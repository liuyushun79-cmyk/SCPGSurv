import os

import h5py
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .clinical_schema import (
    CATEGORY_MAPS,
    UNKNOWN_TOKEN,
    normalize_clinical_category,
)


class WSISurvivalDataset(Dataset):
    """Load per-patient WSI features and clinical data for survival prediction."""

    def __init__(
        self,
        csv_path,
        wsi_feature_dirs,
        coords_dirs,
        time_col="DFS_months",
        event_col="DFS_status",
        n_bins=4,
        eps=1e-6,
        save_summary=True,
        desc="Train_Val",
        known_categories=None,
        bins=None,
        continuous_medians=None,
        summary_dir=None,
    ):
        self.df = pd.read_csv(csv_path, dtype=str)
        self.df[time_col] = self.df[time_col].astype(float)
        self.df[event_col] = self.df[event_col].astype(int)

        self.time_col = time_col
        self.event_col = event_col
        self.n_bins = n_bins
        self.eps = eps
        print("CSV columns:", self.df.columns.tolist())

        self.clin_cols = {
            "sex": "性别",
            "age": "年龄",
            "pathology": "病理类型",
            "diameter": "直径",
            "tnm": "TNM",
        }
        required_cols = (
            [time_col, event_col] + list(self.clin_cols.values()) + ["病理号"]
        )
        missing_cols = [c for c in required_cols if c not in self.df.columns]
        if missing_cols:
            raise ValueError(f"CSV is missing required columns: {missing_cols}")

        # Reuse training-set medians for validation and test data.
        continuous_specs = {
            "age": self.clin_cols["age"],
            "diameter": self.clin_cols["diameter"],
        }
        raw_continuous = {
            name: self.df[column].copy() for name, column in continuous_specs.items()
        }
        numeric_continuous = {
            name: pd.to_numeric(values, errors="coerce").astype(float)
            for name, values in raw_continuous.items()
        }
        invalid_continuous = {
            name: values.isna() | ~np.isfinite(values)
            for name, values in numeric_continuous.items()
        }

        if continuous_medians is None:
            self.continuous_medians = {}
            for name, values in numeric_continuous.items():
                valid_values = values[~invalid_continuous[name]]
                if valid_values.empty:
                    raise ValueError(
                        f"Continuous clinical variable {continuous_specs[name]!r} "
                        "has no valid numeric values; cannot compute a median."
                    )
                self.continuous_medians[name] = float(valid_values.median())
            print(f"Continuous-variable medians computed from the current data: {self.continuous_medians}")
        else:
            required_medians = set(continuous_specs)
            missing_medians = required_medians - set(continuous_medians)
            if missing_medians:
                raise ValueError(
                    f"continuous_medians is missing fields: {sorted(missing_medians)}"
                )
            self.continuous_medians = {
                name: float(continuous_medians[name]) for name in continuous_specs
            }
            invalid_medians = {
                name: value
                for name, value in self.continuous_medians.items()
                if not np.isfinite(value)
            }
            if invalid_medians:
                raise ValueError(f"continuous_medians contains non-finite values: {invalid_medians}")
            print(f"Reusing continuous-variable medians: {self.continuous_medians}")

        for name, column in continuous_specs.items():
            invalid_mask = invalid_continuous[name]
            if invalid_mask.any():
                invalid_counts = (
                    raw_continuous[name][invalid_mask]
                    .fillna("<MISSING>")
                    .astype(str)
                    .value_counts(dropna=False)
                    .to_dict()
                )
                print(
                    f"Warning: {column} contains {int(invalid_mask.sum())} missing, "
                    "non-numeric, or non-finite values; imputing with median "
                    f"{self.continuous_medians[name]:g}: "
                    f"{invalid_counts}"
                )
            encoded_column = f"__{name}_numeric"
            self.df[encoded_column] = numeric_continuous[name].mask(
                invalid_mask,
                self.continuous_medians[name],
            )
        self.patient_to_files = {}
        for feat_dir in wsi_feature_dirs:
            if not os.path.isdir(feat_dir):
                raise FileNotFoundError(f"WSI feature directory does not exist: {feat_dir}")
            pt_files = [f for f in sorted(os.listdir(feat_dir)) if f.endswith(".pt")]
            if not pt_files:
                raise ValueError(
                    f"No .pt feature files found in {feat_dir}; "
                    "check --feature_dirs."
                )
            print(f"Feature directory validated: {feat_dir} ({len(pt_files)} .pt files)")
            for f in pt_files:
                pid = f[:6]
                full_path = os.path.join(feat_dir, f)
                self.patient_to_files.setdefault(pid, []).append(full_path)

        self.patient_to_coords = {}
        for coords_dir in coords_dirs:
            if not os.path.isdir(coords_dir):
                raise FileNotFoundError(f"WSI coordinate directory does not exist: {coords_dir}")
            h5_files = [f for f in sorted(os.listdir(coords_dir)) if f.endswith(".h5")]
            if not h5_files:
                raise ValueError(
                    f"No coordinate .h5 files found in {coords_dir}; "
                    "check that --coords_dirs points to coordinate directories."
                )
            print(f"Coordinate directory validated: {coords_dir} ({len(h5_files)} .h5 files)")
            for f in h5_files:
                pid = f[:6]
                full_path = os.path.join(coords_dir, f)
                self.patient_to_coords.setdefault(pid, []).append(full_path)

        self.feat_to_coord = {}
        for coords_dir in coords_dirs:
            for f in sorted(os.listdir(coords_dir)):
                if f.endswith(".h5"):
                    feat_name = f.replace(".h5", ".pt")
                    self.feat_to_coord[feat_name] = os.path.join(coords_dir, f)

        # Fit time bins on uncensored training events and reuse them for other splits.
        global_min = self.df[time_col].min()
        global_max = self.df[time_col].max()
        print("global_min:", global_min)
        print("global_max:", global_max)

        if bins is None:
            uncensored_df = self.df[self.df[event_col] == 1]
            if len(uncensored_df) < n_bins:
                raise ValueError("Too few uncensored samples for qcut binning; reduce n_bins.")

            _, q_bins = pd.qcut(
                uncensored_df[time_col],
                q=n_bins,
                retbins=True,
                labels=False,
                duplicates="drop",
            )
            if len(q_bins) != n_bins + 1:
                raise ValueError(
                    f"qcut produced {len(q_bins) - 1} valid intervals, "
                    f"but the model requires {n_bins}; check tied survival times or adjust n_bins."
                )
            q_bins[0] = 0
            q_bins[-1] = float("inf")
            print(f"Survival bins computed from the training data: {q_bins}")
        else:
            q_bins = np.asarray(bins, dtype=float).copy()
            if q_bins.ndim != 1 or len(q_bins) != n_bins + 1:
                raise ValueError(
                    f"Provided bins must contain {n_bins + 1} boundaries; got {q_bins}."
                )
            if not np.all(np.diff(q_bins) > 0):
                raise ValueError(f"Bin boundaries must be strictly increasing; got {q_bins}.")
            print(f"Reusing training-set survival bins: {q_bins}")

        self.bins = q_bins

        self.df["label"] = pd.cut(
            self.df[time_col],
            bins=self.bins,
            labels=False,
            right=False,
            include_lowest=True,
        ).astype(int)

        # Reserve index 0 for unknown, missing, or unseen categories.
        self.sex_map = dict(CATEGORY_MAPS["sex"])
        self.pathology_map = dict(CATEGORY_MAPS["pathology"])
        self.tnm_map = dict(CATEGORY_MAPS["tnm"])

        category_specs = {
            "sex": (self.clin_cols["sex"], self.sex_map),
            "pathology": (self.clin_cols["pathology"], self.pathology_map),
            "tnm": (self.clin_cols["tnm"], self.tnm_map),
        }
        self.observed_categories = {}
        for category_name, (column, _) in category_specs.items():
            encoded_column = f"__{category_name}_normalized"
            self.df[encoded_column] = self.df[column].map(
                lambda value: normalize_clinical_category(value, category_name)
            )
            self.observed_categories[category_name] = {
                value
                for value in self.df[encoded_column].unique()
                if value != UNKNOWN_TOKEN
            }

        if known_categories is None:
            # Learn supported categories from the training split only.
            self.known_categories = {
                name: set(values) for name, values in self.observed_categories.items()
            }
        else:
            missing_category_names = set(category_specs) - set(known_categories)
            if missing_category_names:
                raise ValueError(
                    f"known_categories is missing fields: {sorted(missing_category_names)}"
                )
            self.known_categories = {
                name: {
                    value
                    for value in known_categories[name]
                    if value in CATEGORY_MAPS[name] and value != UNKNOWN_TOKEN
                }
                for name in category_specs
            }

        for category_name, (column, category_map) in category_specs.items():
            normalized_column = f"__{category_name}_normalized"
            encoded_column = f"__{category_name}_encoded"
            self.df[encoded_column] = self.df[normalized_column].map(
                lambda value: (
                    value
                    if value in self.known_categories[category_name]
                    else UNKNOWN_TOKEN
                )
            )

            raw_unknown_mask = self.df[normalized_column].eq(UNKNOWN_TOKEN)
            if raw_unknown_mask.any():
                raw_unknown = (
                    self.df.loc[raw_unknown_mask, column]
                    .fillna("<MISSING>")
                    .astype(str)
                    .value_counts(dropna=False)
                    .to_dict()
                )
                print(
                    f"Warning: {column} contains {int(raw_unknown_mask.sum())} "
                    "missing, ambiguous, or unsupported values; "
                    f"encoding as {UNKNOWN_TOKEN}=0: {raw_unknown}"
                )

            unseen_mask = self.df[normalized_column].ne(UNKNOWN_TOKEN) & self.df[
                encoded_column
            ].eq(UNKNOWN_TOKEN)
            if unseen_mask.any():
                unseen_counts = (
                    self.df.loc[unseen_mask, normalized_column].value_counts().to_dict()
                )
                print(
                    f"Warning: {column} contains {int(unseen_mask.sum())} values from categories unseen in training; "
                    f"encoding as {UNKNOWN_TOKEN}=0: {unseen_counts}"
                )

            supported_categories = [
                value
                for value in category_map
                if value in self.known_categories[category_name]
            ]
            print(f"Fixed category mapping for {column}: {category_map}")
            print(f"Training-supported categories for {column}: {supported_categories}")

        self.samples = []
        summary_records = []

        for _, row in self.df.iterrows():
            pid = row["病理号"]

            if pid not in self.patient_to_files:
                print(f"Warning: No .pt feature files found for pathology ID {pid}.")
                continue
            if pid not in self.patient_to_coords:
                print(f"Warning: No coordinate .h5 files found for pathology ID {pid}.")
                continue

            pt_list = self.patient_to_files[pid]
            coord_list = self.patient_to_coords[pid]
            survival_time = float(row[time_col])
            event = int(row[event_col])
            label = int(row["label"])
            sex_idx = self.sex_map[row["__sex_encoded"]]
            pathology_idx = self.pathology_map[row["__pathology_encoded"]]
            tnm_idx = self.tnm_map[row["__tnm_encoded"]]
            age = float(row["__age_numeric"])
            diameter = float(row["__diameter_numeric"])
            cont_vals = torch.tensor([age, diameter], dtype=torch.float)

            self.samples.append(
                (
                    pid,
                    pt_list,
                    coord_list,
                    survival_time,
                    event,
                    label,
                    sex_idx,
                    pathology_idx,
                    tnm_idx,
                    cont_vals,
                )
            )

            summary_records.append(
                {
                    "patient_id": pid,
                    "pt_files": ";".join(self.patient_to_files[pid]),
                    "coords_files": ";".join(coord_list),
                    "survival_time": float(row[self.time_col]),
                    "event": int(row[self.event_col]),
                    "label": int(row["label"]),
                    "sex_idx": sex_idx,
                    "pathology_idx": pathology_idx,
                    "tnm_idx": tnm_idx,
                    "age": age,
                    "diameter": diameter,
                }
            )

        if save_summary:
            output_dir = (
                os.fspath(summary_dir)
                if summary_dir is not None
                else os.path.dirname(os.path.abspath(csv_path))
            )
            os.makedirs(output_dir, exist_ok=True)
            summary_path = os.path.join(
                output_dir, f"{desc.lower()}_dataset_summary.csv"
            )
            pd.DataFrame(summary_records).to_csv(
                summary_path, index=False, encoding="utf-8-sig"
            )
            print(f"Dataset summary saved to: {summary_path}")

        print(f"\nDataset ready: {len(self.samples)} samples")
        print(f"Survival bin boundaries: {self.bins}\n")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        (
            pid,
            pt_files,
            coord_list,
            survival_time,
            event,
            label,
            sex_idx,
            pathology_idx,
            tnm_idx,
            cont_vals,
        ) = self.samples[idx]

        feats = []
        for feat_path in pt_files:
            feat_name = os.path.basename(feat_path)
            coord_path = self.feat_to_coord[feat_name]
            feat = torch.load(feat_path, map_location="cpu", weights_only=True)
            with h5py.File(coord_path, "r") as h5f:
                coord = torch.tensor(h5f["coords"][:], dtype=torch.float)
            if not isinstance(feat, torch.Tensor) or feat.ndim != 2:
                raise ValueError(f"Expected a [N, D] feature tensor: {feat_path}")
            if (
                coord.ndim != 2
                or coord.shape[1] != 2
                or coord.shape[0] != feat.shape[0]
            ):
                raise ValueError(
                    f"Feature/coordinate shape mismatch: {feat_path} and {coord_path}"
                )
            feat_coord = torch.cat([coord, feat], dim=1)
            feats.append(feat_coord)


        return (
            feats,
            torch.tensor(survival_time, dtype=torch.float),
            torch.tensor(event, dtype=torch.float),
            pid,
            torch.tensor(label, dtype=torch.long),
            torch.tensor(self.bins, dtype=torch.float),
            torch.tensor(sex_idx, dtype=torch.long),
            torch.tensor(pathology_idx, dtype=torch.long),
            torch.tensor(tnm_idx, dtype=torch.long),
            cont_vals,
        )
