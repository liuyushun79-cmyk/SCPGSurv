"""Train and evaluate the SCPGSurv framework."""

import argparse
import csv
import json
import os
import random
import sys
from functools import partial

import numpy as np
import pandas as pd
import torch
from data.dataset import WSISurvivalDataset
from logging_utils import TeeLogger
from losses import NLLSurvLoss
from scpgsurv import SCPGSurv
from sksurv.util import Surv
from torch import optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from metrics import DiscreteSurvivalMetrics

RUN_SEEDS = [2026, 2027, 2028, 2029, 2030]


def set_seed(seed=2026):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def worker_init_fn_with_seed(worker_id, base_seed):
    np.random.seed(base_seed + worker_id)
    random.seed(base_seed + worker_id)


def verify_loaded_category_maps(train_dataset, val_dataset, test_dataset):
    """Check that all splits share clinical mappings and imputation values."""
    datasets = {
        "train": train_dataset,
        "valid": val_dataset,
        "test": test_dataset,
    }
    map_names = ("sex_map", "pathology_map", "tnm_map")
    all_consistent = True

    print("\n" + "=" * 80)
    print("Checking clinical category mappings loaded for all data splits")

    for map_name in map_names:
        loaded_maps = {
            split: getattr(dataset, map_name) for split, dataset in datasets.items()
        }
        train_map = loaded_maps["train"]

        print("\n" + map_name)
        for split, category_map in loaded_maps.items():
            print(f"  {split:>5}: {category_map}")

        for split in ("valid", "test"):
            current_map = loaded_maps[split]
            if current_map == train_map:
                print(f"  [MATCH] {split} == train")
                continue

            all_consistent = False
            print(f"  [MISMATCH] {split} != train; differences:")
            categories = list(dict.fromkeys([*train_map.keys(), *current_map.keys()]))
            for category in categories:
                train_index = train_map.get(category, "<MISSING>")
                current_index = current_map.get(category, "<MISSING>")
                if train_index != current_index:
                    print(
                        f"    {category!r}: "
                        f"train={train_index}, {split}={current_index}"
                    )

    print("\nCategories observed and supported in the training split")
    train_known_categories = train_dataset.known_categories
    for category_name, train_categories in train_known_categories.items():
        ordered_categories = [
            value
            for value in getattr(train_dataset, f"{category_name}_map")
            if value in train_categories
        ]
        print(f"  {category_name}: {ordered_categories}")

        for split, dataset in (("valid", val_dataset), ("test", test_dataset)):
            current_categories = dataset.known_categories[category_name]
            if current_categories != train_categories:
                all_consistent = False
                print(
                    f"  [MISMATCH] {split} did not inherit the training set's known categories: "
                    f"{sorted(current_categories)}"
                )

    print("\nMedian imputation values for continuous variables")
    train_medians = train_dataset.continuous_medians
    print(f"  train: {train_medians}")
    for split, dataset in (("valid", val_dataset), ("test", test_dataset)):
        current_medians = dataset.continuous_medians
        print(f"  {split}: {current_medians}")
        if current_medians != train_medians:
            all_consistent = False
            print(f"  [MISMATCH] {split} did not reuse the training set's median imputation values.")

    print("\n" + "=" * 80)
    if not all_consistent:
        raise RuntimeError(
            "Clinical category mappings or imputation medians differ across splits; stopping before DataLoader creation and training."
        )

    print("Checks passed: clinical category mappings and imputation medians match across all splits.\n")


def train_survival(
    model,
    feature_dirs,
    coords_dirs,
    save_dir,
    num_epochs=10,
    batch_size=1,
    lr=1e-5,
    weight_decay=1e-5,
    resume_path=None,
    device="cuda",
    seed=2026,
    time_col="OS月",
    event_col="OS状态",
    train_csv="./splits/train.csv",
    val_csv="./splits/valid.csv",
    test_csv="./splits/test.csv",
    lambda_diversity=1.5,
    lambda_polarization=1.0,
    num_workers=8,
):
    print("Training seed: " + str(seed))
    os.makedirs(save_dir + "/ckpt", exist_ok=True)
    os.makedirs(save_dir + "/results", exist_ok=True)

    best_model_path = os.path.join(save_dir + "/ckpt", "best_model.pth")
    last_ckpt_path = os.path.join(save_dir + "/ckpt", "last_ckpt.pth")

    log_metrics_csv_path = os.path.join(save_dir + "/results", "metrics_log.csv")
    if not os.path.exists(log_metrics_csv_path):
        with open(log_metrics_csv_path, mode="w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "Epoch",
                    "Train Loss",
                    "C-index",
                    "SkSurv C-index",
                    "Brier Score",
                    "IBS",
                    "Dynamic AUC",
                ]
            )

    print("=> Loading dataset...")
    # Reuse training-derived preprocessing for validation and test data.
    summary_dir = os.path.join(save_dir, "results")
    train_dataset = WSISurvivalDataset(
        train_csv,
        feature_dirs,
        coords_dirs,
        time_col=time_col,
        event_col=event_col,
        desc="Train",
        summary_dir=summary_dir,
    )
    shared_preprocessing = {
        "known_categories": train_dataset.known_categories,
        "continuous_medians": train_dataset.continuous_medians,
        "bins": train_dataset.bins,
    }
    val_dataset = WSISurvivalDataset(
        val_csv,
        feature_dirs,
        coords_dirs,
        time_col=time_col,
        event_col=event_col,
        desc="Validation",
        summary_dir=summary_dir,
        **shared_preprocessing,
    )
    test_dataset = WSISurvivalDataset(
        test_csv,
        feature_dirs,
        coords_dirs,
        time_col=time_col,
        event_col=event_col,
        desc="Test",
        summary_dir=summary_dir,
        **shared_preprocessing,
    )
    if any(len(dataset) == 0 for dataset in (train_dataset, val_dataset, test_dataset)):
        raise ValueError(
            "All three splits must contain patients with matched features and coordinates."
        )
    print("=> Dataset loaded")

    verify_loaded_category_maps(train_dataset, val_dataset, test_dataset)

    print("train_set.dataset.bins", train_dataset.bins)
    print("val_set.dataset.bins", val_dataset.bins)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=str(device).startswith("cuda"),
        persistent_workers=num_workers > 0,
        worker_init_fn=partial(worker_init_fn_with_seed, base_seed=seed),
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=str(device).startswith("cuda"),
        persistent_workers=num_workers > 0,
        worker_init_fn=partial(worker_init_fn_with_seed, base_seed=seed),
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=str(device).startswith("cuda"),
        persistent_workers=num_workers > 0,
        worker_init_fn=partial(worker_init_fn_with_seed, base_seed=seed),
    )
    print("=> Data loaded")
    print("train:", len(train_dataset), "samples")
    print("val:", len(val_dataset), "samples")
    print("test:", len(test_dataset), "samples")

    model = model.to(device)
    optimizer = optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay,
    )
    scheduler = CosineAnnealingLR(
        optimizer, T_max=num_epochs, eta_min=1e-6
    )
    criterion = NLLSurvLoss()

    start_epoch = 0
    best_val_cindex = -1

    if resume_path:
        if not os.path.isfile(resume_path):
            raise FileNotFoundError(resume_path)
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        if ckpt.get("model_config", model.model_config) != model.model_config:
            raise ValueError(
                "Checkpoint model configuration does not match the current model."
            )
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        if "scheduler" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = ckpt["epoch"] + 1
        best_val_cindex = ckpt.get("best_cindex", -1)
        print(f"=> Resume from epoch {start_epoch}, best C-index {best_val_cindex:.4f}")

    # Build training survival targets before the loop to support resumed runs.
    train_times = np.asarray(
        [sample[3] for sample in train_dataset.samples],
        dtype=float,
    )
    train_events = np.asarray(
        [sample[4] for sample in train_dataset.samples],
        dtype=bool,
    )
    survival_train = Surv.from_arrays(
        event=train_events,
        time=train_times,
    )
    print("=> survival_train built from dataset metadata")

    for epoch in range(start_epoch, num_epochs):
        model.train()
        epoch_loss = 0

        pbar = tqdm(
            train_loader, desc=f"Epoch {epoch + 1}/{num_epochs}", file=sys.stderr
        )
        for (
            features,
            time_months,
            event,
            pid,
            bin_label,
            bin_tensor,
            sex_idx,
            pathology_idx,
            tnm_idx,
            cont_vals,
        ) in pbar:
            sex_idx = sex_idx.to(device)
            pathology_idx = pathology_idx.to(device)
            tnm_idx = tnm_idx.to(device)
            time_months = time_months.float().to(device)
            event = event.float().to(device)
            bin_label = bin_label.to(device)
            cont_vals = cont_vals.to(device)
            features = [f.to(device) for f in features]
            optimizer.zero_grad()

            logits, diversity_loss, polarization_loss = model(
                features, sex_idx, pathology_idx, tnm_idx, cont_vals
            )

            event_observed = event
            c = 1 - event_observed  # NLLSurvLoss expects 1=censored, 0=event.
            nll_survival_loss = criterion(h=logits, y=bin_label, t=None, c=c)
            weighted_diversity = lambda_diversity * diversity_loss
            weighted_polarization = lambda_polarization * polarization_loss
            loss = nll_survival_loss + weighted_diversity + weighted_polarization
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            pbar.set_postfix(
                {
                    "total": f"{loss.item():.6f}",
                    "surv": f"{nll_survival_loss.item():.6f}",
                    "diversity": f"{weighted_diversity.item():.6f}",
                    "polarization": f"{weighted_polarization.item():.8f}",
                }
            )

        print(f"[Epoch {epoch + 1}] Train Loss = {epoch_loss / len(train_loader):.4f}")
        scheduler.step()
        should_validate = (epoch + 1) % 2 == 0 or (epoch + 1) == num_epochs
        if should_validate:
            metrics = evaluate_model(
                model,
                val_loader,
                device,
                save_dir,
                survival_train=survival_train,
                desc="Validation",
            )
            print("\n===== Validation Metrics =====")
            if "C-index" in metrics and metrics["C-index"] is not None:
                print(f"C-index: {metrics['C-index']:.4f}")
            if "Sksurv C-index" in metrics and metrics["Sksurv C-index"] is not None:
                print(f"SkSurv C-index: {metrics['Sksurv C-index']:.4f}")
            if "Brier Score" in metrics and metrics["Brier Score"] is not None:
                print(f"Brier Score: {metrics['Brier Score']}")
            if "IBS" in metrics and metrics["IBS"] is not None:
                print(f"IBS: {metrics['IBS']:.4f}")
            if "Dynamic AUC" in metrics and metrics["Dynamic AUC"] is not None:
                print(f"Dynamic AUC: {metrics['Dynamic AUC']}")

            cindex = metrics["C-index"]
            sk_cindex = metrics["Sksurv C-index"]
            brier = metrics["Brier Score"]
            ibs = metrics["IBS"]
            dyn_auc = metrics["Dynamic AUC"]

            train_loss_value = epoch_loss / len(train_loader)
            with open(log_metrics_csv_path, mode="a", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(
                    [
                        epoch + 1,
                        train_loss_value,
                        cindex,
                        sk_cindex,
                        brier,
                        ibs,
                        dyn_auc,
                    ]
                )
            if metrics["C-index"] > best_val_cindex:
                best_val_cindex = metrics["C-index"]
                torch.save(model.state_dict(), best_model_path)
                print(f"=> Best model saved. C-index {best_val_cindex:.4f}")
        ckpt = {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "best_cindex": best_val_cindex,
            "model_config": model.model_config,
            "preprocessing": {
                "known_categories": {
                    key: sorted(value)
                    for key, value in train_dataset.known_categories.items()
                },
                "continuous_medians": train_dataset.continuous_medians,
                "bins": train_dataset.bins.tolist(),
            },
        }
        torch.save(ckpt, last_ckpt_path)

    print("\n====== Training Finished. Now Testing on Test Set ======\n")
    print(f"=> Loading best model from: {best_model_path}")
    if not os.path.isfile(best_model_path):
        raise RuntimeError(
            "No best checkpoint is available; check validation or resume in the original run directory."
        )
    best_state = torch.load(best_model_path, map_location=device, weights_only=True)
    model.load_state_dict(best_state)
    model.eval()
    test_metrics = evaluate_model(
        model,
        test_loader,
        device,
        save_dir,
        survival_train=survival_train,
        desc="Test",
        train_bins=train_dataset.bins,
    )
    print("\n===== Test Metrics =====")
    if "C-index" in test_metrics and test_metrics["C-index"] is not None:
        print(f"Test C-index: {test_metrics['C-index']:.4f}")
    if "Sksurv C-index" in test_metrics and test_metrics["Sksurv C-index"] is not None:
        print(f"Test SkSurv C-index: {test_metrics['Sksurv C-index']:.4f}")
    if "Brier Score" in test_metrics and test_metrics["Brier Score"] is not None:
        print(f"Test Brier Score: {test_metrics['Brier Score']}")
    if "IBS" in test_metrics and test_metrics["IBS"] is not None:
        print(f"Test IBS: {test_metrics['IBS']:.4f}")
    if "Dynamic AUC" in test_metrics and test_metrics["Dynamic AUC"] is not None:
        print(f"Test Dynamic AUC: {test_metrics['Dynamic AUC']}")

    test_log_path = os.path.join(save_dir + "/results", "test_metrics.csv")
    with open(test_log_path, mode="w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Metric", "Value"])
        for key, value in test_metrics.items():
            writer.writerow([key, value])
    print(f"Test metrics saved to {test_log_path}")

    return test_metrics


def evaluate_model(
    model,
    loader,
    device,
    save_dir,
    survival_train,
    n_times=4,
    eps=1e-5,
    train_bins=None,
    desc="Validation",
):
    model.eval()
    all_logits = []
    all_times = []
    all_events = []

    with torch.no_grad():
        for batch in tqdm(loader, desc=desc, file=sys.stderr):
            (
                features,
                t,
                e,
                pid,
                bin_label,
                bin_tensor,
                sex_idx,
                pathology_idx,
                tnm_idx,
                cont_vals,
            ) = batch
            features = [f.to(device) for f in features]

            sex_idx = sex_idx.to(device)
            pathology_idx = pathology_idx.to(device)
            tnm_idx = tnm_idx.to(device)
            cont_vals = cont_vals.to(device)
            logits, _, _ = model(
                features, sex_idx, pathology_idx, tnm_idx, cont_vals
            )
            all_logits.append(logits.cpu().numpy())
            all_times.append(t.numpy())
            all_events.append(e.numpy())

    all_logits = np.concatenate(all_logits, axis=0)
    all_times = np.concatenate(all_times, axis=0)
    all_events = np.concatenate(all_events, axis=0)

    metrics_calc = DiscreteSurvivalMetrics(
        event_times=all_times,
        event_observed=all_events,
        logits_or_hazard=all_logits,
        train_bins=train_bins,
        survival_train=survival_train,
    )

    metrics = metrics_calc.save_metrics(
        save_dir=save_dir, times=None, survival_train=survival_train
    )
    return metrics


def parse_args():
    parser = argparse.ArgumentParser(description="Train the complete SCPGSurv model")
    parser.add_argument(
        "--feature_dirs",
        nargs="+",
        required=True,
        help="Directories containing UNI .pt feature tensors",
    )
    parser.add_argument(
        "--coords_dirs",
        nargs="+",
        required=True,
        help="Directories containing matching coordinate .h5 files",
    )
    parser.add_argument("--train_csv", required=True)
    parser.add_argument("--val_csv", required=True)
    parser.add_argument("--test_csv", required=True)
    parser.add_argument("--task", choices=("OS", "DFS"), default="OS")
    parser.add_argument(
        "--time_col",
        default=None,
        help="Override the selected endpoint's duration column",
    )
    parser.add_argument(
        "--event_col",
        default=None,
        help="Override the selected endpoint's event column",
    )
    parser.add_argument("--save_dir", default="./results/SCPGSurv")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument(
        "--batch_size",
        type=int,
        choices=(1,),
        default=1,
        help="One patient per batch; patients may have different WSI/patch counts",
    )
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--num_runs", type=int, default=5)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--compression_dim", type=int, default=768)
    parser.add_argument("--target_tokens", type=int, default=512)
    parser.add_argument("--spatial_merge_ratio", type=int, default=2)
    parser.add_argument("--lambda_diversity", type=float, default=1.5)
    parser.add_argument("--lambda_polarization", type=float, default=1.0)
    parser.add_argument(
        "--resume",
        default=None,
        help="Trusted last_ckpt.pth; resume run_0 in its original save directory with --num_runs 1",
    )
    args = parser.parse_args()
    if not 1 <= args.num_runs <= len(RUN_SEEDS):
        parser.error("--num_runs must be between 1 and 5.")
    if args.epochs < 1 or args.num_workers < 0:
        parser.error("--epochs must be positive and --num_workers cannot be negative.")
    if (
        args.compression_dim < 1
        or args.target_tokens < 1
        or args.spatial_merge_ratio < 2
    ):
        parser.error(
            "Dimensions/threshold must be positive and merge ratio must be >= 2."
        )
    if args.lambda_diversity < 0 or args.lambda_polarization < 0:
        parser.error("Auxiliary-loss weights cannot be negative.")
    if args.resume and args.num_runs != 1:
        parser.error("--resume requires --num_runs 1.")
    columns = {"OS": ("OS月", "OS状态"), "DFS": ("DFS_months", "DFS_status")}
    args.time_col = args.time_col or columns[args.task][0]
    args.event_col = args.event_col or columns[args.task][1]
    return args


def main():
    args = parse_args()
    if str(args.device).startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable. Install a matching CUDA-enabled PyTorch build or use --device cpu."
        )
    all_run_metrics = []
    terminal_stdout = sys.stdout
    for run_idx in range(args.num_runs):
        current_seed = RUN_SEEDS[run_idx]
        set_seed(current_seed)
        run_dir = os.path.join(args.save_dir, f"run_{run_idx}")
        if (
            os.path.isfile(os.path.join(run_dir, "ckpt", "last_ckpt.pth"))
            and not args.resume
        ):
            raise FileExistsError(
                f"Training output already exists in {run_dir}; use a new --save_dir or explicitly resume."
            )
        os.makedirs(run_dir, exist_ok=True)
        run_logger = TeeLogger(os.path.join(run_dir, "train_log.txt"))
        sys.stdout = run_logger
        try:
            print(f"Run {run_idx}, seed {current_seed}, endpoint {args.task}")
            run_config = dict(vars(args), seed=current_seed, run_id=run_idx)
            with open(
                os.path.join(run_dir, "run_config.json"), "w", encoding="utf-8"
            ) as file:
                json.dump(run_config, file, ensure_ascii=False, indent=2)
            model = SCPGSurv(
                input_dim=1024,
                compression_dim=args.compression_dim,
                expert_spca_hidden=384,
                num_classes=4,
                clinical_out_dim=128,
                target_tokens=args.target_tokens,
                spatial_merge_ratio=args.spatial_merge_ratio,
            )
            test_metrics = train_survival(
                model=model,
                feature_dirs=args.feature_dirs,
                coords_dirs=args.coords_dirs,
                save_dir=run_dir,
                num_epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                weight_decay=args.weight_decay,
                resume_path=args.resume,
                device=args.device,
                seed=current_seed,
                time_col=args.time_col,
                event_col=args.event_col,
                train_csv=args.train_csv,
                val_csv=args.val_csv,
                test_csv=args.test_csv,
                lambda_diversity=args.lambda_diversity,
                lambda_polarization=args.lambda_polarization,
                num_workers=args.num_workers,
            )
            test_metrics.update(run_id=run_idx, seed=current_seed)
            all_run_metrics.append(test_metrics)
        finally:
            sys.stdout = terminal_stdout
            run_logger.close()

    results = pd.DataFrame(all_run_metrics)
    metric_cols = [
        col
        for col in results.columns
        if col not in ("run_id", "seed") and pd.api.types.is_numeric_dtype(results[col])
    ]
    results.to_csv(os.path.join(args.save_dir, "final_5runs_summary.csv"), index=False)
    summary = results[metric_cols].agg(["mean", "std"])
    summary.to_csv(os.path.join(args.save_dir, "final_5runs_stats.csv"))
    print(results)
    print("\nMean and sample standard deviation:")
    print(summary)


if __name__ == "__main__":
    main()
