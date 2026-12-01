"""Discrete-time survival metrics and Kaplan-Meier visualization."""

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import os

import matplotlib.pyplot as plt

from lifelines import KaplanMeierFitter
from lifelines.plotting import add_at_risk_counts
from lifelines.statistics import logrank_test
from lifelines.utils import concordance_index

from sksurv.metrics import (
    brier_score,
    concordance_index_censored,
    integrated_brier_score,
)
from sksurv.util import Surv


class DiscreteSurvivalMetrics:
    """Evaluate patient-level discrete-time survival predictions."""

    def __init__(
        self,
        event_times,
        event_observed,
        logits_or_hazard,
        survival_train=None,
        train_bins=None,
        patient_ids=None,
    ):
        """Accept logits [patients, bins] and event flags (1=event, 0=censored)."""
        self.event_times = np.array(event_times)
        self.event_observed = np.array(event_observed)
        self.patient_ids = patient_ids

        self.logits_or_hazard = np.array(logits_or_hazard)

        self.hazard = 1 / (1 + np.exp(-self.logits_or_hazard))
        self.survival = np.cumprod(1 - self.hazard, axis=1)
        self.risk_score = -np.sum(self.survival, axis=1)
        self.surv_struct = Surv.from_arrays(
            event=(self.event_observed == 1), time=self.event_times
        )

    def c_index(self):
        # Lifelines expects higher scores to indicate longer survival.
        return concordance_index(
            self.event_times, -self.risk_score, self.event_observed
        )

    def sksurv_c_index(self):
        return concordance_index_censored(
            self.event_observed.astype(bool), self.event_times, self.risk_score
        )[0]

    def brier_score(self, times, survival_train=None):
        _, scores = brier_score(
            survival_train, self.surv_struct, estimate=self.survival, times=times
        )
        return scores

    def ibs(self, times, survival_train=None):
        print("\n=== [DEBUG] ibs Function Check ===")
        print(f"Evaluation Times: {times}")
        print(f"Number of eval times: {len(times)}")
        print(f"Survival Matrix columns used: {self.survival.shape[1]}")

        if len(times) != self.survival.shape[1]:
            print(
                f"⚠️ Dimension Mismatch: Times({len(times)}) vs Survival Columns({self.survival.shape[1]})"
            )

        return integrated_brier_score(
            survival_train, self.surv_struct, estimate=self.survival[:, :3], times=times
        )

    def plot_km_curve(self, save_path=None, threshold=None):
        if threshold is None:
            threshold = np.median(self.risk_score)

        high_mask = self.risk_score >= threshold
        low_mask = self.risk_score < threshold

        T1, E1 = self.event_times[high_mask], self.event_observed[high_mask]
        T2, E2 = self.event_times[low_mask], self.event_observed[low_mask]

        if len(T1) == 0 or len(T2) == 0:
            print(
                "Warning: One of the risk groups is empty. Skipping Log-rank test and KM plot."
            )
            return None

        try:
            results = logrank_test(
                durations_A=T1, event_observed_A=E1, durations_B=T2, event_observed_B=E2
            )
            p_value = results.p_value
        except Exception as e:
            print(f"Log-rank test failed: {e}")
            p_value = 1.0  # Nonsignificant fallback when the test fails.

        # Leave room for the at-risk table below the axes.
        fig, ax = plt.subplots(figsize=(10, 8))

        kmf_high = KaplanMeierFitter()
        kmf_low = KaplanMeierFitter()

        kmf_high.fit(T1, E1, label="High Risk")
        kmf_high.plot_survival_function(ax=ax, ci_show=True, color="red")

        kmf_low.fit(T2, E2, label="Low Risk")
        kmf_low.plot_survival_function(ax=ax, ci_show=True, color="blue")

        p_text = f"Log-rank p-value: {p_value:.4g}"

        ax.annotate(
            p_text,
            xy=(0.05, 0.05),
            xycoords="axes fraction",
            fontsize=10,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="gray", alpha=0.8),
        )

        ax.set_title("Kaplan-Meier Survival Curves with At-Risk Counts")
        ax.set_xlabel("Time")
        ax.set_ylabel("Survival Probability")
        ax.grid(True, linestyle="--", alpha=0.6)

        add_at_risk_counts(kmf_high, kmf_low, ax=ax)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close()

        return p_value

    def plot_brier_score(self, times, survival_train=None, save_path=None):
        scores = self.brier_score(times, survival_train=survival_train)
        plt.figure(figsize=(8, 6))
        plt.plot(times, scores, marker="o")
        plt.xlabel("Time")
        plt.ylabel("Brier Score")
        plt.title("Brier Score over Time")
        plt.grid(True)
        if save_path:
            plt.savefig(save_path)
        plt.close()

    def save_metrics(self, save_dir, times=None, survival_train=None):
        os.makedirs(save_dir, exist_ok=True)
        os.makedirs(os.path.join(save_dir, "results"), exist_ok=True)

        metrics = {
            "C-index": self.c_index(),
            "Sksurv C-index": self.sksurv_c_index(),
            "Brier Score": None,
            "IBS": None,
            "Dynamic AUC": None,
        }

        if times is not None:
            metrics["IBS"] = self.ibs(times, survival_train=survival_train)

        self.plot_km_curve(save_path=os.path.join(save_dir, "results", "km_curve.png"))

        df = pd.DataFrame.from_dict(metrics, orient="index", columns=["Value"])
        df.to_csv(os.path.join(save_dir, "results", "metrics.csv"))
        return metrics
