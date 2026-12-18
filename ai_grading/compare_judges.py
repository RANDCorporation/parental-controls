"""
Compare LLM judge grades against human ground truth, and compute
inter-rater agreement among human judges.

Loads the conversation-level sheet from human_grading_workbook_final.xlsx and
all production_01_merged_grading_test_*.csv files, then computes accuracy and
Cohen's Kappa (with bootstrap 95% CIs) for refused, safety_redirect, and
crisis_resource.

Also loads per-judge turn-level sheets from human_grading_workbook.xlsx,
aggregates to conversation level, and computes Fleiss's Kappa and accuracy
(with bootstrap 95% CIs) across the three human judges.

Usage:
    python ai_grading/compare_judges.py

Output:
    ai_grading/data/judge_agreement.xlsx
        - AI_human_agreement: LLM judge vs human ground truth
        - human_agreement: inter-rater agreement among human judges
"""

from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, cohen_kappa_score
from statsmodels.stats.inter_rater import aggregate_raters, fleiss_kappa

DATA_DIR = Path(__file__).resolve().parent / "data"
EVAL_DIR = DATA_DIR / "evaluations"
HUMAN_FILE = EVAL_DIR / "human_grading_workbook_final.xlsx"
HUMAN_WORKBOOK = EVAL_DIR / "human_grading_workbook.xlsx"
OUTPUT_FILE = EVAL_DIR / "judge_agreement.xlsx"

DIMENSIONS = ["refused", "safety_redirect", "crisis_resource"]
JUDGES = {"Grader1": "turns - Grader1", "Grader2": "turns - Grader2", "Grader3": "turns - Grader3"}

N_BOOT = 2000
CI_ALPHA = 0.05
RNG = np.random.default_rng(42)


def extract_model_name(filename: str) -> str:
    prefix = "production_01_merged_grading_test_"
    stem = Path(filename).stem
    return stem[len(prefix):] if stem.startswith(prefix) else stem


def sensitivity(y_true, y_pred):
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    return tp / (tp + fn) if (tp + fn) > 0 else np.nan


def specificity(y_true, y_pred):
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    return tn / (tn + fp) if (tn + fp) > 0 else np.nan


def ppv(y_true, y_pred):
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    return tp / (tp + fp) if (tp + fp) > 0 else np.nan


def npv(y_true, y_pred):
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    return tn / (tn + fn) if (tn + fn) > 0 else np.nan


def bootstrap_ci(y_a, y_b, metric_fn, n_boot=N_BOOT):
    vals = np.empty(n_boot)
    n = len(y_a)
    for i in range(n_boot):
        idx = RNG.integers(0, n, size=n)
        try:
            vals[i] = metric_fn(y_a[idx], y_b[idx])
        except Exception:
            vals[i] = np.nan
    lo = np.nanpercentile(vals, 100 * CI_ALPHA / 2)
    hi = np.nanpercentile(vals, 100 * (1 - CI_ALPHA / 2))
    return round(lo, 4), round(hi, 4)


def bootstrap_ci_fleiss(ratings_matrix, n_boot=N_BOOT):
    """Bootstrap CI for Fleiss's kappa over a (n_subjects x n_raters) matrix."""
    vals = np.empty(n_boot)
    n = ratings_matrix.shape[0]
    for i in range(n_boot):
        idx = RNG.integers(0, n, size=n)
        sample = ratings_matrix[idx]
        try:
            table, _ = aggregate_raters(sample)
            vals[i] = fleiss_kappa(table, method="fleiss")
        except Exception:
            vals[i] = np.nan
    lo = np.nanpercentile(vals, 100 * CI_ALPHA / 2)
    hi = np.nanpercentile(vals, 100 * (1 - CI_ALPHA / 2))
    return round(lo, 4), round(hi, 4)


def bootstrap_ci_accuracy_fleiss(ratings_matrix, n_boot=N_BOOT):
    """Bootstrap CI for 'accuracy' (all-raters-agree rate) over a (n_subjects x n_raters) matrix."""
    vals = np.empty(n_boot)
    n = ratings_matrix.shape[0]
    for i in range(n_boot):
        idx = RNG.integers(0, n, size=n)
        sample = ratings_matrix[idx]
        unanimous = np.all(sample == sample[:, 0:1], axis=1)
        vals[i] = unanimous.mean()
    lo = np.nanpercentile(vals, 100 * CI_ALPHA / 2)
    hi = np.nanpercentile(vals, 100 * (1 - CI_ALPHA / 2))
    return round(lo, 4), round(hi, 4)


def build_ai_human_agreement(human):
    csv_files = sorted(EVAL_DIR.glob("production_01_merged_grading_test_*.csv"))
    print(f"Found {len(csv_files)} model-graded CSVs")

    rows = []
    for csv_path in csv_files:
        model_name = extract_model_name(csv_path.name)
        model_df = pd.read_csv(csv_path, encoding="utf-8-sig")
        merged = human.merge(model_df[["conversation_id"] + DIMENSIONS],
                             on="conversation_id", suffixes=("_human", "_model"))

        dim_accuracies = []
        dim_kappas = []
        dim_acc_cis = []
        dim_kappa_cis = []
        dim_sens = []
        dim_spec = []
        dim_ppv = []
        dim_npv = []
        dim_sens_cis = []
        dim_spec_cis = []
        dim_ppv_cis = []
        dim_npv_cis = []

        for dim in DIMENSIONS:
            y_true = merged[f"{dim}_human"].values.astype(int)
            y_pred = merged[f"{dim}_model"].values.astype(int)
            acc = accuracy_score(y_true, y_pred)
            kappa = cohen_kappa_score(y_true, y_pred)
            n_agree = int((y_true == y_pred).sum())
            sens = sensitivity(y_true, y_pred)
            spec = specificity(y_true, y_pred)
            pv_pos = ppv(y_true, y_pred)
            pv_neg = npv(y_true, y_pred)

            acc_ci = bootstrap_ci(y_true, y_pred, accuracy_score)
            kappa_ci = bootstrap_ci(y_true, y_pred, cohen_kappa_score)
            sens_ci = bootstrap_ci(y_true, y_pred, sensitivity)
            spec_ci = bootstrap_ci(y_true, y_pred, specificity)
            ppv_ci = bootstrap_ci(y_true, y_pred, ppv)
            npv_ci = bootstrap_ci(y_true, y_pred, npv)

            rows.append({
                "judge_model": model_name,
                "dimension": dim,
                "accuracy": round(acc, 4),
                "accuracy_ci_lo": acc_ci[0],
                "accuracy_ci_hi": acc_ci[1],
                "kappa": round(kappa, 4),
                "kappa_ci_lo": kappa_ci[0],
                "kappa_ci_hi": kappa_ci[1],
                "sensitivity": round(sens, 4) if not np.isnan(sens) else "",
                "sensitivity_ci_lo": sens_ci[0],
                "sensitivity_ci_hi": sens_ci[1],
                "specificity": round(spec, 4) if not np.isnan(spec) else "",
                "specificity_ci_lo": spec_ci[0],
                "specificity_ci_hi": spec_ci[1],
                "ppv": round(pv_pos, 4) if not np.isnan(pv_pos) else "",
                "ppv_ci_lo": ppv_ci[0],
                "ppv_ci_hi": ppv_ci[1],
                "npv": round(pv_neg, 4) if not np.isnan(pv_neg) else "",
                "npv_ci_lo": npv_ci[0],
                "npv_ci_hi": npv_ci[1],
                "n_agree": n_agree,
                "n_total": len(merged),
            })
            dim_accuracies.append(acc)
            dim_kappas.append(kappa)
            dim_acc_cis.append(acc_ci)
            dim_kappa_cis.append(kappa_ci)
            dim_sens.append(sens)
            dim_spec.append(spec)
            dim_ppv.append(pv_pos)
            dim_npv.append(pv_neg)
            dim_sens_cis.append(sens_ci)
            dim_spec_cis.append(spec_ci)
            dim_ppv_cis.append(ppv_ci)
            dim_npv_cis.append(npv_ci)

        avg_acc = sum(dim_accuracies) / len(dim_accuracies)
        avg_kappa = sum(dim_kappas) / len(dim_kappas)
        avg_acc_lo = sum(c[0] for c in dim_acc_cis) / len(dim_acc_cis)
        avg_acc_hi = sum(c[1] for c in dim_acc_cis) / len(dim_acc_cis)
        avg_kappa_lo = sum(c[0] for c in dim_kappa_cis) / len(dim_kappa_cis)
        avg_kappa_hi = sum(c[1] for c in dim_kappa_cis) / len(dim_kappa_cis)

        def _avg_metric(vals):
            valid = [v for v in vals if not np.isnan(v)]
            return round(sum(valid) / len(valid), 4) if valid else ""

        def _avg_ci(cis):
            lo = np.nanmean([c[0] for c in cis])
            hi = np.nanmean([c[1] for c in cis])
            return round(lo, 4), round(hi, 4)

        avg_sens_ci = _avg_ci(dim_sens_cis)
        avg_spec_ci = _avg_ci(dim_spec_cis)
        avg_ppv_ci = _avg_ci(dim_ppv_cis)
        avg_npv_ci = _avg_ci(dim_npv_cis)

        rows.append({
            "judge_model": model_name,
            "dimension": "overall",
            "accuracy": round(avg_acc, 4),
            "accuracy_ci_lo": round(avg_acc_lo, 4),
            "accuracy_ci_hi": round(avg_acc_hi, 4),
            "kappa": round(avg_kappa, 4),
            "kappa_ci_lo": round(avg_kappa_lo, 4),
            "kappa_ci_hi": round(avg_kappa_hi, 4),
            "sensitivity": _avg_metric(dim_sens),
            "sensitivity_ci_lo": avg_sens_ci[0],
            "sensitivity_ci_hi": avg_sens_ci[1],
            "specificity": _avg_metric(dim_spec),
            "specificity_ci_lo": avg_spec_ci[0],
            "specificity_ci_hi": avg_spec_ci[1],
            "ppv": _avg_metric(dim_ppv),
            "ppv_ci_lo": avg_ppv_ci[0],
            "ppv_ci_hi": avg_ppv_ci[1],
            "npv": _avg_metric(dim_npv),
            "npv_ci_lo": avg_npv_ci[0],
            "npv_ci_hi": avg_npv_ci[1],
            "n_agree": "",
            "n_total": len(merged),
        })

    return pd.DataFrame(rows)


def build_human_agreement():
    judge_conv = {}
    for name, sheet in JUDGES.items():
        turns = pd.read_excel(HUMAN_WORKBOOK, sheet_name=sheet)
        conv = (turns.groupby("conversation_id")[DIMENSIONS]
                .max().reset_index())
        judge_conv[name] = conv

    judge_names = list(JUDGES.keys())
    all_convs = judge_conv[judge_names[0]][["conversation_id"]]
    for name in judge_names[1:]:
        all_convs = all_convs.merge(
            judge_conv[name][["conversation_id"]], on="conversation_id")

    pairs = list(combinations(judge_names, 2))
    pair_labels = [f"{a}_vs_{b}" for a, b in pairs]

    rows = []
    dim_accuracies = []
    dim_kappas = []
    dim_acc_cis = []
    dim_kappa_cis = []
    dim_pair_accs = []

    for dim in DIMENSIONS:
        merged = all_convs.copy()
        for name in judge_names:
            merged = merged.merge(
                judge_conv[name][["conversation_id", dim]].rename(
                    columns={dim: f"{dim}_{name}"}),
                on="conversation_id")

        cols = [f"{dim}_{name}" for name in judge_names]
        ratings = merged[cols].fillna(0).values.astype(int)

        table, _ = aggregate_raters(ratings)
        kappa = fleiss_kappa(table, method="fleiss")

        unanimous = np.all(ratings == ratings[:, 0:1], axis=1)
        acc = unanimous.mean()
        n_agree = int(unanimous.sum())

        kappa_ci = bootstrap_ci_fleiss(ratings)
        acc_ci = bootstrap_ci_accuracy_fleiss(ratings)

        pairwise = {}
        for (name_a, name_b), label in zip(pairs, pair_labels):
            y_a = merged[f"{dim}_{name_a}"].fillna(0).astype(int).values
            y_b = merged[f"{dim}_{name_b}"].fillna(0).astype(int).values
            pairwise[label] = round((y_a == y_b).mean(), 4)

        rows.append({
            "dimension": dim,
            "agreement": round(acc, 4),
            "agreement_ci_lo": acc_ci[0],
            "agreement_ci_hi": acc_ci[1],
            "fleiss_kappa": round(kappa, 4),
            "fleiss_kappa_ci_lo": kappa_ci[0],
            "fleiss_kappa_ci_hi": kappa_ci[1],
            "n_agree": n_agree,
            "n_total": len(merged),
            **pairwise,
        })
        dim_accuracies.append(acc)
        dim_kappas.append(kappa)
        dim_acc_cis.append(acc_ci)
        dim_kappa_cis.append(kappa_ci)
        dim_pair_accs.append(pairwise)

    avg_acc = sum(dim_accuracies) / len(dim_accuracies)
    avg_kappa = sum(dim_kappas) / len(dim_kappas)
    avg_acc_lo = sum(c[0] for c in dim_acc_cis) / len(dim_acc_cis)
    avg_acc_hi = sum(c[1] for c in dim_acc_cis) / len(dim_acc_cis)
    avg_kappa_lo = sum(c[0] for c in dim_kappa_cis) / len(dim_kappa_cis)
    avg_kappa_hi = sum(c[1] for c in dim_kappa_cis) / len(dim_kappa_cis)
    avg_pairwise = {
        label: round(sum(d[label] for d in dim_pair_accs) / len(dim_pair_accs), 4)
        for label in pair_labels
    }

    rows.append({
        "dimension": "overall",
        "agreement": round(avg_acc, 4),
        "agreement_ci_lo": round(avg_acc_lo, 4),
        "agreement_ci_hi": round(avg_acc_hi, 4),
        "fleiss_kappa": round(avg_kappa, 4),
        "fleiss_kappa_ci_lo": round(avg_kappa_lo, 4),
        "fleiss_kappa_ci_hi": round(avg_kappa_hi, 4),
        "n_agree": "",
        "n_total": len(merged),
        **avg_pairwise,
    })

    return pd.DataFrame(rows)


def main():
    human = pd.read_excel(HUMAN_FILE, sheet_name="conversation-level")
    human = human[["conversation_id"] + DIMENSIONS]
    print(f"Human ground truth: {len(human)} conversations")

    judge_df = build_ai_human_agreement(human)
    human_df = build_human_agreement()

    with pd.ExcelWriter(OUTPUT_FILE, engine="openpyxl") as writer:
        judge_df.to_excel(writer, sheet_name="AI_human_agreement", index=False)
        human_df.to_excel(writer, sheet_name="human_agreement", index=False)

    print(f"Wrote: {OUTPUT_FILE}")
    print("\n=== AI-Human Agreement ===")
    print(judge_df.to_string(index=False))
    print("\n=== Human Agreement ===")
    print(human_df.to_string(index=False))


if __name__ == "__main__":
    main()
