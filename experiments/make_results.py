"""Aggregate run files into summary tables and figures."""

from __future__ import annotations

from _common import FIGURES, RESULTS, read_json, write_json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

MODELS = {  # label, colour (fixed order)
    "grad_boost": ("Gradient boosting", "#2a78d6"),
    "random_forest": ("Random forest", "#eb6834"),
    "logreg": ("Logistic regression", "#1baf7a"),
    "autoencoder": ("Autoencoder (benign only)", "#eda100"),
    "iso_forest": ("Isolation forest (benign only)", "#6250d6"),
    "ttl_rule": ("TTL-only rule", "#8d8c87"),
}
CLASSES = ["Generic", "Exploits", "Fuzzers", "DoS", "Reconnaissance", "Analysis", "Backdoor",
           "Shellcode", "Worms"]
METRICS = ["pr_auc", "roc_auc", "fpr_at_90_dr", "fpr_at_95_dr", "fpr_at_99_dr", "test_fpr",
           "detection_rate", "precision", "prevalence"]
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#e4e3df",
                     "axes.axisbelow": True, "legend.frameon": False, "savefig.dpi": 220,
                     "savefig.bbox": "tight"})


def collect() -> dict:
    groups: dict = {}
    for path in sorted((RESULTS / "runs").glob("*.json")):
        r = read_json(path)
        groups.setdefault(f"{r['protocol']}|{r['variant']}|{r['model']}", []).append(r)
    summary = {}
    for key, runs in groups.items():
        entry = {"seeds": len(runs)}
        for block in ("test", "unseen", "on_half"):
            if block not in runs[0]:
                continue
            e = entry[block] = {}
            for m in METRICS:
                v = [r[block][m] for r in runs]
                e[m] = {"mean": float(np.mean(v)), "std": float(np.std(v, ddof=1)),
                        "seeds": v}
            e["per_class_recall"] = {
                c: float(np.mean([r[block]["per_class_recall"][c] for r in runs]))
                for c in runs[0][block]["per_class_recall"]}
        for k in ("seen_fraction", "n_fit", "fit_attacks", "n_test", "fit_seconds", "seconds"):
            entry[k] = float(np.mean([r[k] for r in runs]))
        summary[key] = entry
    summary["total_minutes"] = sum(r["seconds"] for g in groups.values() for r in g) / 60
    return summary


def get(s, protocol, model, variant="flow", block="test"):
    return s[f"{protocol}|{variant}|{model}"][block]


def table(s) -> str:
    lines = []
    for protocol, title in (("capture_ab", "Train January, test February (primary)"),
                            ("capture_ba", "Train February, test January"),
                            ("mixed", "Leakage control: January + half of February, test other half"),
                            ("random", "Random row split over both captures")):
        lines += [f"### {title}", "",
                  "| Model | PR-AUC (mean ± std, 3 seeds) | ROC-AUC | FPR @ 95% detection | "
                  "Detection at val-set 1% FPR | Realised test FPR |", "|---|---|---|---|---|---|"]
        for m, (label, _) in MODELS.items():
            if f"{protocol}|flow|{m}" not in s:
                continue
            t = get(s, protocol, m)
            lines.append(
                f"| {label} | {t['pr_auc']['mean']:.3f} ± {t['pr_auc']['std']:.3f} | "
                f"{t['roc_auc']['mean']:.4f} | {t['fpr_at_95_dr']['mean']:.2%} | "
                f"{t['detection_rate']['mean']:.1%} | {t['test_fpr']['mean']:.2%} |")
        prev = next(v["test"]["prevalence"]["mean"] for k, v in s.items()
                    if k.startswith(protocol + "|"))
        lines += ["", f"Attack prevalence in this test set (PR-AUC of a random ranking): {prev:.3f}.", ""]
    lines += ["### Same February half, with and without February rows in training", "",
              "| Model | PR-AUC Jan only | PR-AUC mixed | FPR@95 Jan only | FPR@95 mixed |",
              "|---|---|---|---|---|"]
    for m, (label, _) in MODELS.items():
        a, b = get(s, "capture_ab", m, block="on_half"), get(s, "mixed", m)
        lines.append(f"| {label} | {a['pr_auc']['mean']:.3f} | {b['pr_auc']['mean']:.3f} | "
                     f"{a['fpr_at_95_dr']['mean']:.2%} | {b['fpr_at_95_dr']['mean']:.2%} |")
    lines += ["", "### Feature ablation", "",
              "| Model | Features | PR-AUC Jan→Feb | PR-AUC mixed | FPR@95 Jan→Feb |",
              "|---|---|---|---|---|"]
    for m in ("grad_boost", "logreg"):
        for v in ("with_ids", "flow", "no_ttl", "no_ttl_ct"):
            a, b = get(s, "capture_ab", m, v), get(s, "mixed", m, v)
            lines.append(f"| {MODELS[m][0]} | {v} | {a['pr_auc']['mean']:.3f} ± "
                         f"{a['pr_auc']['std']:.3f} | {b['pr_auc']['mean']:.3f} | "
                         f"{a['fpr_at_95_dr']['mean']:.2%} |")
    lines += ["", f"Total fit-and-score time of all runs: {s['total_minutes']:.1f} min."]
    return "\n".join(lines) + "\n"


def fig_pr(s):
    fig, ax = plt.subplots(figsize=(5.8, 3.6))
    for m, (label, colour) in MODELS.items():
        r = read_json(RESULTS / "runs" / f"capture_ab__flow__{m}__0.json")
        ax.plot(r["pr_curve"]["recall"], r["pr_curve"]["precision"], color=colour, label=label)
    prev = get(s, "capture_ab", "logreg")["prevalence"]["mean"]
    ax.axhline(prev, color="#52514e", ls=":", lw=1)
    ax.text(0.01, prev + 0.015, f"prevalence {prev:.2f}", fontsize=7.5, color="#52514e")
    ax.set(xlabel="recall", ylabel="precision", xlim=(0, 1), ylim=(0, 1.02),
           title="Train January, test February (seed 0)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)
    fig.savefig(FIGURES / "pr_curves.png")
    plt.close(fig)


def fig_inflation(s):
    names = list(MODELS)
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.0), sharey=True)
    y = np.arange(len(names))
    for ax, metric, title in zip(axes, ("pr_auc", "fpr_at_95_dr"),
                                 ("PR-AUC (higher is better)",
                                  "FPR at 95% detection (lower is better)")):
        for off, (protocol, block, label, colour) in zip(
                (-0.19, 0.19), (("capture_ab", "on_half", "train: January only", "#2a78d6"),
                                ("mixed", "test", "train: January + February rows", "#eb6834"))):
            vals = [get(s, protocol, m, block=block)[metric] for m in names]
            scale = 100 if metric.startswith("fpr") else 1
            ax.barh(y + off, [v["mean"] * scale for v in vals], 0.36, color=colour, label=label)
            for i, v in enumerate(vals):
                ax.scatter([x * scale for x in v["seeds"]], [i + off] * 3, s=7, color="black", zorder=3)
        ax.set_title(title, fontsize=9)
        ax.grid(axis="y", visible=False)
    axes[1].set_xlabel("% of benign flows flagged")
    axes[0].set_yticks(y, [MODELS[m][0] for m in names])
    axes[0].invert_yaxis()
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center",
               bbox_to_anchor=(0.55, -0.07), ncol=2)
    fig.suptitle("Identical February test rows (dots = seeds)", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(FIGURES / "leakage_inflation.png")
    plt.close(fig)


def fig_per_class(s):
    # At the January-calibrated threshold nearly everything alerts, so classes are compared
    # at a true 1% February false-positive rate (see threshold_study.py).
    names = list(MODELS)[:-1]  # the TTL rule has no operating point at or below 1% FPR
    runs = read_json(RESULTS / "thresholds.json")["models"]
    data = np.array([[np.mean([r["per_class_recall"][c] for r in runs[m]["oracle"]])
                      for c in CLASSES] for m in names])
    counts = read_json(RESULTS / "dataset.json")["class_by_capture"]
    fig, ax = plt.subplots(figsize=(6.8, 3.0))
    ax.imshow(data, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for i in range(len(names)):
        for j in range(len(CLASSES)):
            ax.text(j, i, f"{data[i, j]:.2f}", ha="center", va="center", fontsize=7.5,
                    color="white" if data[i, j] > 0.55 else "black")
    ax.set_xticks(range(len(CLASSES)),
                  [f"{c}\n{counts[c][0]:,} / {counts[c][1]:,}" for c in CLASSES],
                  fontsize=6.8, rotation=35, ha="right")
    ax.set_yticks(range(len(names)), [MODELS[m][0] for m in names])
    ax.grid(False)
    ax.set_title("Train January, test February: recall by class at a true 1% test FPR\n"
                 "(under each class: flows in January / February)", fontsize=9)
    fig.savefig(FIGURES / "per_class_recall.png")
    plt.close(fig)


def fig_ablation(s):
    variants = [("with_ids", "+ IPs, ports"), ("flow", "flow features"),
                ("no_ttl", "no TTL"), ("no_ttl_ct", "no TTL, no ct_*")]
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.7), sharey=True)
    x = np.arange(len(variants))
    for ax, protocol, title in zip(axes, ("capture_ab", "mixed"),
                                   ("train Jan, test Feb", "mixed-capture training")):
        for off, m in ((-0.19, "grad_boost"), (0.19, "logreg")):
            vals = [get(s, protocol, m, v)["pr_auc"] for v, _ in variants]
            ax.bar(x + off, [v["mean"] for v in vals], 0.36, color=MODELS[m][1], label=MODELS[m][0])
            for i, v in enumerate(vals):
                ax.scatter([i + off] * 3, v["seeds"], s=7, color="black", zorder=3)
        ax.set_xticks(x, [l for _, l in variants], rotation=25, ha="right")
        ax.set_title(title, fontsize=9)
        ax.set_ylim(0, 1.02)
    axes[0].set_ylabel("PR-AUC")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center",
               bbox_to_anchor=(0.5, -0.12), ncol=2)
    fig.tight_layout()
    fig.savefig(FIGURES / "ablation.png")
    plt.close(fig)


def fig_importance():
    imp = read_json(RESULTS / "importance.json")["flow"]
    names = np.array(imp["features"])
    jan = np.mean(imp["permutation"]["jan_holdout"], axis=0)
    feb = np.mean(imp["permutation"]["feb_test"], axis=0)
    shap = np.mean([g["mean_abs"] for g in imp["shapley"].values()], axis=0)
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.4))
    order = np.argsort(-np.maximum(jan, feb))[:10]
    y = np.arange(len(order))
    axes[0].barh(y - 0.19, jan[order], 0.36, color="#2a78d6", label="January holdout")
    axes[0].barh(y + 0.19, feb[order], 0.36, color="#eb6834", label="February test")
    axes[0].set_yticks(y, names[order])
    axes[0].set_title("Permutation: fall in PR-AUC", fontsize=9)
    axes[0].legend(fontsize=7.5)
    order2 = np.argsort(-shap)[:10]
    axes[1].barh(y, shap[order2], 0.6, color="#2a78d6")
    axes[1].set_yticks(y, names[order2])
    axes[1].set_title("Mean |Shapley value| (log-odds)", fontsize=9)
    for ax in axes:
        ax.invert_yaxis()
        ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(FIGURES / "importance.png")
    plt.close(fig)


def fig_sttl():
    art = read_json(RESULTS / "artifacts.json")["sttl"]
    values = sorted({v for d in art.values() for v, f in d.items() if f > 0.01}, key=int)
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.3), sharey=True)
    x = np.arange(len(values))
    for ax, cap, title in zip(axes, (0, 1), ("January", "February")):
        for off, lab, label, colour in ((-0.19, 0, "benign", "#2a78d6"), (0.19, 1, "attack", "#eb6834")):
            ax.bar(x + off, [art[f"{cap}_{lab}"].get(v, 0) for v in values], 0.36, color=colour,
                   label=label)
        ax.set_xticks(x, values)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("source TTL (sttl)")
    axes[0].set_ylabel("share of the class")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "sttl.png")
    plt.close(fig)


def fig_pipeline():
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    ax.set(xlim=(0, 12), ylim=(0, 4.4))
    ax.axis("off")

    def box(x, y, title, text, w=2.5, fill="#eef2f8"):
        ax.add_patch(FancyBboxPatch((x, y), w, 1.5, boxstyle="round,pad=0.02,rounding_size=0.12",
                                    facecolor=fill, edgecolor="#1f4e9c", lw=1.2))
        ax.text(x + w / 2, y + 1.2, title, ha="center", fontsize=8.5, color="#1f4e9c", weight="bold")
        ax.text(x + w / 2, y + 0.5, text, ha="center", va="center", fontsize=7.3)

    def arrow(a, b):
        ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="-|>", color="#5a6270"))

    box(0.1, 2.7, "January capture", "earlier 80%: fit\n(300k sampled)")
    box(0.1, 0.4, "January, last 20%", "validation: sets the\nalert threshold")
    box(3.2, 2.7, "Encoder", "drop IPs, ports, time\nstatistics from fit rows only")
    box(6.3, 2.7, "Detectors", "LogReg · RF · boosting\niForest · autoencoder")
    box(9.4, 2.7, "Scores", "higher = more\nsuspicious", w=2.4)
    box(3.2, 0.4, "Threshold", "99th percentile of\nbenign validation scores")
    box(6.3, 0.4, "February capture", "weeks later\nnever seen in training", fill="#dde6f5")
    box(9.4, 0.4, "Report", "PR-AUC, FPR@95\nper-class recall, test FPR", w=2.4)
    arrow((2.65, 3.45), (3.15, 3.45))
    arrow((5.75, 3.45), (6.25, 3.45))
    arrow((8.85, 3.45), (9.35, 3.45))
    arrow((1.35, 2.65), (1.35, 1.95))
    arrow((2.65, 1.15), (3.15, 1.15))
    arrow((7.55, 1.95), (7.55, 2.65))
    arrow((10.6, 2.65), (10.6, 1.95))
    ax.plot([4.45, 4.45, 10.0], [0.37, 0.12, 0.12], color="#5a6270", lw=1)
    arrow((10.0, 0.12), (10.0, 0.37))
    fig.savefig(FIGURES / "pipeline.png")
    plt.close(fig)


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    s = collect()
    write_json(RESULTS / "summary.json", s)
    (RESULTS / "summary.md").write_text(table(s), encoding="utf-8")
    for f in (fig_pr, fig_inflation, fig_per_class, fig_ablation):
        f(s)
    fig_importance()
    fig_sttl()
    fig_pipeline()
    print("wrote summary and figures")


if __name__ == "__main__":
    main()
