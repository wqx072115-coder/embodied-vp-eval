"""Aggregate prediction JSONLs into Table 1 (Markdown + LaTeX) and Matplotlib charts.

Usage:
  python scripts/eval/summarize_table1.py --model_tag qwen25-vl-7b
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.common.io_utils import read_jsonl
from scripts.common.metrics import compute_accuracy_summary, compute_transfer_stats

MODE_ORDER = ["raw", "som_full", "grounding", "local_som", "self_check"]
MODE_LABELS = {
    "raw": "Raw Image (Baseline)",
    "som_full": "+ Full-Image SoM",
    "grounding": "+ Grounding Box & Coords",
    "local_som": "+ Grounding-Guided Local SoM",
    "self_check": "+ Local SoM & Self-Check (Ours)",
}


def _plot_ablation_chart(
    model_tag: str,
    available_modes: List[str],
    summaries: Dict[str, Dict[str, Any]],
    transfers: Dict[str, Dict[str, Any]],
    out_png: Path,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), dpi=160)

    # Panel 1: Overall Accuracy bar chart
    accs = [summaries[m]["accuracy"] for m in available_modes]
    colors = ["#64748B", "#DC2626", "#2563EB", "#0D9488", "#047857"][: len(available_modes)]
    x = np.arange(len(available_modes))
    bars = axes[0].bar(x, accs, color=colors, width=0.58, edgecolor="#1E293B", linewidth=0.7)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(available_modes, rotation=15, fontsize=9)
    axes[0].set_ylabel("Accuracy (%)", fontsize=10)
    axes[0].set_title(f"ERQA Progressive Ablation ({model_tag})", fontsize=11, fontweight="bold")
    axes[0].set_ylim(0, max(100, max(accs) + 12))
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)
    for bar, val in zip(bars, accs):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 1.5,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )

    # Panel 2: Positive vs. Negative Transfer relative to Raw Baseline
    comp_modes = [m for m in available_modes if m != "raw" and m in transfers]
    if comp_modes:
        pos_vals = [transfers[m]["positive_transfer_rate_pct"] for m in comp_modes]
        neg_vals = [transfers[m]["negative_transfer_rate_pct"] for m in comp_modes]
        x2 = np.arange(len(comp_modes))
        w = 0.34
        axes[1].bar(x2 - w / 2, pos_vals, width=w, label="Positive Transfer (W→R)", color="#059669")
        axes[1].bar(x2 + w / 2, neg_vals, width=w, label="Negative Transfer (R→W)", color="#EF4444")
        axes[1].set_xticks(x2)
        axes[1].set_xticklabels(comp_modes, rotation=15, fontsize=9)
        axes[1].set_ylabel("Sample Ratio (%)", fontsize=10)
        axes[1].set_title("Prompt Gain vs. Overload Hallucination", fontsize=11, fontweight="bold")
        axes[1].legend(fontsize=8.5)
        axes[1].grid(axis="y", linestyle="--", alpha=0.35)
    else:
        axes[1].text(0.5, 0.5, "Run >=2 modes to compare transfer", ha="center", va="center")
        axes[1].axis("off")

    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize ERQA ablation results into Table 1.")
    parser.add_argument("--model_tag", type=str, required=True, help="e.g., qwen25-vl-7b or mock-vlm")
    parser.add_argument("--results_dir", type=str, default=str(REPO_ROOT / "results"))
    args = parser.parse_args()

    res_dir = Path(args.results_dir)
    mode_recs: Dict[str, List[Dict[str, Any]]] = {}
    for m in MODE_ORDER:
        p = res_dir / f"preds_{args.model_tag}_{m}.jsonl"
        if p.exists():
            mode_recs[m] = read_jsonl(p)

    available = [m for m in MODE_ORDER if m in mode_recs]
    if not available:
        raise FileNotFoundError(f"No prediction files found for model_tag={args.model_tag} in {res_dir}")

    summaries = {m: compute_accuracy_summary(mode_recs[m]) for m in available}
    transfers = {}
    if "raw" in mode_recs:
        for m in available:
            if m != "raw":
                transfers[m] = compute_transfer_stats(mode_recs["raw"], mode_recs[m])

    # Collect all question types
    qtypes = sorted({qt for s in summaries.values() for qt in s["by_question_type"].keys()})

    # Markdown Table 1
    header = ["Method", "Overall Acc (%)"] + qtypes + ["Neg Transfer (%)", "Delta vs Raw"]
    md_lines = [
        f"# Table 1: ERQA Visual Prompting Ablation (`{args.model_tag}`)\n",
        "| " + " | ".join(header) + " |",
        "| " + " | ".join([":---"] + [":---:"] * (len(header) - 1)) + " |",
    ]
    raw_acc = summaries["raw"]["accuracy"] if "raw" in summaries else None

    for m in available:
        s = summaries[m]
        row = [MODE_LABELS[m], f"**{s['accuracy']:.2f}**"]
        for qt in qtypes:
            val = s["by_question_type"].get(qt, {}).get("accuracy", 0.0)
            row.append(f"{val:.1f}")
        if m == "raw" or m not in transfers:
            row.extend(["-", "-"])
        else:
            nt = transfers[m]["negative_transfer_rate_pct"]
            delta = s["accuracy"] - raw_acc if raw_acc is not None else 0.0
            row.extend([f"{nt:.2f}", f"{delta:+.2f}"])
        md_lines.append("| " + " | ".join(row) + " |")

    out_md = res_dir / f"table1_{args.model_tag}.md"
    out_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # Compact LaTeX Table 1
    tex_cols = "l" + "c" * (len(header) - 1)
    tex_lines = [
        r"\begin{table}[t]",
        r"\centering",
        f"\\caption{{ERQA Progressive Visual Prompting Ablation ({args.model_tag}).}}",
        f"\\begin{{tabular}}{{{tex_cols}}}",
        r"\toprule",
        " & ".join(h.replace("%", r"\%") for h in header) + r" \\",
        r"\midrule",
    ]
    for m in available:
        s = summaries[m]
        vals = [MODE_LABELS[m].replace("&", r"\&"), f"{s['accuracy']:.2f}"]
        for qt in qtypes:
            vals.append(f"{s['by_question_type'].get(qt, {}).get('accuracy', 0.0):.1f}")
        if m == "raw" or m not in transfers:
            vals.extend(["-", "-"])
        else:
            vals.append(f"{transfers[m]['negative_transfer_rate_pct']:.2f}")
            vals.append(f"{(s['accuracy'] - raw_acc):+.2f}" if raw_acc is not None else "-")
        tex_lines.append(" & ".join(vals) + r" \\")
    tex_lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])

    out_tex = res_dir / f"table1_{args.model_tag}.tex"
    out_tex.write_text("\n".join(tex_lines) + "\n", encoding="utf-8")

    out_png = res_dir / "figures" / f"ablation_{args.model_tag}.png"
    _plot_ablation_chart(args.model_tag, available, summaries, transfers, out_png)

    print("\n".join(md_lines))
    print(f"\nSaved Markdown table -> {out_md}")
    print(f"Saved LaTeX table    -> {out_tex}")
    print(f"Saved ablation chart -> {out_png}")


if __name__ == "__main__":
    main()
