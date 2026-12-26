#!/usr/bin/env python3
"""Graphical abstract: problem -> release-time gate -> outcomes, plus the checked accuracy of each producer against the reject-option threshold.

Reads ``paper2_v3_v3.json`` (run_paper2_v3.py): reference-cell gain of full XAIR over freshness-only and of a
context-blind revocation of the same volume, and checked accuracy a under C0 per producer. Writes
``graphical_abstract.{png,pdf}`` to --out.

    python experiments/plot_graphical_abstract.py --out ../journal/submission
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.paper2_common import RESULTS_DIR  # noqa: E402

BLUE, VERM, ORANGE, SKY, INK, MUTED = "#0072B2", "#D55E00", "#E69F00", "#56B4E9", "#1f2933", "#52606d"
RATES = (("poisson_0.05", 0.05), ("poisson_0.2", 0.2), ("poisson_1", 1.0))
PRODUCER = "qwen7b_blind"


def box(ax, x, y, w, h, title, body, face, edge, tfs=19.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.0,rounding_size=0.12",
                                facecolor=face, edgecolor=edge, linewidth=2.2, zorder=2))
    ax.text(x + w / 2, y + h * (0.66 if body else 0.5), title, ha="center", va="center", fontsize=tfs,
            fontweight="bold", color=INK, zorder=3)
    if body:
        ax.text(x + w / 2, y + h * 0.30, body, ha="center", va="center", fontsize=14.9, color=MUTED,
                zorder=3, linespacing=1.3)


def arrow(ax, p0, p1, color=MUTED):
    ax.annotate("", xy=p1, xytext=p0, zorder=1,
                arrowprops=dict(arrowstyle="-|>,head_length=0.7,head_width=0.35", color=color, lw=2.4,
                                shrinkA=0, shrinkB=0))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=RESULTS_DIR / "figures")
    args = ap.parse_args()
    v3 = json.loads((RESULTS_DIR / "paper2_v3_v3.json").read_text())["v3"]
    rm = v3["reference_models"]
    ref = v3["reference"]["C0"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "ps.fonttype": 42})

    fig = plt.figure(figsize=(11.0, 4.0))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, 25)
    ax.set_ylim(0, 10)
    ax.axis("off")

    # 1 problem
    box(ax, 0.4, 3.2, 5.0, 3.6, "AI action", "from aged or\nstale evidence", "#e8f4fc", SKY)
    ax.text(2.9, 7.7, "Problem", ha="center", fontsize=17.2, color=MUTED, style="italic")
    # 2 gate
    box(ax, 7.4, 2.8, 5.4, 4.4, "Release-time\nvalidation", "is the evidence\nstill valid now?", "#dcebf6", BLUE)
    ax.text(10.1, 7.9, "Gate", ha="center", fontsize=17.2, color=MUTED, style="italic")
    # 3 outcomes
    box(ax, 14.3, 6.1, 3.6, 1.9, "Released:\nsuccessful", "", "#dcebf6", BLUE, tfs=13.8)
    box(ax, 14.3, 3.7, 3.6, 1.9, "Released:\nadverse", "", "#fff3cc", "#a07800", tfs=13.8)
    box(ax, 14.3, 1.3, 3.6, 1.9, "Revoked", "", "#fbe9dc", VERM, tfs=13.8)
    ax.text(16.1, 8.5, "Outcomes", ha="center", fontsize=17.2, color=MUTED, style="italic")
    arrow(ax, (5.5, 5.0), (7.3, 5.0))
    arrow(ax, (12.9, 6.4), (14.2, 7.0), BLUE)
    arrow(ax, (12.9, 5.0), (14.2, 4.65), "#a07800")
    arrow(ax, (12.9, 3.6), (14.2, 2.3), VERM)

    # what the gate adds over an age check, and what revoking the same volume at random adds
    gain = ref["xair"]["U"] - ref["freshness_only"]["U"]
    rnd = gain - ref["xair_vs_random"]["delta"]
    ax.text(10.1, 1.85, f"gain over an age check: {gain:.2f}", ha="center", fontsize=11.6, color=INK)
    ax.text(10.1, 1.05, f"random revocation of equal volume: {rnd:.2f}", ha="center", fontsize=11.6, color=VERM)

    # small chart: checked accuracy against the reject-option threshold (C0)
    cx = fig.add_axes((0.845, 0.17, 0.13, 0.58))
    prods = [("qwen2.5vl:7b", "Qwen 7B", VERM), ("qwen2.5vl:3b", "Qwen 3B", VERM),
             ("gemma3:12b", "Gemma 3", VERM), ("llama3.2-vision:11b", "Llama 3.2", VERM),
             ("edge_detector", "Edge TPU det.", BLUE), ("detector", "PatchCore", BLUE)]
    names = [n for _, n, _ in prods][::-1]
    vals = [rm[k]["C0"]["xair"]["checked_acc"] for k, _, _ in prods][::-1]
    cols = [c for _, _, c in prods][::-1]
    cx.barh(range(len(vals)), vals, color=cols, height=0.62)
    cx.axvline(5 / 7, color=INK, lw=2.0, ls="--")
    cx.text(5 / 7 + 0.02, len(vals) - 0.35, "5/7", fontsize=11.5, color=INK, va="bottom")
    cx.set_yticks(range(len(vals)), names, fontsize=11.0)
    cx.set_xlim(0, 1)
    cx.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
    cx.set_xlabel("Accuracy of releases", fontsize=11.5)
    cx.tick_params(axis="x", labelsize=11)
    cx.spines[["top", "right"]].set_visible(False)
    fig.text(0.865, 0.86, "Release pays above 5/7", ha="center", fontsize=14.3, fontweight="bold", color=INK)
    args.out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(args.out / f"graphical_abstract.{ext}", dpi=300)
    print(f"[ga] wrote {args.out}/graphical_abstract.{{png,pdf}}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
