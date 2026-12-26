#!/usr/bin/env python3
"""Figures of the 2026-12 revision from results/paper2_v3.json (campaign given as argv[1], default v3).

  fallback_breakeven.pdf  full XAIR minus revoke-all per producer under the four fallback cost models
  drift_alignment.pdf     gain over matched random revocation of each predicate source as the share
                          of drift that hits an undisplayed path grows
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RES = Path(__file__).resolve().parent / "results"
OUT = RES / "figures"
CM_LABEL = {"C0": "C0 symmetric", "C1": "C1 tiered", "C2": "C2 safe hold", "C3": "C3 no-op"}
COLORS = {"C0": "#0072B2", "C1": "#56B4E9", "C2": "#E69F00", "C3": "#D55E00"}
PRODUCERS = [("qwen2.5vl:7b", "Qwen2.5-VL\n7B"), ("qwen2.5vl:3b", "Qwen2.5-VL\n3B"),
             ("llama3.2-vision:11b", "Llama 3.2-V\n11B"), ("gemma3:12b", "Gemma 3\n12B"),
             ("qwen2.5vl:7b_fewshot", "7B, one-shot\nreference"),
             ("always_nominal", "Always\nnominal"), ("detector_1.5s", "PatchCore\n(1.5 s)"),
             ("edge_detector", "Edge, Coral\n(0.36 s)")]


def style():
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "savefig.dpi": 300})


def fallback(d, camp):
    ref = d["reference_models"]
    prods = [(k, lab) for k, lab in PRODUCERS if k in ref]
    fig, ax = plt.subplots(figsize=(6.8, 2.8))
    width = 0.19
    for j, cm in enumerate(("C0", "C1", "C2", "C3")):
        xs, ys, lo, hi = [], [], [], []
        for i, (k, _lab) in enumerate(prods):
            c = ref[k][cm]["xair-revoke_all"]
            xs.append(i + (j - 1.5) * width)
            ys.append(c["delta"])
            lo.append(c["delta"] - c["ci"][0])
            hi.append(c["ci"][1] - c["delta"])
        ax.errorbar(xs, ys, yerr=[lo, hi], fmt="o", ms=3.5, lw=1, capsize=1.5, color=COLORS[cm], label=CM_LABEL[cm])
    ax.axhline(0, color="#52606d", lw=0.8)
    ax.set_xticks(range(len(prods)))
    ax.set_xticklabels([lab for _k, lab in prods], fontsize=7.2)
    ax.set_ylabel("$U$(full XAIR) $-$ $U$(revoke-all)")
    ax.text(-0.45, 0.04, "release better", ha="left", va="bottom", fontsize=6.6, color="#52606d")
    ax.text(-0.45, -0.04, "revocation better", ha="left", va="top", fontsize=6.6, color="#52606d")
    ax.set_xlim(-0.5, len(prods) - 0.5)
    ax.legend(ncol=4, fontsize=6.8, frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0))
    fig.tight_layout(pad=0.3)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "fallback_breakeven.pdf", bbox_inches="tight", pad_inches=0.03)


def alignment(d, camp):
    mix = d["drift_mix"]
    qs = [0, 0.25, 0.5, 0.75, 1.0]
    key = {0: "line", 1.0: "hidden"}
    fig, ax = plt.subplots(figsize=(3.6, 2.4))
    for name, lab, col in (("precond_step_vs_random", "emitted preconditions", "#0072B2"),
                           ("declared_step_vs_random", "declared line-state predicate", "#E69F00"),
                           ("declared_full_step_vs_random", "declared, incl. interlock", "#009E73")):
        ys, lo, hi = [], [], []
        for q in qs:
            c = mix[key.get(q, f"hidden_{q:g}")][name]
            ys.append(c["delta"])
            lo.append(c["delta"] - c["ci"][0])
            hi.append(c["ci"][1] - c["delta"])
        ax.errorbar(qs, ys, yerr=[lo, hi], fmt="-o", ms=3, lw=1, capsize=1.5, color=col, label=lab)
    ax.axhline(0, color="#52606d", lw=0.8)
    ax.set_xlabel("share of drift on a path the prompt omits")
    ax.set_ylabel("gain over matched random")
    ax.legend(fontsize=6.5, frameon=False, loc="lower left", bbox_to_anchor=(0.0, 0.03))
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "drift_alignment.pdf", bbox_inches="tight", pad_inches=0.03)


def main():
    camp = sys.argv[1] if len(sys.argv) > 1 else "v3"
    src = sys.argv[2] if len(sys.argv) > 2 else "paper2_v3.json"
    d = json.loads((RES / src).read_text())[camp]
    style()
    fallback(d, camp)
    alignment(d, camp)
    print(f"figures -> {OUT}")


if __name__ == "__main__":
    main()
