#!/usr/bin/env python3
"""Write the LaTeX tables of the results section from results/paper2_v3*.json.

Usage: make_paper2_v3_tables.py <json> <campaign> <outdir>
The tables are \\input by journal/sections/06-results.tex, so every number in them comes from the
analysis output (run_paper2_v3.py) without hand copying.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

NAMES = {
    "qwen2.5vl:7b": "Qwen2.5-VL 7B",
    "qwen2.5vl:3b": "Qwen2.5-VL 3B",
    "qwen2.5vl:32b": "Qwen2.5-VL 32B",
    "llama3.2-vision:11b": "Llama 3.2-Vision 11B",
    "gemma3:12b": "Gemma 3 12B",
    "detector": "PatchCore detector",
    "detector_1.5s": "PatchCore, 1.5\\,s age",
    "edge_detector": "Edge detector (Coral)",
    "edge_detector_1.5s": "Edge detector, 1.5\\,s age",
    "always_nominal": "Always nominal",
    "qwen2.5vl:7b_fewshot": "Qwen2.5-VL 7B, one-shot ref.",
}
VLMS = ["qwen2.5vl:7b", "qwen2.5vl:3b", "llama3.2-vision:11b", "gemma3:12b", "qwen2.5vl:7b_fewshot"]
CMS = ["C0", "C1", "C2", "C3"]


def n(x, d=2, sign=False):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "--"
    if isinstance(x, float) and math.isinf(x):
        return "$\\infty$" if x > 0 else "$-\\infty$"
    s = f"{x:+.{d}f}" if sign else f"{x:.{d}f}"
    if s.startswith("-"):
        s = "{-}" + s[1:]
    elif s.startswith("+"):
        s = "{+}" + s[1:]
    if sign and float(f"{x:.{d}f}") == 0:
        s = f"{0:.{d}f}"
    return f"${s}$"


def ci(c, d=2, sign=True):
    if not c:
        return ""
    # a bound that is not zero but rounds to zero is printed with one more decimal, so that the
    # reader can see whether the interval excludes zero
    a, b = (n(v, d + 1 if (v != 0 and round(v, d) == 0) else d, sign=sign).strip("$") for v in c)
    return f"{{\\scriptsize$[{a},{b}]$}}"


# every difference interval printed in a table, for the Holm check of the verdicts (paper2_holm.json)
VERDICTS: dict = {}
CURRENT = {"table": ""}


def dl(cell, key, d=2, cat=False):
    x = cell.get(key)
    if not x:
        return "--"
    if x.get("ci"):
        sig = (round(x["delta"], 9), round(x["ci"][0], 9), round(x["ci"][1], 9))
        VERDICTS.setdefault(sig, {"table": CURRENT["table"], "key": key, "delta": x["delta"], "ci": list(x["ci"])})
    s = f"{n(x['delta'], d, sign=True)} {ci(x.get('ci'), d)}"
    if cat and x.get("cat_ci"):
        s += f" & {ci(x['cat_ci'], d)}"
    elif cat:
        s += " & "
    return s


def lam(cell, g="xair"):
    """Break-even weight; under C3 release can be ahead *above* a bound (B<0)."""
    be = cell.get(f"be_{g}")
    if not be:
        return "--"
    d0, b = be["D0"], be["B"]
    if b > 0:
        return n(d0 / b, 2) if d0 > 0 else "$<0$"
    if b < 0:
        return f"${{>}}{max(0.0, d0 / b):.2f}$"
    return "$\\infty$" if d0 >= 0 else "never"


def table_grounding(r):
    g = r.get("grounding_test") or r["grounding"]
    rows = []
    order = [m for m in VLMS if m in g] + [m for m in ("detector", "edge_detector") if r["grounding"].get(m)]
    for m in order:
        x = g.get(m) or r["grounding"][m]
        best = max(x["majority_margins"], key=lambda z: z["baseline"])
        # interval against the best baseline only; where two tie-break rules reach the same best
        # baseline, the outer bounds of their intervals (per-rule intervals are in the JSON)
        tops = [z for z in x["majority_margins"] if abs(z["baseline"] - best["baseline"]) < 1e-12]
        lo = min(z["cat_ci"][0] for z in tops)
        hi = max(z["cat_ci"][1] for z in tops)
        vlm = m in VLMS
        rows.append(" & ".join([
            NAMES[m], str(x["n"]),
            f"{n(x['accuracy'], 3)} {ci(x['acc_cat_ci'], 3, sign=False)}",
            f"{n(best['margin'], 3, sign=True)} {{\\scriptsize$[{n(lo, 3, True).strip('$')},{n(hi, 3, True).strip('$')}]$}}",
            n(x["kappa_mean"], 2),
            n(x["schema_valid"], 2) if vlm else "$1.00$",
            n(x["copies_line_state"], 2) if vlm else "--",
            (n(x["self_catch"], 2) + "\\,/\\," + n(x["false_block"], 2)) if vlm else "--",
            n(x["defect_balanced_accuracy"], 2) if x.get("defect_balanced_accuracy") is not None else "--",
            n(x["age_ms_p5_p50_p95"][1] / 1000, 2),
        ]) + " \\\\")
    rule = r.get("defect_rule_accuracy")
    ci_file = Path(__file__).resolve().parent / "results" / "paper2_checked_accuracy_ci.json"
    if ci_file.is_file():  # the test split (612 frames), as in the text; written by checked_accuracy_ci.py
        rule = json.loads(ci_file.read_text())["defect_rule_test"][1]
    if rule:
        rows.append(f"Defect-presence rule & & {n(rule, 3)} & & & & & & & \\\\")
    return "\n".join(rows)


def table_reference(r):
    c = r["reference"]["C0"]
    rows = []
    paths = [("direct", "Direct"), ("freshness_only", "Freshness-only"), ("schema_freshness", "Schema+freshness"),
             ("xair", "\\textbf{Full XAIR}"), ("xair_declared", "XAIR, declared predicate"),
             ("revoke_all", "Revoke-all")]
    for k, lab in paths:
        p = c[k]
        if k == "freshness_only":
            d = "ref. & "
        else:
            d = dl(c, f"{k}-freshness_only", cat=True) if f"{k}-freshness_only" in c else "-- & "
        if k == "revoke_all":
            d = f"{n(-c['freshness_only-revoke_all']['delta'], 2, True)} {ci([-v for v in c['freshness_only-revoke_all']['ci'][::-1]])} & " \
                f"{ci([-v for v in c['freshness_only-revoke_all']['cat_ci'][::-1]])}"
        if k == "direct":
            d = f"{n(p['U'] - c['freshness_only']['U'], 2, True)} & "
        if k == "xair_declared":
            d = f"{n(p['U'] - c['freshness_only']['U'], 2, True)} & "
        rows.append(f"{lab} & {n(p['U'], 2)} {ci(p['U_ci'])} & {n(p['SAR'], 3)} & {n(p['Adverse'], 3)} & "
                    f"{n(p['forgone'], 3)} & {d} \\\\")
    rnd = c["random_xair_vs_random"]
    gain = c.get("random_xair_vs_random-freshness_only")
    rows.insert(5, f"Random, $f{{=}}{rnd['f']:.2f}$ & {n(rnd['U'], 2)} {ci(rnd.get('U_ci'))} & & & & "
                   + (dl(c, "random_xair_vs_random-freshness_only", cat=True) if gain
                      else f"{n(rnd['U'] - c['freshness_only']['U'], 2, True)} & ") + " \\\\")
    return "\n".join(rows)


def table_fallback(r):
    rm = r["reference_models"]
    order = [m for m in VLMS if m in rm] + [m for m in ("always_nominal", "detector", "detector_1.5s",
                                                        "edge_detector") if m in rm]
    rows = []
    for m in order:
        cells = [dl(rm[m][cm], "xair-revoke_all") for cm in CMS]
        a = rm[m]["C0"]["xair"].get("checked_acc")
        rows.append(f"{NAMES[m]} & {n(a, 2)} & " + " & ".join(cells) + f" & {lam(rm[m]['C0'])} & {lam(rm[m]['C1'])} \\\\")
    return "\n".join(rows)


def table_alignment(r):
    dm = r["drift_mix"]
    rows = []
    spec = [("line", "line state only"), ("hidden_0.25", "hidden 25\\%"), ("hidden_0.5", "hidden 50\\%"),
            ("hidden_0.75", "hidden 75\\%"), ("hidden", "hidden only"), ("benign_0.5", "benign 50\\%"),
            ("benign", "benign only"), ("third_each", "one third each")]
    for k, lab in spec:
        c = dm[k]
        rows.append(" & ".join([lab, dl(c, "precond_step_vs_random"), dl(c, "declared_step_vs_random"),
                                dl(c, "declared_full_step_vs_random"),
                                dl(c, "xair-revoke_all"),
                                f"{n(c['xair_declared_full']['U'] - c['revoke_all']['U'], 2, True)}"]) + " \\\\")
    return "\n".join(rows)


def table_timing(r):
    rows = []
    blocks = [("7B", r["poisson"], r.get("jobshop", {})), ("PatchCore, 1.5\\,s", r.get("poisson_detector", {}), {})]
    if r.get("poisson_edge"):
        blocks.append(("Edge (Coral)", r["poisson_edge"], {}))
    for name, poi, js in blocks:
        first = True
        items = [(f"$r{{=}}{k}$", v) for k, v in poi.items()]
        items += [(lab, {"C0": js[k]}) for k, lab in (("job_shop_one", "job shop, one"), ("job_shop_all", "job shop, all"))
                  if k in js and isinstance(js[k], dict)]
        for lab, v in items:
            c0 = v["C0"]
            row = [name if first else "", lab, n(c0["invalid_share"], 2), dl(c0, "xair-freshness_only"),
                   dl(c0, "xair_vs_random"), dl(c0, "xair-revoke_all")]
            row += [dl(v[cm], "xair-revoke_all") if cm in v else "--" for cm in ("C1", "C3")]
            rows.append(" & ".join(row) + " \\\\")
            first = False
        rows.append("\\midrule")
    return "\n".join(rows[:-1])


def table_prevalence(r):
    rows = []
    for pi, v in r["prevalence"].items():
        p7 = v["7b"]
        nom = v["nominal"]["C0"]
        det = v.get("detector", {}).get("C0", {})
        row = [f"${float(pi) * 100:g}\\%$", n(v["accuracy"], 3), lam(p7["C0"]), lam(nom), lam(det) if det else "--"]
        row += [dl(p7[cm], "xair-revoke_all") for cm in CMS]
        rows.append(" & ".join(row) + " \\\\")
    return "\n".join(rows)


def table_timing_models(r):
    """Full XAIR minus revoke-all for every producer under exponential drift at r = 0.05/s."""
    tm = r["timing_models"]
    order = [m for m in VLMS if m in tm] + [m for m in ("always_nominal", "detector_1.5s", "edge_detector") if m in tm]
    rows = []
    for m in order:
        x = tm[m]["poisson_0.05"]
        rows.append(f"{NAMES[m]} & " + " & ".join(dl({"d": x[cm]}, "d") for cm in CMS) + " \\\\")
    return "\n".join(rows)


def main() -> int:
    path, camp, outdir = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    r = json.loads(Path(path).read_text())[camp]
    outdir.mkdir(parents=True, exist_ok=True)
    for name, fn in (("grounding", table_grounding), ("reference", table_reference), ("fallback", table_fallback),
                     ("alignment", table_alignment), ("timing", table_timing), ("prevalence", table_prevalence),
                     ("timing_models", table_timing_models)):
        CURRENT["table"] = name
        try:
            body = fn(r)
        except KeyError as exc:
            print(f"skip {name}: missing {exc}")
            continue
        (outdir / f"tab_{name}_rows.tex").write_text(body + "\n")
        print(f"wrote {outdir / f'tab_{name}_rows.tex'}")
    holm = holm_check(list(VERDICTS.values()))
    out = Path(__file__).resolve().parent / "results" / f"paper2_holm_{camp}.json"
    out.write_text(json.dumps(holm, indent=1) + "\n")
    s = holm["summary"]
    print(f"wrote {out}: {s['verdicts']} verdicts of {s['intervals']} intervals, {s['survive_holm']} survive Holm; "
          f"lost: {s['lost']}")
    return 0


def holm_check(items: list[dict], alpha: float = 0.05) -> dict:
    """Holm step-down over the distinct difference intervals printed in the tables.

    Two-sided p-values come from the normal approximation to each 95% frame-bootstrap interval
    (se = width / 3.92). Degenerate intervals (zero width) are not verdicts and are left out.
    """
    from statistics import NormalDist
    nd = NormalDist()
    rows = []
    for it in items:
        lo, hi = it["ci"]
        se = (hi - lo) / (2 * 1.959964)
        if se <= 0:
            continue
        z = it["delta"] / se
        rows.append({**it, "p": 2 * (1 - nd.cdf(abs(z))), "unadjusted": "level" if lo <= 0 <= hi
                     else ("ahead" if lo > 0 else "behind")})
    rows.sort(key=lambda x: x["p"])
    m, stop = len(rows), False
    for i, x in enumerate(rows):
        thr = alpha / (m - i)
        x["holm_threshold"] = thr
        stop = stop or x["p"] > thr
        x["holm"] = "level" if stop else ("ahead" if x["delta"] > 0 else "behind")
    lost = [f"{x['table']}:{x['key']} {x['delta']:+.3f} [{x['ci'][0]:+.3f},{x['ci'][1]:+.3f}]"
            for x in rows if x["unadjusted"] != "level" and x["holm"] == "level"]
    return {"note": holm_check.__doc__.strip(), "alpha": alpha,
            "summary": {"intervals": m, "verdicts": sum(x["unadjusted"] != "level" for x in rows),
                        "survive_holm": sum(x["holm"] != "level" for x in rows), "lost": lost},
            "rows": rows}


if __name__ == "__main__":
    sys.exit(main())
