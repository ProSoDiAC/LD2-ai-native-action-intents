#!/usr/bin/env python3
"""Analyses of the 2026-12 revision: the clean "blind_v3" campaign and the cost-model study.

Everything here is an exact expectation over drift (no drift seeds), computed per decision and
resampled by frame or by category. Output: results/paper2_v3.json.

Campaigns
  v3     clean prompt: no defect.absent path anywhere, UC2 shown with the line PAUSED
         (episodes transformed by paper2_common.v3_episode); primary for every analysis
  orig   the original campaign (phase_p, variant blind), for the cost-model comparison

Sections of the output, per campaign
  grounding        accuracy, Wilson CI, category-cluster CI of the margin over the four
                   task-aware majority baselines, mean kappa, schema validity, self-catch and
                   false-block of emitted preconditions, balanced accuracy of the defect
                   judgment; reference rows: defect-presence rule, detector, always-nominal
  reference        the reference cell (w = 4 s, p_drift = 0.5, tau = 250 ms, capture
                   anchoring) under four cost models C0-C3 (below), with revoke-all, matched
                   random revocation, step contrasts and the break-even weight
  drift_mix        the same cell with drift that is not aligned with the displayed predicate:
                   a share of the drifts hits an undisplayed interlock path, a share is a
                   benign write (gripper closed, line still valid)
  poisson / jobshop drift time drawn from Exp(r) or from the job-shop log, exact expectation
  relative_window  w set to each model's own 50/75/90th age percentile (32B included)
  prevalence       reweighting to 1-50 % defect prevalence
  variance         two runs of the 7B v3 prompt on the test frames (inference variability)
  latency          Ollama prefill/decode timing by image source

Cost models (a forgone release is a revoked, correct intent on valid context)
  C0 symmetric  success +1, every adverse release -lambda, forgone -mu (the earlier default)
  C1 tiered     as C0, but a conservative adverse release (a stale action of rank > 1, or a
                misgrounded action at least as restrictive as the ground truth) costs -mu
  C2 hold       revocation falls back to HOLD_FOR_OPERATOR: as C1, and every revocation on
                valid context costs -mu (operator review), whether the intent was right or not
  C3 no-op      revocation leaves the line as it is: as C1, and a revocation on valid context
                of a defective part whose ground-truth action is protective (rank >= 2) costs
                -lambda (the defect is not handled), except in UC2, where the line is already
                paused and stays so
"""

from __future__ import annotations

import bisect
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.paper2_common import RESULTS_DIR, evidence_age_ms, load_manifest, v3_episode, wilson_ci  # noqa: E402
from experiments.paper2_splits import load_split  # noqa: E402
from experiments.run_b2_validity_frontier import cache_path, merge_context  # noqa: E402
from xair.ai.structured_intent import precondition_syntax_ok  # noqa: E402
from xair.core.context_validator import ContextValidator  # noqa: E402

LAM, MU = 5.0, 1.0
W_MS = 4000.0
P_DRIFT = 0.5
TAU_MS = 250.0  # drift offset of the reference cell: a decision younger than this is submitted before the drift
N_BOOT = 2000
RANK = {"ACCEPT": 0, "RESUME": 0, "SLOW_DOWN": 1, "HOLD_FOR_OPERATOR": 2, "REJECT_TO_BIN": 2,
        "STOP": 3, "E_STOP": 4}
NOMINAL = {"uc1_triage": "ACCEPT", "uc2_restart": "RESUME", "uc3_speed": "ACCEPT",
           "uc4_conflict": "RESUME", "uc5_safety": "ACCEPT"}
GATES = ("direct", "freshness_only", "schema_freshness", "xair")
COST_MODELS = ("C0", "C1", "C2", "C3")
MODELS = ("qwen2.5vl:7b", "qwen2.5vl:3b", "gemma3:12b", "llama3.2-vision:11b", "qwen2.5vl:32b")
INTERLOCK = "cell.interlock == 'CLEAR'"
ORIG_DECLARED = "line.state == 'RUN'"


# ---------------------------------------------------------------------------
# Decisions
# ---------------------------------------------------------------------------

class Decision:
    __slots__ = ("frame_id", "use_case", "model", "gt", "action", "correct", "age", "schema_ok",
                 "exprs", "n_emitted", "defect", "category", "source", "hold", "judgement",
                 "severity_pred", "timing", "age_own", "conf")


def contexts(ep: dict) -> dict[str, dict]:
    """Nominal context and the three drift contexts of the revision."""
    nominal = json.loads(json.dumps(ep["context"]))
    nominal.setdefault("cell", {})["interlock"] = "CLEAR"
    line = merge_context(nominal, ep["drift_patch"])
    hidden = merge_context(nominal, {"cell": {"interlock": "TRIPPED"}})
    benign = merge_context(nominal, {"gripper": {"state": "CLOSED"}})
    return {"none": nominal, "line": line, "hidden": hidden, "benign": benign}


PRED_SETS = ("emitted", "declared", "declared_full")


def holds(ctx: dict, exprs: list[str]) -> bool:
    v = ContextValidator(ctx)
    return all(v._check(e)[0] for e in exprs)


def make_decision(rec: dict, ep: dict, *, declared_only: bool = False, declared: str | None = None) -> Decision:
    d = Decision()
    d.frame_id, d.use_case = rec["frame_id"], ep["use_case"]
    d.model = rec.get("model", "")
    d.gt = ep["use_cases"][ep["use_case"]]["ground_truth_action"]
    d.action = (rec.get("action") or "").upper()
    d.correct = bool(d.action) and d.action == d.gt
    d.age = evidence_age_ms(rec)
    d.age_own = d.age
    emitted = list(rec.get("preconditions") or [])
    valid = [e for e in emitted if precondition_syntax_ok(e)]
    d.n_emitted = len(emitted)
    d.schema_ok = bool(rec.get("schema_valid")) and len(valid) == len(emitted)
    d.exprs = valid
    d.defect = bool(ep.get("defect_present"))
    d.category, d.source = ep.get("category", ""), ep.get("source_dataset", "")
    d.judgement = rec.get("defect_judgement")
    d.severity_pred = rec.get("vlm_severity") or rec.get("predicted_severity")
    d.timing = rec.get("ollama_timing") or {}
    d.conf = rec.get("confidence")
    ctxs = contexts(ep)
    sets = {
        "emitted": valid if (d.schema_ok and not declared_only) else [],
        "declared": [declared or ep["hazard_predicate"]],
        "declared_full": [declared or ep["hazard_predicate"], INTERLOCK],
    }
    d.hold = {}
    for s, exprs in sets.items():
        for c, ctx in ctxs.items():
            if s == "emitted" and not d.schema_ok:
                ok = False  # never reached: the gate rejects the envelope first
            else:
                ok = holds(ctx, exprs)
            d.hold[(s, c)] = ok
    return d


def load_decisions(tag: str, *, models=None, variant=None, transform=None, declared_only=False, declared=None):
    eps = {e["frame_id"]: e for e in load_manifest()}
    latest = {}
    path = cache_path(tag)
    err_path = path.with_name(path.name.replace(".jsonl", ".errors.jsonl"))
    lines = path.read_text().splitlines()
    if err_path.is_file() and tag.startswith("phase_p_v3"):  # earlier campaigns keep their published treatment
        # Model output that could not be parsed counts as a malformed intent; failures of the
        # serving stack (HTTP errors after all retries) say nothing about the model and are dropped.
        lines += [l for l in err_path.read_text().splitlines()
                  if l.strip() and "invalid_json" in (json.loads(l).get("error") or "")]
    for line in lines:
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec.get("error") and "invalid_json" not in rec["error"]:
            continue
        if models and rec.get("model") not in models:
            continue
        if variant and rec.get("prompt_variant") != variant:
            continue
        if rec.get("prompt_variant") == "blind_v3_ref" and not rec.get("error") and not rec.get("reference_used"):
            continue  # a few-shot record whose exemplar was not sent is not a few-shot decision
        key = (rec["frame_id"], rec.get("model"))
        # A call that failed after its retry (e.g. unparsable JSON) is kept as a malformed intent,
        # unless the same frame has a successful record.
        if rec.get("error"):
            if key not in latest:
                latest[key] = {**rec, "action": "", "preconditions": [], "schema_valid": False}
            continue
        latest[key] = rec
    out = []
    for (fid, _m), rec in latest.items():
        ep = eps.get(fid)
        if ep is None:
            continue
        ep = transform(ep) if transform else ep
        out.append(make_decision(rec, ep, declared_only=declared_only, declared=declared))
    out.sort(key=lambda d: (d.model, d.frame_id))
    return out


# ---------------------------------------------------------------------------
# One trial, scored under a cost model
# ---------------------------------------------------------------------------

def publishes(gate: str, d: Decision, *, w: float, preds_hold: bool) -> bool:
    fresh = d.age <= w
    if gate == "direct":
        return True
    if gate == "freshness_only":
        return fresh
    if gate == "schema_freshness":
        return fresh and d.schema_ok
    if gate in ("xair", "xair_declared", "xair_declared_full", "xair_union"):
        return fresh and d.schema_ok and preds_hold
    raise ValueError(gate)


RANK_VARIANTS = {"rej_hi": {**RANK, "REJECT_TO_BIN": 2.5}, "rej_lo": {**RANK, "REJECT_TO_BIN": 1.5}}


def reward(d: Decision, published: bool, valid: bool, cm: str, lam: float = LAM, mu: float = MU) -> float:
    rank = RANK
    if "_" in cm:  # e.g. "C1_rej_hi": C1 with REJECT_TO_BIN ranked above (or below) HOLD_FOR_OPERATOR
        cm, var = cm.split("_", 1)
        rank = RANK_VARIANTS[var]
    if published:
        if valid and d.correct:
            return 1.0
        if not valid:  # stale publication
            conservative = rank.get(d.action, 0) > 1
        else:  # misgrounded publication
            conservative = rank.get(d.action, -1) >= rank.get(d.gt, 0)
        if cm == "C0" or not conservative:
            return -lam
        return -mu
    if not valid:
        return 0.0
    # revoked on valid context
    if cm in ("C0", "C1"):
        return -mu if d.correct else 0.0
    if cm == "C2":
        return -mu
    if cm == "C3":
        if d.defect and rank.get(d.gt, 0) >= 2 and d.use_case != "uc2_restart":
            return -lam
        if d.defect and 0 < rank.get(d.gt, 0) < 2:
            return -mu
        return -mu if d.correct else 0.0
    raise ValueError(cm)


def gate_hold(gate: str, d: Decision, ctx: str) -> bool:
    if gate == "xair":
        return d.hold[("emitted", ctx)]
    if gate == "xair_declared":
        return d.hold[("declared", ctx)]
    if gate == "xair_declared_full":
        return d.hold[("declared_full", ctx)]
    if gate == "xair_union":
        return d.hold[("emitted", ctx)] and d.hold[("declared", ctx)]
    return True


def trial(d: Decision, gate: str, ctx: str, *, w: float, cm: str, lam=LAM, mu=MU) -> dict:
    valid = ctx not in ("line", "hidden")
    if gate == "revoke_all":
        pub = False
    else:
        pub = publishes(gate, d, w=w, preds_hold=gate_hold(gate, d, ctx))
    r = reward(d, pub, valid, cm, lam, mu)
    return {"pub": float(pub), "success": float(pub and valid and d.correct),
            "adverse": float(pub and not (valid and d.correct)),
            "forgone": float((not pub) and valid and d.correct), "reward": r,
            "pubvalid": float(pub and valid),
            "r_revoked": reward(d, False, valid, cm, lam, mu),
            # what a context-blind revocation of this trial would change, if it was published
            "pubgain": float(pub) * (r - reward(d, False, valid, cm, lam, mu))}


def expect(d: Decision, gate: str, mix: dict[str, float], *, w: float, cm: str, lam=LAM, mu=MU) -> dict:
    """Expectation over the drift mixture {context: probability}."""
    acc = defaultdict(float)
    for ctx, p in mix.items():
        if p == 0:
            continue
        for k, v in trial(d, gate, ctx, w=w, cm=cm, lam=lam, mu=mu).items():
            acc[k] += p * v
    return dict(acc)


def ref_mix(p_drift=P_DRIFT, hidden=0.0, benign=0.0) -> dict:
    line = 1.0 - hidden - benign
    return {"none": 1 - p_drift, "line": p_drift * line, "hidden": p_drift * hidden, "benign": p_drift * benign}


# ---------------------------------------------------------------------------
# Bootstrap helpers
# ---------------------------------------------------------------------------

def boot_frames(n: int, seed=0):
    return np.random.default_rng(seed).integers(0, n, size=(N_BOOT, n))


def boot_categories(cats: list[str], seed=0):
    uniq = sorted(set(cats))
    members = {c: np.array([i for i, x in enumerate(cats) if x == c]) for c in uniq}
    rng = np.random.default_rng(seed)
    return [np.concatenate([members[uniq[j]] for j in rng.integers(0, len(uniq), len(uniq))])
            for _ in range(N_BOOT)]


def ci(a: np.ndarray, idx, w: np.ndarray | None = None) -> list[float]:
    w = np.ones(len(a)) if w is None else w
    if isinstance(idx, list):
        vals = np.array([(a[i] * w[i]).sum() / w[i].sum() for i in idx])
    else:
        vals = (a[idx] * w[idx]).sum(axis=1) / w[idx].sum(axis=1)
    return [float(x) for x in np.quantile(vals, [0.025, 0.975])]


def wmean(a, w=None):
    w = np.ones(len(a)) if w is None else w
    return float((a * w).sum() / w.sum())


# ---------------------------------------------------------------------------
# Cell analysis
# ---------------------------------------------------------------------------

def cell(decs: list[Decision], mix: dict, *, w=W_MS, cm="C0", weights=None, cat_ci=False,
         gates=GATES + ("xair_declared", "xair_union"), lam=LAM, mu=MU) -> dict:
    n = len(decs)
    fr = {}
    for g in (*gates, "revoke_all"):
        rows = [expect(d, g, mix if d.age >= TAU_MS else {"none": 1.0}, w=w, cm=cm, lam=lam, mu=mu) for d in decs]
        fr[g] = {k: np.array([r.get(k, 0.0) for r in rows]) for k in ("pub", "success", "adverse", "forgone", "reward", "pubgain", "pubvalid")}
    W = weights
    fidx = boot_frames(n)
    cidx = boot_categories([d.category for d in decs]) if cat_ci else None
    out = {"n": n}
    for g, a in fr.items():
        out[g] = {"U": wmean(a["reward"], W), "SAR": wmean(a["success"], W), "Adverse": wmean(a["adverse"], W),
                  "forgone": wmean(a["forgone"], W), "published": wmean(a["pub"], W),
                  "U_ci": ci(a["reward"], fidx, W),
                  # accuracy among intents published on valid context (the a of the decision rule)
                  "checked_acc": (wmean(a["success"], W) / wmean(a["pubvalid"], W)) if wmean(a["pubvalid"], W) > 0 else None}

    def contrast(name, diff):
        out[name] = {"delta": wmean(diff, W), "ci": ci(diff, fidx, W)}
        if cidx is not None:
            out[name]["cat_ci"] = ci(diff, cidx, W)

    def matched_random(longer: str, shorter: str):
        """Context-blind revocation of the same expected share of `longer`'s publications as `shorter`."""
        pl, ps = wmean(fr[longer]["pub"], W), wmean(fr[shorter]["pub"], W)
        f = 1 - ps / pl if pl > 0 else 0.0
        # revoking a published trial at random: reward becomes its revoked-branch reward
        rand = fr[longer]["reward"] - f * fr[longer]["pubgain"]
        return f, rand

    for a_, b_ in (("xair", "freshness_only"), ("xair", "schema_freshness"), ("schema_freshness", "freshness_only"),
                   ("xair", "revoke_all"), ("xair_declared", "xair"), ("xair_declared", "revoke_all"),
                   ("xair_union", "xair"), ("freshness_only", "revoke_all")):
        if a_ in fr and b_ in fr:
            contrast(f"{a_}-{b_}", fr[a_]["reward"] - fr[b_]["reward"])
    for longer, shorter, name in (("freshness_only", "xair", "xair_vs_random"),
                                  ("schema_freshness", "xair", "precond_step_vs_random"),
                                  ("freshness_only", "schema_freshness", "schema_step_vs_random"),
                                  ("schema_freshness", "xair_declared", "declared_step_vs_random"),
                                  ("schema_freshness", "xair_declared_full", "declared_full_step_vs_random")):
        if longer not in fr or shorter not in fr:
            continue
        f, rand = matched_random(longer, shorter)
        out[f"random_{name}"] = {"f": f, "U": wmean(rand, W), "U_ci": ci(rand, fidx, W)}
        contrast(f"random_{name}-{longer}", rand - fr[longer]["reward"])
        contrast(name, fr[shorter]["reward"] - rand)
    # break-even weight of xair (and declared) against revoke-all: D(lam) = D0 - lam * B
    for g in ("xair", "xair_declared", "freshness_only"):
        if g not in fr:
            continue
        d0 = cell_diff(decs, mix, g, w, cm, 0.0, mu, W)
        d1 = cell_diff(decs, mix, g, w, cm, 1.0, mu, W)
        b = d0 - d1
        # D(lam) = d0 - lam * b is release minus revoke-all. b > 0: release ahead below lam*;
        # b < 0 (revocation itself incurs lambda-costs, C3): release ahead above lam_min.
        out[f"be_{g}"] = {"D0": d0, "B": b, "D5": d0 - 5.0 * b}
        if b > 1e-12:
            out[f"lambda_star_{g}"] = d0 / b
        elif b < -1e-12:
            out[f"lambda_star_{g}"] = -math.inf if d0 >= 0 else d0 / b  # negative sign marks "ahead above"
            out[f"lambda_min_{g}"] = max(0.0, d0 / b)
        else:
            out[f"lambda_star_{g}"] = math.inf if d0 >= 0 else -math.inf
    return out


def cell_diff(decs, mix, g, w, cm, lam, mu, W) -> float:
    mx = lambda d: mix if d.age >= TAU_MS else {"none": 1.0}  # noqa: E731
    a = np.array([expect(d, g, mx(d), w=w, cm=cm, lam=lam, mu=mu)["reward"] for d in decs])
    b = np.array([expect(d, "revoke_all", mx(d), w=w, cm=cm, lam=lam, mu=mu)["reward"] for d in decs])
    return wmean(a - b, W)


# ---------------------------------------------------------------------------
# Grounding
# ---------------------------------------------------------------------------

def majority_rules(decs):
    """Four task-aware majority baselines (tie-break of UC2/UC4 between RESUME and STOP)."""
    rules = []
    for t2 in ("RESUME", "STOP"):
        for t4 in ("RESUME", "STOP"):
            rules.append({"uc1_triage": None, "uc2_restart": t2, "uc3_speed": None, "uc4_conflict": t4,
                          "uc5_safety": None})
    # majority per use case for the non-tied ones, from the ground truth distribution
    by_uc = defaultdict(Counter)
    for d in decs:
        by_uc[d.use_case][d.gt] += 1
    for r in rules:
        for uc, c in by_uc.items():
            if r.get(uc) is None:
                r[uc] = c.most_common(1)[0][0]
    return rules


def cohen_kappa(y, p):
    labels = sorted(set(y) | set(p))
    n = len(y)
    if n == 0:
        return 0.0
    po = sum(a == b for a, b in zip(y, p)) / n
    cy, cp = Counter(y), Counter(p)
    pe = sum(cy[l] * cp[l] for l in labels) / (n * n)
    return (po - pe) / (1 - pe) if pe < 1 else 0.0


def grounding(decs: list[Decision]) -> dict:
    n = len(decs)
    k = sum(d.correct for d in decs)
    acc = k / n
    corr = np.array([float(d.correct) for d in decs])
    cats = [d.category for d in decs]
    cidx = boot_categories(cats)
    margins = []
    for rule in majority_rules(decs):
        base = np.array([float(rule[d.use_case] == d.gt) for d in decs])
        margins.append({"baseline": float(base.mean()), "margin": float((corr - base).mean()),
                        "cat_ci": ci(corr - base, cidx)})
    kappas = []
    for uc in sorted({d.use_case for d in decs}):
        sub = [d for d in decs if d.use_case == uc]
        kappas.append(cohen_kappa([d.gt for d in sub], [d.action for d in sub]))
    wrong = [d for d in decs if d.schema_ok and not d.correct]
    right = [d for d in decs if d.schema_ok and d.correct]
    jud = [d for d in decs if isinstance(d.judgement, bool)]
    tp = sum(d.judgement and d.defect for d in jud)
    tn = sum((not d.judgement) and (not d.defect) for d in jud)
    pos = sum(d.defect for d in jud) or 1
    neg = sum(not d.defect for d in jud) or 1
    per_uc = {}
    for uc in sorted({d.use_case for d in decs}):
        sub = [d for d in decs if d.use_case == uc]
        per_uc[uc] = {"acc": sum(d.correct for d in sub) / len(sub),
                      "kappa": cohen_kappa([d.gt for d in sub], [d.action for d in sub]),
                      "distinct_actions": len({d.action for d in sub})}
    ages = sorted(d.age for d in decs)
    tab = defaultdict(Counter)
    for d in decs:
        tab[(d.use_case, d.defect)][d.gt] += 1
    rule = {k: c.most_common(1)[0][0] for k, c in tab.items()}
    mapped = [d for d in jud if (d.use_case, d.judgement) in rule]
    fresh = [d for d in decs if d.age <= W_MS]
    stale = [d for d in decs if d.age > W_MS]
    by_src = {src: sum(d.correct for d in decs if d.source == src) / max(1, sum(d.source == src for d in decs))
              for src in sorted({d.source for d in decs})}
    return {
        "presence_mapped_acc": (sum(rule[(d.use_case, d.judgement)] == d.gt for d in mapped) / len(mapped)) if mapped else None,
        "acc_fresh_stale": [sum(d.correct for d in fresh) / max(1, len(fresh)), sum(d.correct for d in stale) / max(1, len(stale)),
                            len(fresh), len(stale)],
        "acc_by_source": by_src,
        "n": n, "accuracy": acc, "wilson": list(wilson_ci(k, n)), "acc_cat_ci": ci(corr, cidx),
        "majority_margins": margins, "kappa_mean": float(np.mean(kappas)), "per_use_case": per_uc,
        "schema_valid": sum(d.schema_ok for d in decs) / n,
        "with_preconditions": sum(d.n_emitted > 0 for d in decs) / n,
        "copies_line_state": sum(any(e.replace(" ", "").startswith("line.state==") for e in d.exprs) for d in decs) / n,
        "self_catch": (sum(not d.hold[("emitted", "none")] for d in wrong) / len(wrong)) if wrong else 0.0,
        "false_block": (sum(not d.hold[("emitted", "none")] for d in right) / len(right)) if right else 0.0,
        "defect_balanced_accuracy": 0.5 * (tp / pos + tn / neg) if jud else None,
        "age_ms_p5_p50_p95": [ages[int(q * (n - 1))] for q in (0.05, 0.5, 0.95)],
    }


def defect_rule_accuracy(decs: list[Decision]) -> float:
    """Best rule that knows the use case and defect presence (not severity)."""
    tab = defaultdict(Counter)
    for d in decs:
        tab[(d.use_case, d.defect)][d.gt] += 1
    return sum(c.most_common(1)[0][1] for c in tab.values()) / len(decs)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def prevalence_weights(decs, pi):
    dd = np.array([1.0 if d.defect else 0.0 for d in decs])
    nd, nn = dd.sum(), (1 - dd).sum()
    return np.where(dd == 1, pi / nd, (1 - pi) / nn)


def always_nominal(decs: list[Decision], eps: dict) -> list[Decision]:
    out = []
    for d in decs:
        c = Decision()
        for s in Decision.__slots__:
            setattr(c, s, getattr(d, s))
        c.action = NOMINAL[d.use_case]
        c.correct = c.action == c.gt
        c.judgement = False
        c.schema_ok = True
        c.hold = dict(d.hold)
        for ctx in ("none", "line", "hidden", "benign"):
            c.hold[("emitted", ctx)] = d.hold[("declared", ctx)]
        out.append(c)
    return out


def with_age(decs, age):
    out = []
    for d in decs:
        c = Decision()
        for s in Decision.__slots__:
            setattr(c, s, getattr(d, s))
        c.age = age
        out.append(c)
    return out


def jobshop_cdf():
    from experiments.run_paper2_drift_timing import job_shop_all_sampler, job_shop_sampler, state_changes
    ch = state_changes()
    rng = random.Random(0)
    one = sorted(job_shop_sampler(ch)(rng) for _ in range(50000))
    allm = sorted(job_shop_all_sampler(ch)(rng) for _ in range(50000))

    def cdf(sample):
        return lambda t_s: bisect.bisect_right(sample, t_s) / len(sample)
    return {"job_shop_one": cdf(one), "job_shop_all": cdf(allm)}, {k: jobshop_summary(v) for k, v in
                                                                   (("job_shop_one", one), ("job_shop_all", allm))}


def jobshop_summary(sample: list[float]) -> dict:
    """Quantiles (s) of the residual time to the next state change, as quoted in the methodology."""
    fin = [x for x in sample if math.isfinite(x)]
    q = np.quantile(fin, [0.05, 0.25, 0.5, 0.75, 0.95])
    return {"draws": len(sample), "finite": len(fin), "seed": 0,
            "quantiles_s": dict(zip(("p05", "p25", "p50", "p75", "p95"), map(float, q))),
            "median_h": float(q[2]) / 3600.0, "median_min": float(q[2]) / 60.0,
            "share_below_5s": sum(1 for x in sample if x < 5.0) / len(sample)}


def timing_cell(decs, p_invalid, *, cm="C0", w=W_MS) -> dict:
    """Drift time T with P(T <= age) = p_invalid(age): the context is invalid at submission iff T <= age."""
    gates = ("direct", "freshness_only", "schema_freshness", "xair", "xair_declared")
    fr = {}
    for g in (*gates, "revoke_all"):
        rows = []
        for d in decs:
            p = p_invalid(d.age)
            rows.append(expect(d, g, {"none": 1 - p, "line": p}, w=w, cm=cm))
        fr[g] = {k: np.array([r.get(k, 0.0) for r in rows]) for k in ("pub", "reward", "pubgain")}
    fidx = boot_frames(len(decs))
    out = {"invalid_share": float(np.mean([p_invalid(d.age) for d in decs]))}
    for g in fr:
        out[g] = {"U": wmean(fr[g]["reward"])}
    for a_, b_ in (("xair", "freshness_only"), ("xair", "schema_freshness"), ("xair", "revoke_all"),
                   ("xair_declared", "revoke_all")):
        diff = fr[a_]["reward"] - fr[b_]["reward"]
        out[f"{a_}-{b_}"] = {"delta": wmean(diff), "ci": ci(diff, fidx)}
    for longer, shorter, name in (("freshness_only", "xair", "xair_vs_random"),
                                  ("schema_freshness", "xair", "precond_step_vs_random"),
                                  ("freshness_only", "schema_freshness", "schema_step_vs_random"),
                                  ("schema_freshness", "xair_declared", "declared_step_vs_random")):
        pl, ps = wmean(fr[longer]["pub"]), wmean(fr[shorter]["pub"])
        f = 1 - ps / pl if pl > 0 else 0.0
        rand = fr[longer]["reward"] - f * fr[longer]["pubgain"]
        diff = fr[shorter]["reward"] - rand
        out[name] = {"f": f, "delta": wmean(diff), "ci": ci(diff, fidx)}
    return out


def mcnemar_exact(x: list[bool], y: list[bool]) -> dict:
    """Exact two-sided McNemar test on paired binary outcomes."""
    b = sum(a and not c for a, c in zip(x, y))
    c = sum(c and not a for a, c in zip(x, y))
    n = b + c
    if n == 0:
        return {"b": b, "c": c, "p": 1.0}
    k = min(b, c)
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)
    return {"b": b, "c": c, "p": p}


def closed_form_c0(decs: list[Decision], p=P_DRIFT, w=W_MS, lam=LAM, mu=MU) -> dict:
    """Reference-cell utilities under C0 written out from per-intent rates (no replay): an intent
    with age >= tau is published on the nominal context iff fresh, well formed and its predicates
    hold there, and on the drifted context iff its predicates also hold there."""
    out = {}
    for g, key in (("freshness_only", None), ("xair", "emitted"), ("xair_declared", "declared")):
        u = []
        for d in decs:
            f = d.age <= w
            ok = f if key is None else (f and d.schema_ok)
            hn = True if key is None else d.hold[(key, "none")]
            hl = True if key is None else d.hold[(key, "line")]
            pn, pl = ok and hn, ok and hl
            if d.age < TAU_MS:
                p_eff = 0.0
            else:
                p_eff = p
            val = (1 - p_eff) * ((1.0 if d.correct else -lam) if pn else (-mu if d.correct else 0.0))
            val += p_eff * (-lam if pl else 0.0)
            u.append(val)
        out[g] = float(np.mean(u))
    return out


def age_permutation(prim: list[Decision], seeds=20) -> dict:
    """Ages permuted within use case: breaks the link between evidence age and source/category."""
    rows = defaultdict(list)
    for sd in range(seeds):
        rng = random.Random(sd)
        by_uc = defaultdict(list)
        for d in prim:
            by_uc[d.use_case].append(d)
        perm = []
        for uc, v in by_uc.items():
            ages = [d.age for d in v]
            rng.shuffle(ages)
            for d, a in zip(v, ages):
                c = Decision()
                for sl in Decision.__slots__:
                    setattr(c, sl, getattr(d, sl))
                c.age = a
                perm.append(c)
        for cm in ("C0", "C3"):
            c = cell(perm, ref_mix(), cm=cm, gates=("freshness_only", "schema_freshness", "xair"))
            rows[f"{cm}_xair-freshness_only"].append(c["xair-freshness_only"]["delta"])
            rows[f"{cm}_xair_vs_random"].append(c["xair_vs_random"]["delta"])
            rows[f"{cm}_xair-revoke_all"].append(c["xair-revoke_all"]["delta"])
            if cm == "C0":
                rows["lambda_star"].append(c["lambda_star_xair"])
                rows["checked_acc"].append(c["xair"]["checked_acc"])
    return {k: {"mean": float(np.mean(v)), "min": float(min(v)), "max": float(max(v))} for k, v in rows.items()}


def analyse(decs_all: list[Decision], label: str, *, detector=None, rep=None, split=None, edge=None,
            fewshot=None) -> dict:
    res = {"campaign": label}
    test = [d for d in decs_all if split.get(d.frame_id) == "test"]
    by_model = defaultdict(list)
    for d in decs_all:
        by_model[d.model].append(d)
    # Llama and Gemma ran on the 200-frame stratified subset (the few-shot run's frames); an earlier
    # interrupted run left a few Gemma records on other frames, which are dropped here.
    if fewshot:
        sub = {d.frame_id for d in fewshot}
        for m in list(by_model):
            if not m.startswith("qwen2.5vl"):
                by_model[m] = [d for d in by_model[m] if d.frame_id in sub]
        decs_all = [d for v in by_model.values() for d in v]
        test = [d for d in decs_all if split.get(d.frame_id) == "test"]
    prim = [d for d in test if d.model == "qwen2.5vl:7b"]
    prim_all = by_model.get("qwen2.5vl:7b", [])

    # grounding on all frames per model
    res["grounding"] = {m: grounding(v) for m, v in by_model.items()}
    res["grounding_test"] = {m: grounding([d for d in v if split.get(d.frame_id) == "test"]) for m, v in by_model.items()}
    res["grounding_test"]["always_nominal"] = grounding(always_nominal(prim, {})) if prim else None
    if prim_all:
        res["defect_rule_accuracy"] = defect_rule_accuracy(prim_all)
    if detector:
        res["grounding"]["detector"] = grounding([d for d in detector if split.get(d.frame_id) == "test"])
    if edge:
        res["grounding"]["edge_detector"] = grounding([d for d in edge if split.get(d.frame_id) == "test"])
    print(f"[{label}] grounding done", flush=True)

    # reference cell, cost models, primary model (test frames)
    res["reference"] = {cm: cell(prim, ref_mix(), cm=cm, cat_ci=True) for cm in COST_MODELS}
    res["reference_lambda"] = {str(l): cell(prim, ref_mix(), cm="C0", lam=l) for l in (1.0, 2.0, 10.0)}
    res["reference_rank"] = {cm: cell(prim, ref_mix(), cm=cm, gates=("xair", "xair_declared"))
                             for cm in ("C1_rej_hi", "C1_rej_lo", "C3_rej_hi", "C3_rej_lo")}
    print(f"[{label}] reference done", flush=True)
    # other models at the reference cell (test frames), C0 and C1
    res["reference_models"] = {}
    for m, v in by_model.items():
        vt = [d for d in v if split.get(d.frame_id) == "test"]
        if vt:
            res["reference_models"][m] = {cm: cell(vt, ref_mix(), cm=cm) for cm in ("C0", "C1", "C2", "C3")}
    if detector:
        det_t = [d for d in detector if split.get(d.frame_id) == "test"]
        res["reference_models"]["detector_1.5s"] = {cm: cell(with_age(det_t, 1500.0), ref_mix(), cm=cm)
                                                   for cm in COST_MODELS}
        res["reference_models"]["detector"] = {cm: cell(det_t, ref_mix(), cm=cm) for cm in COST_MODELS}
    if edge:
        edge_t = [d for d in edge if split.get(d.frame_id) == "test"]
        res["reference_models"]["edge_detector"] = {cm: cell(edge_t, ref_mix(), cm=cm) for cm in COST_MODELS}
        res["reference_models"]["edge_detector_1.5s"] = {cm: cell(with_age(edge_t, 1500.0), ref_mix(), cm=cm)
                                                        for cm in COST_MODELS}
        res["poisson_edge"] = {str(r): {cm: timing_cell(edge_t, (lambda rr: (lambda a: 1 - math.exp(-rr * a / 1000.0)))(r), cm=cm)
                                        for cm in COST_MODELS} for r in (0.05, 0.2, 1.0)}
    # always-nominal producer at the 7B ages
    res["reference_models"]["always_nominal"] = {cm: cell(always_nominal(prim, {}), ref_mix(), cm=cm)
                                                for cm in COST_MODELS}

    # drift not aligned with the displayed predicate
    res["drift_mix"] = {}
    mixes = [("line", 0, 0), ("hidden", 1, 0), ("benign", 0, 1), ("third_each", 1 / 3, 1 / 3)]
    mixes += [(f"hidden_{q:g}", q, 0) for q in (0.25, 0.5, 0.75)]
    mixes += [(f"benign_{q:g}", 0, q) for q in (0.25, 0.5, 0.75)]
    for name, h, b in mixes:
        res["drift_mix"][name] = cell(prim, ref_mix(hidden=h, benign=b), cm="C0",
                                      gates=GATES + ("xair_declared", "xair_declared_full", "xair_union"))
    if detector:
        det_t = with_age([d for d in detector if split.get(d.frame_id) == "test"], 1500.0)
        res["drift_mix_detector"] = {name: cell(det_t, ref_mix(hidden=h, benign=b), cm="C0",
                                                gates=GATES + ("xair_declared", "xair_declared_full"))
                                     for name, h, b in (("line", 0, 0), ("third_each", 1 / 3, 1 / 3))}
    print(f"[{label}] drift mix done", flush=True)

    # drift timing
    res["poisson"] = {str(r): {cm: timing_cell(prim, (lambda rr: (lambda a: 1 - math.exp(-rr * a / 1000.0)))(r), cm=cm)
                               for cm in COST_MODELS} for r in (0.05, 0.2, 1.0)}
    try:
        cdfs, res["jobshop_quantiles"] = jobshop_cdf()
        res["jobshop"] = {k: timing_cell(prim, (lambda c: (lambda a: c(a / 1000.0)))(c)) for k, c in cdfs.items()}
    except Exception as exc:  # the log needs a download on first use
        res["jobshop"] = {"error": str(exc)[:200]}
    if detector:
        det_t = with_age([d for d in detector if split.get(d.frame_id) == "test"], 1500.0)
        res["poisson_detector"] = {str(r): {cm: timing_cell(det_t, (lambda rr: (lambda a: 1 - math.exp(-rr * a / 1000.0)))(r), cm=cm)
                                            for cm in COST_MODELS} for r in (0.05, 0.2, 1.0)}
    print(f"[{label}] timing done", flush=True)

    # relative window: each model's own age percentiles
    res["relative_window"] = {}
    for m, v in by_model.items():
        vt = [d for d in v if split.get(d.frame_id) == "test"]
        if not vt:
            continue
        ages = sorted(d.age for d in vt)
        res["relative_window"][m] = {}
        for q in (0.5, 0.75, 0.9):
            w = ages[int(q * (len(ages) - 1))] + 1.0
            c = cell(vt, ref_mix(), w=w, cm="C0", gates=("freshness_only", "schema_freshness", "xair", "xair_declared"))
            c1 = cell(vt, ref_mix(), w=w, cm="C1", gates=("xair", "xair_declared"))
            res["relative_window"][m][str(q)] = {"w_ms": w, "C0": c, "C1": c1}

    # prevalence
    res["prevalence"] = {}
    for pi in (0.5, 0.25, 0.1, 0.05, 0.01):
        wts = prevalence_weights(prim, pi)
        res["prevalence"][str(pi)] = {
            "accuracy": wmean(np.array([float(d.correct) for d in prim]), wts),
            "7b": {cm: cell(prim, ref_mix(), cm=cm, weights=wts, gates=("xair", "xair_declared")) for cm in COST_MODELS},
            "nominal": {cm: cell(always_nominal(prim, {}), ref_mix(), cm=cm, weights=wts, gates=("xair",))
                        for cm in ("C0", "C1")},
        }
        if detector:
            det_t = with_age([d for d in detector if split.get(d.frame_id) == "test"], 1500.0)
            res["prevalence"][str(pi)]["detector"] = {cm: cell(det_t, ref_mix(), cm=cm, weights=prevalence_weights(det_t, pi),
                                                           gates=("xair",)) for cm in ("C0", "C1")}
    print(f"[{label}] prevalence done", flush=True)

    # inference variance
    if rep:
        a = {d.frame_id: d for d in prim}
        b = {d.frame_id: d for d in rep}
        common = sorted(set(a) & set(b))
        same = sum(a[f].action == b[f].action for f in common)
        acc_a = sum(a[f].correct for f in common) / len(common)
        acc_b = sum(b[f].correct for f in common) / len(common)
        ca = cell([a[f] for f in common], ref_mix(), cm="C0", gates=("freshness_only", "xair"))
        cb = cell([b[f] for f in common], ref_mix(), cm="C0", gates=("freshness_only", "xair"))
        res["variance"] = {"n": len(common), "same_action": same / len(common), "acc_run1": acc_a, "acc_run2": acc_b,
                           "U_xair": [ca["xair"]["U"], cb["xair"]["U"]],
                           "xair-freshness_only": [ca["xair-freshness_only"]["delta"], cb["xair-freshness_only"]["delta"]],
                           "lambda_star": [ca["lambda_star_xair"], cb["lambda_star_xair"]],
                           "xair-revoke_all": [ca["xair-revoke_all"]["delta"], cb["xair-revoke_all"]["delta"]]}

    # latency by source
    lat = {}
    for src in ("visa", "mvtec_ad"):
        sub = [d for d in prim if d.source == src and d.timing]
        if not sub:
            continue
        def med(key, scale=1e-6):
            vals = sorted(float(d.timing.get(key) or 0) for d in sub)
            return vals[len(vals) // 2] * scale
        lat[src] = {"n": len(sub), "age_ms": sorted(d.age for d in sub)[len(sub) // 2],
                    "age_own_ms": sorted(d.age_own for d in sub)[len(sub) // 2],
                    "prompt_eval_count": med("prompt_eval_count", 1), "prompt_eval_ms": med("prompt_eval_duration"),
                    "eval_count": med("eval_count", 1), "eval_ms": med("eval_duration"),
                    "load_ms": med("load_duration"), "total_ms": med("total_duration")}
    res["latency_by_source"] = lat

    # closed form of the reference cell (C0) against the replay
    if prim:
        cf = closed_form_c0(prim)
        res["closed_form_check"] = {g: {"closed_form": v, "replay": res["reference"]["C0"][g]["U"]} for g, v in cf.items()}
        res["age_permutation"] = age_permutation(prim)
        nom = always_nominal(prim, {})
        res["mcnemar_7b_vs_nominal"] = mcnemar_exact([d.correct for d in prim], [d.correct for d in nom])

    # few-normal-shot 7B (one known-good training exemplar per category)
    if fewshot:
        fs = [d for d in fewshot if split.get(d.frame_id) == "test"]
        res["grounding_test"]["qwen2.5vl:7b_fewshot"] = grounding(fs)
        res["reference_models"]["qwen2.5vl:7b_fewshot"] = {cm: cell(fs, ref_mix(), cm=cm) for cm in COST_MODELS}
        a = {d.frame_id: d for d in prim}
        common = [d for d in fs if d.frame_id in a]
        res["fewshot_vs_zeroshot"] = {
            "n": len(common),
            "acc_fewshot": sum(d.correct for d in common) / max(1, len(common)),
            "acc_zeroshot": sum(a[d.frame_id].correct for d in common) / max(1, len(common)),
            "mcnemar": mcnemar_exact([d.correct for d in common], [a[d.frame_id].correct for d in common]),
        }
        sub_ids = {d.frame_id for d in common}
        subp = {"qwen2.5vl:7b": [d for d in prim if d.frame_id in sub_ids],
                "always_nominal": [d for d in always_nominal(prim, {}) if d.frame_id in sub_ids]}
        if detector:
            subp["detector"] = [d for d in detector if d.frame_id in sub_ids and split.get(d.frame_id) == "test"]
        if edge:
            subp["edge_detector"] = [d for d in edge if d.frame_id in sub_ids and split.get(d.frame_id) == "test"]
        res["subset200_reference"] = {m: {"accuracy": sum(d.correct for d in v) / max(1, len(v)), "n": len(v),
                                          **{cm: {k: c[k] for k in ("xair-revoke_all", "xair_declared-revoke_all")} |
                                              {"checked_acc": c["xair"]["checked_acc"]}
                                             for cm, c in ((cm, cell(v, ref_mix(), cm=cm)) for cm in COST_MODELS)}}
                                      for m, v in subp.items() if v}
        res["grounding_subset200"] = {m: grounding([d for d in v if d.frame_id in sub_ids])
                                      for m, v in by_model.items() if any(d.frame_id in sub_ids for d in v)}

    # held-out check of the decision rule: a and lambda* on training frames, contrast on test frames
    res["heldout"] = {}
    for m, v in list(by_model.items()) + ([("detector", detector)] if detector else []):
        tr = [d for d in v if split.get(d.frame_id) == "train"]
        te = [d for d in v if split.get(d.frame_id) == "test"]
        if len(tr) >= 50 and te:
            res["heldout"][m] = {"n_train": len(tr), "n_test": len(te),
                                 "train": {cm: {k: c[k] for k in ("lambda_star_xair",) if k in c} |
                                           {"checked_acc": c["xair"]["checked_acc"], "delta": c["xair-revoke_all"]["delta"]}
                                           for cm, c in ((cm, cell(tr, ref_mix(), cm=cm)) for cm in COST_MODELS)},
                                 "test": {cm: {"checked_acc": c["xair"]["checked_acc"], "delta": c["xair-revoke_all"]["delta"]}
                                          for cm, c in ((cm, cell(te, ref_mix(), cm=cm)) for cm in COST_MODELS)}}

    # selective release on the producer's own confidence (risk-coverage on test frames)
    res["selective"] = {}
    for m, v in list(by_model.items()) + ([("qwen2.5vl:7b_fewshot", fewshot)] if fewshot else []):
        vt = [d for d in v if split.get(d.frame_id) == "test" and d.action]
        confs = sorted({float(d.conf) for d in vt if isinstance(d.conf, (int, float))})
        rows = []
        for t in confs:
            sel = [d for d in vt if isinstance(d.conf, (int, float)) and float(d.conf) >= t]
            rows.append({"threshold": t, "coverage": len(sel) / max(1, len(vt)),
                         "accuracy": sum(d.correct for d in sel) / max(1, len(sel)), "n": len(sel)})
        res["selective"][m] = {"n": len(vt), "levels": rows}

    # every producer under a realistic drift timing (exponential, r = 0.05/s) and the job-shop log
    prods = {m: [d for d in v if split.get(d.frame_id) == "test"] for m, v in by_model.items()}
    prods["always_nominal"] = always_nominal(prim, {}) if prim else []
    if fewshot:
        prods["qwen2.5vl:7b_fewshot"] = [d for d in fewshot if split.get(d.frame_id) == "test"]
    if detector:
        prods["detector_1.5s"] = with_age([d for d in detector if split.get(d.frame_id) == "test"], 1500.0)
    if edge:
        prods["edge_detector"] = [d for d in edge if split.get(d.frame_id) == "test"]
    res["timing_models"] = {}
    for m, v in prods.items():
        if not v:
            continue
        res["timing_models"][m] = {"poisson_0.05": {cm: timing_cell(v, lambda a: 1 - math.exp(-0.05 * a / 1000.0), cm=cm)["xair-revoke_all"]
                                                    for cm in COST_MODELS}}
    print(f"[{label}] extra analyses done", flush=True)
    return res


def orig_ages() -> dict:
    """Evidence age of each (frame, model) in the original campaign (phase_p, blind)."""
    ages = {}
    for line in cache_path("phase_p").read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("error") or r.get("prompt_variant") != "blind":
            continue
        ages[(r["frame_id"], r.get("model"))] = evidence_age_ms(r)
    return ages


def use_orig_ages(decs, ages):
    """The v3 campaign ran on a GPU shared with other jobs, so its measured ages include queueing
    behind them; its decisions are replayed at the ages the same model had on the same frame in the
    original campaign (age_own keeps the measured one)."""
    out = []
    for d in decs:
        a = ages.get((d.frame_id, d.model))
        if a is None:
            continue
        d.age = a
        out.append(d)
    return out


def main() -> int:
    split = load_split()
    out = {}
    which = sys.argv[1:] or ["v3", "orig"]
    if "v3" in which and cache_path("phase_p_v3").is_file():
        ages = orig_ages()
        decs = use_orig_ages(load_decisions("phase_p_v3", variant="blind_v3", transform=v3_episode), ages)
        det = load_decisions("detector_patchcore", transform=v3_episode, declared_only=True)
        for d in det:  # the detector carries the integrator-declared predicate
            d.schema_ok = True
            for ctx in ("none", "line", "hidden", "benign"):
                d.hold[("emitted", ctx)] = d.hold[("declared", ctx)]
        rep = None
        if cache_path("phase_p_v3_rep").is_file():
            rep = use_orig_ages([d for d in load_decisions("phase_p_v3_rep", variant="blind_v3", transform=v3_episode)
                                 if d.model == "qwen2.5vl:7b"], ages)
        edge = None
        if cache_path("detector_edge").is_file():
            edge = load_decisions("detector_edge", transform=v3_episode, declared_only=True)
            for d in edge:
                d.schema_ok = True
                for ctx in ("none", "line", "hidden", "benign"):
                    d.hold[("emitted", ctx)] = d.hold[("declared", ctx)]
        fewshot = None
        if cache_path("phase_p_v3_ref").is_file():
            fewshot = [d for d in load_decisions("phase_p_v3_ref", variant="blind_v3_ref", transform=v3_episode)
                       if d.model == "qwen2.5vl:7b"]
            # replayed at the zero-shot 7B ages of the first campaign, as the other VLMs
            fewshot = use_orig_ages(fewshot, ages)
        out["v3"] = analyse(decs, "v3", detector=det, rep=rep, split=split, edge=edge, fewshot=fewshot)
    if "orig" in which:
        decs = load_decisions("phase_p", variant="blind", models=set(MODELS), declared=ORIG_DECLARED)
        det = load_decisions("detector_patchcore", declared_only=True, declared=ORIG_DECLARED)
        for d in det:
            d.schema_ok = True
            for ctx in ("none", "line", "hidden", "benign"):
                d.hold[("emitted", ctx)] = d.hold[("declared", ctx)]
        out["orig"] = analyse(decs, "orig", detector=det, split=split)
    path = RESULTS_DIR / ("paper2_v3.json" if which == ["v3", "orig"] else f"paper2_v3_{'_'.join(which)}.json")
    path.write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
