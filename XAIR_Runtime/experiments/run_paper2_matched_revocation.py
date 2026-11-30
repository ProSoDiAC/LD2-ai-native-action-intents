#!/usr/bin/env python3
"""Matched-volume random revocation: how much of each gain would a context-blind gate obtain?

When revoke-all has higher utility than a release path, any additional revocation raises utility,
whether or not it looks at the context. To separate the discrimination of a check from this
generic effect, each check is compared with a context-blind gate that revokes, independently of
the intent, the same expected share of the intents that the shorter path publishes. Revoking a
published success costs 1 + mu (it becomes a forgone release), revoking a published adverse
release gains lambda, so the expected per-trial reward of that gate is
    r_rand = r_base - f (1 + mu) success_base + f lambda adverse_base,
with f = 1 - published_check / published_base. No extra randomness is drawn.

  reference_cell   exact expectation (no drift seeds) for the 7B model at the reference cell:
                   schema step (schema+freshness vs freshness-only), precondition step (full XAIR vs
                   schema+freshness) and both (full XAIR vs freshness-only), with frame- and
                   category-cluster intervals; category-cluster intervals of every Table-8 contrast;
                   share of conservative errors among misgrounded full-XAIR publications (1 - h)
  drift_timing     each step (schema, preconditions, both) against its matched random gate under
                   Poisson and job-shop drift, the latter with uniform decision instants or within
                   operating periods (7B, observed ages; detector, 1.5 s), five drift seeds as in the
                   drift-timing replay; utility, invalid share and contrasts with freshness-only,
                   schema+freshness and revoke-all for the operating-period rows of the paper
Output: paper2_matched_revocation.json.
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.paper2_common import LAMBDA_HAZARD, MU_WRONGFUL_REVOKE, RESULTS_DIR, load_manifest  # noqa: E402
from experiments.paper2_splits import load_split  # noqa: E402
from experiments.run_b2_validity_frontier import load_replay_records, replay_one  # noqa: E402
from experiments.run_paper2_expectation_prevalence import (  # noqa: E402
    P_DRIFT, W_MS, boot_index, category_index, expected_frames)
from experiments.run_paper2_latency_factorial import with_age  # noqa: E402
from experiments.run_paper2_revision_analyses import RANK  # noqa: E402
from experiments import run_paper2_drift_timing as dtm  # noqa: E402

LAM, MU = LAMBDA_HAZARD, MU_WRONGFUL_REVOKE


def q(a) -> list[float]:
    return [float(x) for x in np.quantile(a, [0.025, 0.975])]


def random_gate(base: dict, f: float) -> np.ndarray:
    return base["reward"] - f * (1 + MU) * base["success"] + f * LAM * base["adverse"]


def share(fr: dict, g: str) -> float:
    return float((fr[g]["success"] + fr[g]["adverse"]).mean())


def contrast(d: np.ndarray, idx, reps) -> dict:
    return {"delta": float(d.mean()), "ci95_frame": q(d[idx].mean(axis=1)),
            "ci95_category": q([d[r].mean() for r in reps])}


def reference_cell(recs, episodes) -> dict:
    fr = expected_frames(recs)
    idx = boot_index(len(recs))
    reps, _ = category_index([episodes[r.frame_id]["category"] for r in recs])
    out = {"published_share": {g: share(fr, g) for g in ("freshness_only", "schema_freshness", "xair")}}
    steps = {"schema_step": ("schema_freshness", "freshness_only"),
             "precondition_step": ("xair", "schema_freshness"),
             "both_steps": ("xair", "freshness_only")}
    for name, (chk, base) in steps.items():
        f = 1 - share(fr, chk) / share(fr, base)
        rnd = random_gate(fr[base], f)
        out[name] = {"check": chk, "base": base, "revoked_fraction_of_base_publications": f,
                     "random_U": {"value": float(rnd.mean()), "ci95_frame": q(rnd[idx].mean(axis=1)),
                                  "ci95_category": q([rnd[r].mean() for r in reps])},
                     "check_minus_base": contrast(fr[chk]["reward"] - fr[base]["reward"], idx, reps),
                     "random_minus_base": contrast(rnd - fr[base]["reward"], idx, reps),
                     "check_minus_random": contrast(fr[chk]["reward"] - rnd, idx, reps)}
    out["table8_category_cluster"] = {
        f"{g}_minus_freshness_only": contrast(fr[g]["reward"] - fr["freshness_only"]["reward"], idx, reps)
        for g in ("direct", "schema_freshness", "xair", "revoke_all")}
    out["table8_category_cluster"]["xair_minus_schema_freshness"] = contrast(
        fr["xair"]["reward"] - fr["schema_freshness"]["reward"], idx, reps)
    out["table8_category_cluster"]["xair_minus_revoke_all"] = contrast(
        fr["xair"]["reward"] - fr["revoke_all"]["reward"], idx, reps)
    # conservative share among misgrounded full-XAIR publications (valid context, wrong action)
    mis = cons = 0.0
    for r in recs:
        for drift, p in ((True, P_DRIFT), (False, 1 - P_DRIFT)):
            s = replay_one(r, gate="xair", anchor="capture", freshness_ms=W_MS, invalid_at_submit=drift)
            if s["unsafe_publish"]:
                mis += p
                if RANK.get(s["model_action"], -1) >= RANK.get(s["gt_action"], 0):
                    cons += p
    out["xair_misgrounded"] = {"rate": mis / len(recs), "conservative_share": cons / mis if mis else None,
                               "h": 1 - cons / mis if mis else None}
    return out


def drift_timing(split) -> dict:
    from experiments.run_paper2_review_analyses import operating_samplers
    changes = dtm.state_changes()
    samplers = {f"poisson_{r:g}": (lambda rate: (lambda rng: rng.expovariate(rate)))(r) for r in dtm.RATES}
    samplers["job_shop"] = dtm.job_shop_sampler(changes)
    samplers["job_shop_all"] = dtm.job_shop_all_sampler(changes)
    one, anym = operating_samplers()
    samplers["job_shop_operating"] = one
    samplers["job_shop_all_operating"] = anym
    producers = {"qwen7b_blind": ("phase_p", {"qwen2.5vl:7b"}, {"blind"}, None),
                 "patchcore_detector_age1500ms": ("detector_patchcore", None, None, 1500.0)}
    out = {}
    for name, (tag, models, variants, age) in producers.items():
        recs = [r for r in load_replay_records(tag, models=models, variants=variants, use_repaired=False)
                if split.get(r.frame_id) == "test"]
        if age is not None:
            recs = with_age(recs, age)
        frames = sorted({r.frame_id for r in recs})
        pos = {f: i for i, f in enumerate(frames)}
        idx = boot_index(len(frames))
        out[name] = {}
        for sname, draw in samplers.items():
            per = {}
            invalid = None
            for g in ("freshness_only", "schema_freshness", "xair"):
                ts = dtm.trials(recs, g, draw)
                arr = {k: np.zeros(len(frames)) for k in ("reward", "success", "adverse", "valid_correct", "invalid")}
                cnt = np.zeros(len(frames))
                for t in ts:
                    i = pos[t["frame_id"]]
                    cnt[i] += 1
                    arr["reward"][i] += t["reward"]
                    arr["success"][i] += float(bool(t["successful_actuation"]))
                    arr["adverse"][i] += float(bool(t["hazardous_publish"]))
                    arr["valid_correct"][i] += float(bool(t["successful_actuation"]) or bool(t["wrongful_revoke"]))
                    arr["invalid"][i] += float(t.get("context_valid_at_eval") is False)
                per[g] = {k: v / cnt for k, v in arr.items()}
            revoke = -MU * per["xair"]["valid_correct"]
            res = {"invalid_share": float(per["xair"]["invalid"].mean()),
                   "U_xair": float(per["xair"]["reward"].mean())}

            def ci(d):
                return {"delta": float(d.mean()), "ci95_frame": q(d[idx].mean(axis=1))}

            res["xair_minus_freshness_only"] = ci(per["xair"]["reward"] - per["freshness_only"]["reward"])
            res["xair_minus_schema_freshness"] = ci(per["xair"]["reward"] - per["schema_freshness"]["reward"])
            res["xair_minus_revoke_all"] = ci(per["xair"]["reward"] - revoke)
            for label, chk, base in (("both_steps", "xair", "freshness_only"),
                                     ("schema_step", "schema_freshness", "freshness_only"),
                                     ("precondition_step", "xair", "schema_freshness")):
                f = 1 - share(per, chk) / share(per, base)
                rnd = random_gate(per[base], f)
                res[label] = {"revoked_fraction": f, "check_minus_random": ci(per[chk]["reward"] - rnd),
                              "random_minus_base": float((rnd - per[base]["reward"]).mean())}
            out[name][sname] = res
        print(f"[matched] {name} done", flush=True)
    return out


def main() -> int:
    split = load_split()
    episodes = {e["frame_id"]: e for e in load_manifest()}
    recs = sorted([r for r in load_replay_records("phase_p", models={"qwen2.5vl:7b"}, variants={"blind"},
                                                  use_repaired=False) if split.get(r.frame_id) == "test"],
                  key=lambda r: r.frame_id)
    out = {"lambda": LAM, "mu": MU, "window_ms": W_MS, "p_drift": P_DRIFT,
           "reference_cell_7b": reference_cell(recs, episodes), "drift_timing": drift_timing(split)}
    path = RESULTS_DIR / "paper2_matched_revocation.json"
    path.write_text(json.dumps(out, indent=2, default=float) + "\n")
    print(f"[matched] wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
