#!/usr/bin/env python3
"""Defect-presence rule on the test split, and frame-bootstrap 95% intervals for the checked accuracy a
(accuracy among intents full XAIR releases on valid context) of the 7B model and the two detectors at the
reference cell under C0 (Sec. 6.3). Output: results/paper2_checked_accuracy_ci.json."""
import json
import numpy as np
import run_paper2_v3 as R

split = R.load_split()
ages = R.orig_ages()
decs = R.use_orig_ages(R.load_decisions("phase_p_v3", variant="blind_v3", transform=R.v3_episode), ages)
prim_all = [d for d in decs if d.model == "qwen2.5vl:7b"]
prim_t = [d for d in prim_all if split.get(d.frame_id) == "test"]
out = {"defect_rule_all_7b_frames": [len(prim_all), R.defect_rule_accuracy(prim_all)],
       "defect_rule_test": [len(prim_t), R.defect_rule_accuracy(prim_t)]}

def a_ci(ds, name, n_boot=2000):
    rows = [R.expect(d, "xair", R.ref_mix() if d.age >= R.TAU_MS else {"none": 1.0}, w=R.W_MS, cm="C0") for d in ds]
    s = np.array([r.get("success", 0.0) for r in rows]); pv = np.array([r.get("pubvalid", 0.0) for r in rows])
    rng = np.random.default_rng(20261227)
    idx = rng.integers(0, len(ds), size=(n_boot, len(ds)))
    vals = s[idx].sum(1) / np.maximum(pv[idx].sum(1), 1e-12)
    out[name] = {"n": len(ds), "a": float(s.sum() / pv.sum()), "ci": [float(x) for x in np.quantile(vals, [0.025, 0.975])]}

def declared(ds):
    for d in ds:
        d.schema_ok = True
        for ctx in ("none", "line", "hidden", "benign"):
            d.hold[("emitted", ctx)] = d.hold[("declared", ctx)]
    return [d for d in ds if split.get(d.frame_id) == "test"]

a_ci(prim_t, "qwen7b")
edge = declared(R.load_decisions("detector_edge", transform=R.v3_episode, declared_only=True))
a_ci(edge, "edge_detector")
det = declared(R.load_decisions("detector_patchcore", transform=R.v3_episode, declared_only=True))
a_ci(R.with_age(det, 1500.0), "patchcore_1.5s")
(R.RESULTS_DIR / "paper2_checked_accuracy_ci.json").write_text(json.dumps(out, indent=1) + "\n")
print(json.dumps(out, indent=1))
