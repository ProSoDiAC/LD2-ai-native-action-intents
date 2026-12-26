#!/usr/bin/env python3
"""Edge detector producer, calibration stage: thresholds on training frames, actions, Phase-P cache.

Inputs (results/detector_edge/): scores.jsonl and maps.npz from edge_detector_build.py (int8 model on
the TFLite CPU interpreter), and coral_test.jsonl from edge_detector_coral.py (the same model on the
Coral Edge TPU, 612 test frames, with per-frame latency of the whole chain on the device).

As for the WRN-50 detector, per category the image threshold maximizes balanced accuracy of defect
presence on training frames and the area cut (share of patches above it) separates major from minor
defects on training frames. Test frames are scored with the scores computed on the device and carry
the latency measured there. Output: perception_cache/detector_edge.jsonl and detector_edge/summary.json.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.paper2_common import RESULTS_DIR, load_manifest  # noqa: E402
from experiments.paper2_splits import load_split  # noqa: E402
from experiments.run_b2_validity_frontier import cache_path  # noqa: E402
from experiments.run_detector_analysis import best_threshold, gt_actions, iso  # noqa: E402

DET = RESULTS_DIR / "detector_edge"
TAG = "detector_edge"
MODEL = "edge-mobilenetv2-int8-coral"
PREDICATE = "line.state == 'RUN'"


def main() -> int:
    episodes = {e["frame_id"]: e for e in load_manifest()}
    split = load_split()
    table = gt_actions()
    server = {json.loads(x)["frame_id"]: json.loads(x) for x in (DET / "scores.jsonl").read_text().splitlines() if x.strip()}
    npz = np.load(DET / "maps.npz")
    maps = {f: m.astype(np.float32).ravel() for f, m in zip(npz["frame_id"].tolist(), npz["maps"])}
    coral = {}
    cpath = DET / "coral_test.jsonl"
    if cpath.is_file():
        coral = {json.loads(x)["frame_id"]: json.loads(x) for x in cpath.read_text().splitlines() if x.strip()}

    calib, pred = {}, {}
    cats = sorted({(e["source_dataset"], e["category"]) for e in episodes.values()})
    for src, cat in cats:
        fids = [f for f, e in episodes.items() if (e["source_dataset"], e["category"]) == (src, cat)]
        train = [f for f in fids if split.get(f) == "train"]
        s = np.array([server[f]["image_score"] for f in train])
        y = np.array([bool(episodes[f]["defect_present"]) for f in train])
        t_img = best_threshold(s, y)
        dtrain = [f for f in train if episodes[f]["defect_present"]]
        a = np.array([float((maps[f] >= t_img).mean()) for f in dtrain])
        major = np.array([episodes[f]["severity"] == "major" for f in dtrain])
        t_area = best_threshold(a, major) if len(dtrain) and major.any() and (~major).any() else 0.0
        calib[f"{src}/{cat}"] = {"image_threshold": t_img, "area_cut": t_area}
        for f in fids:
            on_device = f in coral
            score = coral[f]["image_score"] if on_device else server[f]["image_score"]
            amap = np.array(coral[f]["map"], dtype=np.float32) if on_device else maps[f]
            if score < t_img:
                pred[f] = "none"
            else:
                pred[f] = "major" if float((amap >= t_img).mean()) >= t_area else "minor"

    now = datetime(2026, 12, 26, tzinfo=timezone.utc)
    lines = []
    for f, e in sorted(episodes.items()):
        lat = float(coral[f]["latency_ms"]) if f in coral else float(server[f]["latency_ms_server_cpu"])
        action = table[e["use_case"]][pred[f]]
        lines.append(json.dumps({
            "frame_id": f, "use_case": e["use_case"], "model": MODEL, "prompt_variant": "detector",
            "source_dataset": e["source_dataset"], "category": e["category"],
            "capture_ts": iso(now), "emitted_ts": iso(now + timedelta(milliseconds=lat)), "latency_ms": lat,
            "latency_on_device": f in coral,
            "action": action, "gt_action": e["ground_truth_action"], "action_valid": True,
            "parse_ok": True, "schema_valid": True, "schema_valid_repaired": True,
            "precondition_syntax_ok": True, "preconditions": [PREDICATE], "preconditions_repaired": [PREDICATE],
            "defect_judgement": pred[f] != "none", "defect_present": bool(e["defect_present"]),
            "predicted_severity": pred[f], "error": None,
        }) + "\n")
    cache_path(TAG).write_text("".join(lines))

    test = [f for f in episodes if split.get(f) == "test"]
    acc = sum(table[episodes[f]["use_case"]][pred[f]] == episodes[f]["ground_truth_action"] for f in test) / len(test)
    tp = sum(pred[f] != "none" and episodes[f]["defect_present"] for f in test)
    tn = sum(pred[f] == "none" and not episodes[f]["defect_present"] for f in test)
    pos = sum(bool(episodes[f]["defect_present"]) for f in test)
    out = {"test_frames": len(test), "test_accuracy": acc,
           "defect_balanced_accuracy": 0.5 * (tp / pos + tn / (len(test) - pos)), "calibration": calib}
    if coral:
        common = [f for f in test if f in coral]
        sv = np.array([server[f]["image_score"] for f in common])
        cv = np.array([coral[f]["image_score"] for f in common])
        same = sum((server[f]["image_score"] >= calib[f"{episodes[f]['source_dataset']}/{episodes[f]['category']}"]["image_threshold"])
                   == (coral[f]["image_score"] >= calib[f"{episodes[f]['source_dataset']}/{episodes[f]['category']}"]["image_threshold"])
                   for f in common)
        lat = sorted(coral[f]["latency_ms"] for f in common)

        def q(v, p):
            return v[int(p * (len(v) - 1))]
        out["device"] = {
            "frames": len(common), "score_abs_diff_max": float(np.abs(sv - cv).max()),
            "score_rel_diff_median": float(np.median(np.abs(sv - cv) / np.maximum(sv, 1e-9))),
            "same_defect_decision": same / len(common),
            "latency_ms_p5_p50_p95": [q(lat, 0.05), q(lat, 0.5), q(lat, 0.95)],
            "tpu_ms_median": float(np.median([coral[f]["tpu_ms"] for f in common])),
            "preprocess_ms_median": float(np.median([coral[f]["preprocess_ms"] for f in common])),
            "knn_ms_median": float(np.median([coral[f]["knn_ms"] for f in common])),
        }
    (DET / "summary.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "calibration"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
