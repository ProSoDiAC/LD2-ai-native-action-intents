#!/usr/bin/env python3
"""Edge detector producer, device stage: runs on a Coral Dev Board Mini (Edge TPU, Mendel Linux).

For each frame in the list: decode the JPEG, resize to 224 px, run the int8 feature extractor on the
Edge TPU, project the 196 patch features with the category's PCA and take the distance to the nearest
bank patch; the frame's anomaly score is the maximum. The latency of the whole chain, from reading the
file to the score, is measured per frame. Usage on the device:

    python3 edge_detector_coral.py <bundle_dir> <frames_dir> <frames.json> <out.jsonl>
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
from pycoral.utils.edgetpu import make_interpreter


def main() -> int:
    bundle, frames_dir, frames_json, out_path = (Path(a) for a in sys.argv[1:5])
    bank = np.load(bundle / "bank.npz")
    it = make_interpreter(str(bundle / "edge_features_int8_edgetpu.tflite"))
    it.allocate_tensors()
    inp = it.get_input_details()[0]
    out = it.get_output_details()[0]
    scale, zero = out["quantization"]
    items = json.loads(frames_json.read_text())
    cache = {}
    with out_path.open("w") as sink:
        for i, f in enumerate(items):
            key = f"{f['source_dataset']}/{f['category']}"
            if key not in cache:
                cache[key] = (bank[f"mean::{key}"], bank[f"comp::{key}"], bank[f"bank::{key}"],
                              (bank[f"bank::{key}"] ** 2).sum(1)[None])
            mean, comp, b, b2 = cache[key]
            t0 = time.perf_counter()
            img = Image.open(frames_dir / Path(f["path"]).name).convert("RGB").resize((224, 224), Image.BILINEAR)
            it.set_tensor(inp["index"], np.asarray(img, dtype=np.uint8)[None])
            t1 = time.perf_counter()
            it.invoke()
            t2 = time.perf_counter()
            q = it.get_tensor(out["index"])[0].astype(np.float32)
            z = (((q - zero) * scale).reshape(-1, q.shape[-1]) - mean) @ comp
            d2 = (z ** 2).sum(1)[:, None] - 2 * z @ b.T + b2
            dist = np.sqrt(np.maximum(d2.min(1), 0))
            t3 = time.perf_counter()
            sink.write(json.dumps({"frame_id": f["frame_id"], "image_score": float(dist.max()),
                                   "latency_ms": (t3 - t0) * 1000, "preprocess_ms": (t1 - t0) * 1000,
                                   "tpu_ms": (t2 - t1) * 1000, "knn_ms": (t3 - t2) * 1000,
                                   "map": [round(float(x), 4) for x in dist]}) + "\n")
            if i % 50 == 0:
                print(i, f["frame_id"], round((t3 - t0) * 1000, 1), "ms", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
