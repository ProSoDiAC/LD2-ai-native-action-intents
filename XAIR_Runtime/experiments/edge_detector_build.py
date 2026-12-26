#!/usr/bin/env python3
"""Edge detector producer, build stage (server CPU, TensorFlow): a PatchCore-style detector whose
feature extractor runs on a Coral Edge TPU.

Features: an ImageNet MobileNetV2, truncated at block_6 (28x28x192) and block_13 (14x14x576),
locally averaged (3x3) and pooled to a 14x14 grid, concatenated (768 channels), quantized to int8 with
a representative set of nominal images and compiled with edgetpu_compiler. Per category, the patch
features of 100 nominal images outside the corpus (matched by SHA-256, as for the WRN-50 detector) are
projected to 64 dimensions by PCA and reduced to a 2,000-patch k-center coreset. A frame's anomaly map
is the distance of each patch to its nearest bank patch, and its score the maximum.

The int8 model is evaluated here with the TFLite CPU interpreter (the Edge TPU executes the same
quantized graph; edge_detector_coral.py checks agreement and measures latency on the device).
Outputs in results/detector_edge/: model files, bank.npz, scores.jsonl, maps.npz, fit.json.

Run with an environment that has TensorFlow (2.21 used):
    python experiments/edge_detector_build.py
"""

from __future__ import annotations

import hashlib
import json
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "experiments" / "datasets"
MANIFEST = DATA / "manufacturing-a1" / "manifest.jsonl"
FRAMES = DATA / "manufacturing-a1"
RAW = DATA / "raw"
OUT = ROOT / "experiments" / "results" / "detector_edge"
SIZE = 224
BANK_IMAGES = 100
PCA_DIM = 64
CORESET = 2000
SEED = 0


def sha16(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def nominal_pool(source: str, category: str) -> list[Path]:
    if source == "mvtec_ad":
        base = RAW / "mvtec_ad" / category
        return sorted((base / "train" / "good").glob("*.png")) + sorted((base / "test" / "good").glob("*.png"))
    return sorted((RAW / category / "Data" / "Images" / "Normal").glob("*.JPG"))


def load_u8(path: Path) -> np.ndarray:
    img = Image.open(path).convert("RGB").resize((SIZE, SIZE), Image.Resampling.BILINEAR)
    return np.asarray(img, dtype=np.uint8)


def build_model() -> tf.keras.Model:
    inp = tf.keras.Input((SIZE, SIZE, 3))
    x = tf.keras.layers.Rescaling(1 / 127.5, offset=-1.0)(inp)
    base = tf.keras.applications.MobileNetV2(input_tensor=x, include_top=False, weights="imagenet")
    f6 = base.get_layer("block_6_expand_relu").output        # 28x28x192
    f13 = base.get_layer("block_13_expand_relu").output      # 14x14x576
    f6 = tf.keras.layers.AveragePooling2D(3, 1, "same")(f6)
    f6 = tf.keras.layers.AveragePooling2D(2)(f6)              # 14x14x192
    f13 = tf.keras.layers.AveragePooling2D(3, 1, "same")(f13)
    out = tf.keras.layers.Concatenate()([f6, f13])            # 14x14x768
    return tf.keras.Model(inp, out)


def quantize(model, rep: list[np.ndarray]) -> bytes:
    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]

    def gen():
        for a in rep:
            yield [a[None].astype(np.float32)]
    conv.representative_dataset = gen
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.uint8
    conv.inference_output_type = tf.int8
    return conv.convert()


class Extractor:
    def __init__(self, path: Path):
        self.it = tf.lite.Interpreter(model_path=str(path), num_threads=8)
        self.it.allocate_tensors()
        self.inp = self.it.get_input_details()[0]
        self.out = self.it.get_output_details()[0]
        self.scale, self.zero = self.out["quantization"]

    def __call__(self, u8: np.ndarray) -> np.ndarray:
        self.it.set_tensor(self.inp["index"], u8[None])
        self.it.invoke()
        q = self.it.get_tensor(self.out["index"])[0].astype(np.float32)
        return ((q - self.zero) * self.scale).reshape(-1, q.shape[-1])   # (196, 768)


def kcenter(z: np.ndarray, n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    idx = [int(rng.integers(len(z)))]
    dmin = ((z - z[idx[0]]) ** 2).sum(1)
    for _ in range(min(n, len(z)) - 1):
        nxt = int(np.argmax(dmin))
        idx.append(nxt)
        dmin = np.minimum(dmin, ((z - z[nxt]) ** 2).sum(1))
    return np.array(idx)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    frames = [json.loads(line) for line in MANIFEST.read_text().splitlines() if line.strip()]
    bench = {f["evidence"]["scene_hash"] for f in frames}
    cats = sorted({(f["source_dataset"], f["category"]) for f in frames})
    pools = {}
    for src, cat in cats:
        pool = [p for p in nominal_pool(src, cat) if sha16(p) not in bench]
        rng = random.Random(f"{SEED}:{src}:{cat}")
        pools[(src, cat)] = rng.sample(pool, min(BANK_IMAGES, len(pool)))
        print(f"[edge] {src}/{cat}: pool {len(pool)}", flush=True)

    rep_rng = random.Random(SEED)
    rep_paths = rep_rng.sample([p for v in pools.values() for p in v], 300)
    model = build_model()
    tfl = quantize(model, [load_u8(p) for p in rep_paths])
    (OUT / "edge_features_int8.tflite").write_bytes(tfl)
    comp = subprocess.run(["edgetpu_compiler", "-s", "-o", str(OUT), str(OUT / "edge_features_int8.tflite")],
                          capture_output=True, text=True)
    (OUT / "edgetpu_compiler.log").write_text(comp.stdout + comp.stderr)
    print(comp.stdout[-800:], flush=True)

    ext = Extractor(OUT / "edge_features_int8.tflite")
    banks, means, comps, fit = {}, {}, {}, {}
    rows, maps, ids = [], [], []
    for src, cat in cats:
        t0 = time.perf_counter()
        feats = np.concatenate([ext(load_u8(p)) for p in pools[(src, cat)]])   # (100*196, 768)
        mean = feats.mean(0)
        _u, _s, vt = np.linalg.svd(feats - mean, full_matrices=False)
        comp = vt[:PCA_DIM].T.astype(np.float32)                               # (768, 64)
        z = (feats - mean) @ comp
        bank = z[kcenter(z, CORESET, SEED)].astype(np.float32)
        key = f"{src}/{cat}"
        banks[key], means[key], comps[key] = bank, mean.astype(np.float32), comp
        fit[key] = {"bank_images": len(pools[(src, cat)]), "bank_patches": int(len(bank)),
                    "fit_s": time.perf_counter() - t0}
        for f in (f for f in frames if (f["source_dataset"], f["category"]) == (src, cat)):
            t = time.perf_counter()
            zf = (ext(load_u8(FRAMES / f["path"])) - mean) @ comp
            d2 = (zf ** 2).sum(1)[:, None] - 2 * zf @ bank.T + (bank ** 2).sum(1)[None]
            dist = np.sqrt(np.maximum(d2.min(1), 0)).reshape(14, 14)
            lat = (time.perf_counter() - t) * 1000.0
            rows.append({"frame_id": f["frame_id"], "source_dataset": src, "category": cat,
                         "image_score": float(dist.max()), "latency_ms_server_cpu": lat})
            maps.append(dist.astype(np.float16))
            ids.append(f["frame_id"])
        print(f"[edge] {key}: bank {len(bank)}, {fit[key]['fit_s']:.1f}s", flush=True)

    np.savez_compressed(OUT / "bank.npz", **{f"bank::{k}": v for k, v in banks.items()},
                        **{f"mean::{k}": v for k, v in means.items()}, **{f"comp::{k}": v for k, v in comps.items()})
    np.savez_compressed(OUT / "maps.npz", frame_id=np.array(ids), maps=np.stack(maps))
    (OUT / "scores.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (OUT / "fit.json").write_text(json.dumps({
        "method": "PatchCore-style kNN on int8 MobileNetV2 block_6+block_13 features (ImageNet), 224 px, "
                  f"PCA {PCA_DIM}, k-center coreset {CORESET}", "bank_images_per_category": BANK_IMAGES,
        "seed": SEED, "tensorflow": tf.__version__, "categories": fit}, indent=2) + "\n")
    print(f"[edge] wrote {len(rows)} frames to {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
