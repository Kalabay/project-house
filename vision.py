import argparse
import hashlib
import io
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

import numpy as np
from PIL import Image, ImageOps

from prepare import DATES, ROOT, read_snapshot


CACHE = ROOT / "vision"
CHECKPOINT = "https://huggingface.co/Xenova/dinov2-small/resolve/c2bb04a/onnx/model.onnx"
SHA256 = "83141175ec78b4ff9a2bb58a4c7c264ba0054d1c2e122e5a8114b79a8d4179ea"
SIDE = 224


def encoder():
    import onnxruntime as ort

    CACHE.mkdir(parents=True, exist_ok=True)
    file = CACHE / "dinov2-small.onnx"
    if not file.exists():
        with urlopen(CHECKPOINT, timeout=90) as response:
            data = response.read(110_000_000)
        if hashlib.sha256(data).hexdigest() != SHA256:
            raise RuntimeError("Неверная контрольная сумма весов DINOv2")
        file.write_bytes(data)
    if hashlib.file_digest(file.open("rb"), "sha256").hexdigest() != SHA256:
        raise RuntimeError("Неверная контрольная сумма локальных весов DINOv2")
    options = ort.SessionOptions()
    options.intra_op_num_threads = int(os.getenv("VISION_THREADS", "6"))
    options.inter_op_num_threads = 1
    return ort.InferenceSession(str(file), sess_options=options, providers=["CPUExecutionProvider"])


def download(url):
    parsed = urlsplit(url)
    if parsed.scheme != "https" or parsed.netloc != "a0.muscache.com":
        return None
    try:
        req = Request(url.split("?")[0] + "?im_w=240", headers={"User-Agent": "Mozilla/5.0"})
        with urlopen(req, timeout=9) as response:
            if int(response.headers.get('Content-Length') or 0) > 12_000_000:
                return None
            data = response.read(12_000_001)
            if len(data) > 12_000_000:
                return None
        with Image.open(io.BytesIO(data)) as img:
            return ImageOps.exif_transpose(img).convert("RGB")
    except (OSError, ValueError):
        return None


def encode(session, images):
    images = [ImageOps.fit(img, (SIDE, SIDE), Image.Resampling.BICUBIC) for img in images]
    batch = np.asarray(images, dtype=np.float32) / 255
    batch -= np.array([.485, .456, .406], dtype=np.float32)
    batch /= np.array([.229, .224, .225], dtype=np.float32)
    raw = session.run(["last_hidden_state"], {"pixel_values": batch.transpose(0, 3, 1, 2).copy()})[0][:, 0].copy()
    return raw / np.maximum(np.linalg.norm(raw, axis=1, keepdims=True), 1e-8)


def load_vectors(path=None):
    path = path or ROOT / "vectors.npz"
    if not path.exists():
        return {}
    with np.load(path, allow_pickle=False) as data:
        return dict(zip(data["urls"].tolist(), data["vectors"].astype(np.float32)))


def store_vectors(vectors, path=None):
    if not vectors:
        return
    path = path or ROOT / "vectors.npz"
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as file:
        np.savez_compressed(file, urls=np.asarray(list(vectors)), vectors=np.asarray(list(vectors.values()), dtype=np.float16))
    tmp.replace(path)


def build(urls, existing=None, path=None):
    vectors = {} if existing is None else existing
    missing = list(dict.fromkeys(url for url in urls if url and url not in vectors))
    if not missing:
        return vectors
    session = encoder()
    failed = 0
    with ThreadPoolExecutor(max_workers=16) as pool:
        for i in range(0, len(missing), 96):
            group = missing[i:i+96]
            good = [(url, image) for url, image in zip(group, pool.map(download, group)) if image is not None]
            failed += len(group) - len(good)
            for k in range(0, len(good), 24):
                chunk = good[k:k+24]
                arr = encode(session, [image for _, image in chunk])
                vectors.update(zip([url for url, _ in chunk], arr))
            store_vectors(vectors, path)
            print(f"фото {i + len(group)}/{len(missing)}, векторов {len(vectors)}, недоступно {failed}", flush=True)
    return vectors


if __name__ == "__main__":
    import random
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    a, b = [read_snapshot(d) for d in DATES]
    recurring = sorted(a.keys() & b.keys())
    random.Random(422).shuffle(recurring)
    if args.limit:
        recurring = recurring[:args.limit]
    urls = [row[key]["image"] for key in recurring for row in (a, b)]
    if not args.limit:
        urls.extend(row["image"] for snapshot in (a, b) for row in snapshot.values())
    path = ROOT / "amsterdam-vectors.npz"
    build(urls, load_vectors(path), path)
