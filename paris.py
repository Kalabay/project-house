import csv
import gzip
import hashlib
import math
import random
import re
from collections import defaultdict
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
from sklearn.neighbors import BallTree

from prepare import APARTMENT_TYPES, ROOT


PARIS_DATE = "2026-09-16"
PARIS_URL = f"https://data.insideairbnb.com/france/ile-de-france/paris/{PARIS_DATE}/data/listings.csv.gz"
REGISTRATION = re.compile(r"751(?:0[1-9]|1\d|20)\d{8}")


def partition(code):
    value = int(hashlib.sha256(code.encode()).hexdigest()[:8], 16) % 100
    return 0 if value < 60 else 1 if value < 80 else 2


def distance(a, b):
    lat, lon = (float(a[key]) for key in ("latitude", "longitude"))
    other_lat, other_lon = (float(b[key]) for key in ("latitude", "longitude"))
    return 6371000 * math.radians(math.hypot(lat - other_lat, (lon - other_lon) * math.cos(math.radians(lat))))


def sample_paris():
    path = ROOT / "raw" / f"paris-{PARIS_DATE}.csv.gz"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        temporary = path.with_suffix(".tmp")
        urlretrieve(PARIS_URL, temporary)
        temporary.replace(path)
    groups = defaultdict(list)
    with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as file:
        for record in csv.DictReader(file):
            code = re.sub(r"[\s-]", "", record["license"])
            if record["room_type"] == "Entire home/apt" and record["property_type"] in APARTMENT_TYPES and REGISTRATION.fullmatch(code):
                groups[code].append(record)
    sample = []
    for split in range(3):
        current = {code: rows for code, rows in groups.items() if partition(code) == split}
        controls = [rows[0] for rows in current.values() if len(rows) == 1]
        point_fields = ("latitude", "longitude")
        tree = BallTree(np.radians([[float(row[k]) for k in point_fields] for row in controls]), metric="haversine")
        queries = []
        rng = random.Random(738 + split)
        for group in current.values():
            if len(group) != 2:
                continue
            query, positive = sorted(group, key=lambda row: int(row["id"]), reverse=True)
            pictures = [row["picture_url"].split("?")[0] for row in (query, positive)]
            if query["id"] == positive["id"] or query["host_id"] == positive["host_id"]:
                continue
            if not all(pictures) or pictures[0] == pictures[1] or distance(query, positive) > 100:
                continue
            radians = np.radians([[float(query[k]) for k in point_fields]])
            indices = tree.query(radians, k=40, return_distance=False)[0]
            options = []
            for index in indices:
                row = controls[index]
                if row["picture_url"].split("?")[0] not in pictures and distance(query, row) <= 650:
                    options.append(row)
            if len(options) >= 6:
                close = options[:3]
                negatives = close + rng.sample(options[3:], 3)
                queries.append((query, [positive, *negatives]))
        sample.append(queries)
    return sample


if __name__ == "__main__":
    from vision import build, load_vectors

    samples = sample_paris()
    urls = []
    for sample in samples:
        for query, options in sample:
            for row in (query, *options):
                url = row["picture_url"].split("?")[0]
                if url.startswith("https://a0.muscache.com/"):
                    urls.append(url)
    print("Pairs by split:", [len(sample) for sample in samples], flush=True)
    build(urls, load_vectors(ROOT / "paris-vectors.npz"), ROOT / "paris-vectors.npz")
