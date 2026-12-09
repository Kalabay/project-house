import hashlib
import json
from pathlib import Path

import numpy as np
from catboost import CatBoostClassifier
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve, precision_score, recall_score

from pairs import FEATURE_SCHEMA, FIELDS, IMAGE_FIELD, probability


MODERATION_THRESHOLD = 0.079

OPTIONAL_FIELDS = (
    "price_gap", "area_gap", "review_rating_gap", "review_count_gap", "full_amenities_overlap",
    "full_amenities_containment", "full_amenities_count_gap", "description_cosine",
    "description_word_overlap", "description_word_containment", "description_length_ratio",
)


def fit(x, y, sources=None):
    rng = np.random.default_rng(108)
    weight = np.ones(len(y))
    if sources is not None:
        weight[sources == 1] = 12
        weight[sources == 2] = 12
    hard_negative = (y == 0) & (x[:, 0] <= np.log1p(30))
    weight[hard_negative] *= 5
    chosen = rng.choice(len(y), size=len(y) // 5, replace=False)
    partial = x[chosen].copy()
    partial[:, IMAGE_FIELD] = 0
    for field in OPTIONAL_FIELDS:
        index = FIELDS.index(field)
        if index < x.shape[1]:
            partial[:, index] = np.nan
    x = np.concatenate([x, partial])
    y = np.concatenate([y, y[chosen]])
    weight = np.concatenate([weight, weight[chosen] * .7])
    model = CatBoostClassifier(
        iterations=350, depth=6, learning_rate=.065, thread_count=6,
        monotone_constraints={IMAGE_FIELD: 1}, random_seed=42, verbose=False, allow_writing_files=False,
    )
    return model.fit(x, y, sample_weight=weight)


def measure_scores(scores, y, threshold):
    return {
        "ap": float(average_precision_score(y, scores)),
        "precision": float(precision_score(y, scores >= threshold, zero_division=0)),
        "recall": float(recall_score(y, scores >= threshold, zero_division=0)),
        "f1": float(f1_score(y, scores >= threshold, zero_division=0)),
        "true_positive": int(((scores >= threshold) & (y == 1)).sum()),
        "false_positive": int(((scores >= threshold) & (y == 0)).sum()),
        "false_negative": int(((scores < threshold) & (y == 1)).sum()),
    }


def measure(model, x, y, threshold):
    return measure_scores(probability(model, x), y, threshold)


def choose_threshold(model, x, y):
    p, r, t = precision_recall_curve(y, probability(model, x))
    acceptable = p[:-1] >= .98
    if acceptable.any():
        best = r[:-1][acceptable].max()
        i = int(np.flatnonzero(acceptable & (r[:-1] == best))[-1])
    else:
        i = int(np.argmax(2 * p[:-1] * r[:-1] / np.maximum(p[:-1] + r[:-1], 1e-10)))
    return float(t[i])


def version(path):
    return FEATURE_SCHEMA + "-" + hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def load_model(path):
    model = CatBoostClassifier()
    model.load_model(str(path))
    return model


def write_json(path, value):
    path = Path(path)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    temp.replace(path)
