import json
import os
import random
from collections import Counter

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np

from pairs import BASE_FIELDS, FIELDS, IMAGE_FIELD, PairSearch, probability
from paris import sample_paris
from prepare import DATES, ROOT, listing, read_snapshot
from training import MODERATION_THRESHOLD, OPTIONAL_FIELDS, choose_threshold, fit, load_model, measure, measure_scores, version, write_json
from vision import load_vectors, store_vectors


def collect_amsterdam(catalog, queries, vectors):
    search = PairSearch(catalog, vectors)
    xs, labels, bounds = [], [], [0]
    for row in queries:
        indices = search.candidates(row)
        xs.append(search.features(row, indices))
        labels.extend(int(catalog[i]["id"] == row["id"]) for i in indices)
        bounds.append(len(labels))
    return np.concatenate(xs), np.asarray(labels, dtype=np.int8), np.asarray(bounds)


def split_amsterdam(before, after, vectors):
    ids = sorted(before.keys() & after.keys())
    random.Random(42).shuffle(ids)
    cut, end = int(.65 * len(ids)), int(.8 * len(ids))
    novel = sorted(after.keys() - before.keys())
    random.Random(43).shuffle(novel)
    sections = [ids[:cut], ids[cut:end], ids[end:]]
    samples = []
    for i, shared in enumerate(sections):
        keys = set(shared + novel[i::3])
        catalog = [r for j, r in enumerate(before.values()) if r["id"] in keys or (r["id"] not in after and j % 3 == i)]
        queries = [after[k] for k in sorted(keys)]
        samples.append(collect_amsterdam(catalog, queries, vectors))
        print(f"Amsterdam split {i}: {len(queries)} queries", flush=True)
    return samples, len(ids)


def split_paris(vectors):
    all_catalog, demos, samples = {}, [], []
    covered = []
    for split, pairs in enumerate(sample_paris()):
        catalog, queries, candidate_ids = {}, [], []
        for raw_query, raw_options in pairs:
            row = listing(raw_query, "Paris")
            queries.append(row)
            choices = [listing(record, "Paris") for record in raw_options]
            catalog.update((choice["id"], choice) for choice in choices)
            candidate_ids.append([choice["id"] for choice in choices])
        lookup = {key: i for i, key in enumerate(catalog)}
        search = PairSearch(list(catalog.values()), vectors)
        matrices, labels, photo_coverage = [], [], []
        for row, choices in zip(queries, candidate_ids):
            ordered = sorted(choices)
            matrix, scores = search.features(row, [lookup[key] for key in ordered], with_photo_scores=True)
            matrices.append(matrix)
            labels.extend(int(key == choices[0]) for key in ordered)
            photo_coverage.extend(score is not None for score in scores)
        y = np.asarray(labels, dtype=np.int8)
        samples.append((np.concatenate(matrices), y, np.arange(0, len(y) + 1, 7)))
        coverage = np.asarray(photo_coverage)
        covered.append({"positive": int(coverage[y == 1].sum()), "negative": int(coverage[y == 0].sum())})
        all_catalog.update(catalog)
        if split == 2:
            demos = queries[:6]
        print(f"Paris split {split}: {len(queries)} queries, {covered[-1]}", flush=True)
    return samples, all_catalog, demos, covered


def counts(data):
    _, y, bounds = data
    return {"queries": len(bounds) - 1, "positive": int(y.sum()), "negative": int(len(y) - y.sum())}


def ranking(data, scores):
    _, y, bounds = data
    report = Counter()
    for start, end in zip(bounds[:-1], bounds[1:]):
        if not y[start:end].any():
            continue
        report["retrieved"] += 1
        report["top1"] += int(y[start + scores[start:end].argmax()])
    return dict(report)


def evaluate(model, threshold, cities, columns):
    report = {}
    for city, (_, validation, test) in cities.items():
        x, y, _ = test
        vx, vy, _ = validation
        scores = probability(model, x[:, :columns])
        report[city] = {
            "validation": measure(model, vx[:, :columns], vy, threshold),
            "test": {**measure_scores(scores, y, threshold), **ranking(test, scores)},
        }
    return {"threshold": threshold, **report}


def combine(a, b):
    x = np.concatenate([a[0], b[0]])
    y = np.concatenate([a[1], b[1]])
    sources = np.concatenate([np.zeros(len(a[1]), dtype=np.int8), np.ones(len(b[1]), dtype=np.int8)])
    return x, y, sources


def learning_simulation(train, validation, test, bounds):
    x, y, sources = train
    vx, vy, _ = validation
    tx, ty, _ = test
    paris = np.flatnonzero(sources == 1)
    rng = np.random.default_rng(42)
    order = rng.permutation(len(bounds) - 1)
    curve = []
    for fraction in (.5, .75):
        queries = order[:int(len(order) * fraction)]
        amsterdam = np.concatenate([np.arange(bounds[j], bounds[j + 1]) for j in queries])
        indices = np.concatenate([amsterdam, paris])
        model = fit(x[indices], y[indices], sources[indices])
        threshold = MODERATION_THRESHOLD
        curve.append({"size": fraction, "queries": len(queries) + len(paris) // 7, **measure(model, tx, ty, threshold)})
        print(f"Learning curve {fraction}", flush=True)
    return curve


def main():
    before, after = [read_snapshot(d) for d in DATES]
    vectors = load_vectors(ROOT / "amsterdam-vectors.npz")
    if not vectors:
        vectors = load_vectors()
        store_vectors(vectors, ROOT / "amsterdam-vectors.npz")
    paris_vectors = load_vectors(ROOT / "paris-vectors.npz")
    if not vectors or not paris_vectors:
        raise RuntimeError("Сначала нужны кэши DINOv2 для Амстердама и Парижа")
    amsterdam, shared = split_amsterdam(before, after, vectors)
    paris, paris_catalog, paris_demos, photo_coverage = split_paris(paris_vectors)
    cities = {"amsterdam": amsterdam, "paris": paris}
    train, validation, test = [combine(a, b) for a, b in zip(amsterdam, paris)]
    x, y, sources = train
    vx, vy, _ = validation
    tx, ty, _ = test

    previous = load_model(ROOT / "baseline-v2.cbm")
    prior = json.loads((ROOT / "baseline-v2.json").read_text(encoding="utf-8"))
    models = {"v2": evaluate(previous, prior["threshold"], cities, len(BASE_FIELDS))}
    print("V2 evaluated", flush=True)
    for name, dimensions, mixed in (
        ("amsterdam_49", len(FIELDS), False), ("mixed_12", len(BASE_FIELDS), True), ("mixed_49", len(FIELDS), True),
    ):
        model = fit(x[:, :dimensions], y, sources) if mixed else fit(amsterdam[0][0], amsterdam[0][1])
        threshold = MODERATION_THRESHOLD if name == "mixed_49" else choose_threshold(model, vx[:, :dimensions], vy)
        models[name] = evaluate(model, threshold, cities, dimensions)
        print(name, models[name], flush=True)

    masked = {}
    for city, (_, _, city_test) in cities.items():
        xx, yy, bounds = city_test
        less = xx.copy()
        less[:, IMAGE_FIELD] = 0
        for field in OPTIONAL_FIELDS:
            less[:, FIELDS.index(field)] = np.nan
        scores = probability(model, less)
        masked[city] = {**measure_scores(scores, yy, threshold), **ranking((less, yy, bounds), scores)}

    curve = learning_simulation(train, validation, test, amsterdam[0][2])
    curve.append({"size": 1.0, "queries": len(amsterdam[0][2]) + len(paris[0][2]) - 2,
                  **measure(model, tx, ty, threshold)})
    ranked_importance = sorted(zip(FIELDS, map(float, model.feature_importances_)), key=lambda entry: -entry[1])
    temporary = ROOT / "seed.tmp"
    model.save_model(str(temporary), format="cbm")
    model_version = version(temporary)
    report = {
        "version": model_version, "threshold": threshold, "vectors": len(vectors | paris_vectors),
        "catalog": len(before) + len(paris_catalog), "later": len(after), "same_ids": shared,
        "splits": [counts(data) for data in amsterdam],
        "paris_splits": [counts(data) for data in paris], "paris_photo_coverage": photo_coverage,
        "validation": measure(model, vx, vy, threshold), "test": measure(model, tx, ty, threshold),
        "ranking": models["mixed_49"]["amsterdam"]["test"], "comparison": models, "missing_fields_test": masked,
        "features": FIELDS, "feature_importance": dict(ranked_importance), "learning_simulation": curve,
        "missing_rates": {city: dict(zip(FIELDS, map(float, np.isnan(data[2][0]).mean(axis=0)))) for city, data in cities.items()},
    }
    previous_pending = json.loads((ROOT / "pending.json").read_text(encoding="utf-8"))
    pending = [after[row["id"]] for row in previous_pending if row["id"] in after] + paris_demos
    write_json(ROOT / "catalog.json", list(before.values()) + list(paris_catalog.values()))
    write_json(ROOT / "pending.json", pending)
    store_vectors(vectors | paris_vectors)
    np.savez_compressed(ROOT / "pairs.tmp.npz", train=x, train_y=y, train_sources=sources,
                        val=vx, val_y=vy, val_sources=validation[2], test=tx, test_y=ty, test_sources=test[2])
    (ROOT / "pairs.tmp.npz").replace(ROOT / "pairs.npz")
    temporary.replace(ROOT / "seed.cbm")
    write_json(ROOT / "report.json", report)
    print(f"Saved {model_version}: {len(FIELDS)} features, {len(y)} training pairs", flush=True)


if __name__ == "__main__":
    main()
