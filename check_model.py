import json

import numpy as np

from pairs import FIELDS, IMAGE_FIELD, PairSearch, probability
from paris import sample_paris
from prepare import ROOT, listing
from training import load_model, measure, version
from vision import load_vectors


def run():
    report = json.loads((ROOT / "report.json").read_text(encoding="utf-8"))
    model = load_model(ROOT / "seed.cbm")
    assert version(ROOT / "seed.cbm") == report["version"]
    assert tuple(report["features"]) == FIELDS and len(model.feature_names_) == len(FIELDS)
    with np.load(ROOT / "pairs.npz", allow_pickle=False) as data:
        for split in ("train", "val", "test"):
            matrix, labels, sources = (data[key] for key in (split, split + "_y", split + "_sources"))
            assert matrix.shape == (len(labels), len(FIELDS))
            assert set(sources) == {0, 1}
            assert not np.isinf(matrix).any()
        x, y = data["test"], data["test_y"]
    metrics = measure(model, x, y, report["threshold"])
    for key in metrics:
        assert np.isclose(metrics[key], report["test"][key])
    low = x[::31].copy()
    low[:, IMAGE_FIELD] = 0
    high = low.copy()
    high[:, IMAGE_FIELD] = .30
    assert np.all(probability(model, high) >= probability(model, low) - 1e-10)
    catalog = json.loads((ROOT / "catalog.json").read_text(encoding="utf-8"))
    search = PairSearch(catalog, load_vectors())
    queries = sample_paris()[2]
    retrieved, top1 = 0, 0
    for raw, options in queries:
        query = listing(raw, "Paris")
        expected = options[0]["id"]
        retrieved += any(catalog[i]["id"] == expected for i in search.candidates(query))
        ranked = search.rank(query, model)
        top1 += bool(ranked and ranked[0]["listing"]["id"] == expected)
        assert all(match["listing"]["city"] == "Paris" for match in ranked)
    print(json.dumps({"test": metrics, "paris_catalog": {"queries": len(queries), "retrieved": retrieved, "top1": top1}}))


if __name__ == "__main__":
    run()
