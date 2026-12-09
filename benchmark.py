import json
from statistics import median
from time import perf_counter

from batch import DATA, read
from pairs import PairSearch
from training import load_model
from vision import load_vectors


def run():
    catalog, pending, vectors = read("catalog.json"), read("pending.json"), load_vectors()
    model = load_model(DATA / "seed.cbm")
    demo = [{**row, "id": "demo-" + row["id"], "exclude_id": "demo-" + row["id"]} for row in pending]
    times = []
    for repeat in range(6):
        started = perf_counter()
        search = PairSearch(catalog + demo, vectors)
        results = [search.rank(row, model) for row in demo]
        elapsed = perf_counter() - started
        if repeat:
            times.append(elapsed)
    total = median(times)
    return {
        "model": read("report.json")["version"],
        "catalog_listings": len(catalog),
        "listings_per_batch": len(demo),
        "repetitions": len(times),
        "seconds": [round(value, 3) for value in times],
        "median_seconds": round(total, 3),
        "median_listings_per_second": round(len(results) / total, 2),
    }


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False))
