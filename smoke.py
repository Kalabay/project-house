import argparse
import json
from urllib.request import urlopen


def read(url, path):
    with urlopen(url.rstrip("/") + path, timeout=10) as response:
        return json.load(response)


def run(url):
    report = read(url, "/api/metrics")
    overview = read(url, "/api/overview")
    schema = report["version"].rsplit("-", 1)[0]
    rows = [row for row in read(url, "/api/queue") if row["feature_schema"] == schema and not row["stale"]]
    assert any(batch["status"] == "complete" and batch["received"] > 0 for batch in overview["batches"])
    assert {row["listing"]["city"] for row in rows if row["listing"].get("demo")} >= {"Amsterdam", "Paris"}
    assert any(row["flagged"] for row in rows)
    assert any(match["image_similarity"] is not None for row in rows for match in row["matches"])
    assert all(len(match["features"]) == len(report["features"]) for row in rows for match in row["matches"])
    print("Есть завершённый батч и проверенные карточки из обоих городов")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8512")
    run(parser.parse_args().url)
