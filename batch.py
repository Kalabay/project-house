import json
import logging
import os
import time
from pathlib import Path

import numpy as np
from confluent_kafka import Producer
from psycopg2.extras import Json, execute_values

from pairs import FEATURE_SCHEMA, PairSearch
from store import TOPIC, database
from training import MODERATION_THRESHOLD, fit, load_model, measure, version
from vision import build, load_vectors


DATA = Path(__file__).parent / "data"
MODELS = Path(os.getenv("MODEL_DIR", "/models"))
DEMO_REVISION = 5
log = logging.getLogger("uvicorn.error")


def read(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def active_model(cursor):
    cursor.execute("SELECT version FROM model_runs WHERE promoted AND version LIKE %s ORDER BY created_at DESC LIMIT 1", (FEATURE_SCHEMA+"-%",))
    latest = cursor.fetchone()
    if latest:
        return load_model(MODELS / (latest["version"] + ".cbm")), latest["version"], MODERATION_THRESHOLD
    seed = read("report.json")
    return load_model(DATA / "seed.cbm"), seed["version"], MODERATION_THRESHOLD


def load_pending(run):
    fixtures = read("pending.json")
    with database() as cursor:
        cursor.execute("CREATE TABLE IF NOT EXISTS training_simulation (fraction double precision PRIMARY KEY, examples integer NOT NULL, metrics jsonb NOT NULL)")
        execute_values(cursor, "INSERT INTO training_simulation(fraction,examples,metrics) VALUES %s ON CONFLICT (fraction) DO UPDATE SET examples=excluded.examples,metrics=excluded.metrics",
                       [(r["size"],r["queries"],Json(r)) for r in read("report.json")["learning_simulation"]])
        execute_values(cursor, "INSERT INTO pending(listing_id,revision,payload) VALUES %s ON CONFLICT DO NOTHING",
                       [("demo-" + r["id"], DEMO_REVISION, Json({**r, "id": "demo-" + r["id"], "demo": True})) for r in fixtures])
        cursor.execute("""SELECT count(*) AS waiting FROM pending p
                          WHERE NOT EXISTS (SELECT 1 FROM result_outbox o WHERE o.listing_id=p.listing_id AND o.revision=p.revision)
                          AND NOT EXISTS (SELECT 1 FROM pending newer WHERE newer.listing_id=p.listing_id AND newer.revision>p.revision)""")
        waiting = cursor.fetchone()["waiting"]
    log.info("батч %s: в очереди %s", run, waiting)
    return {"waiting": waiting}


def score_pending(run):
    started = time.monotonic()
    with database() as cursor:
        cursor.execute("SELECT pg_advisory_xact_lock(8101)")
        cursor.execute("SELECT received, suspicious, status FROM batches WHERE id=%s", (run,))
        if existing := cursor.fetchone():
            return dict(existing)
        model, model_version, threshold = active_model(cursor)
        cursor.execute("""SELECT listing_id, revision, payload FROM pending p
                          WHERE NOT EXISTS (SELECT 1 FROM result_outbox o WHERE o.listing_id=p.listing_id AND o.revision=p.revision)
                          AND NOT EXISTS (SELECT 1 FROM pending newer WHERE newer.listing_id=p.listing_id AND newer.revision>p.revision)
                          ORDER BY listing_id""")
        incoming = cursor.fetchall()
        waiting = [row["payload"] for row in incoming]
        cursor.execute("INSERT INTO batches(id,received,suspicious,status,model_version) VALUES (%s,%s,0,'scoring',%s)",
                       (run, len(waiting), model_version))
        if waiting:
            known = read("catalog.json")
            vectors = load_vectors()
            if os.getenv("FETCH_NEW_PHOTOS", "0") == "1":
                vectors = build([r["image"] for r in waiting if not r.get("demo")], vectors)
            search = PairSearch(known + waiting, vectors)
            scores = {r["id"]: search.rank({**r, "exclude_id": r["id"]}, model) for r in waiting}
        else:
            scores = {}
        events = []
        suspicious = 0
        for row in incoming:
            listing_id = row["listing_id"]
            matches = scores[listing_id]
            flagged = bool(matches and matches[0]["score"] >= threshold)
            suspicious += flagged
            result = {"id": listing_id, "revision": row["revision"], "run": run, "listing": row["payload"],
                      "matches": matches, "flagged": flagged, "threshold": threshold, "model": model_version,
                      "feature_schema": FEATURE_SCHEMA}
            events.append((listing_id, row["revision"], run, Json(result)))
        if events:
            execute_values(cursor, "INSERT INTO result_outbox(listing_id,revision,batch_id,event) VALUES %s", events)
        cursor.execute("UPDATE batches SET suspicious=%s,status='scored' WHERE id=%s", (suspicious, run))
    log.info("батч %s: обработано %s, на проверку %s, %.2f сек", run, len(events), suspicious, time.monotonic()-started)
    return {"scored": len(events), "suspicious": suspicious}


def publish_results(run):
    producer = Producer({"bootstrap.servers": os.environ["KAFKA_SERVER"], "enable.idempotence": True, "message.timeout.ms": 15000})
    with database() as cursor:
        cursor.execute("SELECT listing_id,revision,event FROM result_outbox WHERE sent_at IS NULL")
        events = cursor.fetchall()
    errors = []

    def sent(error, _):
        if error is not None:
            errors.append(str(error))

    for row in events:
        producer.produce(TOPIC, key=row["listing_id"], value=json.dumps(row["event"], ensure_ascii=False), on_delivery=sent)
        producer.poll(0)
    if producer.flush(20) or errors:
        raise RuntimeError(f"Kafka не подтвердила публикацию: {errors[:3]}")
    with database() as cursor:
        if events:
            execute_values(cursor, "UPDATE result_outbox o SET sent_at=now() FROM (VALUES %s) AS v(id,revision) WHERE o.listing_id=v.id AND o.revision=v.revision AND o.sent_at IS NULL", [(row["listing_id"],row["revision"]) for row in events])
        cursor.execute("""UPDATE batches b SET status='published' WHERE b.status='scored' AND NOT EXISTS (SELECT 1 FROM result_outbox o WHERE o.batch_id=b.id AND o.sent_at IS NULL)""")
    log.info("батч %s: опубликовано %s результатов", run, len(events))
    return {"published": len(events)}


def finish(run):
    with database() as cursor:
        cursor.execute("""UPDATE batches b SET status='complete',finished_at=coalesce(finished_at,now())
                          WHERE b.status='published'
                          AND b.received=(SELECT count(*) FROM results r WHERE r.batch_id=b.id)
                          """)
        cursor.execute("SELECT received,suspicious,finished_at FROM batches WHERE id=%s AND status='complete'", (run,))
        result = cursor.fetchone()
        if result is None:
            return {"complete": False}
    return {"complete": True, **dict(result)}


def train_week(run):
    with database() as cursor:
        cursor.execute("SELECT pg_advisory_xact_lock(8102)")
        cursor.execute("SELECT version,promoted FROM model_runs WHERE run_id=%s", (run,))
        if existing := cursor.fetchone():
            return dict(existing)
        cursor.execute("""SELECT f.features,f.label FROM training_labels f
                          JOIN results r USING(listing_id,revision)
                          WHERE coalesce((r.event->'listing'->>'demo')::boolean,false)=false
                          AND r.event->>'feature_schema'=%s""", (FEATURE_SCHEMA,))
        feedback = cursor.fetchall()
        with np.load(DATA / "pairs.npz", allow_pickle=False) as data:
            x, y = data["train"], data["train_y"]
            sources = data["train_sources"]
            val_sources, test_sources = data["val_sources"], data["test_sources"]
            vx, vy = data["val"], data["val_y"]
            tx, ty = data["test"], data["test_y"]
        if feedback:
            x = np.concatenate([x, np.asarray([r["features"] for r in feedback], dtype=np.float32)])
            y = np.concatenate([y, np.array([r["label"] == "duplicate" for r in feedback], dtype=np.int8)])
            sources = np.concatenate([sources, np.full(len(feedback), 2, dtype=np.int8)])
        old, _, old_threshold = active_model(cursor)
        baseline = measure(old, vx, vy, old_threshold)
        candidate = fit(x, y, sources)
        threshold = MODERATION_THRESHOLD
        validation = measure(candidate, vx, vy, threshold)
        test = measure(candidate, tx, ty, threshold)
        metrics = ("ap", "precision", "recall")
        promoted = all(validation[key] + .000001 >= baseline[key] for key in metrics)
        for source, city in enumerate(("amsterdam", "paris")):
            vmask, tmask = val_sources == source, test_sources == source
            city_baseline = measure(old, vx[vmask], vy[vmask], old_threshold)
            validation[city] = measure(candidate, vx[vmask], vy[vmask], threshold)
            test[city] = measure(candidate, tx[tmask], ty[tmask], threshold)
            promoted = promoted and all(validation[city][key] + .000001 >= city_baseline[key] for key in metrics)
        MODELS.mkdir(parents=True, exist_ok=True)
        temporary = MODELS / "candidate.tmp"
        candidate.save_model(str(temporary), format="cbm")
        model_version = version(temporary)
        temporary.replace(MODELS / (model_version + ".cbm"))
        cursor.execute("""INSERT INTO model_runs(run_id,version,train_pairs,human_pairs,threshold,validation,test,promoted)
                          VALUES (%s,%s,%s,%s,%s,%s,%s,%s)""",
                       (run, model_version, len(y), len(feedback), threshold, Json(validation), Json(test), promoted))
    log.info("обучение %s: %s пар, %s ручных, версия %s, активирована %s", run, len(y), len(feedback), model_version, promoted)
    return {"version": model_version, "promoted": promoted, "human_pairs": len(feedback)}
