from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from psycopg2.extras import Json
from pydantic import BaseModel, Field

from batch import finish, load_pending, publish_results, read, score_pending, train_week
from prepare import clean_text
from store import database


ROOT = Path(__file__).parent
app = FastAPI(title="Ночная проверка объявлений")
app.mount("/web", StaticFiles(directory=ROOT / "web"), name="web")


class Listing(BaseModel):
    id: str = Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,80}$")
    revision: int = Field(default=1, ge=1)
    title: str = Field(min_length=1, max_length=180)
    district: str = Field(default="", max_length=100)
    city: str = Field(default="Amsterdam", min_length=1, max_length=100)
    deal_type: Literal["rent", "sale"] = "rent"
    lat: float = Field(ge=-90, le=90)
    lon: float = Field(ge=-180, le=180)
    bedrooms: int = Field(default=-1, ge=-1, le=100)
    guests: int = Field(default=0, ge=0, le=100)
    price: float = Field(default=0, ge=0, le=1000000000)
    image: str = Field(default="", max_length=1000)
    floor: int | None = Field(default=None, ge=-10, le=200)
    beds: float | None = Field(default=None, ge=0, le=100)
    baths: float | None = Field(default=None, ge=0, le=100)
    tags: list[Literal["garden","balcony","terrace","lift","parking","aircon","fireplace","canal"]] = Field(default_factory=list,max_length=8)
    property_type: str | None = Field(default=None,max_length=100)
    description: str = Field(default="", max_length=2400)
    amenities: list[str] = Field(default_factory=list, max_length=200)
    area: float | None = Field(default=None, gt=0, le=10000)
    min_nights: int | None = Field(default=None, ge=0)
    max_nights: int | None = Field(default=None, ge=0)
    instant_bookable: bool | None = None
    availability_30: int | None = Field(default=None, ge=0, le=30)
    availability_90: int | None = Field(default=None, ge=0, le=90)
    review_rating: float | None = Field(default=None, ge=0, le=100)
    reviews_count: int | None = Field(default=None, ge=0)


class Review(BaseModel):
    listing_id: str
    revision: int
    candidate_id: str
    label: Literal["duplicate", "different", "unsure"]


@app.get("/", include_in_schema=False)
def homepage():
    return FileResponse(ROOT / "web/index.html")


@app.get("/health")
def health():
    return {"ok": True}


@app.get("/api/overview")
def overview():
    with database() as cursor:
        cursor.execute("SELECT id,received,suspicious,status,started_at,finished_at,model_version FROM batches WHERE status='complete' AND received > 0 ORDER BY finished_at DESC LIMIT 1")
        batches = cursor.fetchall()
        cursor.execute("""SELECT count(*) AS waiting FROM pending p
                          WHERE NOT EXISTS (SELECT 1 FROM results r WHERE r.listing_id=p.listing_id AND r.revision=p.revision)
                          AND NOT EXISTS (SELECT 1 FROM pending newer WHERE newer.listing_id=p.listing_id AND newer.revision>p.revision)""")
        waiting = cursor.fetchone()["waiting"]
    return {"waiting": waiting, "batches": batches}


@app.get("/api/queue")
def queue(limit: int = Query(100, ge=1, le=1000)):
    with database() as cursor:
        cursor.execute("""SELECT r.event, r.saved_at,
                                 (SELECT jsonb_object_agg(f.candidate_id,f.label) FROM feedback f
                                  WHERE f.listing_id=r.listing_id AND f.revision=r.revision) AS labels,
                                 (p.listing_id IS NOT NULL AND p.revision<>r.revision) AS stale
                          FROM latest_results r JOIN batches b ON b.id=r.batch_id AND b.status='complete'
                          LEFT JOIN LATERAL
                            (SELECT listing_id,revision FROM pending WHERE pending.listing_id=r.listing_id ORDER BY revision DESC LIMIT 1) p ON true
                          WHERE r.batch_id = (SELECT id FROM batches WHERE status='complete' AND received > 0 ORDER BY finished_at DESC LIMIT 1)
                          ORDER BY r.saved_at DESC LIMIT %s""", (limit,))
        rows = cursor.fetchall()
    return [dict(row["event"], saved_at=row["saved_at"], labels=row["labels"] or {}, stale=row["stale"]) for row in rows]


@app.post("/api/pending", status_code=201)
def stage(listing: Listing):
    if listing.id.startswith("demo-"):
        raise HTTPException(422, "Префикс demo зарезервирован")
    url = urlsplit(listing.image)
    if listing.image and (url.scheme != "https" or url.netloc != "a0.muscache.com"):
        raise HTTPException(422, "Поддерживается ссылка на фото из источника Airbnb")
    payload = listing.model_dump(exclude={"revision"})
    payload["image"] = listing.image.split("?")[0]
    payload["description"] = clean_text(listing.description)
    payload["amenities"] = sorted({item.casefold().strip() for item in listing.amenities if item.strip()})
    with database() as cursor:
        cursor.execute("INSERT INTO pending(listing_id,revision,payload) VALUES (%s,%s,%s) ON CONFLICT DO NOTHING RETURNING revision",
                       (listing.id, listing.revision, Json(payload)))
        if cursor.fetchone() is None:
            raise HTTPException(409, "Эта версия уже принята")
    return {"id": listing.id, "revision": listing.revision}


@app.post("/api/feedback")
def feedback(review: Review):
    with database() as cursor:
        cursor.execute("SELECT event FROM results WHERE listing_id=%s AND revision=%s", (review.listing_id,review.revision))
        row = cursor.fetchone()
        match = next((x for x in row["event"]["matches"] if x["listing"]["id"] == review.candidate_id), None) if row else None
        if not match:
            raise HTTPException(404, "Пара не найдена")
        cursor.execute("""INSERT INTO feedback(listing_id,revision,candidate_id,label,features)
                          VALUES (%s,%s,%s,%s,%s)
                          ON CONFLICT (listing_id,revision,candidate_id)
                          DO UPDATE SET label=excluded.label,reviewed_at=now()""",
                       (review.listing_id,review.revision,review.candidate_id,review.label,Json(match["features"])))
    return {"label": review.label}


@app.get("/api/metrics")
def metrics():
    return read("report.json")


@app.post("/internal/{step}")
def internal(step: str, run: str = Query(min_length=1,max_length=250)):
    actions = {"load": load_pending, "score": score_pending, "publish": publish_results,
               "finish": finish, "train": train_week}
    if step not in actions:
        raise HTTPException(404, "Неизвестный шаг")
    return actions[step](run)
