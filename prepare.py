import csv
import gzip
import html
import json
import re
from pathlib import Path
from urllib.request import urlretrieve


ROOT = Path(__file__).parent / "data"
DATES = ("2026-09-16", "2026-12-01")
SOURCE = "https://data.insideairbnb.com/the-netherlands/north-holland/amsterdam"
APARTMENT_TYPES = {"Entire rental unit", "Entire condo", "Entire loft", "Entire serviced apartment"}
CONTACT = re.compile(r"[\w.+-]+@[\w.-]+\.[a-zA-Z]{2,}|\+?\d[\d ()-]{6,}\d")
FLOORS = [
    (0, r"ground floor|ground-floor|begane grond|rez-de-chaussée"),
    (1, r"first floor|first-floor|1st floor|eerste verdieping|1er étage|premier étage"),
    (2, r"second floor|second-floor|2nd floor|tweede verdieping|2[eè]me étage|2e étage"),
    (3, r"third floor|third-floor|3rd floor|derde verdieping|3[eè]me étage|3e étage"),
    (4, r"fourth floor|4th floor|vierde verdieping|4[eè]me étage|4e étage"),
    (5, r"fifth floor|5th floor|vijfde verdieping|5[eè]me étage|5e étage"),
]
TAGS = {
    "garden": r"garden|backyard|tuin|jardin", "balcony": r"balcon|balkon",
    "terrace": r"terrace|patio|roof deck|terras|terrasse", "lift": r"elevator|lift access|ascenseur",
    "parking": r"parking|garage|stationnement", "aircon": r"air conditioning|airconditioning|airco|climatisation",
    "fireplace": r"fireplace|open haard|cheminée", "canal": r"canal view|uitzicht op de gracht|vue sur le canal",
}


def clean_text(value):
    return " ".join(CONTACT.sub(" ", re.sub(r"<[^>]*>", " ", html.unescape(value or ""))).split())


def number(value):
    return float(value) if value else None


def details(record, city):
    description = clean_text(record.get("description")).casefold()
    seen = [level for level, pattern in FLOORS if re.search(pattern, description)]
    try:
        amenities = sorted({item.casefold().strip() for item in json.loads(record.get("amenities") or "[]") if item.strip()})
    except (ValueError, TypeError):
        amenities = []
    text = description + " " + " ".join(amenities)
    tags = sorted(name for name, pattern in TAGS.items() if re.search(pattern, text))
    bath = re.match(r"\d+(?:\.\d+)?", record.get("bathrooms") or record.get("bathrooms_text") or "")
    area = set(re.findall(r"(?<!\d)(\d{2,3}(?:[.,]\d+)?)\s*(?:m²|m2|sqm|square metres|square meters)\b", description))
    return {
        "floor": seen[0] if len(seen) == 1 else None,
        "beds": number(record.get("beds")),
        "baths": float(bath.group()) if bath else None,
        "tags": tags,
        "property_type": record.get("property_type") or None,
        "description": description[:2400],
        "amenities": amenities,
        "area": float(next(iter(area)).replace(",", ".")) if len(area) == 1 else None,
        "min_nights": number(record.get("minimum_nights")),
        "max_nights": number(record.get("maximum_nights")),
        "instant_bookable": {"t": True, "f": False}.get(record.get("instant_bookable")),
        "availability_30": number(record.get("availability_30")),
        "availability_90": number(record.get("availability_90")),
        "review_rating": number(record.get("review_scores_rating")),
        "reviews_count": number(record.get("number_of_reviews")),
        "city": city,
    }


def listing(record, city="Amsterdam"):
    url = record["picture_url"].split("?")[0]
    return {
        "id": record["id"], "title": clean_text(record["name"])[:180],
        "district": record["neighbourhood_cleansed"],
        "lat": round(float(record["latitude"]), 4), "lon": round(float(record["longitude"]), 4),
        "bedrooms": int(float(record["bedrooms"] or -1)), "guests": int(record["accommodates"] or 0),
        "price": float(re.sub(r"[^\d.]", "", record["price"]) or 0),
        "image": url if url.startswith("https://a0.muscache.com/") else "",
        **details(record, city),
    }


def read_snapshot(date):
    path = ROOT / "raw" / f"{date}.csv.gz"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        temp = path.with_suffix(".tmp")
        urlretrieve(f"{SOURCE}/{date}/data/listings.csv.gz", temp)
        temp.replace(path)
    with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as file:
        return {record["id"]: listing(record) for record in csv.DictReader(file)
                if record["property_type"] in APARTMENT_TYPES}
