import math
import re
from dataclasses import dataclass
from functools import cached_property

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer, TfidfVectorizer
from sklearn.neighbors import BallTree


BASE_FIELDS = (
    "log_distance", "title_cosine", "rooms_gap", "guests_gap", "price_gap", "image_evidence", "same_district",
    "floor_gap", "beds_gap", "baths_gap", "amenities_overlap", "same_property_type",
)
TAG_FIELDS = ("garden", "balcony", "terrace", "lift", "parking", "aircon", "fireplace", "canal")
FIELDS = BASE_FIELDS + (
    "north_south_gap", "east_west_gap", "same_point", "same_normalized_title", "title_word_overlap",
    "title_word_containment", "title_length_ratio", "title_number_overlap", "description_cosine",
    "description_word_overlap", "description_word_containment", "description_length_ratio", "guests_per_bed_gap",
    "beds_per_bedroom_gap", "guests_per_bedroom_gap", "baths_per_bedroom_gap", "full_amenities_overlap",
    "full_amenities_containment", "full_amenities_count_gap", "area_gap", "min_nights_gap", "max_nights_gap",
    "availability_30_gap", "availability_90_gap", "review_rating_gap", "review_count_gap",
    "same_instant_booking", "same_studio_status", "same_guest_capacity",
) + tuple(f"{name}_agreement" for name in TAG_FIELDS)
IMAGE_FIELD = FIELDS.index("image_evidence")
PHOTO_FLOOR = .60
FEATURE_SCHEMA = "pairs-v3"
WORDS = re.compile(r"[^\W_]+", re.UNICODE)


@dataclass
class ListingText:
    title: str
    description: str
    amenities: frozenset
    tags: frozenset

    @classmethod
    def from_row(cls, row):
        return cls(row.get("title") or "", row.get("description") or "",
                   frozenset(row.get("amenities") or []), frozenset(row.get("tags") or []))

    @cached_property
    def title_words(self):
        return WORDS.findall(self.title.casefold())

    @cached_property
    def normalized_title(self):
        return " ".join(self.title_words)

    @cached_property
    def title_tokens(self):
        return frozenset(self.title_words)

    @cached_property
    def title_numbers(self):
        return frozenset(word for word in self.title_words if word.isdigit())

    @cached_property
    def description_tokens(self):
        return frozenset(WORDS.findall(self.description.casefold()))


def optional_gap(left, right, field):
    a, b = left.get(field), right.get(field)
    return abs(a - b) if a is not None and b is not None else np.nan


def log_gap(a, b):
    return abs(math.log1p(a) - math.log1p(b)) if a is not None and b is not None else np.nan


def ratio_gap(left, right, numerator, denominator):
    def ratio(row):
        a, b = row.get(numerator), row.get(denominator)
        return a / b if a is not None and a >= 0 and b is not None and b > 0 else None

    a, b = ratio(left), ratio(right)
    return abs(a - b) if a is not None and b is not None else np.nan


def overlap(a, b):
    return len(a & b) / len(a | b) if a and b else np.nan


def containment(a, b):
    return len(a & b) / min(len(a), len(b)) if a and b else np.nan


def length_ratio(a, b):
    return min(len(a), len(b)) / max(len(a), len(b)) if a and b else np.nan


def agreement(a, b):
    return float(a == b) if a is not None and b is not None else np.nan


def extended_features(row, item, a, b, delta_lat, delta_lon, description_score):
    availability = (optional_gap(row, item, "availability_30"), optional_gap(row, item, "availability_90"))
    return [
        math.log1p(abs(delta_lat)), math.log1p(abs(delta_lon)), float(delta_lat == 0 and delta_lon == 0),
        agreement(a.normalized_title or None, b.normalized_title or None),
        overlap(a.title_tokens, b.title_tokens), containment(a.title_tokens, b.title_tokens),
        length_ratio(a.normalized_title, b.normalized_title), overlap(a.title_numbers, b.title_numbers),
        description_score if a.description_tokens and b.description_tokens else np.nan,
        overlap(a.description_tokens, b.description_tokens), containment(a.description_tokens, b.description_tokens),
        length_ratio(a.description, b.description),
        ratio_gap(row, item, "guests", "beds"), ratio_gap(row, item, "beds", "bedrooms"),
        ratio_gap(row, item, "guests", "bedrooms"), ratio_gap(row, item, "baths", "bedrooms"),
        overlap(a.amenities, b.amenities), containment(a.amenities, b.amenities),
        abs(len(a.amenities) - len(b.amenities)) if a.amenities and b.amenities else np.nan,
        optional_gap(row, item, "area"), log_gap(row.get("min_nights"), item.get("min_nights")),
        log_gap(row.get("max_nights"), item.get("max_nights")), *availability,
        optional_gap(row, item, "review_rating"), log_gap(row.get("reviews_count"), item.get("reviews_count")),
        agreement(row.get("instant_bookable"), item.get("instant_bookable")),
        agreement(row["bedrooms"] == 0, item["bedrooms"] == 0) if min(row["bedrooms"], item["bedrooms"]) >= 0 else np.nan,
        agreement(row["guests"] or None, item["guests"] or None),
        *[float((tag in a.tags) and (tag in b.tags)) if tag in (a.tags | b.tags) else np.nan for tag in TAG_FIELDS],
    ]


def probability(model, features):
    if not len(features):
        return np.empty(0)
    return model.predict_proba(features, thread_count=2)[:, 1]


def market(row):
    return row.get("city", "Amsterdam").strip().casefold(), row.get("deal_type", "rent")


class PairSearch:
    def __init__(self, rows, vectors):
        self.rows = rows
        self.vectors = vectors
        self.groups = {}
        for index, row in enumerate(rows):
            self.groups.setdefault(market(row), []).append(index)
        self.geo = {
            key: BallTree(np.radians([[rows[i]["lat"], rows[i]["lon"]] for i in indices]), metric="haversine")
            for key, indices in self.groups.items()
        }
        self.text = TfidfVectorizer(analyzer="char", ngram_range=(2, 4), min_df=1)
        self.titles = self.text.fit_transform(row["title"] or "без названия" for row in rows)
        self.description_text = HashingVectorizer(n_features=2**18, ngram_range=(1, 2), alternate_sign=False)
        self.descriptions = self.description_text.transform(row.get("description") or "" for row in rows)
        self.text_rows = [ListingText.from_row(row) for row in rows]
        self.image_indices = {}
        for key, indices in self.groups.items():
            present = [i for i in indices if rows[i]["image"] in vectors]
            if present:
                self.image_indices[key] = (np.array(present), np.array([vectors[rows[i]["image"]] for i in present]))

    def candidates(self, row, visual=True):
        key = market(row)
        indices = self.groups.get(key)
        if not indices:
            return []
        distances, nearby = self.geo[key].query(np.radians([[row["lat"], row["lon"]]]), k=min(61, len(indices)))
        result = {indices[i] for i, d in zip(nearby[0], distances[0]) if d * 6371000 <= 650}
        query = self.vectors.get(row["image"])
        if visual and query is not None and key in self.image_indices:
            visual_ids, vectors = self.image_indices[key]
            scores = vectors @ query
            limit = min(21, len(scores))
            top = np.argpartition(scores, len(scores) - limit)[-limit:]
            result.update(visual_ids[i] for i in top if scores[i] >= .5)
        return sorted(i for i in result if self.rows[i]["id"] != row.get("exclude_id"))

    def features(self, row, candidates, visual=True, with_photo_scores=False):
        if not len(candidates):
            matrix = np.empty((0, len(FIELDS)), dtype=np.float32)
            return (matrix, []) if with_photo_scores else matrix
        a = ListingText.from_row(row)
        title = self.text.transform([a.title or "без названия"])
        text = (self.titles[candidates] @ title.T).toarray().ravel()
        description = self.description_text.transform([a.description])
        descriptions = (self.descriptions[candidates] @ description.T).toarray().ravel()
        output = []
        photo_scores = []
        photo = self.vectors.get(row["image"]) if visual else None
        for index, title_score, description_score in zip(candidates, text, descriptions):
            item = self.rows[index]
            delta_lat = 6371000 * math.radians(row["lat"] - item["lat"])
            mid = math.radians((row["lat"] + item["lat"]) / 2)
            delta_lon = 6371000 * math.cos(mid) * math.radians(row["lon"] - item["lon"])
            meters = math.hypot(delta_lat, delta_lon)
            price = abs(math.log(row["price"] / item["price"])) if row["price"] and item["price"] else np.nan
            rooms = abs(row["bedrooms"] - item["bedrooms"]) if min(row["bedrooms"], item["bedrooms"]) >= 0 else np.nan
            other = self.vectors.get(item["image"]) if photo is not None else None
            photo_score = float(np.clip(photo @ other, -1, 1)) if other is not None else np.nan
            image_evidence = max(0.0, photo_score - PHOTO_FLOOR) if other is not None else 0.0
            b = self.text_rows[index]
            guests = abs(row["guests"] - item["guests"]) if row["guests"] and item["guests"] else np.nan
            base = [
                math.log1p(meters), title_score, rooms, guests, price,
                image_evidence, agreement(row.get("district") or None, item.get("district") or None),
                optional_gap(row, item, "floor"), optional_gap(row, item, "beds"), optional_gap(row, item, "baths"),
                overlap(a.tags, b.tags), agreement(row.get("property_type"), item.get("property_type")),
            ]
            output.append(base + extended_features(row, item, a, b, delta_lat, delta_lon, description_score))
            photo_scores.append(None if other is None else round(photo_score, 3))
        matrix = np.asarray(output, dtype=np.float32).reshape(-1, len(FIELDS))
        return (matrix, photo_scores) if with_photo_scores else matrix

    def rank(self, row, model):
        indices = self.candidates(row)
        features, photo_scores = self.features(row, indices, with_photo_scores=True)
        scores = probability(model, features)
        result = []
        for i in np.argsort(-scores, kind="stable")[:5]:
            values = [None if np.isnan(v) else float(v) for v in features[i]]
            result.append({"listing": self.rows[indices[i]], "score": float(scores[i]), "features": values,
                           "meters": round(math.expm1(values[0])), "title_similarity": round(values[1], 3),
                           "image_similarity": photo_scores[i], "floor_gap": values[FIELDS.index("floor_gap")]})
        return result
