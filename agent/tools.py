"""Qdrant ingestion and retrieval tools exposed to the HiDevs evaluator."""

from contextlib import closing, nullcontext
from hashlib import blake2s
from math import sqrt
from typing import TYPE_CHECKING

from .text import query_terms, terms

if TYPE_CHECKING:
    from qdrant_client import QdrantClient
    from qdrant_client.models import SparseVector


COLLECTION = "notes"
VECTOR = "terms"
CHAR_VECTOR = "character_ngrams"
CHAR_DIMENSIONS = 512
MAX_NOTES = 128
MAX_NOTE_LENGTH = 8_000
SEARCH_LIMIT = 8
FALLBACK_LIMIT = 3
MIN_CHARACTER_SIMILARITY = 0.20


def session(client: "QdrantClient | None" = None):
    """Use a supplied client or open a fresh in-memory Qdrant instance."""
    if client is not None:
        return nullcontext(client)

    import qdrant_client

    return closing(qdrant_client.QdrantClient(":memory:"))


def parse_notes(text: str) -> list[tuple[str, str]]:
    notes = []
    for raw_line in text.splitlines():
        if not raw_line.strip():
            continue
        note_id, separator, body = raw_line.partition(":")
        note_id, body = note_id.strip(), body.strip()
        if not separator or not note_id or not body or len(raw_line) > MAX_NOTE_LENGTH:
            raise ValueError("Each note needs an ID and text on one line.")
        notes.append((note_id, body))
        if len(notes) > MAX_NOTES:
            raise ValueError("Too many notes.")
    return notes


def sparse_vector(words: set[str]) -> "SparseVector":
    from qdrant_client import models

    indices = sorted({
        int.from_bytes(blake2s(word.encode(), digest_size=4).digest())
        for word in words or {""}
    })
    # Unit-length document vectors prevent long notes from dominating the ranking.
    return models.SparseVector(indices=indices, values=[1 / sqrt(len(indices))] * len(indices))


def character_vector(words: set[str]) -> list[float]:
    """Encode overlapping spellings for queries with no exact term hits."""
    vector = [0.0] * CHAR_DIMENSIONS
    for word in words or {""}:
        padded = f"^{word}$"
        for offset in range(max(1, len(padded) - 2)):
            chunk = padded[offset:offset + 3].encode()
            index = int.from_bytes(blake2s(chunk, digest_size=2).digest()) % CHAR_DIMENSIONS
            vector[index] += 1.0
    norm = sqrt(sum(weight * weight for weight in vector))
    return [weight / norm for weight in vector]


def qdrant_upsert(text: str, *, client: "QdrantClient | None" = None) -> int:
    """Create the request's collection and upsert its notes into Qdrant."""
    from qdrant_client import models

    notes = parse_notes(text)
    with session(client) as db:
        db.create_collection(
            collection_name=COLLECTION,
            vectors_config={CHAR_VECTOR: models.VectorParams(
                size=CHAR_DIMENSIONS, distance=models.Distance.DOT,
            )},
            sparse_vectors_config={VECTOR: models.SparseVectorParams(modifier=models.Modifier.IDF)},
        )
        points = []
        for index, (note_id, body) in enumerate(notes, start=1):
            words = terms(note_id) | terms(body)
            points.append(models.PointStruct(
                id=index,
                vector={VECTOR: sparse_vector(words), CHAR_VECTOR: character_vector(words)},
                payload={"id": note_id, "text": body},
            ))
        if points:
            db.upsert(collection_name=COLLECTION, points=points, wait=True)
    return len(points)


def qdrant_search(text: str, query: str, *, client: "QdrantClient | None" = None) -> list[dict]:
    """Rank the notes with Qdrant's sparse vector query."""
    with session(client) as db:
        if client is None:
            qdrant_upsert(text, client=db)
        words = query_terms(query)
        response = db.query_points(
            collection_name=COLLECTION,
            query=sparse_vector(words),
            using=VECTOR,
            limit=SEARCH_LIMIT,
            with_payload=True,
        )
        if not response.points and text.strip():
            response = db.query_points(
                collection_name=COLLECTION,
                query=character_vector(words),
                using=CHAR_VECTOR,
                limit=FALLBACK_LIMIT,
                score_threshold=MIN_CHARACTER_SIMILARITY,
                with_payload=True,
            )
        return [
            {"id": point.payload["id"], "text": point.payload["text"], "score": point.score}
            for point in response.points
        ]
