"""
Búsqueda semántica sobre la colección `mensajes` usando $vectorSearch de Atlas.

Requisitos:
- Índice Vector Search creado en Atlas (nombre en VECTOR_INDEX_NAME).
- Campo `embedding` (lista de 384 floats) en cada documento indexable.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from pymongo import MongoClient
from pymongo.collection import Collection
from pymongo.errors import PyMongoError
from sentence_transformers import SentenceTransformer

from config import EMBEDDING_DIMENSIONS, EMBEDDING_MODEL_NAME, get_mongo_settings

logger = logging.getLogger(__name__)


@dataclass
class VectorSearchFilters:
    """Filtros opcionales para pre-filtering en $vectorSearch."""

    modalidad: str | None = None
    intencion: str | None = None
    sentimiento: str | None = None
    enviado_en_desde: datetime | None = None
    enviado_en_hasta: datetime | None = None
    sesion_id: int | None = None
    remitente_id: int | None = None

    def to_mongo_filter(self) -> dict[str, Any] | None:
        clauses: list[dict[str, Any]] = []

        if self.modalidad is not None:
            clauses.append({"modalidad": {"$eq": self.modalidad}})
        if self.intencion is not None:
            clauses.append({"metadata_ia.intencion": {"$eq": self.intencion}})
        if self.sentimiento is not None:
            clauses.append({"metadata_ia.sentimiento": {"$eq": self.sentimiento}})
        if self.sesion_id is not None:
            clauses.append({"sesion_id": {"$eq": self.sesion_id}})
        if self.remitente_id is not None:
            clauses.append({"remitente_id": {"$eq": self.remitente_id}})

        range_filter: dict[str, Any] = {}
        if self.enviado_en_desde is not None:
            range_filter["$gte"] = self.enviado_en_desde
        if self.enviado_en_hasta is not None:
            range_filter["$lte"] = self.enviado_en_hasta
        if range_filter:
            clauses.append({"enviado_en": range_filter})

        if not clauses:
            return None
        if len(clauses) == 1:
            return clauses[0]
        return {"$and": clauses}


def encode_query(model: SentenceTransformer, texto: str) -> list[float]:
    vec = model.encode(
        [texto],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )[0]
    out = vec.tolist()
    if len(out) != EMBEDDING_DIMENSIONS:
        raise ValueError(f"Vector query dim={len(out)}, esperado {EMBEDDING_DIMENSIONS}")
    return out


def vector_search(
    coll: Collection,
    *,
    index_name: str,
    query_vector: list[float],
    limit: int = 5,
    num_candidates: int = 100,
    filters: VectorSearchFilters | None = None,
    projection: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """
    Ejecuta agregación $vectorSearch y devuelve documentos con score.

    `num_candidates` debe ser >= `limit` (Atlas recomienda ampliar para mejor recall).
    """
    if limit < 1:
        raise ValueError("limit debe ser >= 1")
    if num_candidates < limit:
        num_candidates = limit

    filt = filters.to_mongo_filter() if filters else None
    stage: dict[str, Any] = {
        "$vectorSearch": {
            "index": index_name,
            "path": "embedding",
            "queryVector": query_vector,
            "numCandidates": num_candidates,
            "limit": limit,
        }
    }
    if filt:
        stage["$vectorSearch"]["filter"] = filt

    default_project = {
        "score": {"$meta": "vectorSearchScore"},
        "contenido": 1,
        "modalidad": 1,
        "metadata_ia": 1,
        "enviado_en": 1,
        "sesion_id": 1,
        "remitente_id": 1,
    }
    proj = {**default_project, **(projection or {})}

    pipeline: list[dict[str, Any]] = [
        stage,
        {"$project": proj},
    ]

    try:
        return list(coll.aggregate(pipeline))
    except PyMongoError as exc:
        logger.error("vector_search falló: %s", exc)
        raise


def semantic_search(
    texto_consulta: str,
    *,
    limit: int = 5,
    num_candidates: int = 100,
    filters: VectorSearchFilters | None = None,
    model: SentenceTransformer | None = None,
    client: MongoClient | None = None,
) -> list[dict[str, Any]]:
    """
    Punto de entrada de alto nivel: codifica la consulta y busca en Atlas.

    Si no pasas `client`, se crea uno nuevo y se cierra al salir.
    """
    settings = get_mongo_settings()
    close_client = False
    if client is None:
        client = MongoClient(settings.uri, serverSelectionTimeoutMS=15_000)
        close_client = True
    try:
        coll = client[settings.database][settings.collection]
        m = model or SentenceTransformer(EMBEDDING_MODEL_NAME)
        qv = encode_query(m, texto_consulta)
        return vector_search(
            coll,
            index_name=settings.vector_index_name,
            query_vector=qv,
            limit=limit,
            num_candidates=num_candidates,
            filters=filters,
        )
    finally:
        if close_client:
            client.close()


# --- Ejemplos de uso (ejecutar: python -m vector_search) ---
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    print("Ejemplo 1: búsqueda semántica sin filtros")
    try:
        hits = semantic_search("¿Cómo saludó el usuario al asistente?", limit=3)
        for h in hits:
            print(f"  score={h.get('score', 0):.4f} | {h.get('contenido', '')[:80]!r}")
    except Exception as exc:  # noqa: BLE001
        print(f"Error (¿índice Atlas y embeddings listos?): {exc}")

    print("\nEjemplo 2: con filtro por modalidad e intención")
    try:
        f = VectorSearchFilters(modalidad="texto", intencion="saludo")
        hits2 = semantic_search("mensajes de bienvenida", limit=3, filters=f)
        for h in hits2:
            print(f"  score={h.get('score', 0):.4f} | {h.get('contenido', '')[:80]!r}")
    except Exception as exc:  # noqa: BLE001
        print(f"Error: {exc}")
