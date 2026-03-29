#!/usr/bin/env python3
"""
Genera embeddings (384 dimensiones, cosine-compatible) para documentos en la colección
`mensajes` que tengan `contenido` no vacío y aún no tengan el campo `embedding`.

Modelo: sentence-transformers/all-MiniLM-L6-v2
"""

from __future__ import annotations

import argparse
import logging
import sys
from typing import Any, Iterable

from pymongo import MongoClient
from pymongo.collection import Collection
from pymongo.errors import PyMongoError
from sentence_transformers import SentenceTransformer

from config import EMBEDDING_DIMENSIONS, EMBEDDING_MODEL_NAME, get_mongo_settings

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def iter_batches(items: list[Any], batch_size: int) -> Iterable[list[Any]]:
    for i in range(0, len(items), batch_size):
        yield items[i : i + batch_size]


def build_query(include_existing: bool) -> dict[str, Any]:
    base: dict[str, Any] = {
        "contenido": {"$exists": True, "$type": "string", "$ne": ""},
    }
    if not include_existing:
        base["$or"] = [
            {"embedding": {"$exists": False}},
            {"embedding": None},
            {"embedding": {"$size": 0}},
        ]
    return base


def validate_embedding_stats(coll: Collection, sample_limit: int = 5) -> None:
    """Comprueba dimensión y presencia de embeddings en una muestra."""
    total_with_content = coll.count_documents(
        {"contenido": {"$exists": True, "$type": "string", "$ne": ""}}
    )
    with_embedding = coll.count_documents(
        {
            "contenido": {"$exists": True, "$type": "string", "$ne": ""},
            "embedding": {"$exists": True, "$type": "array", "$ne": []},
        }
    )
    logger.info("Mensajes con contenido texto no vacío: %s", total_with_content)
    logger.info("Mensajes con embedding generado: %s", with_embedding)

    samples = list(
        coll.find(
            {"embedding": {"$exists": True, "$type": "array"}},
            {"contenido": 1, "embedding": 1},
        ).limit(sample_limit)
    )
    bad_dims = 0
    for doc in samples:
        emb = doc.get("embedding")
        if not isinstance(emb, list):
            bad_dims += 1
            continue
        if len(emb) != EMBEDDING_DIMENSIONS:
            logger.warning(
                "Documento _id=%s: embedding len=%s (esperado %s)",
                doc.get("_id"),
                len(emb),
                EMBEDDING_DIMENSIONS,
            )
            bad_dims += 1
    if samples and bad_dims == 0:
        logger.info(
            "Validación muestral OK: %s documentos con dimensión %s.",
            len(samples),
            EMBEDDING_DIMENSIONS,
        )
    elif not samples:
        logger.warning("No hay documentos con embedding para validar muestralmente.")


def run(
    *,
    batch_size: int,
    force_all: bool,
    dry_run: bool,
) -> int:
    settings = get_mongo_settings()
    logger.info("Conectando a MongoDB (db=%s, coll=%s)", settings.database, settings.collection)

    try:
        client = MongoClient(settings.uri, serverSelectionTimeoutMS=15_000)
        client.admin.command("ping")
    except PyMongoError as exc:
        logger.error("No se pudo conectar a MongoDB: %s", exc)
        return 1

    coll = client[settings.database][settings.collection]
    model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    query = build_query(include_existing=force_all)

    try:
        cursor = coll.find(query, {"_id": 1, "contenido": 1})
        docs = list(cursor)
    except PyMongoError as exc:
        logger.error("Error leyendo documentos: %s", exc)
        client.close()
        return 1

    if not docs:
        logger.info("No hay mensajes pendientes de embedding (query=%s).", query)
        validate_embedding_stats(coll)
        client.close()
        return 0

    logger.info("Documentos a procesar: %s", len(docs))
    if dry_run:
        logger.info("Dry-run: no se escribirá nada en MongoDB.")
        client.close()
        return 0

    updated = 0
    try:
        for batch in iter_batches(docs, batch_size):
            texts = [d["contenido"] for d in batch]
            vectors = model.encode(
                texts,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            for doc, row in zip(batch, vectors):
                vec_list = row.tolist()
                if len(vec_list) != EMBEDDING_DIMENSIONS:
                    raise RuntimeError(
                        f"Dimensión inesperada del modelo: {len(vec_list)} != {EMBEDDING_DIMENSIONS}"
                    )
                coll.update_one({"_id": doc["_id"]}, {"$set": {"embedding": vec_list}})
                updated += 1
            logger.info("Lote actualizado (%s documentos acumulados).", updated)
    except PyMongoError as exc:
        logger.error("Error durante actualización: %s", exc)
        client.close()
        return 1
    except Exception as exc:  # noqa: BLE001 — script CLI: registrar y salir
        logger.exception("Fallo inesperado: %s", exc)
        client.close()
        return 1

    logger.info("Embeddings escritos: %s", updated)
    validate_embedding_stats(coll)
    client.close()
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Generar embeddings para mensajes en MongoDB Atlas.")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Tamaño de lote para encode (default 32).",
    )
    parser.add_argument(
        "--force-all",
        action="store_true",
        help="Regenerar embedding incluso si el campo ya existe.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Solo cuenta cuántos documentos coinciden; no escribe.",
    )
    parser.add_argument(
        "--stats-only",
        action="store_true",
        help="Solo mostrar estadísticas de validación y salir.",
    )
    args = parser.parse_args()

    settings = get_mongo_settings()
    if args.stats_only:
        client = MongoClient(settings.uri, serverSelectionTimeoutMS=15_000)
        client.admin.command("ping")
        coll = client[settings.database][settings.collection]
        validate_embedding_stats(coll)
        client.close()
        sys.exit(0)

    code = run(
        batch_size=max(1, args.batch_size),
        force_all=args.force_all,
        dry_run=args.dry_run,
    )
    sys.exit(code)


if __name__ == "__main__":
    main()
