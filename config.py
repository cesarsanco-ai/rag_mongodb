"""Carga centralizada de variables de entorno para scripts RAG / embeddings."""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIMENSIONS = 384


@dataclass(frozen=True)
class MongoSettings:
    uri: str
    database: str
    collection: str
    vector_index_name: str


def get_mongo_settings() -> MongoSettings:
    uri = os.getenv("MONGODB_URI", "").strip()
    if not uri:
        raise ValueError(
            "Falta MONGODB_URI en el entorno o en el archivo .env. "
            "Copia .env.example a .env y define tu cadena de conexión Atlas."
        )
    return MongoSettings(
        uri=uri,
        database=os.getenv("MONGODB_DB", "aletza_db").strip(),
        collection=os.getenv("MONGODB_COLLECTION", "mensajes").strip(),
        vector_index_name=os.getenv("VECTOR_INDEX_NAME", "vector_index").strip(),
    )
