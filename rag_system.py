"""
Sistema RAG para Aletza: recuperación por $vectorSearch y generación opcional con LLM.

Proveedores: Ollama (local), OpenAI, o solo contexto sin LLM (provider=none).
"""

from __future__ import annotations

import logging
import os
from typing import Any

import httpx
from pymongo import MongoClient
from sentence_transformers import SentenceTransformer

from config import EMBEDDING_MODEL_NAME, get_mongo_settings
from vector_search import VectorSearchFilters, encode_query, vector_search

logger = logging.getLogger(__name__)


def _build_context_block(hits: list[dict[str, Any]]) -> str:
    lines: list[str] = []
    for i, doc in enumerate(hits, start=1):
        content = (doc.get("contenido") or "").strip()
        meta = doc.get("metadata_ia") or {}
        modal = doc.get("modalidad", "")
        sent = doc.get("enviado_en")
        lines.append(
            f"[{i}] ({modal}) intención={meta.get('intencion')} "
            f"sentimiento={meta.get('sentimiento')} fecha={sent}\n{content}"
        )
    return "\n\n".join(lines)


def _ollama_generate(
    prompt: str,
    *,
    base_url: str,
    model: str,
    timeout: float = 120.0,
) -> str:
    url = f"{base_url.rstrip('/')}/api/generate"
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
    }
    with httpx.Client(timeout=timeout) as client:
        r = client.post(url, json=payload)
        r.raise_for_status()
        data = r.json()
    return (data.get("response") or "").strip()


def _openai_generate(prompt: str, *, model: str, api_key: str, timeout: float = 120.0) -> str:
    from openai import OpenAI

    client = OpenAI(api_key=api_key, timeout=timeout)
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": "Eres Aletza, asistente virtual del caso de estudio. "
                "Responde en español de forma clara y breve usando solo el contexto si es posible.",
            },
            {"role": "user", "content": prompt},
        ],
    )
    choice = resp.choices[0].message.content
    return (choice or "").strip()


class RAGSystem:
    """
    Orquesta embeddings + MongoDB Atlas Vector Search + prompt + LLM opcional.
    """

    def __init__(
        self,
        *,
        mongo_client: MongoClient | None = None,
        embedding_model: SentenceTransformer | None = None,
        llm_provider: str | None = None,
    ) -> None:
        self.settings = get_mongo_settings()
        self._own_mongo = mongo_client is None
        self.mongo_client = mongo_client or MongoClient(
            self.settings.uri,
            serverSelectionTimeoutMS=15_000,
        )
        self.collection = self.mongo_client[self.settings.database][self.settings.collection]
        self.embedding_model = embedding_model or SentenceTransformer(EMBEDDING_MODEL_NAME)

        self.llm_provider = (llm_provider or os.getenv("RAG_LLM_PROVIDER", "none")).strip().lower()
        self.ollama_base = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
        self.ollama_model = os.getenv("OLLAMA_MODEL", "llama3.2").strip()
        self.openai_key = os.getenv("OPENAI_API_KEY", "").strip()
        self.openai_model = os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip()

    def close(self) -> None:
        if self._own_mongo:
            self.mongo_client.close()

    def __enter__(self) -> RAGSystem:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def buscar_contexto(
        self,
        pregunta: str,
        *,
        k: int = 5,
        num_candidates: int = 100,
        filters: VectorSearchFilters | None = None,
    ) -> list[dict[str, Any]]:
        """Recupera los k mensajes más similares semánticamente a la pregunta."""
        qv = encode_query(self.embedding_model, pregunta)
        return vector_search(
            self.collection,
            index_name=self.settings.vector_index_name,
            query_vector=qv,
            limit=k,
            num_candidates=num_candidates,
            filters=filters,
        )

    def construir_prompt_rag(self, pregunta: str, hits: list[dict[str, Any]]) -> str:
        contexto = _build_context_block(hits)
        return (
            "Usa el siguiente contexto de mensajes previos del usuario con Aletza "
            "(asistente con autenticación por voz). Si no hay datos suficientes, dilo.\n\n"
            f"Contexto:\n{contexto}\n\n"
            f"Pregunta actual del usuario: {pregunta}\n\n"
            "Responde de forma útil y concisa en español."
        )

    def responder(
        self,
        pregunta: str,
        *,
        k: int = 5,
        num_candidates: int = 100,
        filters: VectorSearchFilters | None = None,
    ) -> dict[str, Any]:
        """
        Pipeline RAG completo: búsqueda + prompt + (opcional) LLM.

        Retorna dict con keys: contexto_hits, prompt, respuesta (puede estar vacía si provider=none).
        """
        hits = self.buscar_contexto(
            pregunta,
            k=k,
            num_candidates=num_candidates,
            filters=filters,
        )
        prompt = self.construir_prompt_rag(pregunta, hits)
        respuesta = ""

        if self.llm_provider == "ollama":
            try:
                respuesta = _ollama_generate(
                    prompt,
                    base_url=self.ollama_base,
                    model=self.ollama_model,
                )
            except Exception as exc:  # noqa: BLE001
                logger.exception("Ollama falló: %s", exc)
                respuesta = f"[Error Ollama] {exc}"
        elif self.llm_provider == "openai":
            if not self.openai_key:
                respuesta = "[Error] OPENAI_API_KEY no configurada."
            else:
                try:
                    respuesta = _openai_generate(
                        prompt,
                        model=self.openai_model,
                        api_key=self.openai_key,
                    )
                except Exception as exc:  # noqa: BLE001
                    logger.exception("OpenAI falló: %s", exc)
                    respuesta = f"[Error OpenAI] {exc}"
        else:
            respuesta = (
                "[Sin LLM configurado: RAG_LLM_PROVIDER=none] "
                "Revisa el prompt arriba o configura ollama/openai en .env."
            )

        return {
            "contexto_hits": hits,
            "prompt": prompt,
            "respuesta": respuesta,
        }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    demo_pregunta = "¿Algun usuario hablo de playlist?"
    print("Demo RAG (requiere índice Atlas + embeddings):\n")
    with RAGSystem() as rag:
        out = rag.responder(demo_pregunta, k=17)
        print("--- Prompt (extracto) ---")
        print(out["prompt"][:600] + ("..." if len(out["prompt"]) > 600 else ""))
        print("\n--- Respuesta ---")
        print(out["respuesta"])
