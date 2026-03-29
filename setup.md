# Guía de configuración — Aletza RAG (MongoDB Atlas)

Este documento detalla lo que **debes preparar en MongoDB Atlas** y en tu máquina antes de ejecutar los scripts.

---

## 1. Qué necesitas entregarme o tener a mano (checklist)

| Elemento | Dónde obtenerlo |
|----------|-----------------|
| **URI de conexión** | Atlas → *Database* → *Connect* → *Drivers* → cadena `mongodb+srv://...` |
| **Usuario de base de datos** | *Database Access* → usuario con rol `readWriteAnyDatabase` o al menos en `aletza_db` |
| **Nombre del cluster** | Ej.: `Cluster-CLASE-UMA` |
| **Región del cluster** | Debe soportar **Atlas Search / Vector Search** en tu tier (M0 suele ser válido; confirma en la documentación actual de Atlas). |
| **IP permitida** | *Network Access* → añade tu IP o `0.0.0.0/0` solo para pruebas (menos seguro). |

**No compartas** usuario, contraseña ni URI completos en público. Usa variables de entorno y `.gitignore` para `.env`.

---

## 2. Variables de entorno (`.env`)

1. Copia `.env.example` a `.env`.
2. Completa al menos:
   - `MONGODB_URI`
   - `MONGODB_DB` (por defecto `aletza_db`)
   - `MONGODB_COLLECTION` (por defecto `mensajes`)
   - `VECTOR_INDEX_NAME` (debe coincidir con el nombre del índice en Atlas, ej. `vector_index`)

Para RAG con LLM:

- `RAG_LLM_PROVIDER=ollama` o `openai` o `none`
- Si Ollama: `OLLAMA_BASE_URL`, `OLLAMA_MODEL`
- Si OpenAI: `OPENAI_API_KEY`, `OPENAI_MODEL`

---

## 3. Python y dependencias

- Python **3.10+** recomendado.
- Entorno virtual:

```bash
cd PROY_RAG_MONGODB
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

La primera ejecución de `sentence-transformers` descargará el modelo `all-MiniLM-L6-v2` (requiere red).

---

## 4. Índice Vector Search en Atlas (resumen)

Los pasos completos y el JSON están en `README.md`. En la UI:

1. *Database* → tu cluster → pestaña **Search** o **Search & Vector Search**.
2. **Create Search Index** → tipo **Vector Search**.
3. Base de datos `aletza_db`, colección `mensajes`.
4. Nombre del índice: el mismo que `VECTOR_INDEX_NAME` (ej. `vector_index`).
5. En el editor JSON, pega el contenido de `atlas_vector_index.json` (o el fragmento del README).
6. Espera a que el índice pase a estado **Active**.

**Importante:** crea el índice **después** de tener al menos algunos documentos con el campo `embedding` (o crea el índice y luego ejecuta `generate_embeddings.py`; Atlas puede indexar cuando aparezcan los vectores). Si el índice falla al construirse, revisa que `embedding` sea un array de 384 números.

---

## 5. Orden recomendado de ejecución

1. Configurar Atlas (usuario, red, URI, índice).
2. `python generate_embeddings.py` (o `--dry-run` primero).
3. `python generate_embeddings.py --stats-only` para validar conteos y dimensión.
4. `python vector_search.py` o usar `RAGSystem` desde `rag_system.py`.

---

## 6. Problemas frecuentes

| Síntoma | Acción |
|---------|--------|
| `No suitable servers found` | Red/IP allowlist, URI mal copiada, cluster pausado. |
| Error en `$vectorSearch` / índice no encontrado | Nombre del índice distinto a `VECTOR_INDEX_NAME`; índice aún *Building*. |
| Filtros no aplican | Campos de filtro deben estar en el índice como `type: filter` (ver `atlas_vector_index.json`). |
| `metadata_ia.intencion` no filtra | Comprueba que el path en el JSON del índice coincida con los documentos; si Atlas no indexa rutas anidadas en tu versión, duplica `intencion` y `sentimiento` en la raíz del documento solo para búsqueda. |

---

## 7. Seguridad para GitHub

- No subas `.env`.
- Rota credenciales si alguna vez se filtraron.
- En el README del repo describe **qué** variables hacen falta, no valores reales.
