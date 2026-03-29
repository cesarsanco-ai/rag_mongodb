# Aletza — RAG y búsqueda semántica con MongoDB Atlas

Proyecto de laboratorio para el asistente **Aletza** (autenticación por voz, mensajes multimodales): generación de **embeddings** en la colección `mensajes`, índice **Vector Search** en **MongoDB Atlas** (tier **M0**), consultas con **`$vectorSearch`** y un **sistema RAG** opcionalmente conectado a **Ollama** u **OpenAI**.

## Caso de negocio (resumen)

Aletza es un asistente virtual al que los usuarios acceden por distintos canales; el registro incluye *enrollment* de voz (la palabra «aletza») y las conversaciones quedan modeladas en datos relacionales (p. ej. Supabase) y en MongoDB para flexibilidad. Este repositorio se centra en **recuperar mensajes pasados por similitud semántica** para enriquecer respuestas (RAG).

## Contenido del repositorio

| Archivo | Descripción |
|---------|-------------|
| `generate_embeddings.py` | Genera vectores 384D con `all-MiniLM-L6-v2` y los guarda en `embedding`. |
| `vector_search.py` | Funciones de búsqueda con `$vectorSearch` y pre-filtros. |
| `rag_system.py` | Clase `RAGSystem`: `buscar_contexto()`, `responder()`. |
| `config.py` | Lectura de variables de entorno compartidas. |
| `atlas_vector_index.json` | Definición lista para pegar en el editor de índices de Atlas. |
| `setup.md` | Checklist de lo que debes configurar en Atlas y localmente. |
| `requirements.txt` | Dependencias Python. |
| `.env.example` | Plantilla de variables (copiar a `.env`). |

## Requisitos

- Python 3.10+
- Cuenta **MongoDB Atlas** y cluster (p. ej. M0)
- Colección `mensajes` en `aletza_db` con campo texto `contenido` (y opcionalmente `metadata_ia`, `modalidad`, `enviado_en`, etc.)

## Instalación rápida

```bash
git clone <tu-repo>
cd PROY_RAG_MONGODB
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Edita .env con tu MONGODB_URI y demás variables
```

Detalle adicional: [setup.md](setup.md).

## Qué debes proporcionar desde MongoDB Atlas

Para que el proyecto funcione sin fricción, necesitas:

1. **Cadena `MONGODB_URI`** (usuario con permiso de lectura/escritura sobre `aletza_db`).
2. **Acceso de red**: tu IP (o política temporal de pruebas) en *Network Access*.
3. **Índice Vector Search** creado sobre la colección `mensajes`, con:
   - Campo vectorial: `embedding`, tipo **`vector`**, **384** dimensiones, similitud **cosine**.
   - Campos de filtro alineados con las consultas: `modalidad`, `metadata_ia.intencion`, `metadata_ia.sentimiento`, `enviado_en`, `sesion_id`, `remitente_id` (ver `atlas_vector_index.json`).
4. El **nombre exacto del índice** (p. ej. `vector_index`) copiado en `VECTOR_INDEX_NAME` dentro de `.env`.

> **Nota sobre sintaxis del índice:** En el editor JSON actual de Atlas, la definición usa un arreglo `fields` con `numDimensions` y `path`. Eso corresponde al tipo **`vector`** (no uses definiciones antiguas con `knnVector`). Si en otro tutorial ves `mappings.fields.embedding.dimensions`, es conceptualmente lo mismo; en la UI reciente suele usarse el formato de `atlas_vector_index.json`.

## Crear el índice Vector Search en la UI de Atlas (paso a paso)

1. Inicia sesión en [MongoDB Atlas](https://cloud.mongodb.com).
2. Selecciona tu **organización** y **proyecto**, luego el **cluster** (p. ej. `Cluster-CLASE-UMA`).
3. En el menú lateral: **Database** → **Search** o **Search & Vector Search** (según la versión de la UI).
4. Pulsa **Create Search Index**.
5. Elige **Vector Search** (búsqueda para IA / similitud semántica).
6. **Paso Setup:**
   - Nombre del índice: por ejemplo `vector_index` (debe coincidir con `VECTOR_INDEX_NAME`).
   - Base de datos: `aletza_db`.
   - Colección: `mensajes`.
7. **Paso Configuration:** abre el **JSON Editor** y pega el contenido de **`atlas_vector_index.json`** de este repositorio.
8. **Review** → crear. Espera hasta que el estado sea **Active** (puede tardar varios minutos).

Restricción de Atlas: los índices de búsqueda **no** se crean sobre colecciones **time series**.

## Generar embeddings

Procesa solo documentos con `contenido` string no vacío y sin `embedding` (salvo que fuerces):

```bash
python generate_embeddings.py
```

Otras opciones:

```bash
python generate_embeddings.py --dry-run          # cuenta sin escribir
python generate_embeddings.py --force-all       # recalcula todos los embeddings
python generate_embeddings.py --stats-only      # validación: conteos y dimensión en muestra
```

**Validación:** el script informa cuántos mensajes tienen contenido y cuántos tienen `embedding`; en una muestra comprueba que la longitud del vector sea **384**.

## Búsqueda vectorial (`vector_search.py`)

Ejemplos incluidos al ejecutar como módulo:

```bash
python vector_search.py
```

Uso programático:

```python
from vector_search import semantic_search, VectorSearchFilters

resultados = semantic_search(
    "¿Alguien preguntó por el clima?",
    limit=5,
    filters=VectorSearchFilters(modalidad="texto", intencion="clima"),
)
for doc in resultados:
    print(doc["score"], doc.get("contenido"))
```

La agregación usa el operador **`$vectorSearch`** (no `knnBeta`) con `queryVector`, `path: "embedding"`, `numCandidates` y `limit`, y opcionalmente `filter` para pre-filtering.

## Sistema RAG (`rag_system.py`)

```python
from rag_system import RAGSystem
from vector_search import VectorSearchFilters

with RAGSystem() as rag:
    hits = rag.buscar_contexto("Resúmenes de saludos", k=5)
    salida = rag.responder(
        "¿Qué patrones hay en los saludos de los usuarios?",
        k=5,
        filters=VectorSearchFilters(sentimiento="positivo"),
    )
    print(salida["respuesta"])
```

- Con `RAG_LLM_PROVIDER=none` en `.env`, `responder()` devuelve un aviso y el **prompt** listo para inspección.
- Con `ollama`: asegúrate de tener Ollama en marcha y el modelo indicado en `OLLAMA_MODEL`.
- Con `openai`: define `OPENAI_API_KEY`.

Demo en consola:

```bash
python rag_system.py
```

## Modelo y parámetros técnicos

| Parámetro | Valor |
|-----------|--------|
| Modelo embeddings | `sentence-transformers/all-MiniLM-L6-v2` |
| Dimensiones | 384 |
| Similitud en índice | `cosine` |
| Vectores de consulta | Normalizados (cosine equivalente a producto escalar) |

## Estructura de documento esperada (`mensajes`)

Ejemplo alineado con el caso Aletza:

```json
{
  "_id": 1,
  "sesion_id": 1,
  "remitente_id": 1,
  "contenido": "Hola Aletza, ¿cómo estás?",
  "modalidad": "texto",
  "metadata_ia": {
    "intencion": "saludo",
    "sentimiento": "positivo"
  },
  "enviado_en": { "$date": "2024-01-15T10:30:15Z" },
  "embedding": [0.01, -0.02, "... 384 floats ..."]
}
```

## Licencia y uso académico

Proyecto orientado a portafolio / laboratorio. Ajusta licencia y datos sensibles antes de publicar.

## Referencias

- [Atlas Vector Search](https://www.mongodb.com/docs/atlas/atlas-vector-search/vector-search-overview/)
- [`$vectorSearch` (aggregation)](https://www.mongodb.com/docs/manual/reference/operator/aggregation/vectorSearch/)
- [Sentence-Transformers](https://www.sbert.net/)
