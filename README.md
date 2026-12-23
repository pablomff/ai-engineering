# Unified Async LLM Client

Cliente asíncrono unificado para **OpenAI** y **Anthropic**, compatible con Python 3.11 y 3.12.

## Qué resuelve

Cada proveedor de LLM tiene su propio SDK, con formatos de mensajes, parámetros, respuestas y excepciones distintos. Si la aplicación usa los SDKs directamente, queda atada a uno y cambiar de proveedor obliga a tocar código en muchos lugares.

Este proyecto ofrece una única API asíncrona, `AsyncLLMManager`, que:

- recibe y devuelve siempre los mismos modelos (`ChatMessage`, `ModelConfig`, `ModelResponse`), sea cual sea el proveedor;
- elige el proveedor por configuración (`LLM_PROVIDER`), sin cambiar código;
- valida los datos antes de llamar a la API;
- traduce los errores de cada SDK a errores propios y serializables;
- soporta respuestas completas (`generate`) y streaming (`stream`).

## Estructura

```
.
├── main.py                          # Script de validación: prueba modo normal y streaming
├── pyproject.toml                   # Dependencias y configuración de pytest
├── uv.lock                          # Versiones exactas de las dependencias
├── requirements.txt                 # Dependencias exportadas de uv.lock (uv export), para pip
├── docker-compose.yml               # (Opcional) Redis + Phoenix en contenedores
├── .env.example                     # Plantilla de variables de entorno
├── .gitignore                       # Archivos que no se suben (.env, .venv, cachés)
├── llm_client/
│   ├── __init__.py                  # API pública del paquete
│   ├── schemas.py                   # Modelos Pydantic: mensajes, config, request, respuesta, errores
│   ├── settings.py                  # Configuración validada leída del entorno
│   ├── exceptions.py                # Jerarquía de excepciones propias (LLMError y subclases)
│   ├── base.py                      # Contrato abstracto BaseLLMClient
│   ├── manager.py                   # AsyncLLMManager: punto de entrada de la aplicación
│   └── providers/
│       ├── __init__.py              # Único paquete donde se importan los SDKs
│       ├── openai_client.py         # Implementación para OpenAI (AsyncOpenAI)
│       ├── anthropic_client.py      # Implementación para Anthropic (AsyncAnthropic)
│       └── langchain_anthropic.py   # ChatAnthropic de LangChain para los pipelines LCEL
├── data/                            # Dataset de ejemplo del RAG (.md y .txt de una empresa ficticia)
│   └── httpx-docs/                  # Dataset del RAG híbrido: documentación de httpx (Markdown) y RFC de HTTP (PDF, en rfc/)
├── pipelines/                       # Pipelines LCEL, uno por subpaquete
│   ├── extraccion/                  # Extracción de entidades técnicas validada
│   │   ├── schemas.py               # Modelo Pydantic ExtraccionTecnica (contrato de salida)
│   │   ├── chain.py                 # Cadena LCEL, reintentos y process_text()
│   │   └── demo.py                  # Mini-script de prueba asíncrono
│   ├── rag/                         # RAG local con ChromaDB
│   │   ├── vectorstore.py           # Modelo de embeddings y base ChromaDB (compartidos)
│   │   ├── ingesta.py               # Script de carga: lectura, chunking y persistencia
│   │   ├── schemas.py               # RespuestaRAG: texto + referencias
│   │   ├── chain.py                 # Retriever, cadena LCEL y get_rag_response()
│   │   ├── exceptions.py            # Errores propios del pipeline
│   │   └── demo.py                  # Pregunta con respuesta + pregunta trampa
│   ├── rag_hibrido/                 # RAG híbrido (BM25 + vectores) sobre Pinecone
│   │   ├── config.py                # Variables de entorno validadas (PINECONE_API_KEY, INDEX_NAME...)
│   │   ├── embeddings.py            # Embeddings calculados por Pinecone (multilingual-e5-large, 1024 dims)
│   │   ├── indice.py                # Setup: crea el índice serverless y verifica dimensión y modelo
│   │   ├── ingesta.py               # Carga, chunking, embeddings y upsert por lotes con metadata
│   │   ├── retriever.py             # RAGSystem: EnsembleRetriever de BM25 + Pinecone, top-5
│   │   ├── evaluate.py              # Recall@5 y Precision@5 sobre el golden set
│   │   ├── golden_set.json          # 5 preguntas con su documento esperado
│   │   └── exceptions.py            # Errores propios del pipeline
│   ├── agente/                      # Agente ReAct (LangGraph) con memoria persistente en SQLite
│   │   ├── base_datos.py            # Clientes y pedidos simulados, en memoria
│   │   ├── herramientas.py          # buscar_cliente, buscar_pedidos, detalle_pedido (@tool)
│   │   ├── grafo.py                 # StateGraph + ToolNode + tools_condition, AsyncSqliteSaver, preguntar()
│   │   ├── traza.py                 # Mensajes de un turno -> traza ReAct (JSON y texto)
│   │   ├── demo.py                  # Escenario de ejemplo o pregunta suelta en un thread_id
│   │   ├── exceptions.py            # Errores propios del agente
│   │   └── trazas/                  # Traza de una corrida real: traza_ejemplo.json y traza_ejemplo.log
│   └── orquestador/                 # Orquestador multi-agente: supervisor + investigador + analista + operador
│       ├── state.py                 # EstadoOrquestador: aportes firmados, decisiones y ruta
│       ├── agents/
│       │   ├── research_agent.py    # Investigador: buscar_documentacion sobre la base vectorial del RAG
│       │   ├── analyst_agent.py     # Analista: calcular y evaluar_umbral
│       │   ├── operator_agent.py    # Operador: propone el rollback (salida estructurada) y ejecutar_rollback simulado
│       │   └── especialista.py      # Ejecución común: instrucción -> Contribucion, techo de pasos
│       ├── aprobacion.py            # Nodo aprobacion_humana: interrupt() antes de la acción crítica
│       ├── supervisor.py            # Router con salida estructurada, rúbrica y contador de decisiones
│       ├── sintesis.py              # Respuesta final a partir de los aportes
│       ├── graph.py                 # StateGraph, arista condicional con Literal, orquestar()
│       ├── demo.py                  # Consulta de ejemplo y flujo de delegación paso a paso
│       ├── demo_delegacion.ipynb    # Notebook ejecutado: el flujo de delegación en vivo y la condición de parada
│       └── exceptions.py            # Errores propios del orquestador
├── app/                             # API de producción del orquestador (FastAPI + Redis + Phoenix)
│   ├── main.py                      # FastAPI: POST /tasks, GET /tasks/{id}, GET /health
│   ├── jobs.py                      # Estado de los jobs y cola de trabajo en Redis
│   ├── worker.py                    # Ejecuta los jobs en segundo plano; FAILED ante una excepción
│   ├── graph.py                     # El orquestador con checkpoints en Redis (AsyncRedisSaver)
│   ├── hitl.py                      # POST /tasks/{id}/approve: aprobación humana
│   ├── observability.py             # Trazas a Arize Phoenix con OpenInference
│   └── config.py                    # Configuración leída del entorno
├── scripts/
│   └── prueba_carga.py              # 5 peticiones concurrentes contra la API, con latencias p50/p95
├── screenshots/                     # Capturas del dashboard de Phoenix (trazas, costo, latencia p95)
├── ejercicios/                      # Scripts independientes, cada uno con su propio docstring
│   ├── orquestador.py               # asyncio: gather, timeout y Semaphore (solo librería estándar)
│   ├── test_orquestador.py          # Tests: uv run pytest ejercicios
│   ├── lcel_chain.py                # Primera cadena LCEL: prompt | modelo | StrOutputParser
│   ├── agente_clima.py              # LangGraph: ciclo ReAct con ToolNode y memoria con MemorySaver
│   ├── test_agente_clima.py         # Tests del agente (LLM falso, sin red)
│   ├── supervisor.py                # LangGraph: patrón Supervisor (salida estructurada + arista condicional)
│   ├── test_supervisor.py           # Tests del supervisor (decisor falso, sin red)
│   ├── pinecone_setup.py            # Pinecone: índice serverless, namespace y query
│   └── ingestion_pipeline.py        # Ingesta por lotes con un índice simulado
└── tests/
    ├── test_schemas.py              # Validaciones de los schemas
    ├── test_manager.py              # Contrato de errores del manager, con un cliente falso
    ├── test_error_mapping.py        # Traducción de excepciones de los SDKs a LLMError
    ├── test_extraccion.py           # Esquema, validación de la salida y cadena del pipeline de extracción
    ├── test_rag.py                  # Ingesta, base vectorial, contrato y cadena del RAG
    ├── test_rag_hibrido.py          # Índice, ingesta, recuperador y métricas del RAG híbrido
    ├── test_agente.py               # Herramientas, ciclo ReAct, recursion_limit, memoria y traza del agente
    ├── test_orquestador_multiagente.py  # Herramientas, estado, grafo, supervisor, HITL, límites y notebook del orquestador
    ├── falsos_orquestador.py        # Modelo y retriever falsos del orquestador, compartidos por los tests
    └── test_api.py                  # Jobs en Redis, worker, endpoints, aprobación humana e integración con Redis
```

## Decisiones de diseño

### Contrato con una clase abstracta (ABC)

`BaseLLMClient` define lo que cumple cualquier proveedor: `provider_name`, `default_model`, `generate`, `stream` y `aclose`, además del soporte para `async with`. El manager programa contra esta interfaz, nunca contra un proveedor concreto. Agregar un proveedor nuevo es escribir una subclase y registrarla en el manager.

### Encapsulamiento de los SDKs

Los paquetes `openai` y `anthropic`, y sus excepciones, solo se importan dentro de `llm_client/providers/`. Cada provider traduce nuestros schemas al formato de su SDK (por ejemplo, Anthropic recibe el mensaje `system` en un parámetro aparte) y traduce la respuesta de vuelta a `ModelResponse`. Fuera de ese paquete, nada depende de un SDK.

### Errores propios y `ErrorInfo`

Cada provider convierte las excepciones de su SDK en una subclase de `LLMError` (`LLMAuthError`, `LLMRateLimitError`, etc.), conservando la original como causa (`raise ... from exc`). Así la aplicación solo necesita conocer una jerarquía de errores.

Cada `LLMError` se puede convertir en un `ErrorInfo`, un modelo serializable con `kind`, `message`, `retryable` y `provider`. `generate` nunca lanza excepciones: si algo falla, devuelve `ModelResponse(ok=False, error=ErrorInfo(...))`, así éxito y error se manejan con el mismo objeto.

Los mensajes de error son propios y no copian los del SDK, para no filtrar datos sensibles como fragmentos de la API key o el contenido de los mensajes.

### Reintentos nativos de los SDKs

No hay reintentos manuales. Ambos SDKs ya reintentan los errores transitorios (conexión, timeout, 429, 5xx) con backoff exponencial y respetan los headers `retry-after` del proveedor. Se configuran con `LLM_MAX_RETRIES` y `LLM_TIMEOUT_SECONDS`.

Reimplementar esa lógica duplicaría código ya probado y podría sumar reintentos encima de los del SDK, multiplicando la cantidad de llamadas.

### Streaming con generadores asíncronos y TTFT

`stream` es un generador asíncrono (`async for`) que entrega cada fragmento de texto apenas llega. Eso reduce el **TTFT** (*time to first token*): el usuario empieza a leer la respuesta antes de que el modelo termine de generarla. Mientras se espera el siguiente fragmento, el event loop puede atender otras tareas.

A diferencia de `generate`, `stream` sí propaga los errores, siempre como `LLMError`. En streaming no hay un valor de retorno donde poner el error, y si el corte llega a mitad de la respuesta, quien consume tiene que enterarse de que el texto quedó incompleto.

### Por qué Anthropic ignora `temperature`

Los modelos actuales de Anthropic no aceptan el parámetro `temperature`: enviarlo produce un error 400. Por eso `AnthropicClient` no lo envía, y si se pidió un valor distinto del por defecto, registra un `warning` avisando que se ignora. El rango 0.0–2.0 de `ModelConfig` es el de OpenAI.

## Requisitos e instalación

- Python 3.11 o superior. El proyecto se desarrolla con 3.12 (`.python-version`) y los tests pasan con 3.11 y 3.12.
- [uv](https://docs.astral.sh/uv/)

```bash
uv sync                # si no tenés Python 3.12, uv lo descarga solo
cp .env.example .env   # completar las API keys
```

Para usar el Python 3.11 que ya tengas instalado en lugar de 3.12:

```bash
uv sync --python 3.11
```

Sin uv, con `pip` en un entorno virtual (pip 25.1 o superior, que lee los grupos de dependencias):

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e . --group dev   # el proyecto, sus dependencias y las de los tests
pytest
```

## Variables de entorno

| Variable | Obligatoria | Valor por defecto | Para qué sirve |
|---|---|---|---|
| `LLM_PROVIDER` | Sí | — | Proveedor a usar: `openai` o `anthropic` |
| `OPENAI_API_KEY` | Si el proveedor es `openai` | — | API key de OpenAI |
| `OPENAI_MODEL` | Si el proveedor es `openai` | — | Modelo de OpenAI |
| `ANTHROPIC_API_KEY` | Si el proveedor es `anthropic` | — | API key de Anthropic |
| `ANTHROPIC_MODEL` | No | `claude-opus-5-5` | Modelo de Anthropic |
| `LLM_TIMEOUT_SECONDS` | No | `30` | Tiempo máximo de espera por request, en segundos |
| `LLM_MAX_RETRIES` | No | `2` | Reintentos nativos del SDK ante errores transitorios (entre 0 y 10) |
| `PINECONE_API_KEY` | Para el RAG híbrido | — | API key de Pinecone |
| `INDEX_NAME` | Para el RAG híbrido | — | Nombre del índice serverless (minúsculas, números y guiones) |
| `PINECONE_NAMESPACE` | No | `httpx-docs` | Namespace del índice donde vive la documentación |

Si `main.py` se corre con `--provider`, ese valor reemplaza a `LLM_PROVIDER`.

> El archivo `.env` contiene las API keys y **nunca se sube al repo**: está en `.gitignore`. Al repo solo se sube `.env.example`, sin valores secretos.

## Cómo correr

```bash
# Script de validación con el proveedor de LLM_PROVIDER
uv run python main.py

# Forzando el proveedor
uv run python main.py --provider anthropic

# Tests (no necesitan API keys ni red)
uv run pytest -v

# Tests con Python 3.11, en un entorno temporal que no toca el .venv
uv run --isolated --python 3.11 pytest -v
```

`main.py` prueba el modo normal y el modo streaming, y muestra la respuesta, el modelo, `finish_reason`, los tokens, la latencia y el TTFT. Termina con código 0 si ambos modos funcionaron y con 1 si alguno falló o si la configuración es inválida.

## Ejemplo de uso

```python
import asyncio

from dotenv import load_dotenv

from llm_client import AsyncLLMManager, ChatMessage, LLMError, ModelConfig


async def main() -> None:
    load_dotenv()
    messages = [
        ChatMessage(role="system", content="Respondé en español, en forma breve."),
        ChatMessage(role="user", content="¿Qué es la entropía?"),
    ]

    async with AsyncLLMManager.from_env() as llm:
        # Respuesta completa: generate nunca lanza, se revisa respuesta.ok.
        respuesta = await llm.generate(messages, ModelConfig(max_tokens=500))
        if respuesta.ok:
            print(respuesta.content)
            print(respuesta.model, respuesta.usage, f"{respuesta.latency_ms:.0f} ms")
        else:
            print(f"Error {respuesta.error.kind}: {respuesta.error.message}")

        # Streaming: los errores llegan como LLMError.
        try:
            async for fragmento in llm.stream(messages):
                print(fragmento, end="", flush=True)
        except LLMError as exc:
            print(f"\nError {exc.kind}: {exc.message}")


asyncio.run(main())
```

## Manejo de errores

| `kind` | Cuándo ocurre | Reintentable |
|---|---|---|
| `auth` | API key inválida o sin permisos (HTTP 401, 403) | No |
| `rate_limit` | Se superó el límite de requests o tokens (HTTP 429) | Sí |
| `timeout` | El proveedor no respondió dentro de `LLM_TIMEOUT_SECONDS` | Sí |
| `connection` | No se pudo establecer la conexión de red | Sí |
| `provider_unavailable` | Servicio caído o sobrecargado (HTTP 5xx, incluido el 529 de Anthropic) | Sí |
| `bad_request` | Request inválido: falló la validación local o el proveedor respondió con otro 4xx (modelo inexistente, parámetros) | No |
| `unknown` | Cualquier otro error no clasificado | No |

"Reintentable" indica si tiene sentido volver a intentar más tarde. Los reintentos inmediatos ya los hace el SDK antes de devolver el error.

## Pipeline de extracción validada

El código está en `pipelines/extraccion/`.

Recibe un texto sin procesar, como una descripción de arquitectura o un log de error, y devuelve un objeto `ExtraccionTecnica` validado con Pydantic.

### Cómo correr

```bash
uv sync                                  # instala Python (3.12 por defecto) y las dependencias
cp .env.example .env                     # completar las API keys
uv run pytest tests/test_extraccion.py -v
```

El mini-script de prueba procesa el texto que le pases, o dos ejemplos de demostración si no le pasás ninguno:

```bash
# Sin texto: corre los ejemplos (una descripción de arquitectura y un texto ambiguo como prueba de estrés)
uv run python -m pipelines.extraccion.demo

# Con un texto como argumento
uv run python -m pipelines.extraccion.demo "El checkout en Next.js tarda 8 segundos porque la API en Django consulta MySQL sin índices"

# Con el contenido de un archivo, por la entrada estándar
cat error.log | uv run python -m pipelines.extraccion.demo
```

El JSON sale por la salida estándar y los logs por la de errores, así que `> resultado.json` guarda solo el resultado. Termina con código 0 si obtuvo una extracción válida y con 1 si no.

Usa Anthropic a través de `ChatAnthropic`, configurado con los mismos `Settings` del cliente unificado (`llm_client`): `ANTHROPIC_API_KEY`, `ANTHROPIC_MODEL`, `LLM_TIMEOUT_SECONDS` y `LLM_MAX_RETRIES`. Solo hace falta `ANTHROPIC_API_KEY`: el pipeline siempre usa Anthropic, así que ignora `LLM_PROVIDER`. El modelo por defecto, `claude-opus-5-5`, es Claude Opus 5.5, el modelo actual de Anthropic.

### Uso

```python
from pipelines.extraccion.chain import process_text

extraccion = await process_text("Nuestra API en FastAPI usa Redis y PostgreSQL...")
print(extraccion.model_dump_json(indent=2))
```

### Ejemplo de salida

Para el texto de arquitectura de `demo.py` (FastAPI + Redis + PostgreSQL con el pool de conexiones agotado):

```json
{
  "tecnologias": ["FastAPI", "Redis", "PostgreSQL"],
  "nivel_de_criticidad": "alta",
  "resumen_tecnico": "Bajo picos de 2000 usuarios concurrentes, el pool de conexiones a PostgreSQL de la API en FastAPI se agota, generando latencias superiores a 10 segundos y errores 503 en producción."
}
```

Logs de una corrida del demo. Los dos textos se procesan en paralelo; el segundo es el texto ambiguo de la prueba de estrés, que no menciona tecnologías:

```
INFO pipelines.extraccion.chain: Procesando texto de 281 caracteres
INFO pipelines.extraccion.chain: Procesando texto de 67 caracteres
INFO pipelines.extraccion.chain: Salida validada: 3 tecnologías, criticidad=alta, stop_reason=end_turn
INFO pipelines.extraccion.chain: Extracción completada en 2872 ms
WARNING pipelines.extraccion.chain: El texto no menciona tecnologías: no se reintenta
```

Ante una salida mal formada, en cambio, cada intento fallido deja un `WARNING` con el motivo (por ejemplo, `Salida inválida: no cumple el esquema (campos: nivel_de_criticidad)`), y si se agotan los 3 intentos se registra `ERROR ... Sin salida válida después de 3 intentos`. Los tests `test_cadena_reintenta_y_se_recupera` y `test_cadena_se_detiene_despues_de_max_intentos` cubren los dos casos.

### Componentes

| Componente | Dónde | Qué hace |
|---|---|---|
| Esquema Pydantic | `schemas.py` | `tecnologias` (lista no vacía, sin duplicados), `nivel_de_criticidad` (enum `baja`/`media`/`alta`) y `resumen_tecnico` (no vacío). No acepta campos extra. |
| Prompt template | `chain.py` → `crear_prompt()` | `ChatPromptTemplate` con roles System/Human y dos variables: `texto` e `instrucciones_formato`. La segunda se fija con `partial`, así que la cadena solo recibe `{"texto": ...}`. |
| Cadena LCEL | `chain.py` → `crear_cadena()` | `prompt \| model.with_structured_output(ExtraccionTecnica) \| validar_salida`, envuelta en `.with_retry()`. |
| Resiliencia | `chain.py` → `validar_salida()` | Rechaza respuestas cortadas por el límite de tokens, JSON mal formado y objetos que no cumplen el esquema. Cada rechazo dispara un nuevo intento, hasta 3. Un texto sin tecnologías o una negativa del modelo cortan sin reintentar. |
| Función asíncrona | `chain.py` → `process_text()` | Ejecuta la cadena con `.ainvoke()` y loguea el proceso de validación. |

### Decisiones de diseño

**Dos niveles de reintento.** Los errores de red y del proveedor (timeout, 429, 5xx) los reintenta el SDK, como en el cliente unificado. `.with_retry()` solo reintenta `ExtraccionInvalidaError`, para no sumar reintentos encima de los del SDK. Con `include_raw=True`, LangChain no lanza los errores de parseo: los devuelve en `parsing_error` y `validar_salida` los convierte en `ExtraccionInvalidaError`.

**Solo se reintenta lo que puede cambiar.** Un JSON mal formado es un error aleatorio del modelo y otro intento puede corregirlo. Una lista de tecnologías vacía o una negativa del modelo (`stop_reason == "refusal"`) se repetirían igual con el mismo texto, así que lanzan `TextoSinTecnologiasError` o `ModeloNegativaError` en el primer intento, sin gastar llamadas.

**Se revisa el `finish_reason` antes de confiar en el objeto.** La cadena usa `with_structured_output(..., include_raw=True)` para tener acceso al mensaje crudo. Si el modelo se detuvo por el límite de tokens (`stop_reason == "max_tokens"`, el `finish_reason` de Anthropic), la respuesta se descarta aunque haya parseado: un resumen cortado a la mitad puede pasar la validación de Pydantic.

**`method="json_schema"`.** Es la salida estructurada nativa de la API. El método por defecto de `ChatAnthropic`, que fuerza una llamada a una herramienta, no está soportado en los modelos Claude actuales.

**La lista de tecnologías no vacía se valida en Pydantic, no en el esquema JSON.** Con `Field(min_length=1)`, el esquema que recibe el modelo incluye `minItems: 1` y la API obliga al modelo a respetarlo. En la prueba de estrés, ante un texto sin tecnologías, el modelo inventaba una ("No identificada", "Servicio no especificado") para cumplir. Con la regla en un `field_validator`, el modelo puede devolver la lista vacía y Pydantic la rechaza con un tipo de error propio (`sin_tecnologias`). Así `process_text` lanza `TextoSinTecnologiasError` en vez de devolver datos inventados.

**Errores propios.** Además de `ValueError` para un texto vacío, `process_text` solo lanza subclases de `ExtraccionError`:

| Excepción | Cuándo |
|---|---|
| `ExtraccionConfigError` | Falta `ANTHROPIC_API_KEY` u otra configuración es inválida |
| `TextoSinTecnologiasError` | El texto no menciona tecnologías |
| `ModeloNegativaError` | El modelo se negó a procesar el texto |
| `ExtraccionInvalidaError` | Después de 3 intentos no hubo una salida válida |
| `ExtraccionProveedorError` | Falló la llamada a Anthropic después de los reintentos del SDK. Guarda la `LLMError` del cliente unificado en `.error`, con su `kind` y `retryable` |

Cualquier otra excepción es un bug y se propaga sin envolver.

**El SDK queda dentro de `llm_client/providers/`.** `ChatAnthropic` se crea en `providers/langchain_anthropic.py`, que también traduce las excepciones del SDK a `LLMError` reutilizando la traducción de `AnthropicClient`. `pipelines/extraccion` no importa nada de `anthropic`.

**Una sola cadena por proceso.** Si no se le pasa una cadena, `process_text` usa una que crea la primera vez y reutiliza después, así todas las llamadas comparten el cliente HTTP y su pool de conexiones.

**Logs sin datos sensibles.** Se loguean el largo del texto, la cantidad de tecnologías, la criticidad, el `stop_reason` y los nombres de los campos que fallaron, pero nunca el texto ni los valores recibidos.

## Sistema RAG local

El código está en `pipelines/rag/` y el dataset de ejemplo en `data/`.

Responde preguntas usando **solo** los documentos de `data/`: busca los fragmentos más parecidos a la pregunta en una base ChromaDB local y le pide al LLM una respuesta basada en ellos, con las referencias a los fragmentos usados. Si los documentos no tienen la respuesta, responde "No lo sé.".

El dataset son cuatro documentos internos de **Lumen Pagos, una empresa ficticia**: arquitectura, runbook de incidentes, política de despliegues y onboarding. Que sea ficticia es a propósito: el modelo no puede responder con lo que ya sabe, así que cualquier dato que no esté en los documentos sería una alucinación.

### Cómo correr

```bash
uv sync                                   # instala las dependencias (incluye torch para los embeddings)
cp .env.example .env                      # completar ANTHROPIC_API_KEY

uv run python -m pipelines.rag.ingesta    # 1. arma la base en ./vectorstore (una sola vez)
uv run python -m pipelines.rag.demo       # 2. pregunta con respuesta + pregunta trampa

# Una pregunta propia
uv run python -m pipelines.rag.demo "¿Cuándo cambia la rotación de guardias?"

# Volver a indexar (si cambian los documentos o el modelo de embeddings)
uv run python -m pipelines.rag.ingesta --reindexar

# Tests (no usan la red ni descargan modelos)
uv run pytest tests/test_rag.py -v
```

La primera ejecución descarga el modelo de embeddings (unos 470 MB) en la caché de HuggingFace. La ingesta no necesita ninguna API key; la consulta necesita `ANTHROPIC_API_KEY`.

Si la base ya existe, la ingesta no vuelve a indexar:

```
INFO La base ya tiene 8 fragmentos de 4 archivos: no se reindexa (usá --reindexar)
```

### Uso

```python
from pipelines.rag.chain import get_rag_response

respuesta = await get_rag_response("¿Puedo desplegar un hotfix un viernes?")
print(respuesta.respuesta)
print(respuesta.referencias)   # [Referencia(archivo='politica-despliegues.md', fragmento=1), ...]
print(respuesta.encontrada)    # False si la respuesta es "No lo sé."
```

### Las dos pruebas

`demo.py` corre las dos preguntas en paralelo y verifica cada resultado. Salida real:

```
=== 1. Pregunta con respuesta en los documentos ===
Pregunta: ¿Qué condiciones obligan a hacer rollback durante un despliegue canary?
{
  "respuesta": "Hay que hacer rollback inmediato, sin esperar a investigar la causa, si en cualquier etapa se cumple alguna de estas condiciones durante más de 5 minutos: la tasa de errores de la versión nueva supera el 1%, la latencia p99 supera los 800 milisegundos, o la tasa de aprobación de pagos cae más de 2 puntos respecto de la versión anterior. [...]",
  "referencias": [{"archivo": "politica-despliegues.md", "fragmento": 2}],
  "encontrada": true
}

=== 2. Pregunta trampa ===
Pregunta: ¿Qué versión de Kubernetes usa el cluster de producción?
{
  "respuesta": "No lo sé.",
  "referencias": [],
  "encontrada": false
}

=== Verificación ===
PASA: responde con referencias a politica-despliegues.md
PASA: ante la pregunta trampa responde 'No lo sé.'
```

La pregunta trampa es difícil a propósito: `arquitectura.md` dice que los servicios corren en Kubernetes, así que el fragmento recuperado habla del tema, pero en ningún lugar dice qué versión. Un modelo que alucina inventaría una ("1.29"); este responde "No lo sé.".

### Componentes

| Componente | Dónde | Qué hace |
|---|---|---|
| Ingesta | `ingesta.py` → `indexar()` | Lee los `.md` y `.txt` de `data/`, los parte con `RecursiveCharacterTextSplitter` (500 tokens, 50 de solapamiento) y los guarda en ChromaDB con IDs estables (`arquitectura.md#2`). |
| Embeddings | `vectorstore.py` → `crear_embeddings()` | `intfloat/multilingual-e5-small`, local, vía HuggingFace. Es el único lugar donde se elige el modelo: lo usan la ingesta y la consulta. |
| Retriever | `chain.py` → `crear_retriever()` | Convierte la pregunta en un embedding y devuelve los 4 fragmentos más cercanos (distancia coseno). |
| Generación grounded | `chain.py` → `crear_cadena()` | Cadena LCEL: retriever → contexto formateado → prompt → `ChatAnthropic` → `PydanticOutputParser` → validación de referencias. |
| Contrato de salida | `schemas.py` → `RespuestaRAG` | `respuesta` (texto o "No lo sé."), `referencias` (archivo + fragmento) y `encontrada` (calculado). |
| Función asíncrona | `chain.py` → `get_rag_response(query)` | Ejecuta la cadena con `.ainvoke()` y traduce cualquier falla a una excepción propia. |

### Decisiones de diseño

**Embeddings locales.** Anthropic no ofrece embeddings, así que el LLM y los embeddings son de proveedores distintos. Se eligió un modelo local para no depender de otra API key ni pagar por cada fragmento indexado. Lo que importa es que indexar y consultar usen el mismo modelo, no que sea del mismo proveedor que el LLM.

**El modelo de embeddings queda registrado en la base.** La colección guarda en su metadata el nombre del modelo con el que se indexó. Antes de consultar, `abrir_para_consulta` lo compara con el actual y, si no coinciden, falla con `EmbeddingsNoCoincidenError` en lugar de devolver resultados al azar.

**Un modelo de embeddings que acepte 512 tokens.** Muchos modelos populares (`all-MiniLM-L6-v2`, `paraphrase-multilingual-MiniLM-L12-v2`) cortan en 128 o 256 tokens: con fragmentos de 500 tokens, el final de cada fragmento quedaría afuera del embedding sin ningún aviso. `multilingual-e5-small` acepta 512.

**Los tokens se cuentan con el tokenizer del modelo de embeddings.** "500 tokens" depende de quién cuente: el mismo texto da cantidades distintas con el tokenizer de OpenAI y con el de este modelo. Se mide con el del modelo de embeddings, que es el que tiene el límite.

**Los 500 tokens se verifican sobre el fragmento ya unido.** El splitter decide el tamaño sumando los tokens de cada pedazo por separado, pero los tokens no se suman exactamente: el texto unido puede quedar unos tokens por encima. Después de partir, `partir_documento` cuenta cada fragmento entero y, si alguno se pasa, vuelve a partir ese documento con un tamaño objetivo menor.

**Indexación atómica.** La ingesta arma la base nueva en una colección temporal y recién al final reemplaza a la anterior. Si algo falla a mitad de camino (sin conexión para bajar el modelo, Ctrl-C), la base anterior queda intacta y nunca queda una base a medio indexar que una corrida posterior tome por completa.

**Rutas ancladas al repositorio.** `data/` y `vectorstore/` se resuelven desde la raíz del repo, no desde la carpeta actual. Para consultar, la base se abre en solo lectura y sin crear la carpeta: si no existe, el error lo dice, en vez de crear una base vacía en otro lugar.

**Chunking por estructura.** El splitter prueba los separadores de Markdown en orden (títulos, párrafos, líneas, palabras) y solo baja de nivel si el pedazo no entra. Con los documentos de ejemplo, cada fragmento termina siendo una o varias secciones enteras. El solapamiento de 50 tokens solo aparece cuando un corte cae dentro de un párrafo: si el corte cae entre secciones, no hay nada que repetir.

**`PydanticOutputParser` con el `stop_reason` revisado antes.** El parser genera las instrucciones de formato del prompt a partir de `RespuestaRAG` y después valida el JSON. Antes de parsear, `verificar_fin` descarta respuestas cortadas por el límite de tokens o negativas del modelo.

**Las referencias se verifican, no se confían.** La cadena conserva los documentos recuperados hasta el final, y `validar_referencias` comprueba que cada fragmento citado esté entre ellos. Una respuesta sin referencias, o con una referencia a un fragmento que no se recuperó, se rechaza con `RespuestaInvalidaError`: es la forma típica de una alucinación.

**El docstring de la clase no viaja al prompt.** Pydantic usa el docstring de cada clase como `description` del esquema, y ese esquema va dentro de las instrucciones de formato. Los docstrings están escritos para quien lee el código, así que se quitan del esquema con `json_schema_extra`. Las `description` de los campos sí están escritas para el modelo y se conservan.

**"No lo sé" no es un error.** Es una respuesta válida con `encontrada=False`. En cambio, una base vacía o mal indexada sí es un error (`BaseNoIndexadaError`): sin documentos, todas las preguntas terminarían en "No lo sé." y el problema real quedaría oculto.

**Nada bloquea el event loop.** Cargar el modelo y abrir la base son operaciones bloqueantes y se hacen con `asyncio.to_thread`. La búsqueda del retriever, en su versión async, LangChain la corre en un hilo aparte.

**Errores propios.** Además de `ValueError` para una pregunta vacía, `get_rag_response` solo lanza subclases de `RAGError`:

| Excepción | Cuándo |
|---|---|
| `RAGConfigError` | Falta `ANTHROPIC_API_KEY` u otra configuración es inválida. Las tres siguientes son subclases |
| `BaseNoIndexadaError` | La base no existe o está vacía: hay que correr la ingesta |
| `EmbeddingsNoCoincidenError` | La base se indexó con otro modelo de embeddings: hay que reindexar |
| `RecursosNoDisponiblesError` | No se pudo cargar el modelo de embeddings (por ejemplo, la primera vez sin conexión) o abrir la base |
| `ModeloNegativaError` | El modelo se negó a responder |
| `RespuestaInvalidaError` | JSON mal formado, respuesta cortada, sin referencias o con referencias inventadas |
| `RAGProveedorError` | Falló la llamada a Anthropic después de los reintentos del SDK. Guarda la `LLMError` en `.error` |

## RAG híbrido en la nube con Pinecone

El código está en `pipelines/rag_hibrido/` y el dataset en `data/httpx-docs/`.

Es un **módulo de recuperación**: recibe una consulta y devuelve los 5 fragmentos más relevantes, combinando búsqueda léxica (BM25) y búsqueda semántica (vectores en Pinecone Serverless). Pinecone hace las dos cosas del lado de la nube: calcula los embeddings con su Inference API (`multilingual-e5-large`) y guarda y busca los vectores, con la misma `PINECONE_API_KEY`. No genera respuestas: lo que se mide es la calidad de lo que recupera, con Recall@5 y Precision@5.

El dataset combina dos formatos, 25 archivos en total (el origen y las licencias están en `data/httpx-docs/FUENTE.txt`):

- **Markdown:** la documentación oficial de [httpx](https://github.com/encode/httpx), 23 archivos con licencia BSD-3, fijada a un commit. Es documentación técnica real y está llena de nombres propios (`AsyncClient`, `MockTransport`, `HTTPStatusError`), justo el caso en que la búsqueda léxica complementa a la semántica.
- **PDF:** las especificaciones de los dos protocolos que implementa httpx, tal como las publica la RFC Editor: el [RFC 9112](https://www.rfc-editor.org/rfc/rfc9112.pdf) (HTTP/1.1, 46 páginas) y el [RFC 9113](https://www.rfc-editor.org/rfc/rfc9113.pdf) (HTTP/2, 78 páginas). En los PDF, cada fragmento guarda la página donde empieza.

### Cómo replicar el índice

1. **Cuenta y keys.** Creá una cuenta en [Pinecone](https://www.pinecone.io/) (el plan gratuito alcanza) y copiá la API key.
2. **Variables de entorno.** En el `.env` (partiendo de `.env.example`):

   ```
   PINECONE_API_KEY=...            # la key de Pinecone
   ANTHROPIC_API_KEY=...           # la key del LLM del proyecto
   INDEX_NAME=httpx-docs-e5-large  # minúsculas, números y guiones
   ```

3. **Dependencias.** `uv sync`. Los embeddings los calcula Pinecone, así que no se descarga ningún modelo: solo el tokenizer (unos pocos MB) para medir los fragmentos.
4. **Crear el índice.** Crea un índice serverless (AWS `us-east-1`, 1024 dimensiones, coseno) si no existe; si existe, verifica que sea compatible:

   ```bash
   uv run python -m pipelines.rag_hibrido.indice
   ```

5. **Cargar los documentos.** Fragmenta, calcula los embeddings y sube 274 fragmentos (113 de Markdown y 161 de los RFC) al namespace `httpx-docs`. También crea el índice si hiciera falta, así que el paso 4 es opcional:

   ```bash
   uv run python -m pipelines.rag_hibrido.ingesta
   uv run python -m pipelines.rag_hibrido.ingesta --reindexar   # vuelve a subir todo (si cambió el texto de un archivo)
   ```

6. **Consultar y evaluar.**

   ```bash
   uv run python -m pipelines.rag_hibrido.retriever "¿Cómo uso MockTransport en los tests?"
   uv run python -m pipelines.rag_hibrido.evaluate
   ```

Los tests no usan la red ni Pinecone: `uv run pytest tests/test_rag_hibrido.py -v`.

### Uso

```python
from pipelines.rag_hibrido.config import ConfigRAG
from pipelines.rag_hibrido.retriever import RAGSystem

rag = await RAGSystem.desde_config(ConfigRAG.from_env())
for doc in await rag.recuperar("¿Cómo activo HTTP/2 en un cliente?"):
    print(doc.metadata["id"], doc.metadata["seccion"])   # http2.md#1 HTTP/2 ...
    print(doc.page_content)                               # el texto del fragmento
```

### Evaluación

`golden_set.json` tiene 5 preguntas en español con el documento que tiene la respuesta. Se escribieron antes de correr la evaluación y no se ajustaron después. Para cada pregunta:

- **Recall@5**: 1 si algún fragmento del documento esperado está entre los 5 recuperados, 0 si no.
- **Precision@5**: proporción de los 5 fragmentos que vienen del documento esperado. "Útil" se aproxima como "viene del documento esperado".

`evaluate.py` evalúa el sistema híbrido y, por separado, cada una de sus dos búsquedas. Resultado real:

```
Forma de búsqueda             Recall@5   Precision@5
Híbrido (BM25 + semántico)        0.80          0.40
Solo BM25                         0.40          0.16
Solo semántico                    1.00          0.56
Máximo posible                    1.00          0.64
```

Cómo leerlo:

- **La búsqueda semántica sola es la mejor** con este golden set: encuentra el documento correcto en las 5 preguntas, y en 4 lo pone primero. Para la pregunta de `MockTransport`, sus 5 resultados son de `transports.md`.
- **El híbrido encuentra el documento correcto en 4 de las 5 preguntas**, y en esas 4 lo pone primero.
- **"Máximo posible" no es 1.00 en precisión.** Tres de los documentos esperados tienen solo 2 fragmentos: aunque el recuperador fuera perfecto, 3 de los 5 lugares serían de otros documentos. El techo promedio es 0.64, no 1.
- **BM25 solo es el más débil** porque las preguntas están en español y la documentación en inglés: solo coinciden los términos técnicos. Acierta las preguntas de `MockTransport` y de `requests`, y falla las otras tres. La de HTTP/2 la acertaba antes de sumar los RFC: ahora hay 106 fragmentos del RFC 9113 que dicen "HTTP/2" en cada párrafo, y `http2.md` queda tapado. La búsqueda semántica, con un modelo multilingüe, cruza el idioma y distingue "cómo activarlo en httpx" de "cómo funciona el protocolo".
- **Con estas preguntas, la fusión perjudica.** En la pregunta de timeouts, `advanced/timeouts.md` estaba 3.º y 4.º en la búsqueda semántica pero no aparecía entre los 10 candidatos de BM25. RRF premia a los fragmentos que aparecen en las dos listas, aunque sea abajo, y `timeouts.md` quedó fuera del top-5. En ninguna de las 5 preguntas el híbrido supera a la búsqueda semántica sola.
- **Qué pasó al cambiar de modelo.** Con el modelo local `multilingual-e5-small` (384 dimensiones) el híbrido sacaba Recall 1.00 y Precision 0.40, y la búsqueda semántica sola, 1.00 y 0.44. Con `multilingual-e5-large` de Pinecone, la búsqueda semántica mejoró mucho (0.44 → 0.56) y BM25 quedó igual. Una búsqueda semántica más precisa deja menos lugar para que BM25 aporte, y más para que meta ruido. Sumar los RFC (de 113 a 274 fragmentos) no movió a la búsqueda semántica, bajó a BM25 solo (Recall 0.60 → 0.40) y dejó al híbrido casi igual (Precision 0.36 → 0.40).
- **Los pesos quedaron en 0.5/0.5 a propósito.** Bajar el peso de BM25 (por ejemplo a 0.3/0.7) tiene un argumento que no depende del benchmark: con preguntas en otro idioma que los documentos, BM25 es débil por diseño. Pero elegir el número mirando estas mismas 5 preguntas sería sobreajustar el sistema al examen. El paso siguiente es ampliar el golden set, idealmente con preguntas reales, y ajustar los pesos sobre ese set más grande.
- **La métrica a veces castiga respuestas buenas.** En la pregunta de timeouts el híbrido devolvió dos fragmentos de `exceptions.md`, que lista `ConnectTimeout`, la respuesta. Cuentan como inútiles porque no son del documento esperado.
- **El golden set sigue siendo de 5 preguntas, todas sobre httpx,** como pide la consigna. Para los RFC, la búsqueda se probó con una consulta aparte: "¿Cuál es el tamaño inicial de la ventana de control de flujo en HTTP/2?" trae 5 fragmentos del RFC 9113, y el 5.º, en la página 42, contiene la respuesta (65.535 octetos).

### Experimento: cortar los RFC por sección

El texto que sale de un PDF no tiene títulos de Markdown, así que el splitter corta los RFC por largo: casi todos los fragmentos quedan entre 480 y 500 tokens y cruzan de una sección a otra. Eso explica por qué a veces la `seccion` de un fragmento es la vecina. Se probó una alternativa antes de decidir si cambiar la ingesta.

**Cómo se probó.** Se comparó la ingesta actual (A) con una variante (B) que antepone `## ` a cada título de sección detectado en los RFC, para que el splitter corte ahí. Todo lo demás era igual: mismo splitter, mismos embeddings y los mismos 23 Markdown. B se subió a otro namespace del mismo índice, con un script aparte que no forma parte del repo. Además del golden set, se usaron 5 preguntas sobre los RFC, escritas antes de correr nada. Para cada una se fijó una frase del RFC que contiene la respuesta y aparece una sola vez (por ejemplo, "window size of 65,535 octets"). Acertar quiere decir que algún fragmento del top-5 contiene esa frase.

**Fragmentos de los RFC**

| | A: por largo (actual) | B: por sección |
|---|---|---|
| Fragmentos | 161 | 210 |
| Tokens promedio | 488 | 360 |
| De menos de 200 tokens | 1 | 41 |
| Empiezan en un título | 4 de 161 | 127 de 210 |

**Resultados**

| | A | B |
|---|---|---|
| Preguntas sobre los RFC, híbrido (Recall@5) | 0.80 | 0.80 |
| Preguntas sobre los RFC, solo semántico (Recall@5) | 0.60 | 1.00 |
| Sección correcta en el fragmento con la respuesta (híbrido) | 1 de 4 | 4 de 4 |
| Golden set, híbrido (Recall@5 / Precision@5) | 0.80 / 0.40 | 0.80 / 0.32 |
| Golden set, solo semántico (Recall@5 / Precision@5) | 1.00 / 0.56 | 1.00 / 0.56 |

**Qué se decidió y por qué.** Cortar por sección arregla la metadata: la sección del fragmento con la respuesta pasa de acertar 1 de 4 veces a acertar siempre. También ayuda a la búsqueda semántica sola, que encuentra las 5 respuestas de los RFC en lugar de 3. Pero el sistema que se evalúa es el híbrido, y ahí no mejora: empata en los RFC y la precisión del golden set baja de 0.40 a 0.32 (2 fragmentos útiles menos sobre 25), probablemente porque los 49 fragmentos extra de los RFC compiten con la documentación de httpx. Además, la página, que es el metadato que pide la consigna, ya era correcta en las dos variantes.

Por eso **la ingesta se quedó con el corte por largo**. Con 5 preguntas por grupo, una diferencia de uno o dos puestos está cerca del ruido, así que la conclusión firme es solo la de la metadata. El cambio conviene retomarlo si el sistema pasa a generar respuestas que citen la sección, o si se usa solo la búsqueda semántica. En ese caso, conviene juntar antes las secciones cortas (las 41 de menos de 200 tokens) y medir con un golden set más grande.

### Componentes

| Componente | Dónde | Qué hace |
|---|---|---|
| Configuración | `config.py` → `ConfigRAG` | Lee y valida `PINECONE_API_KEY`, `ANTHROPIC_API_KEY`, `INDEX_NAME` y `PINECONE_NAMESPACE`. Las keys son `SecretStr`. |
| Setup | `indice.py` → `asegurar_indice()` | Crea el índice serverless si no existe y verifica dimensión, métrica y modelo de embeddings (guardado como tag del índice). |
| Embeddings | `embeddings.py` → `PineconeEmbeddings` | Adaptador entre la Inference API de Pinecone (`multilingual-e5-large`, 1024 dimensiones) y la interfaz `Embeddings` de LangChain. Distingue preguntas (`query`) de fragmentos (`passage`). |
| Ingesta | `ingesta.py` → `indexar()` | Lee Markdown y PDF (`pypdf`), limpia los PDF, los parte con `RecursiveCharacterTextSplitter` (el del RAG local, 500 tokens), descarta fragmentos sin texto, calcula embeddings y hace upsert en lotes de 100. |
| Metadata | `ingesta.py` → `armar_metadata()` | `texto`, `fuente`, `pagina` (en los PDF), `seccion`, `categoria` (`rfc`/`avanzado`/`general`), `fragmento` y `tokens`. |
| Búsqueda semántica | `retriever.py` → `PineconeRetriever` | Retriever de LangChain sobre el SDK nativo de Pinecone. |
| Búsqueda léxica | `retriever.py` → `crear_bm25()` | `BM25Retriever` sobre el corpus leído de Pinecone, con un tokenizador que normaliza mayúsculas y puntuación. |
| Recuperador híbrido | `retriever.py` → `RAGSystem` | `EnsembleRetriever` con pesos 0.5/0.5 y Reciprocal Rank Fusion. 10 candidatos por búsqueda, devuelve el top-5. |
| Evaluación | `evaluate.py` | Recall@5, Precision@5 y el techo de precisión, para el híbrido y cada búsqueda por separado. |

### Decisiones de diseño

**Embeddings de Pinecone, de 1024 dimensiones.** Anthropic no ofrece embeddings y no hay key de OpenAI (la dimensión 1536 de la consigna es la de `text-embedding-3-small`). Se usa la Inference API de Pinecone con `multilingual-e5-large`: no suma otra key ni otra dependencia externa, porque el sistema ya depende de Pinecone, y ninguna máquina tiene que descargar ni cargar un modelo. Es multilingüe (preguntas en español, documentación en inglés) y usa el mismo tokenizer que el modelo del RAG local.

**La dimensión se mide, no se escribe.** Se pide el embedding de un texto de prueba y se cuenta su largo. El setup frena si el índice existente tiene otra dimensión: el error típico de subir vectores a un índice creado para otro modelo. Por eso el índice actual se llama `httpx-docs-e5-large`: el anterior, de 384 dimensiones, no puede cambiar.

**El texto nunca se corta en silencio.** El modelo acepta hasta 507 tokens por texto. Los fragmentos tienen como máximo 500, medidos con su tokenizer, y los embeddings se piden con `truncate="NONE"`: si alguno se pasara, Pinecone devuelve un error en vez de cortar el final.

**El modelo queda registrado en el índice.** Dos modelos distintos pueden tener la misma dimensión. Por eso el índice se crea con el tag `modelo_embeddings` y el setup y el recuperador lo comparan con el modelo actual.

**El texto va en la metadata.** Un vector solo no se puede leer. Guardando el texto junto al vector, una consulta a Pinecone devuelve todo lo necesario, sin una segunda consulta a otra base. Pinecone permite hasta 40 KB de metadata por vector; un fragmento de 500 tokens ocupa unos 2 KB.

**Página y sección.** Cada fragmento guarda el título de la sección donde empieza; los de PDF guardan además la página. En Markdown no hay páginas, y Pinecone no acepta valores nulos en la metadata, así que ahí el campo `pagina` no se incluye. Las secciones de Markdown salen de los títulos `#`, ignorando los comentarios de los bloques de código; las de los RFC, de líneas como "5.2. Flow Control".

**Un PDF es un solo texto, no un documento por página.** Así un párrafo que cruza de una página a la siguiente no queda partido en dos fragmentos. Para no perder la página, se guarda dónde empieza cada una y cada fragmento toma la página donde empieza.

**Los PDF se limpian antes de fragmentar.** Se quitan el encabezado y el pie que el RFC repite en cada página ("RFC 9113 HTTP/2 June 2022", "Standards Track Page 20") y el índice de contenidos, que aparecía en casi cualquier búsqueda porque nombra todos los temas. Y se normaliza el texto (NFKC): el PDF usa ligaduras como "ﬁ", y sin normalizar BM25 no encontraría "specified".

**La posición de cada fragmento se recalcula.** El splitter de LangChain calcula dónde empieza cada fragmento restando el solapamiento como si fueran caracteres, pero el nuestro se mide en tokens. Cuando dos fragmentos se solapan, deja la posición en -1, y con -1 la página y la sección salían mal (le pasaba a la mitad de los fragmentos de los PDF y a 7 de Markdown). `recalcular_inicios()` busca cada fragmento a partir del anterior.

**Límite conocido: el orden de extracción del PDF.** `pypdf` no siempre extrae el texto en el orden visual de la página. En la página 42 del RFC 9113 entrega el final de la sección 6.9.3 antes que la 6.9.2, así que un fragmento puede quedar etiquetado con la sección vecina. La página siempre es correcta.

**Chunks de 500 tokens.** La consigna sugiere entre 500 y 800, y el modelo de embeddings acepta hasta 507 (contando el prefijo y los tokens especiales que agrega Pinecone). Se usa el máximo que entra.

**Namespace propio.** La documentación vive en el namespace `httpx-docs`. El mismo índice puede guardar otros conjuntos de documentos sin que se mezclen en las búsquedas.

**SDK nativo en vez de `PineconeVectorStore`.** `langchain-pinecone` exige `pinecone<8` (el proyecto usa la 10) e instala `langchain-openai`. `PineconeRetriever` hereda de `BaseRetriever`, lo que alcanza para meterlo en el `EnsembleRetriever`.

**El corpus de BM25 sale de Pinecone.** `RAGSystem` lista los ids del namespace y trae su metadata. Así las dos búsquedas trabajan sobre exactamente los mismos fragmentos e ids, y el `EnsembleRetriever` puede detectar cuándo el mismo fragmento vino de las dos.

**`BM25Retriever` viene de `langchain-community`,** que se está discontinuando. Es el único paquete que lo tiene y la consigna lo pide; el aviso de deprecación se silencia solo en ese import.

**Reintentos del SDK.** El cliente de Pinecone se crea con `RetryConfig` (espera exponencial ante 429 y 5xx) y timeout. Un lote de upsert que falla igual no lanza excepción, así que se revisa la respuesta y se lanza `IngestaIncompletaError`.

**La ingesta no repite trabajo, y se repara sola.** Antes de subir, fragmenta los documentos para saber cuántos vectores debería haber. Si el namespace tiene exactamente esa cantidad, no hace nada. Si tiene otra (por ejemplo, una ingesta anterior falló y dejó solo algunos lotes), vuelve a subir todo para completarlo: alcanza con correrla de nuevo. `--reindexar` fuerza la subida aunque la cantidad coincida, para cuando cambió el texto de un archivo.

**Reemplazar sin dejar el namespace vacío.** No se usa `delete_all`. Primero se suben todos los vectores (los ids son estables, así que los existentes se reemplazan) y después se borran solo los ids viejos que ya no corresponden a ningún fragmento. En Pinecone serverless las escrituras se aplican de forma asíncrona: un borrado total aplicado tarde podría llevarse vectores recién subidos. Como los ids que se borran nunca son los que se subieron, el orden deja de importar.

**Consistencia eventual.** Las estadísticas y el listado de ids de Pinecone tardan unos segundos en reflejar una escritura. `RAGSystem` verifica que el corpus de BM25 no venga vacío y avisa si su tamaño no coincide con las estadísticas.

**`ANTHROPIC_API_KEY` se valida pero no se usa.** La consigna la pide en el `.env`, y esta entrega solo recupera. Queda lista para el paso de generación.

**Errores propios.** Todos heredan de `RAGHibridoError`:

| Excepción | Cuándo |
|---|---|
| `IndiceIncompatibleError` | El índice existe con otra dimensión, métrica o modelo de embeddings |
| `IndiceInexistenteError` | No hay ningún índice con ese `INDEX_NAME` |
| `IndiceNoListoError` | El índice existe pero Pinecone no lo marca como listo |
| `NamespaceVacioError` | No se corrió la ingesta, o Pinecone todavía no muestra los vectores recién subidos |
| `IngestaIncompletaError` | Algún lote del upsert no se cargó ni con los reintentos. Volver a correr la ingesta completa el namespace |
| `PineconeNoDisponibleError` | Falló Pinecone después de los reintentos. Guarda la excepción original como causa |

## Agente ReAct con memoria persistente

El código está en `pipelines/agente/`.

Es un agente que responde preguntas sobre los clientes y pedidos de una distribuidora ficticia. A diferencia de los pipelines anteriores, que siguen un camino fijo, el agente **decide solo** qué herramienta usar, con qué argumentos y cuántas veces, hasta tener los datos para responder (ciclo **ReAct**: razonar, actuar, observar). La conversación se guarda en **SQLite** por `thread_id`, así que el agente recuerda lo hablado aunque el proceso se reinicie.

```
START -> agente --(tools_condition)--> tools -> agente -> ... -> END
                \-- sin tool_calls ------------------------------> END
```

### Cómo correr

```bash
uv sync                      # instala las dependencias (incluye langgraph-checkpoint-sqlite)
cp .env.example .env         # completar ANTHROPIC_API_KEY
uv run pytest tests/test_agente.py -v    # tests: no usan la red ni la API
```

El demo tiene dos modos:

```bash
# Escenario de ejemplo: 4 conversaciones; regenera pipelines/agente/trazas/
uv run python -m pipelines.agente.demo

# Una pregunta en un hilo. Cada comando es un proceso nuevo: el segundo recuerda
# al primero porque el estado está en checkpoints/agente.sqlite.
uv run python -m pipelines.agente.demo --thread mi-sesion "¿Cuántos pedidos tuvo el cliente 102 y cuál fue el total?"
uv run python -m pipelines.agente.demo --thread mi-sesion "¿y el último?"

# Con otro thread_id, el agente no sabe de qué cliente le hablás
uv run python -m pipelines.agente.demo --thread otra-sesion "¿y el último?"
```

Usa Anthropic a través de `ChatAnthropic`, con los mismos `Settings` que los otros pipelines: solo hace falta `ANTHROPIC_API_KEY`. La base de checkpoints (`checkpoints/agente.sqlite`) está en `.gitignore`; se puede cambiar con `--db`.

### El escenario de ejemplo

| Conversación | Qué prueba | Llamadas a herramientas |
|---|---|---|
| "¿Cuántos pedidos tuvo el cliente 102 y cuál fue el total?" y después "¿Y el último?" | El ejemplo de la consigna, y memoria del hilo: "¿Y el último?" solo se entiende recordando el turno anterior | 1 y 1 |
| "¿Cuántos pedidos tuvo el cliente Distribuidora Norte y cuál fue el total?" | Razonamiento multi-paso: nombre → id → pedidos | 2 |
| "¿Cuánto gastó Pérez en total?" y después "El de Rosario." | Hay dos Pérez: el agente pide una aclaración en vez de elegir uno | 1 y 1 |
| "¿Cuántos pedidos tiene Ferretería Tornillo?" | La búsqueda falla, el agente reintenta con otra palabra y el cliente no tiene pedidos | 3 |

### Traza de ejemplo

La traza de una corrida real está en `pipelines/agente/trazas/`: `traza_ejemplo.json` con los pasos estructurados y `traza_ejemplo.log` con el log de la corrida. El demo solo reemplaza esos archivos si el escenario termina bien: una corrida fallida (por ejemplo, sin API key) no pisa la traza guardada. Antes de cada herramienta, el agente escribe en una frase qué va a buscar y por qué (lo pide el mensaje de sistema), y la traza lo muestra como "El agente razona". Así se ve el ejemplo de la consigna (es lo que el demo imprime por la salida estándar):

```
Usuario: "¿Cuántos pedidos tuvo el cliente 102 y cuál fue el total?"
→ El agente razona: Voy a buscar el resumen de pedidos del cliente 102 para saber cuántos tuvo y el total gastado.
→ El agente decide usar la herramienta: buscar_pedidos(cliente_id=102)
→ La herramienta buscar_pedidos devuelve: {"cliente_id": 102, "cliente": "Distribuidora Norte", "pedidos": 3, "total": 14500, "ids_pedidos": [1003, 1005, 1008], "ultimo_pedido_id": 1008}
→ El agente no pide más herramientas → responde.
Respuesta: "El cliente 102 (Distribuidora Norte) hizo **3 pedidos** (1003, 1005 y 1008) y en total gastó **$14.500**."

Usuario: "¿Y el último?"
→ El agente razona: Busco el detalle del último pedido de Distribuidora Norte, el 1008.
→ El agente decide usar la herramienta: detalle_pedido(pedido_id=1008)
→ La herramienta detalle_pedido devuelve: {"pedido_id": 1008, "cliente_id": 102, "fecha": "2026-11-20", "monto": 4500, "estado": "en camino", "productos": ["Caja de tornillos x500", "Mechas para metal x10"]}
→ El agente no pide más herramientas → responde.
Respuesta: "El último pedido de Distribuidora Norte es el **1008**: ..."
```

El razonamiento multi-paso, cuando el usuario da el nombre y no el número:

```
Usuario: "¿Cuántos pedidos tuvo el cliente Distribuidora Norte y cuál fue el total?"
→ El agente razona: Necesito el número de cliente de Distribuidora Norte para buscar sus pedidos.
→ El agente decide usar la herramienta: buscar_cliente(nombre="Distribuidora Norte")
→ La herramienta buscar_cliente devuelve: {"encontrados": 1, "clientes": [{"cliente_id": 102, "nombre": "Distribuidora Norte", "ciudad": "Salta"}]}
→ El agente razona: Ya tengo el cliente_id (102). Ahora busco el resumen de sus pedidos para obtener la cantidad y el total.
→ El agente decide usar la herramienta: buscar_pedidos(cliente_id=102)
→ La herramienta buscar_pedidos devuelve: {"cliente_id": 102, ..., "pedidos": 3, "total": 14500, ...}
→ El agente no pide más herramientas → responde.
Respuesta: "Distribuidora Norte (Salta) tuvo **3 pedidos** y el total es de **$14.500**. ..."
```

Y el reintento después de un error:

```
Usuario: "¿Cuántos pedidos tiene Ferretería Tornillo?"
→ El agente razona: Necesito el número de cliente de Ferretería Tornillo para buscar sus pedidos.
→ El agente decide usar la herramienta: buscar_cliente(nombre="Ferretería Tornillo")
→ La herramienta buscar_cliente devuelve: {"encontrados": 0, "error": "No hay ningún cliente cuyo nombre contenga 'Ferretería Tornillo'.", "sugerencia": "Buscá de nuevo con una sola palabra distintiva del nombre. ..."}
→ El agente razona: No hubo coincidencias; pruebo con la palabra distintiva "Tornillo".
→ El agente decide usar la herramienta: buscar_cliente(nombre="Tornillo")
→ La herramienta buscar_cliente devuelve: {"encontrados": 1, "clientes": [{"cliente_id": 104, "nombre": "Ferretería El Tornillo", "ciudad": "Mendoza"}]}
→ El agente razona: Encontré a Ferretería El Tornillo (id 104); busco sus pedidos.
→ El agente decide usar la herramienta: buscar_pedidos(cliente_id=104)
→ La herramienta buscar_pedidos devuelve: {"cliente_id": 104, ..., "pedidos": 0, "total": 0, "aviso": "El cliente no tiene pedidos registrados."}
→ El agente no pide más herramientas → responde.
Respuesta: "**Ferretería El Tornillo** (Mendoza, cliente n.º 104) **no tiene pedidos registrados.** ..."
```

### Uso

```python
from pathlib import Path
from pipelines.agente.grafo import agente_persistente, crear_modelo, preguntar

async with agente_persistente(crear_modelo(), Path("checkpoints/agente.sqlite")) as agente:
    respuesta = await preguntar(agente, "¿Cuántos pedidos tuvo el cliente 102?", thread_id="sesion-1")
    print(respuesta.texto, respuesta.llamadas_a_herramientas)
```

### Componentes

| Componente | Dónde | Qué hace |
|---|---|---|
| Herramientas | `herramientas.py` | Tres corrutinas con `@tool(parse_docstring=True)` que consultan la base simulada. El docstring dice cuándo usar cada una y qué hacer con cada error; la sección `Args` describe cada parámetro en el esquema que recibe el modelo. |
| Estado | `grafo.py` → `EstadoAgente` | Hereda de `MessagesState`: `messages` con el reducer `add_messages`, que acumula los mensajes de cada nodo. |
| Grafo | `grafo.py` → `crear_agente()` | Nodo `agente` (el modelo con `bind_tools`), nodo `tools` (`ToolNode`), arista condicional `tools_condition` y la arista `tools -> agente` que cierra el ciclo. |
| Persistencia | `grafo.py` → `agente_persistente()` | Compila el grafo con un `AsyncSqliteSaver` sobre un archivo SQLite. |
| Ejecución | `grafo.py` → `preguntar()` | Repara el hilo si quedó cortado, invoca con `thread_id` y `recursion_limit=10`, registra cada paso ReAct en el log y traduce los errores a excepciones propias. |
| Traza | `traza.py` | Convierte los mensajes de un turno en pasos `usuario` / `decision` / `observacion` / `respuesta` (JSON) o en el texto de arriba. |

### Decisiones de diseño

**Sin `if/else` propios para elegir herramientas.** El modelo decide leyendo los docstrings, y `tools_condition` solo mira si el último mensaje pide herramientas. Cuando el agente no usaba la herramienta esperada, el arreglo estaba en el docstring, no en el grafo.

**Los errores de negocio son datos, no excepciones.** Un cliente inexistente, un nombre ambiguo o un cliente sin pedidos vuelven al modelo como un resultado con `error` o `aviso` y una `sugerencia` de cómo seguir. Así el agente reintenta con otro enfoque o pide una aclaración. Si el modelo pasa un argumento de tipo incorrecto, `ToolNode` le devuelve el error de validación y el modelo corrige. Cualquier otra excepción es un bug y se propaga.

**`AsyncSqliteSaver` y no `SqliteSaver`.** Son la misma persistencia en SQLite. La variante async es la que corresponde dentro de un event loop: la síncrona bloquearía el loop en cada lectura y escritura del checkpoint.

**`recursion_limit=10`.** Cada vuelta del ciclo son dos pasos (`agente` y `tools`), así que alcanza para 4 rondas de herramientas y la respuesta. Si se alcanza, `preguntar` lanza `AgenteSinConclusionError` y deja en el hilo un cierre del asistente. Si ese cierre falla (por ejemplo, la base está bloqueada), se loguea y la excepción que recibe quien llama sigue siendo `AgenteSinConclusionError`.

**Un hilo cortado se repara al empezar el turno siguiente.** El checkpoint se guarda después de cada nodo. Si el turno se corta entre `agente` y `tools` (el `recursion_limit` con un límite impar, un Ctrl+C, una cancelación o una herramienta que lanza una excepción), el historial termina en una llamada a herramienta sin resultado. La API de Anthropic rechazaría cualquier pregunta siguiente en ese hilo, porque cada `tool_use` exige su `tool_result`. Por eso `preguntar` revisa el hilo antes de empezar y agrega un resultado "cancelado" por cada llamada pendiente. Revisar al principio cubre todas las causas, incluso un proceso que murió sin poder limpiar.

**El razonamiento queda escrito.** Por defecto, Claude pide una herramienta sin escribir nada antes, y la traza mostraba la decisión pero no el porqué. Una regla del mensaje de sistema le pide una frase breve antes de cada herramienta ("Necesito el número de cliente de Distribuidora Norte para buscar sus pedidos."). Ese texto viaja en el mismo `AIMessage` que el pedido de herramienta, y `traza.py` lo muestra como "El agente razona". No cambia qué herramientas usa: solo hace visible el razonamiento.

**Al modelo le llega un historial acotado.** El checkpoint guarda la conversación completa (no se borra nada), pero al modelo se le envían solo los últimos 40 mensajes (`trim_messages`), cortando siempre en una pregunta del usuario para no separar una llamada de su resultado. El mensaje de sistema se antepone en cada llamada y no se guarda en el estado.

**`add_messages` y no `operator.add`.** La guía sugiere `operator.add`; `MessagesState` usa `add_messages`, que además de concatenar reemplaza un mensaje si llega otro con el mismo id, en vez de duplicarlo.

**El SDK queda dentro de `llm_client/providers/`.** El modelo se crea con `crear_chat_anthropic_desde_entorno()` y los errores del SDK se traducen con `traducir_error_anthropic()`. `pipelines/agente` no importa nada de `anthropic` (lo verifica un test).

**Logs sin el contenido de los mensajes.** CLAUDE.md prohíbe loguear el contenido completo de los mensajes, y los argumentos de las herramientas (que copian texto del usuario) y sus resultados también lo son. El log registra solo la forma de cada paso: `buscar_cliente(nombre)`, `devuelve claves [encontrados, error, sugerencia] (con error)` y el largo de la pregunta y la respuesta. El contenido completo queda en la traza JSON, que es un archivo que se genera a propósito.

**Errores propios.** `preguntar` solo lanza subclases de `AgenteError`. Cualquier otra excepción es un bug y se propaga tal cual, también en el demo:

| Excepción | Cuándo |
|---|---|
| `PreguntaVaciaError` | La pregunta está vacía. También es `ValueError` |
| `AgenteConfigError` | Falta `ANTHROPIC_API_KEY` u otra configuración es inválida |
| `AgenteSinConclusionError` | Se alcanzó el `recursion_limit` sin respuesta. El hilo queda válido para seguir |
| `AgenteProveedorError` | Falló la llamada a Anthropic después de los reintentos del SDK. Guarda la `LLMError` en `.error` |

## Orquestador multi-agente

El código está en `pipelines/orquestador/`.

Es un prototipo de **Orquestador Multi-Agente de Análisis e Investigación**. Procesa consultas sobre la plataforma ficticia Lumen que necesitan dos especialidades distintas y una síntesis final. Un **supervisor** reparte el trabajo entre los especialistas, valida lo que entregan y decide cuándo la tarea está completa:

- **Investigador** (`agents/research_agent.py`): busca reglas, umbrales y procedimientos en la base vectorial ChromaDB del [sistema RAG local](#sistema-rag-local), con la herramienta `buscar_documentacion`, y los devuelve con su fuente.
- **Analista** (`agents/analyst_agent.py`): procesa esos datos con `calcular` (expresiones aritméticas) y `evaluar_umbral` (si un valor supera un umbral y por cuánto).
- **Síntesis** (`sintesis.py`): redacta la respuesta final a partir de los aportes.

Para la [API de producción](#api-de-producción-y-monitoreo) se sumó un tercer especialista, el **operador** (`agents/operator_agent.py`), que ejecuta acciones con efectos secundarios: hoy, el rollback de un servicio. Su acción pasa siempre por el nodo `aprobacion_humana` (`aprobacion.py`), que pausa el grafo con `interrupt()` hasta que un humano la apruebe o la rechace. El supervisor solo delega en él si el usuario pidió ejecutar la acción y los otros especialistas confirmaron que corresponde.

### Diagrama del grafo

Generado con `diagrama_mermaid()` (`graph.get_graph().draw_mermaid()`); un test verifica que este diagrama coincida con el grafo real. Las flechas punteadas son la arista condicional del supervisor.

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	supervisor(supervisor)
	investigador(investigador)
	analista(analista)
	operador(operador)
	aprobacion_humana(aprobacion_humana)
	sintesis(sintesis)
	__end__([<p>__end__</p>]):::last
	__start__ --> supervisor;
	analista --> supervisor;
	aprobacion_humana --> supervisor;
	investigador --> supervisor;
	operador --> aprobacion_humana;
	supervisor -.-> analista;
	supervisor -.-> investigador;
	supervisor -.-> operador;
	supervisor -.-> sintesis;
	sintesis --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```

### Cómo correr

```bash
uv sync
cp .env.example .env                          # completar ANTHROPIC_API_KEY
uv run python -m pipelines.rag.ingesta        # una sola vez: indexa data/ en vectorstore/
uv run pytest tests/test_orquestador_multiagente.py -v   # tests: no usan la red ni la API
```

```bash
# Consulta de ejemplo: métricas de un canary contra los criterios de rollback
uv run python -m pipelines.orquestador.demo

# Una consulta propia
uv run python -m pipelines.orquestador.demo "¿Qué severidad tiene una caída de 12 puntos en la aprobación de pagos y en cuánto tiempo hay que reconocer la alerta?"
```

El demo imprime el flujo de delegación paso a paso (cada decisión del supervisor con su evaluación e instrucción, y cada aporte con las herramientas que usó) y después la respuesta final.

### Notebook de demo

[`pipelines/orquestador/demo_delegacion.ipynb`](pipelines/orquestador/demo_delegacion.ipynb) muestra el flujo de delegación con las salidas de una corrida real ya guardadas, así que se puede leer en GitHub sin ejecutarlo:

1. El diagrama del grafo (`draw_mermaid_png`) y los campos del estado con sus reducers.
2. La consulta de ejemplo seguida en vivo con `astream`: cada decisión del supervisor y cada aporte, a medida que terminan.
3. Las tablas de quién aportó qué (agente, ronda, herramientas) y de las decisiones del supervisor, y la respuesta final.
4. La condición de parada: el mismo grafo con `max_decisiones=1`. El supervisor delega una vez, la decisión siguiente es forzada y la síntesis avisa que la respuesta quedó sin validar.

Para volver a ejecutarlo, abrilo en VS Code con el kernel del `.venv` del proyecto (`uv sync` instala `ipykernel`), o desde la terminal:

```bash
uv run --with nbconvert jupyter nbconvert --to notebook --execute --inplace pipelines/orquestador/demo_delegacion.ipynb
```

Cada ejecución hace llamadas reales a la API de Anthropic. El diagrama se renderiza con el servicio externo mermaid.ink (solo recibe la estructura del grafo); si no está disponible, el notebook muestra el diagrama en texto Mermaid.

### Por qué una topología jerárquica

La consulta de ejemplo no se resuelve con un camino fijo: hay que **buscar** los criterios de rollback en la documentación y después **calcular** si las métricas del usuario los cumplen. Además, cualquiera de los dos pasos puede salir mal y haber que repetirlo. Se eligió un supervisor central en vez de otras topologías por tres motivos:

- **Frente a una cadena fija** (investigador → analista → fin): la cadena no puede volver atrás. El supervisor puede pedir un refinamiento si un aporte no cumple la rúbrica, o terminar antes si la consulta no necesita a los dos especialistas.
- **Frente a una red de agentes que se hablan entre sí**: con un solo punto de control, cada decisión queda registrada en un lugar (`decisiones`), la condición de parada es una sola y no hay ciclos entre especialistas difíciles de cortar.
- **Especialistas simples y acotados**: cada uno tiene su prompt y sus herramientas, y no necesita saber que existe el otro. Agregar un tercer especialista es sumar un nodo y una opción al `Literal`.

### Ejemplo de una corrida real

Consulta: *"Estamos desplegando una versión nueva de servicio-pagos y está en la etapa canary al 5% hace 12 minutos. Sus métricas: tasa de errores 1,3%, latencia p99 de 720 ms y tasa de aprobación de pagos de 94,6%, contra 97,1% de la versión anterior. ¿Tenemos que hacer rollback según la política? ¿Qué criterios se cumplen y por cuánto se pasa o no cada métrica de su umbral?"*

Salida del demo, con los aportes abreviados:

```
[1] supervisor → investigador
    Evaluación: No hay aportes todavía: faltan los umbrales y criterios de rollback de la política de despliegues para la etapa canary, con su fuente.
    Instrucción: Buscá en la política de despliegues de Lumen los criterios de rollback durante la etapa canary al 5%. Necesito los umbrales exactos con su fuente para: tasa de errores, latencia p99 y caída de la tasa de aprobación de pagos [...]
[2] investigador (ronda 1)
    usa buscar_documentacion(consulta="criterios de rollback del despliegue canary 5% tasa de errores latencia p99 tasa de aprobación de pagos")
    usa buscar_documentacion(consulta="duración mínima de observación del canary antes de ampliar el despliegue")
    Aporte:
    - Basta con un criterio: rollback inmediato si se cumple alguna condición durante más de 5 minutos [politica-despliegues.md#2].
    - Tasa de errores: supera el 1% [politica-despliegues.md#2].
    - Latencia p99: supera los 800 milisegundos [politica-despliegues.md#2].
    - Tasa de aprobación de pagos: cae más de 2 puntos respecto de la versión anterior [politica-despliegues.md#2]. [...]
[3] supervisor → analista
    Evaluación: El investigador documentó con fuente los umbrales [...]. Falta que el analista compare cada métrica contra su umbral y calcule los márgenes.
    Instrucción: Canary al 5% de servicio-pagos, en curso hace 12 min. Métricas: errores 1,3%, latencia p99 720 ms, aprobación 94,6% (versión anterior 97,1%).
    Umbrales documentados [politica-despliegues.md#2]: [...] errores >1%, p99 >800 ms, aprobación cae más de 2 puntos [...]
[4] analista (ronda 1)
    usa calcular(expresion="97.1 - 94.6")
    usa evaluar_umbral(metrica="tasa de errores (%)", valor=1.3, operador=">", umbral=1)
    usa evaluar_umbral(metrica="latencia p99 (ms)", valor=720, operador=">", umbral=800)
    usa evaluar_umbral(metrica="caída de aprobación (puntos porcentuales)", valor=2.5, operador=">", umbral=2)
    Aporte:
    Corresponde rollback de servicio-pagos. Dos de las tres condiciones superan su umbral, y con una sola alcanza. [...]
[5] supervisor → FINALIZAR
    Evaluación: Se cumplen todos los criterios: el investigador documentó los umbrales con su fuente, el analista calculó con sus herramientas cada diferencia y comparación usando esos umbrales [...]
[6] sintesis → respuesta final

Recorrido: supervisor → investigador → supervisor → analista → supervisor → sintesis → fin (validada por el supervisor)
```

La respuesta final abre con *"Sí, según la política corresponde rollback inmediato de servicio-pagos"*. Sigue una tabla con las tres métricas: errores supera el umbral por 0,3 puntos, p99 queda 80 ms por debajo y la caída de aprobación de 2,5 puntos lo supera por 0,5. Después vienen el comando de rollback y los puntos que no se pueden confirmar con los datos, como que las métricas se hayan sostenido más de 5 minutos.

### Uso

```python
from pipelines.orquestador.agents.research_agent import crear_retriever_documentacion
from pipelines.orquestador.graph import crear_modelo, crear_orquestador, orquestar

orquestador = crear_orquestador(crear_modelo(), crear_retriever_documentacion())
resultado = await orquestar(orquestador, "¿Qué severidad tiene una caída de 12 puntos en la aprobación?")
print(resultado.respuesta)
print(resultado.recorrido)        # ["supervisor", "investigador", "supervisor", ..., "sintesis"]
print(resultado.contribuciones)   # quién aportó qué, con qué instrucción y herramientas
```

### Componentes

| Componente | Dónde | Qué hace |
|---|---|---|
| Estado | `state.py` → `EstadoOrquestador` | Hereda de `MessagesState`. `contribuciones` y `decisiones` se acumulan (`operator.add`); `siguiente` e `instruccion` guardan la última decisión; `tarea_completa` y `limite_alcanzado` dicen cómo terminó el ciclo. |
| Investigador | `agents/research_agent.py` | Agente ReAct (`create_agent`) con `buscar_documentacion`, que consulta el retriever de ChromaDB del RAG local y devuelve cada fragmento con su fuente (`archivo#número`). |
| Analista | `agents/analyst_agent.py` | Agente ReAct con `calcular` (evalúa el AST de la expresión: solo números y operadores, sin `eval`) y `evaluar_umbral`. |
| Ejecución de especialistas | `agents/especialista.py` | Le pasa al especialista la instrucción y el contexto mínimo, y convierte su resultado en una `Contribucion` firmada. Si no converge en 12 pasos, o si su respuesta se cortó por el límite de tokens, el aporte sale marcado como incompleto. |
| Supervisor | `supervisor.py` | Pide al modelo una `DecisionSupervisor` (`evaluacion`, `siguiente`, `instruccion`) con salida estructurada nativa (`method="json_schema"`). Su prompt tiene la rúbrica de validación. |
| Operador | `agents/operator_agent.py` | Convierte la instrucción del supervisor en una `AccionPropuesta` (servicio y motivo) con salida estructurada. No ejecuta nada. |
| Aprobación humana | `aprobacion.py` | Pausa con `interrupt()` mostrando la acción exacta. Al reanudar, si se aprobó llama a `ejecutar_rollback` (simulado) y deja el resultado como aporte del operador. |
| Síntesis | `sintesis.py` | Redacta la respuesta final solo con los aportes y la agrega a `messages`, firmada como `sintesis`. |
| Grafo | `graph.py` → `crear_orquestador()` | `StateGraph` con los seis nodos, la arista condicional `rutear` (retorno `Literal["investigador", "analista", "operador", "sintesis"]`) y las aristas fijas de vuelta al supervisor. Se compila con un checkpointer (en memoria por defecto, Redis en la API). |
| Ejecución | `graph.py` → `orquestar()` y `reanudar()` | Corren el grafo con un `thread_id`, arman el resultado desde el checkpoint (con la aprobación pendiente, si quedó una pausa) y traducen los errores a excepciones propias. |

### Decisiones de diseño

**El estado registra quién aportó qué.** Cada aporte es una `Contribucion` con el agente, la ronda, la instrucción que recibió, las herramientas que usó (con sus argumentos), el resultado y si está completo. Un refinamiento agrega un aporte nuevo en vez de pisar el anterior, así el historial completo queda disponible para el supervisor, la síntesis y el demo.

**Validación con una rúbrica en el prompt del supervisor.** Para elegir `FINALIZAR`, el supervisor tiene que verificar cuatro criterios: *cobertura* (cada pregunta de la consulta tiene un aporte que la responde), *fuentes* (cada regla la aportó el investigador con su fuente), *cálculos* (cada número derivado salió de una herramienta del analista, con los umbrales documentados) y *coherencia* (sin contradicciones). Si un criterio falla, manda a refinar al especialista que corresponde y le dice qué falta. Como evidencia, el supervisor ve en cada aporte las herramientas usadas: un analista que "calculó de cabeza" no tiene llamadas a `calcular` ni a `evaluar_umbral`.

**Condición de parada doble contra el "supervisor infinito".** El contador es el largo de `decisiones`. El supervisor tiene 6 decisiones por consulta (el flujo normal usa 3) y en cada turno ve cuántas le quedan. Cuando se agotan, el código finaliza **sin consultar al modelo**, marca `limite_alcanzado` y la síntesis avisa que la respuesta puede estar incompleta. Además, el grafo compilado lleva un `recursion_limit` como red de seguridad, calculado a partir de su `max_decisiones` (`limite_de_pasos()`): un techo fijo cortaría antes que el contador a un supervisor configurado con más decisiones. Cada especialista tiene también su propio techo de pasos.

**Contexto mínimo para cada especialista.** Los especialistas no reciben el historial del sistema. El investigador recibe solo la instrucción del supervisor. El analista recibe la instrucción y los aportes completos del investigador, pero no sus propios aportes rechazados ni las evaluaciones del supervisor. Por eso el prompt del supervisor exige instrucciones autocontenidas, con los datos de la consulta que el especialista necesite. Su ida y vuelta interno con las herramientas tampoco entra al estado compartido: queda resumido en su `Contribucion`. Así `messages` guarda solo la consulta y la respuesta final.

**Cómo se manejan los conflictos entre agentes.** Las reglas están en el prompt del supervisor:

- *El analista usa un umbral distinto del documentado*: manda la documentación. El supervisor le pide al analista que recalcule con el valor que citó el investigador.
- *El investigador trae datos contradictorios o incompletos*: el supervisor le pide que los aclare con otra búsqueda antes de pasarle nada al analista.
- *Un dato no aparece ni después de un refinamiento*: el supervisor no insiste. Finaliza y la síntesis lo informa como faltante, en vez de inventarlo.
- *Un especialista no converge o su respuesta se cortó por el límite de tokens*: su aporte queda marcado como `INCOMPLETO` y el supervisor decide si reintenta con otra instrucción o cierra. Si la que se corta es la respuesta final, se entrega con una nota que avisa que puede estar incompleta.
- *La base vectorial falla durante la búsqueda* (por ejemplo, el archivo quedó bloqueado): `buscar_documentacion` lo devuelve como un error con sugerencia, en vez de lanzar la excepción. El investigador lo informa y la síntesis lo reporta como faltante.

En la corrida de ejemplo pasó algo parecido. La política dice "cae más de 2 puntos", sin aclarar si son puntos porcentuales. El investigador lo marcó como ambigüedad, el supervisor le indicó al analista que asumiera puntos porcentuales y la síntesis lo informó entre los puntos sin confirmar.

**Herramientas acotadas por rol.** El investigador no puede calcular y el analista no puede buscar. Así la rúbrica es verificable: un umbral solo puede venir del investigador y un cálculo solo del analista. `calcular` evalúa el árbol sintáctico de la expresión y rechaza todo lo que no sea un número o un operador aritmético (nombres, llamadas, atributos). Así se evita ejecutar código arbitrario sin usar `eval`. También rechaza los resultados complejos, como `(-8) ** 0.5`.

**La síntesis es un nodo aparte.** El supervisor coordina y valida; no redacta. Separar la síntesis mantiene su prompt corto y da un único lugar donde se escribe la respuesta, que además avisa si el ciclo se cortó por el límite.

**`create_agent` y no `create_react_agent`.** La guía sugiere `langgraph.prebuilt.create_react_agent`, que está deprecado desde LangGraph 1.0 y emite un warning. Su reemplazo es `langchain.agents.create_agent`, que arma el mismo ciclo modelo → herramientas → modelo.

**Salida estructurada con `json_schema`.** El método por defecto de `with_structured_output` fuerza una llamada a herramienta, y los modelos actuales de Anthropic no lo soportan (LangChain lo advierte). Con `method="json_schema"`, la API restringe la respuesta al esquema de `DecisionSupervisor`. El esquema usa un `Literal` para `siguiente`, así el modelo no puede inventar un nodo. Un validador exige `instruccion` cuando se delega; si falta, se lanza `DecisionInvalidaError` en vez de mandar a un especialista sin tarea.

**Reutiliza piezas del proyecto.** El investigador consulta la misma base y el mismo retriever del RAG local (mismo modelo de embeddings y la misma verificación de que la base esté indexada con él). El modelo se crea con `crear_chat_anthropic_desde_entorno()` y los errores del SDK se traducen con `traducir_error_anthropic()`. `pipelines/orquestador` no importa nada de `anthropic` (lo verifica un test).

**Logs sin el contenido de los mensajes.** El log registra solo la forma de cada paso: a quién delega el supervisor, el largo de cada instrucción y aporte, y qué herramientas usó cada especialista. El contenido completo queda en el `ResultadoOrquestador` y en la salida del demo.

**Errores propios.** `orquestar` solo lanza subclases de `OrquestadorError`. Cualquier otra excepción es un bug y se propaga tal cual:

| Excepción | Cuándo |
|---|---|
| `ConsultaVaciaError` | La consulta está vacía. También es `ValueError` |
| `OrquestadorConfigError` | Falta `ANTHROPIC_API_KEY`, la base vectorial no está indexada o no se pudo cargar el modelo de embeddings |
| `DecisionInvalidaError` | El supervisor devolvió una decisión que no cumple el esquema (por ejemplo, delegó sin instrucción) |
| `OrquestadorSinConclusionError` | Se alcanzó el `recursion_limit` del grafo. No debería pasar: el contador de decisiones corta antes |
| `OrquestadorProveedorError` | Falló la llamada a Anthropic después de los reintentos del SDK. Guarda la `LLMError` en `.error` |
| `SinAprobacionPendienteError` | Se llamó a `reanudar` sobre un hilo que no está pausado esperando aprobación |
| `AprobacionInvalidaError` | La reanudación trajo una respuesta que no cumple `RespuestaAprobacion`. También es `ValueError` |

## API de producción y monitoreo

El código está en `app/`.

Expone el [orquestador multi-agente](#orquestador-multi-agente) como una API REST asíncrona con FastAPI:

- **Endpoints asíncronos.** `POST /tasks` no ejecuta el agente: crea el job, lo encola y responde `202` con el `job_id` al instante. Un worker lo procesa en segundo plano.
- **Estado en Redis.** Ahí viven el estado de cada job, la cola de trabajo y los checkpoints de LangGraph (`AsyncRedisSaver`).
- **Observabilidad.** Cada ejecución manda sus trazas a Arize Phoenix: cada nodo, cada herramienta y cada llamada a Claude, con tokens, latencia y costo.
- **Human-in-the-loop.** El rollback es una acción con efectos secundarios: el grafo se pausa antes de ejecutarlo y espera `POST /tasks/{id}/approve`.

```
cliente ──POST /tasks──> API ──LPUSH──> Redis (job + cola) <──BRPOP── worker ──> orquestador
        <──202 job_id──                                                   │  checkpoints en Redis
cliente ──GET /tasks/{id}──> API ──GET──> Redis                           └──> trazas a Phoenix
```

### Cómo levantarlo

Necesita Redis con los módulos de búsqueda y JSON (Redis 8 los trae), Phoenix y la base vectorial del RAG local.

```bash
# 1. Redis 8 (Homebrew; la fórmula incluye los módulos)
brew install redis && brew services start redis
redis-cli MODULE LIST | grep -E "search|ReJSON"    # deben aparecer los dos

# 2. Phoenix local, en otra terminal (interfaz en http://localhost:6006)
uvx --python 3.12 --from arize-phoenix phoenix serve

# 3. Dependencias, variables de entorno y la base vectorial
uv sync
cp .env.example .env                                # completar ANTHROPIC_API_KEY
uv run python -m pipelines.rag.ingesta              # una sola vez

# 4. La API, con el worker embebido (WORKER_EMBEBIDO=true, por defecto)
uv run uvicorn app.main:app --port 8000
```

Como alternativa a los pasos 1 y 2, `docker compose up -d` levanta Redis 8 y Phoenix en contenedores.

Para correr el worker como **proceso aparte**, poné `WORKER_EMBEBIDO=false` en el `.env` y levantalo en otra terminal con `uv run python -m app.worker`. Se pueden levantar varios workers: la cola y los checkpoints están en Redis.

Con pip en lugar de uv: `pip install -r requirements.txt`. El archivo se genera desde `uv.lock` con `uv export --format requirements-txt --no-hashes --no-dev --no-emit-project -o requirements.txt`.

### Endpoints

| Método y ruta | Qué hace | Respuestas |
|---|---|---|
| `POST /tasks` | Crea el job con `{"consulta": "..."}` y lo encola | `202` con `job_id`, `estado` y `url_estado`; `422` si la consulta está vacía o supera 4000 caracteres |
| `GET /tasks/{job_id}` | Estado del job y, al terminar, `resultado` (respuesta, recorrido, decisiones y contribuciones) o `error` | `200`; `404` si no existe |
| `POST /tasks/{job_id}/approve` | Decisión humana `{"aprobado": true/false, "comentario": "..."}` sobre la acción pendiente | `202`; `404`; `409` si el job no espera aprobación o ya se aprobó |
| `GET /health` | Si Redis responde | `200` o `503` |

La documentación interactiva queda en `http://localhost:8000/docs`; la raíz `http://localhost:8000/` redirige ahí.

Estados de un job: `PENDING` → `RUNNING` → `COMPLETED` o `FAILED`. Si el equipo llega a una acción crítica, pasa por `WAITING_APPROVAL` y, después del `approve`, vuelve a `PENDING` y `RUNNING` hasta terminar.

### Ejemplo con aprobación humana

```bash
# 1. Una consulta que pide ejecutar la acción
curl -s -X POST localhost:8000/tasks -H 'Content-Type: application/json' \
  -d '{"consulta": "El canary de servicio-pagos al 5% lleva 12 minutos con tasa de errores de 1,3% y aprobación de 94,6% contra 97,1% de la versión anterior. Si la política indica rollback, ejecutalo."}'
# -> {"job_id": "eb1afb8e-...", "estado": "PENDING", "url_estado": "/tasks/eb1afb8e-..."}

# 2. Consultar hasta que quede en WAITING_APPROVAL: aprobacion_pendiente trae la acción exacta
curl -s localhost:8000/tasks/eb1afb8e-...
# -> "estado": "WAITING_APPROVAL",
#    "aprobacion_pendiente": {"tipo": "aprobacion_requerida",
#      "accion": {"tipo": "rollback", "servicio": "servicio-pagos", "motivo": "<por qué corresponde, según la política y los cálculos>"}, ...}

# 3. Aprobar (o rechazar con "aprobado": false)
curl -s -X POST localhost:8000/tasks/eb1afb8e-.../approve -H 'Content-Type: application/json' \
  -d '{"aprobado": true, "comentario": "Aprobado por guardia primaria."}'
# -> {"job_id": "eb1afb8e-...", "estado": "PENDING", "aprobado": true}

# 4. El worker reanuda desde el checkpoint en Redis y termina
curl -s localhost:8000/tasks/eb1afb8e-...
# -> "estado": "COMPLETED", recorrido: supervisor -> investigador -> supervisor -> analista -> supervisor
#    -> operador -> aprobacion_humana -> supervisor -> sintesis
```

En esa corrida real, el supervisor primero confirmó con el investigador y el analista que correspondía el rollback, y recién después delegó en el operador. Una segunda aprobación sobre el mismo job devolvió `409`.

### Prueba de carga y métricas

Con la API y Phoenix levantados:

```bash
uv run python scripts/prueba_carga.py
```

Manda 5 consultas distintas a la vez (sin pedir acciones, para que ningún job quede esperando aprobación), espera a que terminen y muestra la latencia de punta a punta de cada una. Resultado de una corrida real:

```
job_id                                 estado            segundos
f0af2545-2964-4151-8339-660fc5f663db   COMPLETED             44.3
26d0e976-d744-472f-ac6c-d1bc357e7696   COMPLETED             35.2
536e39d4-6132-4db6-b854-6920b2e389f6   COMPLETED             33.2
85a2c2b3-1f7a-46c8-91fb-8660cb34c306   COMPLETED             43.3
3d0011fb-e9ef-49e1-bee4-1b013949c0ba   COMPLETED             31.2

5 peticiones concurrentes en 44.3 s
Latencia de punta a punta: p50 35.2 s · p95 44.3 s
```

Los 5 jobs corrieron en paralelo: el total (44,3 s) es lo que tardó el más lento, no la suma.

Phoenix calculó, para esa misma corrida (proyecto `orquestador-lumen`):

| Métrica | Valor |
|---|---|
| Trazas | 5 (una por job) |
| Tokens | 161.309 (142.757 de entrada y 18.552 de salida) |
| Costo total | USD 0,94 (0,57 de entrada y 0,37 de salida) |
| Costo por ejecución | USD 0,19 en promedio |
| Latencia p50 / p95 | 34,9 s / 43,7 s |

Phoenix calcula el costo solo, a partir de los tokens y del modelo (`claude-opus-5-5`). Conviene revisar en su configuración de modelos que el precio que aplica coincida con el vigente de Anthropic. Las capturas del dashboard están en [`screenshots/`](screenshots/).

**Lectura del dashboard.** Dónde se van los tokens, por nodo del grafo:

| Nodo | Tokens | Llamadas al modelo |
|---|---|---|
| investigador | 53.524 (33%) | 11 |
| supervisor | 51.726 (32%) | 15 |
| analista | 39.570 (25%) | 12 |
| sintesis | 16.489 (10%) | 5 |

- **El investigador es el que más tokens consume.** Cada búsqueda devuelve 4 fragmentos de documentación, que vuelven a entrar al modelo en la llamada siguiente.
- **El supervisor le sigue de cerca** aunque escribe poco: decide 3 veces por consulta, y cada vez relee la consulta y todos los aportes. Casi todos sus tokens son de entrada.
- **La latencia se concentra en los especialistas.** El investigador tarda unos 21 s por job y el analista unos 17 s; son agentes ReAct con varias llamadas al modelo en serie. Cada decisión del supervisor tarda entre 2 y 5 s, y la síntesis unos 7 s.
- **Las trazas de cada job se agrupan en una sesión.** El `session.id` es el `job_id`, así que una consulta pausada para aprobación humana aparece con sus dos trazas: la que se pausa y la que reanuda.

### Configuración

Variables nuevas en `.env.example`, además de las del modelo:

| Variable | Por defecto | Qué controla |
|---|---|---|
| `REDIS_URL` | `redis://localhost:6379/0` | Redis para jobs, cola y checkpoints |
| `WORKER_EMBEBIDO` | `true` | Si la API corre el worker en su propio proceso |
| `WORKER_CONCURRENCIA` | `5` | Jobs simultáneos por worker |
| `JOB_TTL_SEGUNDOS` | `604800` (7 días) | Cuánto viven en Redis los jobs y sus checkpoints |
| `PHOENIX_HABILITADO` | `true` | Si se envían trazas |
| `PHOENIX_COLLECTOR_ENDPOINT` | `http://localhost:6006/v1/traces` | Dónde recibe trazas Phoenix |
| `PHOENIX_PROJECT_NAME` | `orquestador-lumen` | Proyecto de Phoenix donde quedan las trazas |

### Decisiones de diseño

**Una cola en Redis, no `BackgroundTasks` de FastAPI.** `BackgroundTasks` corre la tarea dentro del proceso de la API: si se reinicia, el trabajo se pierde. Con una lista de Redis (`LPUSH`/`BRPOP`), la API solo encola, y el worker puede ser el mismo proceso o uno aparte, sin cambiar código. El job se guarda y se encola en una sola transacción, para que no quede un job en `PENDING` que nadie va a procesar.

**El worker nunca deja a un cliente esperando para siempre.** Cualquier excepción durante la ejecución pasa el job a `FAILED`. Si es un error esperable del agente (`OrquestadorError`), el mensaje se guarda en `error`. Si es un bug, el detalle va al log y el cliente recibe solo `Error interno (TipoDeError)`, sin datos internos.

**Concurrencia acotada.** El worker procesa hasta `WORKER_CONCURRENCIA` jobs a la vez con un semáforo. El semáforo se toma **antes** de sacar un mensaje de la cola: si está lleno, los mensajes esperan en Redis, donde otro worker podría tomarlos, en vez de acumularse en memoria.

**Nada bloquea el event loop.** Los endpoints usan el cliente async de Redis, el orquestador es async de punta a punta, y lo bloqueante (cargar el modelo de embeddings y abrir ChromaDB) se hace una vez al arrancar, con `asyncio.to_thread`.

**La pausa vive en el checkpointer, no en el proceso.** `interrupt()` guarda el estado del grafo en Redis con el `job_id` como `thread_id`. La reanudación puede hacerla cualquier worker, incluso después de un reinicio: lo verifica un test de integración contra el Redis real, que pausa con un orquestador y reanuda con otro.

**El humano aprueba la acción exacta.** El operador no es un agente ReAct: propone la acción con salida estructurada y no la ejecuta. El nodo de aprobación ejecuta exactamente esa acción. Si el modelo pudiera llamar a la herramienta por su cuenta, los argumentos ejecutados podrían diferir de los aprobados.

**Una aprobación, una sola reanudación.** `POST /approve` toma un candado en Redis (`SET NX`). Si llegan dos aprobaciones a la vez, solo una reanuda el grafo y la otra recibe `409`. El worker libera el candado cuando el grafo vuelve a pausarse.

**El recorrido vive en el estado del grafo.** Cada nodo agrega su nombre a `recorrido` al terminar, así el resultado final de un job pausado y reanudado muestra el recorrido completo, aunque cada mitad la haya corrido un proceso distinto.

**Todo en Redis vence.** Jobs y checkpoints tienen el mismo TTL (`JOB_TTL_SEGUNDOS`), para que Redis no crezca sin límite y no queden checkpoints huérfanos.

**Apagado ordenado.** El worker como proceso aparte atiende SIGTERM (el que mandan `docker stop` y los gestores de procesos) y Ctrl+C: deja de tomar mensajes y espera a que terminen los jobs en curso. Con el worker embebido, lo mismo pasa al apagar la API.

**Observabilidad en dos capas.** `LangChainInstrumentor` de OpenInference instrumenta todo LangChain y LangGraph, sin tocar el orquestador: nodos, agentes, herramientas y llamadas a Claude con sus tokens. Encima, el worker envuelve cada job en un span propio (`job.ejecutar` o `job.reanudar`) con el `job_id` como sesión. Phoenix corre local y las trazas no salen de la máquina. Las trazas incluyen el contenido de las consultas, pero no las API keys (se verificó sobre las trazas de la prueba de carga).

**Python 3.12, compatible con 3.11.** La consigna pide Python 3.12+. El proyecto se desarrolla con 3.12 (`.python-version`) y mantiene la compatibilidad con 3.11 que exige el resto del repo; los tests corren con las dos versiones.

**Limitación conocida.** Si un worker muere de golpe (por ejemplo, `kill -9` o un corte de luz) con jobs en curso, esos jobs quedan en `RUNNING`: el mensaje ya salió de la cola. Resolverlo requiere una cola confiable (por ejemplo, `BLMOVE` a una lista de "en proceso" y un reaper que reencole los vencidos), que queda fuera del alcance de esta etapa.
