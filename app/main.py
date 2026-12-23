"""API REST (FastAPI) del orquestador multi-agente.

Endpoints:

- ``POST /tasks``: recibe una consulta, crea el job, lo encola y responde
  ``202`` con el ``job_id`` al instante. No ejecuta el agente.
- ``GET /tasks/{job_id}``: estado del job (``PENDING``, ``RUNNING``,
  ``WAITING_APPROVAL``, ``COMPLETED`` o ``FAILED``) y, al terminar, el
  resultado o el error.
- ``POST /tasks/{job_id}/approve``: decisión humana sobre una acción
  crítica pendiente (ver ``hitl.py``).
- ``GET /health``: si Redis responde.
- ``GET /``: redirige a ``/docs``, la documentación interactiva.

Todos los endpoints son ``async`` y solo hablan con Redis mediante el
cliente async: ninguno bloquea el event loop. El trabajo pesado (el
orquestador, que tarda decenas de segundos) lo hace el worker.

Uso::

    uv run uvicorn app.main:app
"""

import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, status
from fastapi.responses import JSONResponse, RedirectResponse
from pydantic import BaseModel, Field, field_validator
from redis.asyncio import Redis
from redis.exceptions import RedisError

from app.config import ConfigAPI
from app.hitl import Repositorio, router as router_hitl
from app.jobs import EstadoJob, Job, RepositorioJobs
from app.observability import configurar_observabilidad
from app.worker import configurar_logging, worker_desde_config

logger = logging.getLogger(__name__)

MAX_LARGO_CONSULTA = 4000
"""Largo máximo de una consulta. Evita requests enormes que solo gastarían tokens."""


class NuevaTarea(BaseModel):
    """Cuerpo de ``POST /tasks``."""

    consulta: str = Field(min_length=1, max_length=MAX_LARGO_CONSULTA)

    @field_validator("consulta")
    @classmethod
    def _no_vacia(cls, valor: str) -> str:
        """Una consulta de solo espacios no tiene nada que procesar."""
        if not valor.strip():
            raise ValueError("La consulta no puede estar vacía")
        return valor.strip()


class TareaEncolada(BaseModel):
    """Respuesta de ``POST /tasks``: el id con el que consultar el estado."""

    job_id: str
    estado: EstadoJob
    url_estado: str


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Recursos de la app: configuración, observabilidad, Redis y, si corresponde, el worker.

    Todo se crea al arrancar y se cierra al apagar, en orden inverso. Si el
    worker está embebido, al apagar se le pide que se detenga y se esperan
    los jobs en curso.
    """
    load_dotenv()
    configurar_logging()
    config = ConfigAPI.from_env()
    observabilidad = configurar_observabilidad(config)
    redis = Redis.from_url(config.redis_url, decode_responses=True)
    app.state.repositorio = RepositorioJobs(redis, config.ttl_jobs_segundos)
    app.state.redis = redis
    async with AsyncExitStack() as pila:
        pila.push_async_callback(redis.aclose)
        if observabilidad is not None:
            pila.callback(observabilidad.cerrar)
        if config.worker_embebido:
            worker = await pila.enter_async_context(
                worker_desde_config(config, app.state.repositorio, observabilidad)
            )
            detener = asyncio.Event()
            tarea = asyncio.create_task(worker.correr(detener))

            async def detener_worker() -> None:
                """Pide al worker que pare y espera los jobs en curso."""
                detener.set()
                await tarea

            pila.push_async_callback(detener_worker)
        else:
            logger.info("Worker no embebido: levantá 'python -m app.worker' aparte")
        yield


app = FastAPI(
    title="Orquestador multi-agente Lumen",
    description="Consultas asíncronas al orquestador, con estado en Redis y aprobación humana.",
    lifespan=lifespan,
)
app.include_router(router_hitl)


@app.post("/tasks", status_code=status.HTTP_202_ACCEPTED, tags=["tareas"])
async def crear_tarea(tarea: NuevaTarea, repositorio: Repositorio) -> TareaEncolada:
    """Crea el job, lo encola y responde enseguida con su ``job_id``."""
    job = await repositorio.crear(tarea.consulta)
    logger.info("Job %s encolado (%d caracteres)", job.job_id, len(tarea.consulta))
    return TareaEncolada(job_id=job.job_id, estado=job.estado, url_estado=f"/tasks/{job.job_id}")


@app.get("/tasks/{job_id}", responses={404: {"description": "El job no existe"}}, tags=["tareas"])
async def consultar_tarea(job_id: str, repositorio: Repositorio) -> Job:
    """Devuelve el estado del job y, si terminó, su resultado o su error."""
    job = await repositorio.obtener(job_id)
    if job is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "El job no existe")
    return job


@app.get("/health", tags=["operación"])
async def salud() -> JSONResponse:
    """Responde 200 si Redis contesta y 503 si no."""
    try:
        await app.state.redis.ping()
    except RedisError:
        return JSONResponse({"redis": "no disponible"}, status_code=status.HTTP_503_SERVICE_UNAVAILABLE)
    return JSONResponse({"redis": "ok"})


@app.get("/", include_in_schema=False)
async def raiz() -> RedirectResponse:
    """Redirige a ``/docs``: la API no tiene página propia y así el navegador no muestra un 404."""
    return RedirectResponse(url="/docs")
