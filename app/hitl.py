"""Human-in-the-loop en la API: el endpoint que aprueba o rechaza una acción crítica.

El nodo que pausa el grafo es ``aprobacion_humana``
(``pipelines/orquestador/aprobacion.py``): llama a ``interrupt()`` antes de
ejecutar el rollback, y el worker deja el job en ``WAITING_APPROVAL`` con la
acción exacta en ``aprobacion_pendiente`` (visible en ``GET /tasks/{id}``).

Este módulo es la otra mitad: ``POST /tasks/{id}/approve`` recibe la
decisión humana y encola la reanudación. No ejecuta el grafo acá, por la
misma razón que ``POST /tasks``: la API no se bloquea; el worker reanuda el
grafo desde su checkpoint en Redis.
"""

import logging
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel

from app.jobs import EstadoJob, MensajeCola, RepositorioJobs
from pipelines.orquestador.aprobacion import RespuestaAprobacion

logger = logging.getLogger(__name__)

router = APIRouter(tags=["human-in-the-loop"])


def obtener_repositorio(request: Request) -> RepositorioJobs:
    """Dependencia de FastAPI: el repositorio de jobs que creó el ``lifespan`` de la app."""
    repositorio: RepositorioJobs = request.app.state.repositorio
    return repositorio


Repositorio = Annotated[RepositorioJobs, Depends(obtener_repositorio)]
"""Atajo para pedir el repositorio en un endpoint (los tests lo reemplazan)."""


class AprobacionRecibida(BaseModel):
    """Respuesta de ``POST /tasks/{id}/approve``: la reanudación quedó encolada."""

    job_id: str
    estado: EstadoJob
    aprobado: bool


@router.post(
    "/tasks/{job_id}/approve",
    status_code=status.HTTP_202_ACCEPTED,
    responses={404: {"description": "El job no existe"}, 409: {"description": "El job no espera aprobación"}},
)
async def aprobar(job_id: str, respuesta: RespuestaAprobacion, repositorio: Repositorio) -> AprobacionRecibida:
    """Registra la decisión humana sobre la acción pendiente y encola la reanudación.

    Responde 409 si el job no está en ``WAITING_APPROVAL`` o si otra
    aprobación ya se tomó (el candado de Redis evita reanudar dos veces).
    """
    job = await repositorio.obtener(job_id)
    if job is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "El job no existe")
    if job.estado != "WAITING_APPROVAL":
        raise HTTPException(status.HTTP_409_CONFLICT, f"El job no espera aprobación (estado {job.estado})")
    if not await repositorio.reclamar_aprobacion(job_id):
        raise HTTPException(status.HTTP_409_CONFLICT, "La aprobación de este job ya se registró")

    job = await repositorio.actualizar(job, "PENDING", resultado=job.resultado)
    await repositorio.encolar(MensajeCola(tipo="reanudar", job_id=job_id, respuesta=respuesta))
    logger.info("Job %s: acción %s, reanudación encolada", job_id, "aprobada" if respuesta.aprobado else "rechazada")
    return AprobacionRecibida(job_id=job_id, estado=job.estado, aprobado=respuesta.aprobado)
