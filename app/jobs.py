"""Estado de los jobs y cola de trabajo, persistidos en Redis.

Cada consulta que llega a la API es un **job**. Su ciclo de vida::

    PENDING -> RUNNING -> COMPLETED
                      \\-> FAILED              (cualquier excepción del agente)
                      \\-> WAITING_APPROVAL -> PENDING -> RUNNING -> ...
                                             (POST /tasks/{id}/approve)

Por qué Redis y no memoria del proceso: el estado sobrevive a un reinicio de
la API, y la API y el worker pueden ser procesos distintos. Lo mismo vale
para la cola: es una lista de Redis (``LPUSH`` para encolar, ``BRPOP`` para
consumir), así la API solo encola y responde, y el worker trabaja aparte.

Claves (todas con TTL, para que Redis no crezca sin límite):

- ``{prefijo}job:{id}``: el job serializado como JSON.
- ``{prefijo}job:{id}:aprobacion``: "candado" de la aprobación en curso; el
  primer ``approve`` lo toma y los repetidos reciben 409.
- ``{prefijo}cola``: la cola de mensajes para el worker.

El estado del grafo (los checkpoints de LangGraph) no está acá: lo guarda
``AsyncRedisSaver`` con el ``job_id`` como ``thread_id`` (ver ``graph.py``).
"""

import uuid
from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel
from redis.asyncio import Redis

from pipelines.orquestador.aprobacion import RespuestaAprobacion

EstadoJob = Literal["PENDING", "RUNNING", "WAITING_APPROVAL", "COMPLETED", "FAILED"]
"""Estados de un job (ver el docstring del módulo)."""

ESTADOS_FINALES: frozenset[EstadoJob] = frozenset({"COMPLETED", "FAILED"})
"""Estados en los que un job ya no cambia: el cliente puede dejar de consultar."""


def _ahora() -> str:
    """Fecha y hora actual en UTC, en ISO 8601."""
    return datetime.now(UTC).isoformat(timespec="milliseconds")


class Job(BaseModel):
    """Un job tal como se guarda en Redis y se devuelve en ``GET /tasks/{id}``.

    ``resultado`` es el ``ResultadoOrquestador`` serializado: la respuesta,
    el recorrido y quién aportó qué. ``aprobacion_pendiente`` trae la acción
    a aprobar cuando el job está en ``WAITING_APPROVAL``.
    """

    job_id: str
    estado: EstadoJob
    consulta: str
    creado_en: str
    actualizado_en: str
    resultado: dict[str, object] | None = None
    aprobacion_pendiente: dict[str, object] | None = None
    error: str | None = None


class MensajeCola(BaseModel):
    """Un mensaje para el worker: ejecutar un job nuevo o reanudar uno pausado."""

    tipo: Literal["ejecutar", "reanudar"]
    job_id: str
    respuesta: RespuestaAprobacion | None = None


class RepositorioJobs:
    """Lee y escribe jobs y mensajes de la cola en Redis.

    Usa el cliente async de ``redis``: ninguna operación bloquea el event
    loop de la API ni del worker.
    """

    def __init__(self, redis: Redis, ttl_segundos: int, prefijo: str = "") -> None:
        """Recibe el cliente ya creado (uno falso en los tests) y el TTL de las claves.

        ``prefijo`` separa las claves, por ejemplo las de un test de
        integración de las de uso real.
        """
        self._redis: Redis = redis
        self._ttl: int = ttl_segundos
        self._prefijo: str = prefijo

    def _clave_job(self, job_id: str) -> str:
        """Clave del job en Redis."""
        return f"{self._prefijo}job:{job_id}"

    def _clave_aprobacion(self, job_id: str) -> str:
        """Clave del candado de la aprobación en curso del job."""
        return f"{self._prefijo}job:{job_id}:aprobacion"

    @property
    def clave_cola(self) -> str:
        """Clave de la lista que hace de cola de trabajo."""
        return f"{self._prefijo}cola"

    async def crear(self, consulta: str) -> Job:
        """Crea el job en ``PENDING`` y lo encola para el worker, en una sola transacción.

        La transacción (``MULTI``/``EXEC``) evita un job guardado pero nunca
        encolado, que quedaría en ``PENDING`` para siempre.
        """
        ahora = _ahora()
        job = Job(job_id=str(uuid.uuid4()), estado="PENDING", consulta=consulta, creado_en=ahora, actualizado_en=ahora)
        mensaje = MensajeCola(tipo="ejecutar", job_id=job.job_id)
        async with self._redis.pipeline(transaction=True) as tx:
            tx.set(self._clave_job(job.job_id), job.model_dump_json(), ex=self._ttl)
            tx.lpush(self.clave_cola, mensaje.model_dump_json())
            await tx.execute()
        return job

    async def obtener(self, job_id: str) -> Job | None:
        """Devuelve el job, o ``None`` si no existe (o ya venció su TTL)."""
        crudo = await self._redis.get(self._clave_job(job_id))
        return Job.model_validate_json(crudo) if crudo is not None else None

    async def actualizar(
        self,
        job: Job,
        estado: EstadoJob,
        *,
        resultado: dict[str, object] | None = None,
        aprobacion_pendiente: dict[str, object] | None = None,
        error: str | None = None,
    ) -> Job:
        """Guarda el job con su nuevo estado y devuelve la versión guardada.

        Los campos que no se pasan quedan en ``None``: cada estado guarda
        solo lo que le corresponde (por ejemplo, un job que se reanuda ya no
        tiene aprobación pendiente).
        """
        nuevo = job.model_copy(
            update={
                "estado": estado,
                "actualizado_en": _ahora(),
                "resultado": resultado,
                "aprobacion_pendiente": aprobacion_pendiente,
                "error": error,
            }
        )
        await self._redis.set(self._clave_job(job.job_id), nuevo.model_dump_json(), ex=self._ttl)
        return nuevo

    async def reclamar_aprobacion(self, job_id: str) -> bool:
        """Toma el candado de la aprobación en curso; ``False`` si otro ya la tomó.

        ``SET NX`` es atómico: si llegan dos ``approve`` a la vez, solo uno
        reanuda el grafo.
        """
        return bool(await self._redis.set(self._clave_aprobacion(job_id), "1", nx=True, ex=self._ttl))

    async def liberar_aprobacion(self, job_id: str) -> None:
        """Libera el candado, para que una pausa nueva del mismo job pueda aprobarse."""
        await self._redis.delete(self._clave_aprobacion(job_id))

    async def encolar(self, mensaje: MensajeCola) -> None:
        """Agrega un mensaje a la cola del worker."""
        await self._redis.lpush(self.clave_cola, mensaje.model_dump_json())

    async def desencolar(self, timeout_segundos: float) -> MensajeCola | None:
        """Espera el próximo mensaje hasta ``timeout_segundos``; ``None`` si no llegó ninguno.

        ``BRPOP`` espera del lado de Redis sin bloquear el event loop. El
        timeout permite que el worker revise cada tanto si tiene que detenerse.
        """
        par = await self._redis.brpop([self.clave_cola], timeout=timeout_segundos)
        if par is None:
            return None
        _, crudo = par
        return MensajeCola.model_validate_json(crudo)
