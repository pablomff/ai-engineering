"""Worker: consume la cola de Redis y ejecuta los jobs en segundo plano.

Es lo que permite que la API no se bloquee: la API solo crea el job y lo
encola (milisegundos), y el worker ejecuta el orquestador (decenas de
segundos) y va actualizando el estado del job en Redis.

Puede correr de dos formas, con el mismo código:

- **Embebido** en la API (``WORKER_EMBEBIDO=true``, por defecto): un task
  asíncrono en el mismo event loop. Es lo más simple para desarrollo.
- **Proceso aparte**: ``uv run python -m app.worker``, con
  ``WORKER_EMBEBIDO=false`` en la API. Como la cola y los checkpoints están
  en Redis, se pueden levantar varios workers.

Manejo de errores: cualquier excepción del agente pasa el job a ``FAILED``
con un mensaje de error. Sin eso, el cliente quedaría consultando para
siempre un job en ``RUNNING``.
"""

import asyncio
import logging
import signal
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import asdict

from dotenv import load_dotenv
from redis.asyncio import Redis

from app.config import ConfigAPI
from app.graph import orquestador_con_redis
from app.jobs import Job, MensajeCola, RepositorioJobs
from app.observability import Observabilidad, configurar_observabilidad, registrar_salida, span_de_job
from pipelines.orquestador.agents.research_agent import crear_retriever_documentacion
from pipelines.orquestador.exceptions import OrquestadorConfigError, OrquestadorError
from pipelines.orquestador.graph import Orquestador, ResultadoOrquestador, crear_modelo, orquestar, reanudar

logger = logging.getLogger(__name__)

ESPERA_COLA_SEGUNDOS = 1.0
"""Cuánto espera ``BRPOP`` un mensaje antes de volver a revisar si hay que detenerse."""


class Worker:
    """Procesa los mensajes de la cola con un máximo de jobs simultáneos."""

    def __init__(
        self,
        repositorio: RepositorioJobs,
        orquestador: Orquestador,
        concurrencia: int,
        observabilidad: Observabilidad | None = None,
    ) -> None:
        """Recibe sus dependencias ya creadas, para que los tests usen versiones falsas."""
        self._repositorio: RepositorioJobs = repositorio
        self._orquestador: Orquestador = orquestador
        self._concurrencia: int = concurrencia
        self._observabilidad: Observabilidad | None = observabilidad

    async def procesar(self, mensaje: MensajeCola) -> Job | None:
        """Ejecuta (o reanuda) un job y deja su estado final en Redis.

        Devuelve el job guardado, o ``None`` si el job ya no existe (por
        ejemplo, venció su TTL). Nunca lanza por un error del agente: lo
        registra como ``FAILED``.
        """
        job = await self._repositorio.obtener(mensaje.job_id)
        if job is None:
            logger.warning("Job %s inexistente: se descarta el mensaje", mensaje.job_id)
            return None
        job = await self._repositorio.actualizar(job, "RUNNING")
        logger.info("Job %s: %s", job.job_id, mensaje.tipo)
        try:
            with span_de_job(self._observabilidad, f"job.{mensaje.tipo}", job.job_id, job.consulta) as span:
                resultado = await self._ejecutar(job, mensaje)
                registrar_salida(span, resultado.respuesta or "WAITING_APPROVAL")
        except OrquestadorError as exc:
            # Errores esperables del agente: el mensaje es seguro de mostrar.
            logger.error("Job %s falló: %s", job.job_id, type(exc).__name__)
            return await self._repositorio.actualizar(job, "FAILED", error=f"{type(exc).__name__}: {exc}")
        except Exception as exc:
            # Un bug: el detalle va al log, y al cliente solo el tipo, sin datos internos.
            logger.exception("Job %s falló por un error inesperado", job.job_id)
            return await self._repositorio.actualizar(job, "FAILED", error=f"Error interno ({type(exc).__name__})")

        datos = asdict(resultado)
        if resultado.aprobacion_pendiente is not None:
            # Una pausa nueva: se libera el candado para que pueda aprobarse.
            await self._repositorio.liberar_aprobacion(job.job_id)
            logger.info("Job %s: esperando aprobación humana", job.job_id)
            return await self._repositorio.actualizar(
                job, "WAITING_APPROVAL", resultado=datos, aprobacion_pendiente=resultado.aprobacion_pendiente
            )
        logger.info("Job %s: completado", job.job_id)
        return await self._repositorio.actualizar(job, "COMPLETED", resultado=datos)

    async def _ejecutar(self, job: Job, mensaje: MensajeCola) -> ResultadoOrquestador:
        """Corre el orquestador: una consulta nueva, o la reanudación con la decisión humana."""
        if mensaje.tipo == "ejecutar":
            return await orquestar(self._orquestador, job.consulta, thread_id=job.job_id)
        if mensaje.respuesta is None:
            raise ValueError("Un mensaje de reanudación necesita la respuesta de aprobación")
        return await reanudar(self._orquestador, job.job_id, mensaje.respuesta)

    async def correr(self, detener: asyncio.Event) -> None:
        """Consume la cola hasta que se active ``detener``, con hasta ``concurrencia`` jobs a la vez.

        El semáforo se toma **antes** de sacar un mensaje: si todos los
        lugares están ocupados, los mensajes esperan en Redis (donde otro
        worker podría tomarlos) en vez de acumularse en memoria. Al
        detenerse, espera a que terminen los jobs en curso.
        """
        lugares = asyncio.Semaphore(self._concurrencia)
        en_curso: set[asyncio.Task[Job | None]] = set()
        logger.info("Worker escuchando la cola (concurrencia %d)", self._concurrencia)
        while not detener.is_set():
            await lugares.acquire()
            try:
                mensaje = await self._repositorio.desencolar(ESPERA_COLA_SEGUNDOS)
            except Exception:
                lugares.release()
                logger.exception("No se pudo leer la cola; se reintenta en %.0f s", ESPERA_COLA_SEGUNDOS)
                await asyncio.sleep(ESPERA_COLA_SEGUNDOS)
                continue
            if mensaje is None:
                lugares.release()
                continue
            tarea = asyncio.create_task(self.procesar(mensaje))
            en_curso.add(tarea)

            def al_terminar(t: asyncio.Task[Job | None]) -> None:
                """Libera el lugar y deja registro si el job terminó con una excepción sin manejar."""
                en_curso.discard(t)
                lugares.release()
                if not t.cancelled() and t.exception() is not None:
                    # procesar() ya convierte los errores del agente en FAILED: si
                    # llega acá, falló Redis al guardar ese estado.
                    logger.error("Un job terminó sin poder guardar su estado", exc_info=t.exception())

            tarea.add_done_callback(al_terminar)
        if en_curso:
            logger.info("Worker deteniéndose: esperando %d job(s) en curso", len(en_curso))
            await asyncio.gather(*en_curso, return_exceptions=True)


@asynccontextmanager
async def worker_desde_config(
    config: ConfigAPI, repositorio: RepositorioJobs, observabilidad: Observabilidad | None
) -> AsyncIterator[Worker]:
    """Arma el worker real: modelo de Anthropic, base vectorial y checkpoints en Redis.

    Abrir la base y cargar el modelo de embeddings bloquea unos segundos:
    se hace en un hilo aparte para no frenar el event loop.

    Raises:
        OrquestadorConfigError: si falta ``ANTHROPIC_API_KEY`` o la base
            vectorial no está indexada.
    """
    modelo = crear_modelo()
    retriever = await asyncio.to_thread(crear_retriever_documentacion)
    async with orquestador_con_redis(config.redis_url, modelo, retriever, config.ttl_jobs_segundos) as orquestador:
        yield Worker(repositorio, orquestador, config.worker_concurrencia, observabilidad)


def configurar_logging() -> None:
    """Logs a la salida de errores, sin el ruido de los clientes HTTP."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    for ruidoso in ("httpx", "httpx2", "httpcore"):
        logging.getLogger(ruidoso).setLevel(logging.WARNING)


def instalar_apagado_ordenado(detener: asyncio.Event) -> None:
    """Hace que SIGTERM y SIGINT (Ctrl+C) detengan el worker sin cortar los jobs en curso.

    Por qué: ``docker stop`` y los gestores de procesos mandan SIGTERM, que
    por defecto mata el proceso en el acto; los jobs que estaban corriendo
    quedarían en ``RUNNING`` para siempre. Con esto, el worker deja de tomar
    mensajes y espera a que terminen. En Windows no hay ``add_signal_handler``:
    ahí Ctrl+C sigue cortando como siempre.
    """
    loop = asyncio.get_running_loop()
    for senal in (signal.SIGTERM, signal.SIGINT):
        try:
            loop.add_signal_handler(senal, detener.set)
        except NotImplementedError:
            return


async def _main() -> int:
    """Corre el worker como proceso aparte hasta recibir SIGTERM o Ctrl+C."""
    config = ConfigAPI.from_env()
    observabilidad = configurar_observabilidad(config)
    redis = Redis.from_url(config.redis_url, decode_responses=True)
    repositorio = RepositorioJobs(redis, config.ttl_jobs_segundos)
    detener = asyncio.Event()
    instalar_apagado_ordenado(detener)
    try:
        async with worker_desde_config(config, repositorio, observabilidad) as worker:
            await worker.correr(detener)
        logger.info("Worker detenido")
    except OrquestadorConfigError as exc:
        print(exc, file=sys.stderr)
        return 1
    finally:
        await redis.aclose()
        if observabilidad is not None:
            observabilidad.cerrar()
    return 0


def main() -> int:
    """Punto de entrada de ``python -m app.worker``: carga el ``.env`` y corre el worker."""
    load_dotenv()
    configurar_logging()
    try:
        return asyncio.run(_main())
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    sys.exit(main())
