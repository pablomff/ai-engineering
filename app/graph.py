"""El orquestador multi-agente con sus checkpoints persistidos en Redis.

Es el mismo grafo de ``pipelines.orquestador`` (supervisor, investigador,
analista, operador con aprobación humana y síntesis), compilado con un
``AsyncRedisSaver`` en vez del checkpointer en memoria.

Por qué importa: el checkpointer guarda el estado del grafo después de cada
nodo, indexado por ``thread_id`` (la API usa el ``job_id``). Con Redis, una
ejecución pausada esperando aprobación humana sobrevive a un reinicio y
puede reanudarla cualquier worker, no solo el que la empezó.

``AsyncRedisSaver`` necesita Redis con los módulos de búsqueda y JSON
(Redis 8 los trae; también Redis Stack).
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from langchain_core.language_models import BaseChatModel
from langchain_core.retrievers import BaseRetriever
from langgraph.checkpoint.redis.aio import AsyncRedisSaver

from pipelines.orquestador.graph import Orquestador, crear_orquestador


@asynccontextmanager
async def orquestador_con_redis(
    redis_url: str, modelo: BaseChatModel, retriever: BaseRetriever, ttl_segundos: int
) -> AsyncIterator[Orquestador]:
    """Abre el checkpointer de Redis y entrega el orquestador compilado con él.

    ``asetup`` crea los índices de búsqueda que usa el checkpointer (es
    idempotente). Los checkpoints vencen con el mismo TTL que los jobs, para
    que no queden huérfanos. La conexión se cierra al salir del ``async with``.
    """
    ttl = {"default_ttl": max(1, ttl_segundos // 60), "refresh_on_read": True}  # en minutos
    async with AsyncRedisSaver.from_conn_string(redis_url, ttl=ttl) as checkpointer:
        await checkpointer.asetup()
        yield crear_orquestador(modelo, retriever, checkpointer=checkpointer)
