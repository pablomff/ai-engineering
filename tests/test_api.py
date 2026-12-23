"""Tests de la API: jobs en Redis, worker, endpoints, aprobación humana y observabilidad.

Los tests unitarios no usan la red ni el Redis real: los jobs van a
``fakeredis``, el grafo usa ``InMemorySaver`` y el modelo es ``ModeloFalso``.
El test de integración del final usa el Redis local de verdad (con
``AsyncRedisSaver``) y se saltea si no hay un Redis disponible.
"""

import asyncio
import uuid
from collections.abc import AsyncIterator

import httpx
import pytest
from fakeredis import FakeAsyncRedis
from langchain_core.messages import AIMessage
from redis.asyncio import Redis
from redis.exceptions import RedisError

from app import worker as modulo_worker
from app.config import ConfigAPI
from app.hitl import obtener_repositorio
from app.jobs import MensajeCola, RepositorioJobs
from app.main import app
from app.observability import configurar_observabilidad, span_de_job
from app.worker import Worker
from pipelines.orquestador.agents import operator_agent
from pipelines.orquestador.aprobacion import RespuestaAprobacion
from pipelines.orquestador.graph import Orquestador, crear_orquestador
from tests.falsos_orquestador import ModeloFalso, RetrieverFalso, decide, propone, responde

TTL = 3600
CONSULTA = "¿Hay que hacer rollback de servicio-pagos con errores de 1,3%?"


def guion_simple() -> list[AIMessage]:
    """Un flujo que termina sin acciones: el supervisor finaliza y la síntesis responde."""
    return [decide("FINALIZAR"), responde("No hace falta rollback.")]


def guion_con_rollback() -> list[AIMessage]:
    """El supervisor delega un rollback (se pausa) y, al reanudar, finaliza."""
    return [
        decide("operador", "Rollback de servicio-pagos: errores 1,3% > 1%."),
        propone("servicio-pagos"),
        decide("FINALIZAR"),
        responde("Rollback resuelto."),
    ]


@pytest.fixture
async def redis() -> AsyncIterator[FakeAsyncRedis]:
    """Un Redis falso en memoria, vacío en cada test."""
    cliente = FakeAsyncRedis(decode_responses=True)
    yield cliente
    await cliente.aclose()


@pytest.fixture
def repositorio(redis: FakeAsyncRedis) -> RepositorioJobs:
    """El repositorio de jobs sobre el Redis falso."""
    return RepositorioJobs(redis, TTL)


@pytest.fixture(autouse=True)
def sistema_de_despliegues_limpio(monkeypatch: pytest.MonkeyPatch) -> None:
    """Vacía el registro de rollbacks simulados y elimina su latencia."""
    monkeypatch.setattr(operator_agent, "LATENCIA_DESPLIEGUE", 0.0)
    operator_agent.REGISTRO_ROLLBACKS.clear()


def orquestador_falso(*respuestas: AIMessage) -> Orquestador:
    """El orquestador real con un modelo guionado, un retriever falso y checkpoints en memoria."""
    return crear_orquestador(ModeloFalso(respuestas=list(respuestas)), RetrieverFalso(documentos=[]))


@pytest.fixture
async def cliente(repositorio: RepositorioJobs) -> AsyncIterator[httpx.AsyncClient]:
    """Cliente HTTP contra la app, con el repositorio falso y sin el lifespan (sin worker)."""
    app.dependency_overrides[obtener_repositorio] = lambda: repositorio
    transporte = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transporte, base_url="http://api") as http:
        yield http
    app.dependency_overrides.clear()


# --- Configuración --------------------------------------------------------------


def test_la_configuracion_lee_el_entorno_y_tiene_valores_por_defecto(monkeypatch: pytest.MonkeyPatch) -> None:
    for variable in ("REDIS_URL", "WORKER_EMBEBIDO", "PHOENIX_HABILITADO"):
        monkeypatch.delenv(variable, raising=False)
    monkeypatch.setenv("WORKER_CONCURRENCIA", "3")
    monkeypatch.setenv("REDIS_URL", "  ")  # vacía: aplica el valor por defecto

    config = ConfigAPI.from_env()

    assert config.worker_concurrencia == 3
    assert config.redis_url == "redis://localhost:6379/0"
    assert config.worker_embebido is True


# --- Repositorio de jobs --------------------------------------------------------


async def test_crear_guarda_el_job_en_pending_y_lo_encola(
    repositorio: RepositorioJobs, redis: FakeAsyncRedis
) -> None:
    job = await repositorio.crear(CONSULTA)

    guardado = await repositorio.obtener(job.job_id)
    assert guardado is not None and guardado.estado == "PENDING" and guardado.consulta == CONSULTA
    assert 0 < await redis.ttl(f"job:{job.job_id}") <= TTL
    mensaje = await repositorio.desencolar(0.1)
    assert mensaje == MensajeCola(tipo="ejecutar", job_id=job.job_id)


async def test_obtener_un_job_inexistente_devuelve_none(repositorio: RepositorioJobs) -> None:
    assert await repositorio.obtener("no-existe") is None
    assert await repositorio.desencolar(0.1) is None


async def test_reclamar_aprobacion_es_exclusivo_hasta_liberarla(repositorio: RepositorioJobs) -> None:
    assert await repositorio.reclamar_aprobacion("j1") is True
    assert await repositorio.reclamar_aprobacion("j1") is False
    await repositorio.liberar_aprobacion("j1")
    assert await repositorio.reclamar_aprobacion("j1") is True


# --- Worker ---------------------------------------------------------------------


async def test_el_worker_completa_un_job_y_guarda_el_resultado(repositorio: RepositorioJobs) -> None:
    job = await repositorio.crear(CONSULTA)
    worker = Worker(repositorio, orquestador_falso(*guion_simple()), concurrencia=1)

    final = await worker.procesar(MensajeCola(tipo="ejecutar", job_id=job.job_id))

    assert final is not None and final.estado == "COMPLETED"
    assert final.resultado is not None
    assert final.resultado["respuesta"] == "No hace falta rollback."
    assert final.resultado["thread_id"] == job.job_id
    assert final.resultado["recorrido"] == ["supervisor", "sintesis"]


async def test_un_error_del_agente_pasa_el_job_a_failed(repositorio: RepositorioJobs) -> None:
    job = await repositorio.crear(CONSULTA)
    # El supervisor delega sin instrucción: DecisionInvalidaError dentro del grafo.
    worker = Worker(repositorio, orquestador_falso(decide("analista", "")), concurrencia=1)

    final = await worker.procesar(MensajeCola(tipo="ejecutar", job_id=job.job_id))

    assert final is not None and final.estado == "FAILED"
    assert final.error is not None and final.error.startswith("DecisionInvalidaError")


async def test_un_bug_inesperado_tambien_pasa_a_failed_sin_detalles_internos(
    repositorio: RepositorioJobs, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = await repositorio.crear(CONSULTA)

    async def explotar(*args: object, **kwargs: object) -> None:
        raise KeyError("secreto-interno")

    monkeypatch.setattr(modulo_worker, "orquestar", explotar)
    worker = Worker(repositorio, orquestador_falso(), concurrencia=1)

    final = await worker.procesar(MensajeCola(tipo="ejecutar", job_id=job.job_id))

    assert final is not None and final.estado == "FAILED"
    assert final.error == "Error interno (KeyError)"


async def test_un_mensaje_de_un_job_inexistente_se_descarta(repositorio: RepositorioJobs) -> None:
    worker = Worker(repositorio, orquestador_falso(), concurrencia=1)

    assert await worker.procesar(MensajeCola(tipo="ejecutar", job_id="no-existe")) is None


async def test_una_accion_critica_deja_el_job_esperando_aprobacion_y_se_reanuda(
    repositorio: RepositorioJobs,
) -> None:
    job = await repositorio.crear(CONSULTA)
    worker = Worker(repositorio, orquestador_falso(*guion_con_rollback()), concurrencia=1)

    pausado = await worker.procesar(MensajeCola(tipo="ejecutar", job_id=job.job_id))

    assert pausado is not None and pausado.estado == "WAITING_APPROVAL"
    assert pausado.aprobacion_pendiente is not None
    assert pausado.aprobacion_pendiente["accion"] == {
        "tipo": "rollback", "servicio": "servicio-pagos", "motivo": "Errores por encima del umbral."
    }
    assert operator_agent.REGISTRO_ROLLBACKS == []

    respuesta = RespuestaAprobacion(aprobado=True)
    final = await worker.procesar(MensajeCola(tipo="reanudar", job_id=job.job_id, respuesta=respuesta))

    assert final is not None and final.estado == "COMPLETED"
    assert final.aprobacion_pendiente is None
    assert final.resultado is not None and final.resultado["respuesta"] == "Rollback resuelto."
    assert len(operator_agent.REGISTRO_ROLLBACKS) == 1


async def test_el_worker_procesa_la_cola_con_concurrencia_limitada(
    repositorio: RepositorioJobs, monkeypatch: pytest.MonkeyPatch
) -> None:
    activos = 0
    maximo = 0

    async def orquestar_lento(orquestador: Orquestador, consulta: str, thread_id: str) -> object:
        nonlocal activos, maximo
        activos += 1
        maximo = max(maximo, activos)
        await asyncio.sleep(0.05)
        activos -= 1
        raise RuntimeError("fin")  # el job termina en FAILED; acá solo importa la concurrencia

    monkeypatch.setattr(modulo_worker, "orquestar", orquestar_lento)
    monkeypatch.setattr(modulo_worker, "ESPERA_COLA_SEGUNDOS", 0.05)
    jobs = [await repositorio.crear(f"consulta {i}") for i in range(5)]
    worker = Worker(repositorio, orquestador_falso(), concurrencia=2)
    detener = asyncio.Event()

    corrida = asyncio.create_task(worker.correr(detener))
    for _ in range(100):
        estados = [(await repositorio.obtener(j.job_id)).estado for j in jobs]  # type: ignore[union-attr]
        if all(e == "FAILED" for e in estados):
            break
        await asyncio.sleep(0.02)
    detener.set()
    await corrida

    assert all(e == "FAILED" for e in estados)
    assert maximo == 2


# --- Endpoints ------------------------------------------------------------------


async def test_post_tasks_responde_202_con_el_job_id_sin_ejecutar_el_agente(
    cliente: httpx.AsyncClient, repositorio: RepositorioJobs
) -> None:
    respuesta = await cliente.post("/tasks", json={"consulta": f"  {CONSULTA}  "})

    assert respuesta.status_code == 202
    cuerpo = respuesta.json()
    assert cuerpo["estado"] == "PENDING"
    assert cuerpo["url_estado"] == f"/tasks/{cuerpo['job_id']}"
    job = await repositorio.obtener(cuerpo["job_id"])
    assert job is not None and job.consulta == CONSULTA  # sin los espacios
    # Solo quedó encolado: nadie lo ejecutó.
    assert await repositorio.desencolar(0.1) == MensajeCola(tipo="ejecutar", job_id=cuerpo["job_id"])


@pytest.mark.parametrize("cuerpo", [{"consulta": ""}, {"consulta": "   "}, {"consulta": "x" * 4001}, {}])
async def test_post_tasks_rechaza_consultas_invalidas(cliente: httpx.AsyncClient, cuerpo: dict[str, str]) -> None:
    assert (await cliente.post("/tasks", json=cuerpo)).status_code == 422


async def test_get_tasks_devuelve_el_estado_o_404(cliente: httpx.AsyncClient, repositorio: RepositorioJobs) -> None:
    job = await repositorio.crear(CONSULTA)

    encontrado = await cliente.get(f"/tasks/{job.job_id}")
    inexistente = await cliente.get("/tasks/no-existe")

    assert encontrado.status_code == 200 and encontrado.json()["estado"] == "PENDING"
    assert inexistente.status_code == 404


async def test_la_raiz_redirige_a_la_documentacion(cliente: httpx.AsyncClient) -> None:
    respuesta = await cliente.get("/")

    assert respuesta.status_code == 307
    assert respuesta.headers["location"] == "/docs"


async def test_approve_encola_la_reanudacion_una_sola_vez(
    cliente: httpx.AsyncClient, repositorio: RepositorioJobs
) -> None:
    job = await repositorio.crear(CONSULTA)
    await repositorio.desencolar(0.1)  # el worker tomó el job...
    await repositorio.actualizar(job, "WAITING_APPROVAL", aprobacion_pendiente={"accion": {}})  # ...y se pausó

    primera = await cliente.post(f"/tasks/{job.job_id}/approve", json={"aprobado": True, "comentario": "ok"})
    segunda = await cliente.post(f"/tasks/{job.job_id}/approve", json={"aprobado": False})

    assert primera.status_code == 202 and primera.json() == {"job_id": job.job_id, "estado": "PENDING", "aprobado": True}
    assert segunda.status_code == 409
    mensaje = await repositorio.desencolar(0.1)
    assert mensaje == MensajeCola(
        tipo="reanudar", job_id=job.job_id, respuesta=RespuestaAprobacion(aprobado=True, comentario="ok")
    )
    assert await repositorio.desencolar(0.1) is None


async def test_approve_rechaza_jobs_que_no_esperan_aprobacion(
    cliente: httpx.AsyncClient, repositorio: RepositorioJobs
) -> None:
    job = await repositorio.crear(CONSULTA)

    assert (await cliente.post(f"/tasks/{job.job_id}/approve", json={"aprobado": True})).status_code == 409
    assert (await cliente.post("/tasks/no-existe/approve", json={"aprobado": True})).status_code == 404
    assert (await cliente.post(f"/tasks/{job.job_id}/approve", json={"ok": 1})).status_code == 422


async def test_flujo_completo_por_http_con_aprobacion(
    cliente: httpx.AsyncClient, repositorio: RepositorioJobs
) -> None:
    """POST -> worker pausa -> GET muestra la acción -> approve -> worker reanuda -> COMPLETED."""
    worker = Worker(repositorio, orquestador_falso(*guion_con_rollback()), concurrencia=1)
    job_id = (await cliente.post("/tasks", json={"consulta": CONSULTA})).json()["job_id"]

    mensaje = await repositorio.desencolar(0.1)
    assert mensaje is not None
    await worker.procesar(mensaje)
    pausado = (await cliente.get(f"/tasks/{job_id}")).json()
    await cliente.post(f"/tasks/{job_id}/approve", json={"aprobado": False, "comentario": "Todavía no."})
    mensaje = await repositorio.desencolar(0.1)
    assert mensaje is not None
    await worker.procesar(mensaje)
    final = (await cliente.get(f"/tasks/{job_id}")).json()

    assert pausado["estado"] == "WAITING_APPROVAL"
    assert pausado["aprobacion_pendiente"]["accion"]["servicio"] == "servicio-pagos"
    assert final["estado"] == "COMPLETED"
    assert "RECHAZÓ" in final["resultado"]["contribuciones"][0]["contenido"]
    assert operator_agent.REGISTRO_ROLLBACKS == []


# --- Observabilidad -------------------------------------------------------------


def test_sin_observabilidad_el_span_de_job_no_hace_nada() -> None:
    config = ConfigAPI(phoenix_habilitado=False)

    observabilidad = configurar_observabilidad(config)

    assert observabilidad is None
    with span_de_job(observabilidad, "job.ejecutar", "j1", CONSULTA) as span:
        assert span is None


# --- Integración con el Redis real ------------------------------------------------


async def _redis_disponible(url: str) -> bool:
    """Si hay un Redis escuchando en ``url``."""
    cliente: Redis = Redis.from_url(url, decode_responses=True)
    try:
        return bool(await cliente.ping())
    except (RedisError, OSError):
        return False
    finally:
        await cliente.aclose()


async def test_integracion_redis_pausa_en_un_worker_y_reanuda_en_otro() -> None:
    """Jobs y checkpoints en el Redis real: el segundo worker no comparte memoria con el primero."""
    from app.graph import orquestador_con_redis

    url = "redis://localhost:6379/0"
    if not await _redis_disponible(url):
        pytest.skip("No hay un Redis local disponible")
    prefijo = f"test-{uuid.uuid4()}:"
    cliente: Redis = Redis.from_url(url, decode_responses=True)
    repositorio = RepositorioJobs(cliente, TTL, prefijo=prefijo)
    modelo = ModeloFalso(respuestas=guion_con_rollback())
    retriever = RetrieverFalso(documentos=[])
    try:
        job = await repositorio.crear(CONSULTA)
        mensaje = await repositorio.desencolar(0.1)
        assert mensaje is not None
        async with orquestador_con_redis(url, modelo, retriever, TTL) as orquestador:
            pausado = await Worker(repositorio, orquestador, 1).procesar(mensaje)
        assert pausado is not None and pausado.estado == "WAITING_APPROVAL"

        respuesta = RespuestaAprobacion(aprobado=True)
        async with orquestador_con_redis(url, modelo, retriever, TTL) as otro:
            final = await Worker(repositorio, otro, 1).procesar(
                MensajeCola(tipo="reanudar", job_id=job.job_id, respuesta=respuesta)
            )
            await otro.checkpointer.adelete_thread(job.job_id)  # type: ignore[union-attr]

        assert final is not None and final.estado == "COMPLETED"
        assert final.resultado is not None
        assert final.resultado["recorrido"] == ["supervisor", "operador", "aprobacion_humana", "supervisor", "sintesis"]
        assert len(operator_agent.REGISTRO_ROLLBACKS) == 1
    finally:
        claves = [clave async for clave in cliente.scan_iter(f"{prefijo}*")]
        if claves:
            await cliente.delete(*claves)
        await cliente.aclose()


# --- Prueba de carga --------------------------------------------------------------


def test_el_percentil_de_la_prueba_de_carga_usa_el_rango_mas_cercano() -> None:
    from scripts.prueba_carga import CONSULTAS, percentil

    latencias = [31.2, 44.3, 33.2, 43.3, 35.2]

    assert len(CONSULTAS) == 5
    assert percentil(latencias, 50) == 35.2
    assert percentil(latencias, 95) == 44.3  # con 5 muestras, la p95 es la más lenta
