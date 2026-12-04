"""Tests del agente ReAct de pedidos: herramientas, grafo, memoria y traza.

No llaman a la API. El LLM se reemplaza por ``ModeloFalso``, un chat model que
devuelve respuestas guionadas (pedir una herramienta o responder) y registra
qué mensajes recibió en cada llamada. Las herramientas y el grafo son los
reales: el ``ToolNode`` ejecuta de verdad las consultas a la base simulada.
"""

import argparse
import ast
import json
import logging
import uuid
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import get_type_hints

import anthropic
import httpx2
import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, MessagesState
from pydantic import Field

from pipelines.agente import demo, grafo, herramientas
from pipelines.agente.exceptions import (
    AgenteConfigError,
    AgenteProveedorError,
    AgenteSinConclusionError,
    PreguntaVaciaError,
)
from pipelines.agente.grafo import (
    MAX_MENSAJES_CONTEXTO,
    RECURSION_LIMIT,
    SISTEMA,
    Agente,
    EstadoAgente,
    agente_persistente,
    configuracion,
    crear_agente,
    crear_modelo,
    preguntar,
    recortar_historial,
)
from pipelines.agente.herramientas import (
    HERRAMIENTAS,
    buscar_cliente,
    buscar_pedidos,
    detalle_pedido,
)
from pipelines.agente.traza import construir_traza, formatear_traza

TRAZA_DEL_REPO = Path(__file__).parent.parent / "pipelines" / "agente" / "trazas" / "traza_ejemplo.json"


class ModeloFalso(BaseChatModel):
    """Chat model con respuestas guionadas que registra lo que recibe.

    ``bind_tools`` devuelve el mismo modelo (y anota los nombres de las
    herramientas), así el grafo real lo usa como si fuera ``ChatAnthropic``.
    Si ``repetir_ultima`` es verdadero, al agotarse el guion repite la última
    respuesta: sirve para simular un agente que nunca deja de pedir herramientas.
    """

    respuestas: list[AIMessage]
    repetir_ultima: bool = False
    llamadas: list[list[BaseMessage]] = Field(default_factory=list)
    herramientas_vinculadas: list[str] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        """Identificador del modelo, requerido por ``BaseChatModel``."""
        return "falso"

    def _generate(self, messages: list[BaseMessage], *args: object, **kwargs: object) -> ChatResult:
        """Registra los mensajes recibidos y devuelve la próxima respuesta del guion."""
        self.llamadas.append(list(messages))
        if self.repetir_ultima and len(self.respuestas) == 1:
            # Cada repetición lleva ids de llamada nuevos, como haría el modelo real.
            molde = self.respuestas[0]
            llamadas = [
                {**tc, "id": f"{tc['id']}-{len(self.llamadas)}"} for tc in molde.tool_calls
            ]
            respuesta = AIMessage(content=molde.content, tool_calls=llamadas)
        else:
            respuesta = self.respuestas.pop(0)
        return ChatResult(generations=[ChatGeneration(message=respuesta)])

    def bind_tools(  # type: ignore[override]
        self, tools: Sequence[BaseTool], **kwargs: object
    ) -> Runnable[object, BaseMessage]:
        """Anota qué herramientas se vincularon y devuelve el mismo modelo."""
        self.herramientas_vinculadas = [t.name for t in tools]
        return self


def pide(herramienta: str, id_llamada: str, **argumentos: object) -> AIMessage:
    """Arma un ``AIMessage`` en el que el modelo pide ejecutar una herramienta."""
    return AIMessage(
        content="", tool_calls=[{"name": herramienta, "args": argumentos, "id": id_llamada}]
    )


def responde(texto: str) -> AIMessage:
    """Arma un ``AIMessage`` final, sin llamadas a herramientas."""
    return AIMessage(content=texto)


def hilo() -> str:
    """Un thread_id único, para que los tests no compartan memoria."""
    return str(uuid.uuid4())


@pytest.fixture(autouse=True)
def sin_latencia(monkeypatch: pytest.MonkeyPatch) -> None:
    """Elimina la latencia simulada de la base para que los tests sean rápidos."""
    monkeypatch.setattr(herramientas, "LATENCIA_DB", 0.0)


@pytest.fixture
def armar() -> Callable[..., tuple[Agente, ModeloFalso]]:
    """Devuelve una función que arma el agente real con un ``ModeloFalso``.

    Usa ``MemorySaver`` (en memoria) para los tests de comportamiento; la
    persistencia en SQLite se prueba aparte con una base temporal.
    """

    def _armar(*respuestas: AIMessage, repetir_ultima: bool = False) -> tuple[Agente, ModeloFalso]:
        modelo = ModeloFalso(respuestas=list(respuestas), repetir_ultima=repetir_ultima)
        return crear_agente(modelo, MemorySaver()), modelo

    return _armar


# --- Herramientas -----------------------------------------------------------


def test_las_herramientas_usan_tool_y_son_asincronas() -> None:
    """Las tres son ``@tool`` (BaseTool) y corrutinas, para no bloquear el loop."""
    assert [h.name for h in HERRAMIENTAS] == ["buscar_cliente", "buscar_pedidos", "detalle_pedido"]
    for herramienta in HERRAMIENTAS:
        assert isinstance(herramienta, BaseTool)
        assert herramienta.coroutine is not None  # type: ignore[attr-defined]


@pytest.mark.parametrize("herramienta", HERRAMIENTAS, ids=lambda h: h.name)
def test_las_herramientas_tienen_docstring_descriptivo(herramienta: BaseTool) -> None:
    """El modelo elige por la descripción: debe decir cuándo usarla y describir cada parámetro."""
    assert "Usala" in herramienta.description
    assert len(herramienta.description) > 300
    # parse_docstring=True convierte la sección Args en la descripción del parámetro.
    for parametro in herramienta.args.values():
        assert parametro.get("description")


async def test_buscar_cliente_encuentra_sin_distinguir_mayusculas_ni_acentos() -> None:
    resultado = await buscar_cliente.ainvoke({"nombre": "distribuidora norte"})

    assert resultado["encontrados"] == 1
    assert resultado["clientes"][0]["cliente_id"] == 102


async def test_buscar_cliente_ambiguo_avisa_que_hay_que_preguntar() -> None:
    """"perez" (sin acento) coincide con Ana Pérez y Juan Pérez."""
    resultado = await buscar_cliente.ainvoke({"nombre": "perez"})

    assert resultado["encontrados"] == 2
    assert {c["cliente_id"] for c in resultado["clientes"]} == {101, 103}
    assert "preguntale al usuario" in resultado["aviso"]


async def test_buscar_cliente_sin_coincidencias_devuelve_error_y_sugerencia() -> None:
    resultado = await buscar_cliente.ainvoke({"nombre": "Ferretería Tornillo"})

    assert resultado["encontrados"] == 0
    assert "error" in resultado
    assert "una sola palabra" in resultado["sugerencia"]


async def test_buscar_cliente_con_nombre_vacio_devuelve_error() -> None:
    resultado = await buscar_cliente.ainvoke({"nombre": "   "})

    assert "error" in resultado


async def test_buscar_pedidos_resume_cantidad_total_e_ids() -> None:
    """Los datos de la traza de ejemplo: el cliente 102 tiene 3 pedidos por $14.500."""
    resultado = await buscar_pedidos.ainvoke({"cliente_id": 102})

    assert resultado["pedidos"] == 3
    assert resultado["total"] == 14500
    assert resultado["ids_pedidos"] == [1003, 1005, 1008]  # del más viejo al más nuevo
    assert resultado["ultimo_pedido_id"] == 1008


async def test_buscar_pedidos_de_cliente_sin_pedidos_avisa() -> None:
    resultado = await buscar_pedidos.ainvoke({"cliente_id": 104})

    assert resultado["pedidos"] == 0
    assert resultado["total"] == 0
    assert resultado["ultimo_pedido_id"] is None
    assert "no tiene pedidos" in resultado["aviso"]


async def test_buscar_pedidos_de_cliente_inexistente_sugiere_buscar_por_nombre() -> None:
    resultado = await buscar_pedidos.ainvoke({"cliente_id": 999})

    assert "error" in resultado
    assert "buscar_cliente" in resultado["sugerencia"]


async def test_detalle_pedido_devuelve_el_pedido_y_error_si_no_existe() -> None:
    pedido = await detalle_pedido.ainvoke({"pedido_id": 1008})
    inexistente = await detalle_pedido.ainvoke({"pedido_id": 1})

    assert pedido["monto"] == 4500
    assert pedido["estado"] == "en camino"
    assert "error" in inexistente


# --- Estado y grafo ---------------------------------------------------------


def test_el_estado_hereda_de_messages_state() -> None:
    # MessagesState es un TypedDict: no admite issubclass, pero conserva sus
    # bases declaradas en __orig_bases__.
    assert MessagesState in EstadoAgente.__orig_bases__  # type: ignore[attr-defined]
    assert "messages" in get_type_hints(EstadoAgente, include_extras=True)


def test_el_grafo_conecta_modelo_herramientas_y_arista_condicional(
    armar: Callable[..., tuple[Agente, ModeloFalso]],
) -> None:
    agente, modelo = armar()
    dibujo = agente.get_graph()
    aristas = {(a.source, a.target, a.conditional) for a in dibujo.edges}

    assert {"agente", "tools"} <= set(dibujo.nodes)
    assert (START, "agente", False) in aristas
    assert ("tools", "agente", False) in aristas  # cierra el ciclo ReAct
    # tools_condition: desde el modelo se va a las herramientas o se termina.
    assert ("agente", "tools", True) in aristas
    assert ("agente", END, True) in aristas
    # bind_tools recibió las tres herramientas.
    assert modelo.herramientas_vinculadas == [h.name for h in HERRAMIENTAS]


def test_la_configuracion_define_thread_id_y_recursion_limit() -> None:
    config = configuracion("sesion-1")

    assert config["configurable"] == {"thread_id": "sesion-1"}
    assert config["recursion_limit"] == RECURSION_LIMIT == 10


# --- Ciclo ReAct -------------------------------------------------------------


async def test_razonamiento_multi_paso_usa_dos_herramientas_encadenadas(
    armar: Callable[..., tuple[Agente, ModeloFalso]],
) -> None:
    """Nombre -> id con buscar_cliente, id -> pedidos con buscar_pedidos, y responde."""
    agente, modelo = armar(
        pide("buscar_cliente", "c1", nombre="Distribuidora Norte"),
        pide("buscar_pedidos", "c2", cliente_id=102),
        responde("3 pedidos por $14.500"),
    )

    respuesta = await preguntar(agente, "¿Cuántos pedidos tuvo Distribuidora Norte?", hilo())

    assert respuesta.texto == "3 pedidos por $14.500"
    assert respuesta.llamadas_a_herramientas == 2
    assert [type(m) for m in respuesta.mensajes_turno] == [
        HumanMessage, AIMessage, ToolMessage, AIMessage, ToolMessage, AIMessage,
    ]
    # tools -> agente: cada observación vuelve al modelo en la llamada siguiente.
    observacion = json.loads(modelo.llamadas[2][-1].text)
    assert observacion["total"] == 14500


async def test_sin_herramientas_responde_y_termina(
    armar: Callable[..., tuple[Agente, ModeloFalso]],
) -> None:
    """Autonomía: si el modelo no pide herramientas, tools_condition termina el grafo."""
    agente, modelo = armar(responde("¡Hola! ¿Sobre qué cliente querés consultar?"))

    respuesta = await preguntar(agente, "Hola", hilo())

    assert respuesta.llamadas_a_herramientas == 0
    assert len(modelo.llamadas) == 1


async def test_ante_un_error_de_herramienta_el_modelo_lo_ve_y_reintenta(
    armar: Callable[..., tuple[Agente, ModeloFalso]],
) -> None:
    """Ciclo de retorno: la búsqueda falla, el modelo recibe el error y prueba otra vez."""
    agente, modelo = armar(
        pide("buscar_cliente", "c1", nombre="Ferretería Tornillo"),
        pide("buscar_cliente", "c2", nombre="Tornillo"),
        pide("buscar_pedidos", "c3", cliente_id=104),
        responde("No tiene pedidos registrados."),
    )

    respuesta = await preguntar(agente, "¿Cuántos pedidos tiene Ferretería Tornillo?", hilo())

    primer_resultado = json.loads(modelo.llamadas[1][-1].text)
    assert "error" in primer_resultado
    assert respuesta.llamadas_a_herramientas == 3


async def test_ante_argumentos_invalidos_toolnode_devuelve_el_error_al_modelo(
    armar: Callable[..., tuple[Agente, ModeloFalso]],
) -> None:
    """Un argumento de tipo incorrecto no rompe el grafo: el modelo recibe el error y corrige."""
    agente, modelo = armar(
        pide("buscar_pedidos", "c1", cliente_id="ciento dos"),
        pide("buscar_pedidos", "c2", cliente_id=102),
        responde("3 pedidos"),
    )

    respuesta = await preguntar(agente, "Pedidos del cliente 102", hilo())

    error = modelo.llamadas[1][-1]
    assert isinstance(error, ToolMessage)
    assert error.status == "error"
    assert respuesta.texto == "3 pedidos"


async def test_ante_un_nombre_ambiguo_el_agente_puede_pedir_aclaracion(
    armar: Callable[..., tuple[Agente, ModeloFalso]],
) -> None:
    """El aviso de ambigüedad llega al modelo, que responde con una pregunta."""
    agente, modelo = armar(
        pide("buscar_cliente", "c1", nombre="Pérez"),
        responde("¿Ana Pérez (Córdoba) o Juan Pérez (Rosario)?"),
    )

    respuesta = await preguntar(agente, "¿Cuánto gastó Pérez?", hilo())

    assert "aviso" in json.loads(modelo.llamadas[1][-1].text)
    assert respuesta.texto.endswith("?")


async def test_el_sistema_se_envia_pero_no_se_guarda_en_el_estado(
    armar: Callable[..., tuple[Agente, ModeloFalso]],
) -> None:
    agente, modelo = armar(responde("Hola"))
    thread_id = hilo()

    await preguntar(agente, "Hola", thread_id)
    estado = await agente.aget_state(configuracion(thread_id))

    assert modelo.llamadas[0][0] == SystemMessage(SISTEMA)
    assert not any(isinstance(m, SystemMessage) for m in estado.values["messages"])


async def test_pregunta_vacia_lanza_pregunta_vacia_error(
    armar: Callable[..., tuple[Agente, ModeloFalso]],
) -> None:
    """Es ``AgenteError`` (el demo la maneja) y también ``ValueError`` (argumento inválido)."""
    agente, _ = armar()

    with pytest.raises(PreguntaVaciaError) as info:
        await preguntar(agente, "  ", hilo())

    assert isinstance(info.value, ValueError)


class ClientesRotos(dict[int, object]):
    """Reemplaza la base de clientes por una que falla, para simular un bug en una herramienta."""

    def get(self, *args: object, **kwargs: object) -> object:  # type: ignore[override]
        """Lanza siempre: la consulta a la base "se cae"."""
        raise RuntimeError("la base se cayó")


async def test_si_una_herramienta_falla_el_hilo_se_repara_en_el_turno_siguiente(
    armar: Callable[..., tuple[Agente, ModeloFalso]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Un turno cortado entre ``agente`` y ``tools`` deja una llamada sin resultado.

    Pasa con una herramienta que lanza, un Ctrl+C o una cancelación: el
    checkpoint ya guardó el pedido de herramienta, pero no su resultado. La
    pregunta siguiente tiene que completarlo antes de llamar al modelo.
    """
    agente, modelo = armar(pide("buscar_pedidos", "c1", cliente_id=102), responde("Listo"))
    thread_id = hilo()
    monkeypatch.setattr(herramientas, "CLIENTES", ClientesRotos())

    with pytest.raises(RuntimeError):  # un bug se propaga tal cual
        await preguntar(agente, "Pedidos del 102", thread_id)
    monkeypatch.undo()

    respuesta = await preguntar(agente, "¿Y ahora?", thread_id)

    historial = modelo.llamadas[-1][1:]  # sin el mensaje de sistema
    pedidas = {tc["id"] for m in historial if isinstance(m, AIMessage) for tc in m.tool_calls}
    cancelados = [m for m in historial if isinstance(m, ToolMessage)]
    assert pedidas == {m.tool_call_id for m in cancelados} == {"c1"}
    assert cancelados[0].status == "error"
    assert respuesta.texto == "Listo"
    assert [m.text for m in respuesta.mensajes_turno] == ["¿Y ahora?", "Listo"]


# --- recursion_limit ----------------------------------------------------------


async def test_un_agente_que_no_converge_se_corta_en_el_recursion_limit(
    armar: Callable[..., tuple[Agente, ModeloFalso]],
) -> None:
    """Un modelo que pide herramientas sin fin se detiene en 10 pasos (5 llamadas al LLM)."""
    agente, modelo = armar(pide("buscar_pedidos", "c1", cliente_id=102), repetir_ultima=True)

    with pytest.raises(AgenteSinConclusionError):
        await preguntar(agente, "Pedidos del 102", hilo())

    assert len(modelo.llamadas) == RECURSION_LIMIT // 2


@pytest.mark.parametrize("limite", [RECURSION_LIMIT, RECURSION_LIMIT - 1])
async def test_despues_del_recursion_limit_el_hilo_sigue_siendo_valido(
    armar: Callable[..., tuple[Agente, ModeloFalso]],
    monkeypatch: pytest.MonkeyPatch,
    limite: int,
) -> None:
    """Toda llamada a herramienta queda con su resultado, así la API acepta la pregunta siguiente.

    Con un límite impar el corte cae justo después de que el modelo pidió una
    herramienta: sin la reparación, esa llamada quedaría sin resultado.
    """
    monkeypatch.setattr(grafo, "RECURSION_LIMIT", limite)
    agente, modelo = armar(pide("buscar_pedidos", "c1", cliente_id=102), repetir_ultima=True)
    thread_id = hilo()
    with pytest.raises(AgenteSinConclusionError):
        await preguntar(agente, "Pedidos del 102", thread_id)

    modelo.repetir_ultima = False
    modelo.respuestas = [responde("Listo")]
    respuesta = await preguntar(agente, "¿Y ahora?", thread_id)

    historial = modelo.llamadas[-1][1:]  # sin el mensaje de sistema
    pedidas = {tc["id"] for m in historial if isinstance(m, AIMessage) for tc in m.tool_calls}
    respondidas = {m.tool_call_id for m in historial if isinstance(m, ToolMessage)}
    assert pedidas <= respondidas
    assert respuesta.texto == "Listo"


async def test_si_falla_el_cierre_del_turno_igual_lanza_agente_sin_conclusion(
    armar: Callable[..., tuple[Agente, ModeloFalso]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Un error al guardar el cierre (base bloqueada) no tapa el error documentado."""
    agente, _ = armar(pide("buscar_pedidos", "c1", cliente_id=102), repetir_ultima=True)

    async def base_bloqueada(*args: object, **kwargs: object) -> None:
        raise RuntimeError("database is locked")

    monkeypatch.setattr(grafo, "_cerrar_turno_inconcluso", base_bloqueada)

    with pytest.raises(AgenteSinConclusionError):
        await preguntar(agente, "Pedidos del 102", hilo())


# --- Estado sucio: recorte del historial --------------------------------------


def test_recortar_historial_limita_la_cantidad_y_empieza_en_el_usuario() -> None:
    mensajes: list[BaseMessage] = []
    for i in range(30):  # 30 turnos de 3 mensajes: 90 en total
        mensajes += [HumanMessage(f"p{i}"), pide("buscar_pedidos", f"c{i}", cliente_id=102)]
        mensajes += [ToolMessage("{}", tool_call_id=f"c{i}")]

    recortado = recortar_historial(mensajes)

    assert len(recortado) <= MAX_MENSAJES_CONTEXTO
    assert isinstance(recortado[0], HumanMessage)
    assert recortado[-1] == mensajes[-1]


async def test_el_nodo_del_modelo_envia_el_historial_recortado(
    armar: Callable[..., tuple[Agente, ModeloFalso]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """El estado guarda todo, pero al modelo le llegan solo los últimos mensajes."""
    monkeypatch.setattr(grafo, "MAX_MENSAJES_CONTEXTO", 4)
    agente, modelo = armar(*(responde(f"r{i}") for i in range(4)))
    thread_id = hilo()

    for i in range(4):
        await preguntar(agente, f"p{i}", thread_id)
    estado = await agente.aget_state(configuracion(thread_id))

    assert len(estado.values["messages"]) == 8
    assert [m.text for m in modelo.llamadas[-1][1:]] == ["p2", "r2", "p3"]


def test_recortar_historial_no_toca_un_historial_corto() -> None:
    mensajes: list[BaseMessage] = [HumanMessage("hola"), responde("hola")]

    assert recortar_historial(mensajes) == mensajes


# --- Memoria por thread_id ----------------------------------------------------


async def test_mismo_thread_id_recuerda_la_conversacion(
    armar: Callable[..., tuple[Agente, ModeloFalso]],
) -> None:
    """En "¿Y el último?" el modelo recibe todo el turno anterior."""
    agente, modelo = armar(
        pide("buscar_pedidos", "c1", cliente_id=102),
        responde("3 pedidos por $14.500"),
        pide("detalle_pedido", "c2", pedido_id=1008),
        responde("El último es el 1008"),
    )
    thread_id = hilo()

    await preguntar(agente, "¿Cuántos pedidos tuvo el cliente 102?", thread_id)
    await preguntar(agente, "¿Y el último?", thread_id)

    vistos = [m.text for m in modelo.llamadas[2][1:]]  # sin el mensaje de sistema
    assert vistos[0] == "¿Cuántos pedidos tuvo el cliente 102?"
    assert "3 pedidos por $14.500" in vistos
    assert vistos[-1] == "¿Y el último?"


async def test_otro_thread_id_no_tiene_memoria(
    armar: Callable[..., tuple[Agente, ModeloFalso]],
) -> None:
    agente, modelo = armar(responde("3 pedidos"), responde("¿De qué cliente?"))

    await preguntar(agente, "¿Cuántos pedidos tuvo el cliente 102?", hilo())
    await preguntar(agente, "¿Y el último?", hilo())

    assert [m.text for m in modelo.llamadas[1][1:]] == ["¿Y el último?"]


async def test_sqlite_saver_conserva_la_conversacion_al_reabrir_la_base(tmp_path: Path) -> None:
    """Simula un reinicio: se cierra la conexión, se abre otra y el hilo sigue ahí."""
    ruta_db = tmp_path / "checkpoints.sqlite"
    modelo = ModeloFalso(
        respuestas=[
            pide("buscar_pedidos", "c1", cliente_id=102),
            responde("3 pedidos"),
            responde("El último es el 1008"),
            responde("¿De qué cliente?"),
        ]
    )

    async with agente_persistente(modelo, ruta_db) as agente:
        await preguntar(agente, "¿Cuántos pedidos tuvo el cliente 102?", "sesion")

    assert ruta_db.exists()

    async with agente_persistente(modelo, ruta_db) as agente:
        await preguntar(agente, "¿Y el último?", "sesion")
        await preguntar(agente, "¿Y el último?", "otra-sesion")

    reabierto = [m.text for m in modelo.llamadas[2][1:]]
    assert reabierto[0] == "¿Cuántos pedidos tuvo el cliente 102?"
    assert len(reabierto) == 5  # 4 mensajes del turno anterior + la pregunta nueva
    assert [m.text for m in modelo.llamadas[3][1:]] == ["¿Y el último?"]


# --- Log ---------------------------------------------------------------------------


async def test_el_log_no_vuelca_el_contenido_de_los_mensajes(
    armar: Callable[..., tuple[Agente, ModeloFalso]],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Muestra herramientas, parámetros y claves, pero no los valores (CLAUDE.md, Logging)."""
    agente, _ = armar(
        pide("buscar_cliente", "c1", nombre="Ferretería Tornillo"),
        responde("No encontré a ese cliente"),
    )

    with caplog.at_level(logging.INFO, logger="pipelines.agente.grafo"):
        await preguntar(agente, "¿Pedidos de Ferretería Tornillo?", hilo())

    log = caplog.text
    assert "buscar_cliente(nombre)" in log
    assert "claves [encontrados, error, sugerencia] (con error)" in log
    assert "Tornillo" not in log
    assert "No hay ningún cliente" not in log


# --- Errores del proveedor y configuración ------------------------------------


async def test_un_error_del_sdk_se_traduce_a_agente_proveedor_error(
    armar: Callable[..., tuple[Agente, ModeloFalso]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    agente, modelo = armar()

    def fallar(*args: object, **kwargs: object) -> ChatResult:
        respuesta = httpx2.Response(429, request=httpx2.Request("POST", "https://api.example.com"))
        raise anthropic.RateLimitError("x", response=respuesta, body=None)

    monkeypatch.setattr(ModeloFalso, "_generate", fallar)

    with pytest.raises(AgenteProveedorError) as info:
        await preguntar(agente, "Pedidos del 102", hilo())

    assert info.value.error.kind == "rate_limit"
    assert info.value.error.retryable


def test_crear_modelo_sin_api_key_lanza_agente_config_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

    with pytest.raises(AgenteConfigError, match="ANTHROPIC_API_KEY"):
        crear_modelo()


# --- Traza --------------------------------------------------------------------


def turno_de_ejemplo() -> list[BaseMessage]:
    """Los mensajes de un turno como el de la traza de ejemplo de la consigna."""
    return [
        HumanMessage("¿Cuántos pedidos tuvo el cliente 102 y cuál fue el total?"),
        pide("buscar_pedidos", "c1", cliente_id=102),
        ToolMessage('{"pedidos": 3, "total": 14500}', tool_call_id="c1", name="buscar_pedidos"),
        responde("El cliente 102 tuvo 3 pedidos por un total de $14.500."),
    ]


def test_construir_traza_devuelve_los_pasos_react_serializables() -> None:
    pasos = construir_traza(turno_de_ejemplo())

    assert [p["paso"] for p in pasos] == ["usuario", "decision", "observacion", "respuesta"]
    assert pasos[1]["herramientas"] == [{"nombre": "buscar_pedidos", "argumentos": {"cliente_id": 102}}]
    assert pasos[2]["resultado"] == {"pedidos": 3, "total": 14500}
    json.dumps(pasos)  # no lanza: todo es serializable


def test_construir_traza_conserva_resultados_que_no_son_json() -> None:
    error = ToolMessage("Error: cliente_id inválido", tool_call_id="c1", name="buscar_pedidos")

    assert construir_traza([error])[0]["resultado"] == "Error: cliente_id inválido"


def test_formatear_traza_sigue_el_formato_del_ejemplo() -> None:
    texto = formatear_traza(turno_de_ejemplo())

    assert texto.splitlines() == [
        'Usuario: "¿Cuántos pedidos tuvo el cliente 102 y cuál fue el total?"',
        "→ El agente decide usar la herramienta: buscar_pedidos(cliente_id=102)",
        '→ La herramienta buscar_pedidos devuelve: {"pedidos": 3, "total": 14500}',
        "→ El agente no pide más herramientas → responde.",
        'Respuesta: "El cliente 102 tuvo 3 pedidos por un total de $14.500."',
    ]


def test_formatear_traza_muestra_el_razonamiento_antes_de_la_herramienta() -> None:
    """Si el modelo escribe por qué usa la herramienta, la traza lo muestra antes de la llamada."""
    decision = AIMessage(
        content="Busco los pedidos del cliente 102.",
        tool_calls=[{"name": "buscar_pedidos", "args": {"cliente_id": 102}, "id": "c1"}],
    )

    lineas = formatear_traza([decision]).splitlines()

    assert lineas == [
        "→ El agente razona: Busco los pedidos del cliente 102.",
        "→ El agente decide usar la herramienta: buscar_pedidos(cliente_id=102)",
    ]
    assert construir_traza([decision])[0]["razonamiento"] == "Busco los pedidos del cliente 102."


def test_el_sistema_pide_explicar_cada_herramienta_antes_de_usarla() -> None:
    assert "Antes de usar una herramienta" in SISTEMA


# --- Demo y traza del repo ------------------------------------------------------


async def test_el_escenario_del_demo_guarda_la_traza_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Con un escenario de un turno, el demo imprime la traza y escribe el JSON."""
    escenario = (demo.Conversacion("prueba", "Multi-paso", ("¿Pedidos de Distribuidora Norte?",)),)
    monkeypatch.setattr(demo, "ESCENARIO", escenario)
    agente = crear_agente(
        ModeloFalso(
            respuestas=[
                pide("buscar_cliente", "c1", nombre="Distribuidora Norte"),
                pide("buscar_pedidos", "c2", cliente_id=102),
                responde("3 pedidos por $14.500"),
            ]
        ),
        MemorySaver(),
    )

    await demo.correr_escenario(agente, tmp_path)

    traza = json.loads((tmp_path / "traza_ejemplo.json").read_text(encoding="utf-8"))
    turno = traza["conversaciones"][0]["turnos"][0]
    assert traza["recursion_limit"] == RECURSION_LIMIT
    assert turno["llamadas_a_herramientas"] == 2
    assert 'Respuesta: "3 pedidos por $14.500"' in capsys.readouterr().out


def test_publicar_log_reemplaza_solo_si_la_corrida_salio_bien(tmp_path: Path) -> None:
    """Una corrida fallida descarta su log parcial y no toca el log guardado."""
    destino = tmp_path / "traza_ejemplo.log"
    destino.write_text("log bueno anterior\n", encoding="utf-8")
    raiz = logging.getLogger()

    for exito, esperado in ((False, "log bueno anterior"), (True, "corrida nueva")):
        parcial = tmp_path / "traza_ejemplo.log.parcial"
        handler = logging.FileHandler(parcial, mode="w", encoding="utf-8", delay=True)
        handler.setFormatter(logging.Formatter("%(message)s"))
        raiz.addHandler(handler)
        raiz.warning("corrida nueva")

        demo.publicar_log(handler, destino, exito=exito)

        assert handler not in raiz.handlers
        assert not parcial.exists()
        assert destino.read_text(encoding="utf-8").strip() == esperado


async def test_el_demo_no_esconde_errores_que_no_son_del_agente(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Un ``ValueError`` que no es del agente es un bug: se propaga, no sale como código 1."""

    async def con_bug(*args: object, **kwargs: object) -> None:
        raise ValueError("contenido malformado")

    monkeypatch.setattr(demo, "correr_pregunta", con_bug)
    args = argparse.Namespace(pregunta="Hola", thread="t", db=tmp_path / "db.sqlite", trazas=tmp_path)

    with pytest.raises(ValueError, match="malformado"):
        await demo.ejecutar(args, ModeloFalso(respuestas=[]))


async def test_el_demo_devuelve_1_ante_una_pregunta_vacia(tmp_path: Path) -> None:
    args = argparse.Namespace(pregunta=" ", thread="t", db=tmp_path / "db.sqlite", trazas=tmp_path)

    assert await demo.ejecutar(args, ModeloFalso(respuestas=[])) == 1


EJEMPLO_DE_LA_CONSIGNA = "¿Cuántos pedidos tuvo el cliente 102 y cuál fue el total?"


def test_el_escenario_empieza_con_el_ejemplo_de_la_consigna_y_su_seguimiento() -> None:
    primera = demo.ESCENARIO[0]

    assert primera.preguntas == (EJEMPLO_DE_LA_CONSIGNA, "¿Y el último?")


def test_la_traza_del_repo_incluye_el_ejemplo_de_la_consigna_con_su_razonamiento() -> None:
    """La traza real tiene el ejemplo de la consigna, y cada decisión explica su porqué."""
    traza = json.loads(TRAZA_DEL_REPO.read_text(encoding="utf-8"))
    turnos = [t for c in traza["conversaciones"] for t in c["turnos"]]
    decisiones = [p for t in turnos for p in t["pasos"] if p["paso"] == "decision"]

    assert turnos[0]["pregunta"] == EJEMPLO_DE_LA_CONSIGNA
    assert turnos[0]["llamadas_a_herramientas"] >= 1
    assert decisiones and all(d["razonamiento"] for d in decisiones)


def test_la_traza_del_repo_muestra_razonamiento_multi_paso() -> None:
    """La traza incluida en el repo tiene un turno con 2 o más llamadas a herramientas."""
    traza = json.loads(TRAZA_DEL_REPO.read_text(encoding="utf-8"))
    turnos = [t for c in traza["conversaciones"] for t in c["turnos"]]

    assert max(t["llamadas_a_herramientas"] for t in turnos) >= 2
    assert all(t["pasos"][-1]["paso"] == "respuesta" for t in turnos)


def test_el_agente_no_importa_el_sdk_de_anthropic() -> None:
    """Encapsulamiento: ``anthropic`` y ``langchain_anthropic`` solo se importan en providers/."""
    carpeta = Path(grafo.__file__).parent
    for archivo in carpeta.glob("*.py"):
        arbol = ast.parse(archivo.read_text(encoding="utf-8"))
        importados = {alias.name for n in ast.walk(arbol) if isinstance(n, ast.Import) for alias in n.names}
        importados |= {n.module for n in ast.walk(arbol) if isinstance(n, ast.ImportFrom) and n.module}
        raices = {nombre.split(".")[0] for nombre in importados}
        assert not raices & {"anthropic", "langchain_anthropic", "openai"}, archivo.name
