import uuid
from collections.abc import Sequence
from typing import get_type_hints

import pytest
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableBinding, RunnableConfig
from langchain_anthropic import ChatAnthropic
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START
from langgraph.graph.message import add_messages
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode

import agente_clima as ag


class ModeloFalso:
    """Sustituto del LLM: devuelve ``respuestas`` en orden y guarda lo que recibe."""

    def __init__(self, respuestas: Sequence[AIMessage]) -> None:
        """Guarda el guion de respuestas e inicia el registro de llamadas vacío."""
        self._respuestas: list[AIMessage] = list(respuestas)
        self.llamadas: list[list[BaseMessage]] = []

    async def ainvoke(self, mensajes: list[BaseMessage]) -> AIMessage:
        """Registra una copia del historial recibido y devuelve la próxima respuesta."""
        self.llamadas.append(list(mensajes))
        return self._respuestas.pop(0)


def pide_clima(ciudad: str, id_llamada: str) -> AIMessage:
    """Arma un AIMessage en el que el LLM pide ejecutar ``get_weather``."""
    return AIMessage(
        content="",
        tool_calls=[{"name": "get_weather", "args": {"location": ciudad}, "id": id_llamada}],
    )


def hilo_nuevo() -> RunnableConfig:
    """Config con un thread_id único, para que los tests no compartan memoria."""
    return {"configurable": {"thread_id": str(uuid.uuid4())}}


@pytest.fixture
def usar_modelo(monkeypatch: pytest.MonkeyPatch):  # noqa: ANN201
    """Devuelve una función que instala un ModeloFalso en lugar del LLM real.

    ``call_model`` lee la variable global ``model`` en cada llamada, así que
    reemplazarla en el módulo alcanza para que el grafo use el falso.
    """

    def instalar(*respuestas: AIMessage) -> ModeloFalso:
        falso = ModeloFalso(respuestas)
        monkeypatch.setattr(ag, "model", falso)
        return falso

    return instalar


# --- Piezas pedidas por la consigna ----------------------------------------


def test_estado_usa_add_messages() -> None:
    """``messages`` debe ser Annotated[list[BaseMessage], add_messages]."""
    anotacion = get_type_hints(ag.AgentState, include_extras=True)["messages"]

    assert anotacion.__origin__ == list[BaseMessage]
    assert anotacion.__metadata__ == (add_messages,)


def test_get_weather_devuelve_clima_fijo() -> None:
    assert ag.get_weather("Madrid") == "Soleado, 22°C"


def test_tool_node_envuelve_get_weather() -> None:
    assert isinstance(ag.tool_node, ToolNode)
    assert list(ag.tool_node.tools_by_name) == ["get_weather"]


def test_modelo_es_haiku_sin_temperatura_y_con_tools() -> None:
    """``bind_tools`` devuelve un RunnableBinding que envuelve al ChatAnthropic."""
    assert isinstance(ag.model, RunnableBinding)
    assert isinstance(ag.model.bound, ChatAnthropic)
    assert ag.model.bound.model == "claude-haiku-5-5"
    # Claude 5 rechaza `temperature`: no debe enviarse.
    assert ag.model.bound.temperature is None

    nombres = [t["name"] for t in ag.model.kwargs["tools"]]
    assert nombres == ["get_weather"]


def test_grafo_tiene_nodos_y_aristas_del_ciclo_react() -> None:
    grafo = ag.app.get_graph()
    aristas = {(a.source, a.target, a.conditional) for a in grafo.edges}

    assert {"agent", "tools"} <= set(grafo.nodes)
    assert (START, "agent", False) in aristas
    assert ("tools", "agent", False) in aristas
    # tools_condition: desde agent se puede ir a tools o terminar.
    assert ("agent", "tools", True) in aristas
    assert ("agent", END, True) in aristas


def test_app_compilado_con_memory_saver() -> None:
    assert isinstance(ag.memory, MemorySaver)
    assert isinstance(ag.app, CompiledStateGraph)
    assert ag.app.checkpointer is ag.memory


# --- Ciclo ReAct -------------------------------------------------------------


async def test_ciclo_react_usa_la_herramienta_y_responde(usar_modelo) -> None:  # noqa: ANN001
    """Human → AI(tool_call) → ToolMessage → AI final, y el LLM ve la observación."""
    falso = usar_modelo(pide_clima("Madrid", "call_1"), AIMessage(content="En Madrid: soleado, 22°C"))

    resultado = await ag.app.ainvoke(
        {"messages": [HumanMessage(content="¿Qué tiempo hace en Madrid?")]}, hilo_nuevo()
    )
    mensajes = resultado["messages"]

    assert [type(m) for m in mensajes] == [HumanMessage, AIMessage, ToolMessage, AIMessage]
    observacion = mensajes[2]
    assert observacion.content == "Soleado, 22°C"
    assert observacion.tool_call_id == "call_1"
    assert mensajes[-1].content == "En Madrid: soleado, 22°C"

    # tools → agent: la segunda llamada al LLM incluye el resultado de la tool.
    assert len(falso.llamadas) == 2
    assert falso.llamadas[1][-1] == observacion


async def test_termina_sin_herramientas_si_el_llm_no_las_pide(usar_modelo) -> None:  # noqa: ANN001
    falso = usar_modelo(AIMessage(content="¡Hola! ¿De qué ciudad querés el clima?"))

    resultado = await ag.app.ainvoke({"messages": [HumanMessage(content="Hola")]}, hilo_nuevo())

    assert [type(m) for m in resultado["messages"]] == [HumanMessage, AIMessage]
    assert len(falso.llamadas) == 1


async def test_el_ciclo_se_repite_mientras_el_llm_pida_herramientas(usar_modelo) -> None:  # noqa: ANN001
    """Dos rondas de herramientas antes de la respuesta final: 3 llamadas al LLM."""
    falso = usar_modelo(
        pide_clima("Madrid", "call_1"),
        pide_clima("Londres", "call_2"),
        AIMessage(content="Ambas soleadas"),
    )

    resultado = await ag.app.ainvoke(
        {"messages": [HumanMessage(content="Clima en Madrid y Londres")]}, hilo_nuevo()
    )

    tool_messages = [m for m in resultado["messages"] if isinstance(m, ToolMessage)]
    assert [m.tool_call_id for m in tool_messages] == ["call_1", "call_2"]
    assert len(falso.llamadas) == 3
    assert resultado["messages"][-1].content == "Ambas soleadas"


# --- Memoria con checkpoints -------------------------------------------------


async def test_mismo_thread_id_recuerda_la_conversacion(usar_modelo) -> None:  # noqa: ANN001
    """En el paso 2 el LLM recibe el historial del paso 1 más la pregunta nueva."""
    falso = usar_modelo(
        pide_clima("Madrid", "call_1"),
        AIMessage(content="En Madrid: soleado"),
        pide_clima("Londres", "call_2"),
        AIMessage(content="En Londres: soleado"),
    )
    config = hilo_nuevo()

    await ag.app.ainvoke({"messages": [HumanMessage(content="¿Qué tiempo hace en Madrid?")]}, config)
    resultado = await ag.app.ainvoke({"messages": [HumanMessage(content="¿Y en Londres?")]}, config)

    vistos_en_paso_2 = falso.llamadas[2]
    contenidos = [m.content for m in vistos_en_paso_2]
    assert contenidos[0] == "¿Qué tiempo hace en Madrid?"
    assert "En Madrid: soleado" in contenidos
    assert contenidos[-1] == "¿Y en Londres?"
    assert len(vistos_en_paso_2) == 5  # 4 del paso 1 + la pregunta nueva

    # add_messages concatenó: el estado final tiene los 8 mensajes de los dos pasos.
    assert len(resultado["messages"]) == 8
    assert resultado["messages"][-1].content == "En Londres: soleado"


async def test_otro_thread_id_no_tiene_memoria(usar_modelo) -> None:  # noqa: ANN001
    """Con un thread_id distinto, el LLM solo ve "¿Y en Londres?" sin contexto."""
    falso = usar_modelo(
        pide_clima("Madrid", "call_1"),
        AIMessage(content="En Madrid: soleado"),
        AIMessage(content="¿Londres qué? No sé de qué me hablás."),
    )

    await ag.app.ainvoke({"messages": [HumanMessage(content="¿Qué tiempo hace en Madrid?")]}, hilo_nuevo())
    await ag.app.ainvoke({"messages": [HumanMessage(content="¿Y en Londres?")]}, hilo_nuevo())

    assert [m.content for m in falso.llamadas[2]] == ["¿Y en Londres?"]


async def test_el_checkpoint_guarda_el_estado_del_hilo(usar_modelo) -> None:  # noqa: ANN001
    """El estado queda en el MemorySaver y se puede leer con el thread_id."""
    usar_modelo(pide_clima("Madrid", "call_1"), AIMessage(content="En Madrid: soleado"))
    config = hilo_nuevo()

    await ag.app.ainvoke({"messages": [HumanMessage(content="¿Qué tiempo hace en Madrid?")]}, config)
    snapshot = await ag.app.aget_state(config)

    assert len(snapshot.values["messages"]) == 4
    assert snapshot.next == ()  # terminó: no queda ningún nodo pendiente
    assert ag.memory.get_tuple(config) is not None


# --- main() ------------------------------------------------------------------


async def test_main_imprime_ambos_pasos_y_reusa_el_thread(
    usar_modelo,  # noqa: ANN001
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """main() imprime el último mensaje de cada paso usando un único thread."""
    # Grafo con memoria propia: el thread "dev_test_01" de main no se mezcla
    # con el MemorySaver global ni con otras corridas.
    monkeypatch.setattr(ag, "app", ag.workflow.compile(checkpointer=MemorySaver()))
    falso = usar_modelo(
        pide_clima("Madrid", "call_1"),
        AIMessage(content="En Madrid: soleado, 22°C"),
        pide_clima("Londres", "call_2"),
        AIMessage(content="En Londres: soleado, 22°C"),
    )

    await ag.main()

    salida = capsys.readouterr().out.splitlines()
    assert salida == [
        "--- Paso 1 ---",
        "En Madrid: soleado, 22°C",
        "--- Paso 2 ---",
        "En Londres: soleado, 22°C",
    ]
    # El paso 2 arrancó con el historial del paso 1: mismo thread_config.
    assert falso.llamadas[2][0].content == "¿Qué tiempo hace en Madrid?"
