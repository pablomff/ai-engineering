"""Tests del patrón Supervisor (``supervisor.py``), con un decisor falso y sin red.

El decisor falso reemplaza al LLM del supervisor: devuelve decisiones en el
orden indicado y guarda lo que recibe, para verificar tanto el recorrido del
grafo como lo que se le muestra al modelo.

Correr con::

    uv run pytest ejercicios
"""

from collections.abc import Sequence
from typing import Literal, get_args, get_type_hints

import pytest
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langgraph.errors import GraphRecursionError
from langgraph.graph import END
from langgraph.graph.message import add_messages

import supervisor as sv


class DecisorFalso:
    """Sustituto del LLM con salida estructurada: devuelve ``decisiones`` en orden."""

    def __init__(self, decisiones: Sequence[object]) -> None:
        """Guarda el guion de decisiones e inicia el registro de llamadas vacío."""
        self._decisiones: list[object] = list(decisiones)
        self.llamadas: list[list[BaseMessage]] = []

    async def ainvoke(self, mensajes: list[BaseMessage]) -> object:
        """Registra los mensajes recibidos y devuelve la próxima decisión."""
        self.llamadas.append(list(mensajes))
        return self._decisiones.pop(0)


@pytest.fixture
def usar_decisor(monkeypatch: pytest.MonkeyPatch):  # noqa: ANN201
    """Devuelve una función que instala un DecisorFalso en lugar del LLM."""

    def instalar(*decisiones: object) -> DecisorFalso:
        falso = DecisorFalso(decisiones)
        monkeypatch.setattr(sv, "decisor", falso)
        return falso

    return instalar


def decide(agente: str) -> dict[str, str]:
    """Arma la salida estructurada que devolvería el LLM."""
    return {"next_agent": agente}


# --- Piezas pedidas por la consigna ----------------------------------------


def test_estado_tiene_messages_con_add_messages_y_next() -> None:
    hints = get_type_hints(sv.AgentState, include_extras=True)

    assert hints["messages"].__origin__ == list[BaseMessage]
    assert hints["messages"].__metadata__ == (add_messages,)
    assert hints["next"] is str


def test_decision_es_un_literal_con_las_tres_opciones() -> None:
    anotacion = get_type_hints(sv.Decision)["next_agent"]

    assert anotacion.__origin__ is Literal
    assert get_args(anotacion) == ("Analista", "Escritor", "FINALIZAR")


def test_el_decisor_real_usa_salida_estructurada_de_haiku() -> None:
    """``with_structured_output`` envuelve al modelo y fuerza la herramienta ``Decision``."""
    decisor = sv.crear_decisor()
    modelo = decisor.first  # type: ignore[attr-defined]

    assert modelo.bound.model == "claude-haiku-5-5"
    assert [t["name"] for t in modelo.kwargs["tools"]] == ["Decision"]


def test_el_prompt_indica_el_orden_y_cuando_finalizar() -> None:
    texto = sv.SISTEMA

    assert texto.index("Analista") < texto.index("Escritor")
    assert '"FINALIZAR"' in texto
    assert "nunca hacés el trabajo" in texto


def test_grafo_tiene_nodos_entrada_y_aristas_del_patron() -> None:
    grafo = sv.graph.get_graph()
    aristas = {(a.source, a.target, a.conditional) for a in grafo.edges}

    assert {"supervisor", "Analista", "Escritor"} <= set(grafo.nodes)
    assert ("__start__", "supervisor", False) in aristas
    assert ("Analista", "supervisor", False) in aristas
    assert ("Escritor", "supervisor", False) in aristas
    assert ("supervisor", "Analista", True) in aristas
    assert ("supervisor", "Escritor", True) in aristas
    assert ("supervisor", END, True) in aristas


# --- Recorrido ---------------------------------------------------------------


async def test_recorrido_esperado_de_la_consigna(usar_decisor) -> None:  # noqa: ANN001
    usar_decisor(decide("Analista"), decide("Escritor"), decide("FINALIZAR"))

    nodos = await sv.recorrido("Necesito un reporte sobre ventas.")

    assert nodos == ["supervisor", "Analista", "supervisor", "Escritor", "supervisor"]


async def test_el_supervisor_ve_quien_escribio_cada_mensaje(usar_decisor) -> None:  # noqa: ANN001
    """Anthropic descarta ``name``: el autor tiene que llegar dentro del texto."""
    falso = usar_decisor(decide("Analista"), decide("Escritor"), decide("FINALIZAR"))

    await sv.recorrido("Necesito un reporte sobre ventas.")

    sistema, historial = falso.llamadas[-1]
    assert isinstance(sistema, SystemMessage)
    assert historial.content == (
        "[Usuario] Necesito un reporte sobre ventas.\n"
        "[Analista] Datos procesados: +20% incremento.\n"
        "[Escritor] El informe está listo: Crecimiento positivo."
    )


async def test_el_supervisor_no_agrega_mensajes(usar_decisor) -> None:  # noqa: ANN001
    """Coordina, no produce: solo los especialistas suman mensajes."""
    usar_decisor(decide("Analista"), decide("Escritor"), decide("FINALIZAR"))

    final = await sv.graph.ainvoke({"messages": [HumanMessage(content="Reporte")]})

    assert [m.name for m in final["messages"]] == [None, "Analista", "Escritor"]
    assert final["next"] == "FINALIZAR"


async def test_un_supervisor_que_nunca_finaliza_lo_corta_el_limite(usar_decisor) -> None:  # noqa: ANN001
    """Si el prompt no deja claro cuándo FINALIZAR, el grafo entra en bucle."""
    usar_decisor(*[decide("Analista")] * 20)

    with pytest.raises(GraphRecursionError):
        await sv.recorrido("Necesito un reporte sobre ventas.")


@pytest.mark.parametrize("respuesta", [decide("Gerente"), {}, None])
async def test_decision_invalida_da_un_error_claro(usar_decisor, respuesta: object) -> None:  # noqa: ANN001
    usar_decisor(respuesta)

    with pytest.raises(ValueError, match="decisión inválida"):
        await sv.recorrido("Necesito un reporte sobre ventas.")
