"""Patrón Supervisor en LangGraph: un LLM decide qué especialista trabaja.

Topología jerárquica con tres nodos:

- ``supervisor``: no hace el trabajo, solo **coordina**. En cada paso lee el
  historial y le pide al LLM una salida estructurada
  ``{"next_agent": "Analista" | "Escritor" | "FINALIZAR"}``.
- ``Analista`` y ``Escritor``: los especialistas, que **ejecutan**. Acá son
  funciones fijas (vienen dadas por la consigna) que agregan su resultado al
  historial.

Los especialistas siempre devuelven el control al supervisor (aristas fijas),
y el supervisor no tiene una ruta fija: su decisión, guardada en
``state["next"]``, elige la próxima arista (arista condicional). El ciclo
termina cuando el supervisor responde ``FINALIZAR``.

Salida esperada: supervisor → Analista → supervisor → Escritor → supervisor → fin.

Requiere la variable de entorno ``ANTHROPIC_API_KEY`` (también se lee de
``.env``). La consigna pide ``OPENAI_API_KEY``; el proyecto usa Anthropic.

Uso::

    uv run python ejercicios/supervisor.py

Tests::

    uv run pytest ejercicios
"""

import asyncio
from typing import Annotated, Literal, TypedDict, get_args

from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_core.runnables import Runnable, RunnableConfig
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages
from langgraph.graph.state import CompiledStateGraph

# Carga ANTHROPIC_API_KEY desde .env si no está exportada en la terminal.
load_dotenv()

Siguiente = Literal["Analista", "Escritor", "FINALIZAR"]
"""Las únicas decisiones posibles del supervisor."""

OPCIONES: tuple[str, ...] = get_args(Siguiente)

# Límite de pasos del grafo. Una corrida correcta usa 5 (3 del supervisor y 2
# de los especialistas); si el prompt no deja claro cuándo FINALIZAR, el grafo
# entraría en bucle y este límite lo corta antes de gastar tokens de más.
LIMITE_DE_PASOS = 10


# 1. Estado global
class AgentState(TypedDict):
    """Estado que comparten todos los nodos del grafo.

    - ``messages``: el historial. El reducer ``add_messages`` suma los mensajes
      que devuelve cada nodo en vez de reemplazar la lista.
    - ``next``: la última decisión del supervisor. La lee la arista
      condicional para saber a qué nodo ir.
    """

    messages: Annotated[list[BaseMessage], add_messages]
    next: str


# 2. Supervisor
class Decision(TypedDict):
    """Salida estructurada que el supervisor le pide al LLM.

    Un ``Literal`` en vez de un ``str`` libre: el esquema que recibe el modelo
    enumera las tres opciones válidas, así no puede inventar un nodo.
    """

    next_agent: Siguiente


SISTEMA = """Sos el supervisor de un equipo que arma informes. Tu único \
trabajo es decidir quién trabaja a continuación; nunca hacés el trabajo vos.

Equipo:
- Analista: procesa los datos y obtiene las cifras.
- Escritor: redacta el informe a partir del análisis del Analista.

Orden obligatorio:
1. Si el Analista todavía no participó, respondé "Analista".
2. Si el Analista ya participó y el Escritor todavía no, respondé "Escritor".
3. Si el Escritor ya entregó el informe, el informe está listo: respondé \
"FINALIZAR". No vuelvas a llamar a ningún agente.

Cada mensaje del historial indica entre corchetes quién lo escribió."""


def historial_con_autores(mensajes: list[BaseMessage]) -> str:
    """Convierte el historial en texto, con el autor de cada mensaje.

    Por qué: los especialistas firman sus mensajes con ``name``, pero la API de
    Anthropic descarta ese campo. Sin esta conversión el supervisor no sabría
    si "Datos procesados" lo escribió el Analista o el usuario, y no podría
    seguir el orden.
    """
    return "\n".join(f"[{m.name or 'Usuario'}] {m.content}" for m in mensajes)


def crear_decisor() -> Runnable[list[BaseMessage], Decision]:
    """Crea el LLM del supervisor con salida estructurada ``Decision``.

    Haiku alcanza: la tarea es elegir una de tres opciones. Sin ``temperature``
    porque la familia Claude 5 la rechaza con un error 400.
    """
    modelo = ChatAnthropic(model="claude-haiku-5-5")
    return modelo.with_structured_output(Decision)  # type: ignore[return-value]


# Global para que los tests lo reemplacen por un decisor falso, sin red.
decisor: Runnable[list[BaseMessage], Decision] | None = None


async def supervisor_node(state: AgentState) -> dict[str, str]:
    """Nodo ``supervisor``: pregunta al LLM quién sigue y lo guarda en ``next``.

    No agrega mensajes al historial: el supervisor coordina, no produce
    contenido. Devuelve ``{"next": ...}`` como pide la consigna.
    """
    global decisor
    if decisor is None:
        decisor = crear_decisor()
    decision = await decisor.ainvoke(
        [
            SystemMessage(content=SISTEMA),
            HumanMessage(content=historial_con_autores(state["messages"])),
        ]
    )
    siguiente = decision.get("next_agent") if isinstance(decision, dict) else None
    # Sin esta validación, una respuesta fuera del esquema terminaría en un
    # KeyError poco claro dentro de la arista condicional.
    if siguiente not in OPCIONES:
        raise ValueError(f"El supervisor devolvió una decisión inválida: {decision!r}")
    return {"next": siguiente}


# 3. Especialistas (dados por la consigna)
def analyst_node(state: AgentState) -> dict[str, list[BaseMessage]]:
    """Nodo ``Analista``: devuelve un análisis fijo, firmado con su nombre."""
    return {"messages": [HumanMessage(content="Datos procesados: +20% incremento.", name="Analista")]}


def writer_node(state: AgentState) -> dict[str, list[BaseMessage]]:
    """Nodo ``Escritor``: devuelve un informe fijo, firmado con su nombre."""
    return {
        "messages": [HumanMessage(content="El informe está listo: Crecimiento positivo.", name="Escritor")]
    }


# 4. Grafo
def construir_grafo() -> CompiledStateGraph:
    """Arma y compila el grafo del patrón Supervisor.

    Está en una función para que cada test compile un grafo limpio.
    """
    builder = StateGraph(AgentState)

    builder.add_node("supervisor", supervisor_node)
    builder.add_node("Analista", analyst_node)
    builder.add_node("Escritor", writer_node)

    builder.set_entry_point("supervisor")

    # Los especialistas siempre vuelven al supervisor: él decide qué sigue.
    builder.add_edge("Analista", "supervisor")
    builder.add_edge("Escritor", "supervisor")

    # La única ruta dinámica: la decisión del supervisor elige el próximo nodo.
    builder.add_conditional_edges(
        "supervisor",
        lambda s: s["next"],
        {"Analista": "Analista", "Escritor": "Escritor", "FINALIZAR": END},
    )
    return builder.compile()


graph = construir_grafo()


async def recorrido(pedido: str) -> list[str]:
    """Ejecuta el grafo con ``astream`` y devuelve los nodos en orden de ejecución.

    ``stream_mode="updates"`` emite un evento por nodo terminado, con lo que
    ese nodo devolvió; alcanza para reconstruir la secuencia.
    """
    config: RunnableConfig = {"recursion_limit": LIMITE_DE_PASOS}
    nodos: list[str] = []
    async for evento in graph.astream(
        {"messages": [HumanMessage(content=pedido)]}, config, stream_mode="updates"
    ):
        for nodo, salida in evento.items():
            nodos.append(nodo)
            if nodo == "supervisor":
                print(f"supervisor → decide: {salida['next']}")
            else:
                print(f"{nodo} → {salida['messages'][-1].content}")
    return nodos


async def main() -> None:
    """Corre el ejemplo de la consigna y muestra la secuencia completa."""
    nodos = await recorrido("Necesito un reporte sobre ventas.")
    print("\nSecuencia:", " → ".join([*nodos, "fin"]))


if __name__ == "__main__":
    asyncio.run(main())
