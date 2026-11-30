"""Agente climatológico con ciclo ReAct y memoria por checkpoints (LangGraph).

El grafo tiene dos nodos que forman un ciclo:

- ``agent``: el LLM razona sobre el historial y decide si necesita llamar a
  una herramienta (Reason/Act).
- ``tools``: un ``ToolNode`` ejecuta las llamadas pedidas y devuelve los
  resultados como ``ToolMessage`` (Observe), que vuelven al agente.

``tools_condition`` corta el ciclo hacia ``END`` solo cuando el último mensaje
del LLM no pide herramientas. Por qué un checkpointer: ``MemorySaver`` guarda
el estado tras cada nodo, indexado por ``thread_id``; al volver a invocar con
el mismo ``thread_id`` el grafo retoma el historial y el agente entiende
preguntas que dependen del contexto, como "¿Y en Londres?".

Requiere la variable de entorno ``ANTHROPIC_API_KEY`` (también se lee de ``.env``).

Uso::

    uv run python ejercicios/agente_clima.py

Tests::

    uv run pytest ejercicios
"""

import asyncio
from typing import Annotated, TypedDict

from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

# Carga ANTHROPIC_API_KEY desde .env si no está exportada en la terminal.
load_dotenv()


# 1. Estado del agente
class AgentState(TypedDict):
    """Estado que viaja por el grafo y que el checkpointer persiste.

    El reducer ``add_messages`` concatena los mensajes que devuelve cada nodo
    en vez de sobrescribir la lista: así el historial crece con cada
    observación y el LLM ve toda la conversación.
    """

    messages: Annotated[list[BaseMessage], add_messages]


# 2. Herramientas
def get_weather(location: str) -> str:
    """Consulta el clima actual."""
    # Respuesta fija: el ejercicio trata sobre el ciclo y la memoria, no sobre
    # una API de clima real.
    return "Soleado, 22°C"


tools = [get_weather]
tool_node = ToolNode(tools)

# 3. LLM con herramientas vinculadas: bind_tools le envía al modelo el esquema
# de get_weather para que pueda decidir llamarla. Haiku es el equivalente a
# gpt-4o-mini de la consigna (modelo chico y barato). Sin `temperature`: la
# familia Claude 5 la rechaza con un error 400.
model = ChatAnthropic(model="claude-haiku-5-5").bind_tools(tools)


# 4. Nodos
async def call_model(state: AgentState) -> dict[str, list[BaseMessage]]:
    """Nodo ``agent``: invoca al LLM con todo el historial y agrega su respuesta.

    Devuelve solo el mensaje nuevo; ``add_messages`` se encarga de sumarlo al
    historial existente.
    """
    response = await model.ainvoke(state["messages"])
    return {"messages": [response]}


# 5. Orquestación del grafo
workflow = StateGraph(AgentState)

workflow.add_node("agent", call_model)
workflow.add_node("tools", tool_node)

workflow.add_edge(START, "agent")
# tools_condition devuelve "tools" si el último AIMessage tiene tool_calls y
# END si no: el grafo termina solo cuando el LLM deja de pedir herramientas.
workflow.add_conditional_edges("agent", tools_condition)
# Cierra el ciclo ReAct: las observaciones de las herramientas vuelven al LLM.
workflow.add_edge("tools", "agent")

# 6. Persistencia
memory = MemorySaver()
app = workflow.compile(checkpointer=memory)


async def main() -> None:
    """Hace dos preguntas en el mismo hilo para mostrar la memoria del agente.

    La segunda ("¿Y en Londres?") solo tiene sentido si el agente recuerda la
    primera, que recupera del checkpoint gracias al mismo ``thread_id``.
    """
    # Identificador de sesión para persistencia
    thread_config: RunnableConfig = {"configurable": {"thread_id": "dev_test_01"}}

    # Primera interacción
    print("--- Paso 1 ---")
    respuesta = await app.ainvoke(
        {"messages": [HumanMessage(content="¿Qué tiempo hace en Madrid?")]},
        thread_config,
    )
    print(respuesta["messages"][-1].content)

    # Segunda interacción (reanudando desde checkpoint)
    print("--- Paso 2 ---")
    respuesta = await app.ainvoke(
        {"messages": [HumanMessage(content="¿Y en Londres?")]},
        thread_config,
    )
    print(respuesta["messages"][-1].content)


if __name__ == "__main__":
    asyncio.run(main())
