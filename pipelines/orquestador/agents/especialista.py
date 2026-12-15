"""Ejecución de un especialista: de la instrucción del supervisor a una ``Contribucion``.

Cada especialista es un agente ReAct propio (``create_agent``) con sus
herramientas acotadas. Este módulo concentra lo que tienen en común:

- **Contexto mínimo.** El especialista no recibe el historial del sistema:
  recibe solo la instrucción del supervisor y, si hace falta, el contexto
  que el grafo le pasa (al analista, los aportes del investigador). Así cada
  agente ve lo que necesita y nada más (evita la "contaminación de
  contexto").
- **Resultado rastreable.** Su ida y vuelta interno con las herramientas no
  vuelve al estado compartido: se resume en una ``Contribucion`` con el texto
  final, las herramientas que usó y sus argumentos.
- **Techo de pasos propio.** Si el especialista no converge, se corta y su
  aporte queda marcado como incompleto, en vez de tirar abajo todo el grafo:
  el supervisor decide qué hacer con eso.
"""

import logging
from collections.abc import Sequence

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.errors import GraphRecursionError
from langgraph.graph.state import CompiledStateGraph

from llm_client.providers.langchain_anthropic import MOTIVO_TRUNCADO
from pipelines.orquestador.state import Contribucion, LlamadaHerramienta, NombreEspecialista

logger = logging.getLogger(__name__)

AgenteEspecialista = CompiledStateGraph
"""Un especialista compilado: el grafo ReAct que devuelve ``create_agent``."""

RECURSION_LIMIT_ESPECIALISTA = 12
"""Máximo de pasos internos de un especialista por instrucción.

Cada ronda de herramientas son dos pasos (modelo y herramientas), así que
alcanza para 5 rondas y la respuesta. Es más que suficiente para una
instrucción acotada; si no le alcanza, la instrucción era demasiado amplia.
"""

SIN_CONCLUSION = "No llegué a un resultado dentro del límite de pasos."
"""Contenido del aporte de un especialista que agotó su límite de pasos."""


def armar_pedido(instruccion: str, contexto: str | None) -> HumanMessage:
    """Arma el único mensaje que recibe el especialista: instrucción y contexto.

    El contexto va separado y rotulado para que el especialista distinga lo
    que tiene que hacer de los datos con los que trabaja.
    """
    texto = f"INSTRUCCIÓN DEL SUPERVISOR:\n{instruccion}"
    if contexto:
        texto += f"\n\nCONTEXTO (aportes previos del equipo):\n{contexto}"
    return HumanMessage(texto)


def fue_truncada(mensaje: BaseMessage) -> bool:
    """Indica si el modelo cortó la respuesta por el límite de tokens.

    Una respuesta cortada tiene un texto que parece normal pero le falta el
    final (por ejemplo, la mitad de una lista de reglas). Sin esta revisión
    llegaría al supervisor y a la síntesis como si estuviera completa.
    """
    return mensaje.response_metadata.get("stop_reason") == MOTIVO_TRUNCADO


def herramientas_usadas(mensajes: Sequence[BaseMessage]) -> list[LlamadaHerramienta]:
    """Lista las herramientas que pidió el especialista, en orden, con sus argumentos."""
    return [
        {"nombre": llamada["name"], "argumentos": dict(llamada["args"])}
        for mensaje in mensajes
        if isinstance(mensaje, AIMessage)
        for llamada in mensaje.tool_calls
    ]


async def ejecutar_especialista(
    agente: AgenteEspecialista,
    nombre: NombreEspecialista,
    instruccion: str,
    ronda: int,
    contexto: str | None = None,
) -> Contribucion:
    """Ejecuta el especialista con la instrucción y devuelve su aporte firmado.

    Si alcanza ``RECURSION_LIMIT_ESPECIALISTA``, el aporte sale con
    ``completa=False`` y las herramientas quedan sin registrar (el estado
    interno del especialista se descarta). Si su respuesta final se cortó
    por el límite de tokens, el aporte conserva el texto parcial pero
    también sale con ``completa=False``, para que el supervisor lo vea. Los errores del SDK no se atrapan
    acá: los traduce ``orquestar``, igual que los del supervisor.
    """
    config: RunnableConfig = {"recursion_limit": RECURSION_LIMIT_ESPECIALISTA}
    pedido = armar_pedido(instruccion, contexto)
    logger.info(
        "%s (ronda %d): recibe una instrucción de %d caracteres%s",
        nombre,
        ronda,
        len(instruccion),
        f" y {len(contexto)} de contexto" if contexto else "",
    )
    try:
        resultado = await agente.ainvoke({"messages": [pedido]}, config)
    except GraphRecursionError:
        logger.warning("%s no llegó a un resultado en %d pasos", nombre, RECURSION_LIMIT_ESPECIALISTA)
        return Contribucion(
            agente=nombre,
            ronda=ronda,
            instruccion=instruccion,
            contenido=SIN_CONCLUSION,
            herramientas=[],
            completa=False,
        )

    mensajes: list[BaseMessage] = resultado["messages"]
    herramientas = herramientas_usadas(mensajes)
    contenido = mensajes[-1].text
    completa = not fue_truncada(mensajes[-1])
    if not completa:
        logger.warning("%s (ronda %d): la respuesta se cortó por el límite de tokens", nombre, ronda)
    logger.info(
        "%s (ronda %d): aporta %d caracteres tras usar %s",
        nombre,
        ronda,
        len(contenido),
        ", ".join(h["nombre"] for h in herramientas) or "ninguna herramienta",
    )
    return Contribucion(
        agente=nombre,
        ronda=ronda,
        instruccion=instruccion,
        contenido=contenido,
        herramientas=herramientas,
        completa=completa,
    )
