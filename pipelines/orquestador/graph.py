"""Grafo del orquestador: topología jerárquica con un supervisor y dos especialistas.

Flujo::

    START -> supervisor --(rutear)--> investigador -> supervisor
                        \\-----------> analista     -> supervisor
                        \\-----------> sintesis     -> END

- ``supervisor``: decide quién trabaja a continuación y valida los aportes con
  su rúbrica (ver ``supervisor.py``). Es el único nodo con salidas dinámicas.
- ``investigador`` y ``analista``: ejecutan la instrucción del supervisor y
  siempre le devuelven el control (aristas fijas).
- ``sintesis``: redacta la respuesta final cuando el supervisor elige
  ``FINALIZAR`` (ver ``sintesis.py``).

La arista condicional es ``rutear``, que devuelve un ``Literal`` con los
nombres de los nodos: LangGraph lo usa para validar las rutas y para dibujar
el diagrama sin un mapa aparte.
"""

import logging
from dataclasses import dataclass
from typing import cast

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage
from langchain_core.retrievers import BaseRetriever
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from llm_client.providers.langchain_anthropic import (
    crear_chat_anthropic_desde_entorno,
    traducir_error_anthropic,
)
from pipelines.orquestador.agents.analyst_agent import crear_analista
from pipelines.orquestador.agents.especialista import AgenteEspecialista, ejecutar_especialista
from pipelines.orquestador.agents.research_agent import crear_investigador
from pipelines.orquestador.exceptions import (
    ConsultaVaciaError,
    OrquestadorConfigError,
    OrquestadorError,
    OrquestadorProveedorError,
    OrquestadorSinConclusionError,
)
from pipelines.orquestador.sintesis import crear_nodo_sintesis
from pipelines.orquestador.state import (
    Contribucion,
    Decision,
    Destino,
    EstadoOrquestador,
    NombreEspecialista,
)
from pipelines.orquestador.supervisor import MAX_DECISIONES, crear_nodo_supervisor

logger = logging.getLogger(__name__)

Orquestador = CompiledStateGraph
"""El grafo compilado, listo para invocar."""

MAX_TOKENS = 2048
"""Límite de tokens de cada respuesta del modelo.

Alcanza para una decisión con su instrucción, un aporte o la respuesta final.
Con 1024, una decisión del supervisor llegó a cortarse a mitad del JSON."""

def limite_de_pasos(max_decisiones: int) -> int:
    """Techo de pasos del grafo para un supervisor con ``max_decisiones``, como red de seguridad.

    Con todas las decisiones delegando, una consulta usa ``2 * max_decisiones``
    pasos (supervisor y especialista) más la decisión forzada y la síntesis;
    se suman 2 de margen. El corte normal lo hace el contador del supervisor:
    este límite solo salta si ese corte falla. Depende de ``max_decisiones``
    porque un techo fijo cortaría antes que el contador a un supervisor con
    más decisiones.
    """
    return 2 * max_decisiones + 4


RECURSION_LIMIT = limite_de_pasos(MAX_DECISIONES)
"""Techo de pasos del orquestador con el ``MAX_DECISIONES`` por defecto."""


@dataclass(frozen=True)
class ResultadoOrquestador:
    """Resultado de una consulta: la respuesta y el rastro de quién hizo qué."""

    respuesta: str
    recorrido: list[str]
    decisiones: list[Decision]
    contribuciones: list[Contribucion]
    tarea_completa: bool
    limite_alcanzado: bool


def rutear(estado: EstadoOrquestador) -> Destino:
    """Arista condicional del supervisor: va al nodo que eligió en ``siguiente``."""
    return estado["siguiente"]


def _ronda(estado: EstadoOrquestador, agente: NombreEspecialista) -> int:
    """Número de ronda del próximo aporte del agente: 1, o más si es un refinamiento."""
    return 1 + sum(1 for c in estado.get("contribuciones", []) if c["agente"] == agente)


def _aportes_de(estado: EstadoOrquestador, agente: NombreEspecialista) -> str | None:
    """Los aportes de un agente como contexto para otro, o ``None`` si no hay."""
    textos = [
        f"[{c['agente']} · ronda {c['ronda']}]\n{c['contenido']}"
        for c in estado.get("contribuciones", [])
        if c["agente"] == agente and c["completa"]
    ]
    return "\n\n".join(textos) or None


def crear_modelo() -> BaseChatModel:
    """Crea el ``ChatAnthropic`` con la configuración del entorno.

    Raises:
        OrquestadorConfigError: si falta ``ANTHROPIC_API_KEY`` u otra
            configuración es inválida.
    """
    try:
        return crear_chat_anthropic_desde_entorno(max_tokens=MAX_TOKENS)
    except ValueError as exc:
        # El mensaje ya viene sin valores sensibles (ver providers/).
        raise OrquestadorConfigError(str(exc)) from exc


def crear_orquestador(
    modelo: BaseChatModel, retriever: BaseRetriever, max_decisiones: int = MAX_DECISIONES
) -> Orquestador:
    """Arma y compila el grafo con el modelo y el retriever dados.

    Recibe el modelo y el retriever en vez de crearlos para que los tests
    usen versiones falsas, sin red ni modelo de embeddings. El mismo modelo
    sirve a los cuatro roles: lo que cambia entre ellos es el prompt y las
    herramientas.
    """
    investigador_react: AgenteEspecialista = crear_investigador(modelo, retriever)
    analista_react: AgenteEspecialista = crear_analista(modelo)

    async def investigador(estado: EstadoOrquestador) -> dict[str, list[Contribucion]]:
        """Nodo ``investigador``: recibe solo la instrucción del supervisor."""
        aporte = await ejecutar_especialista(
            investigador_react, "investigador", estado["instruccion"], _ronda(estado, "investigador")
        )
        return {"contribuciones": [aporte]}

    async def analista(estado: EstadoOrquestador) -> dict[str, list[Contribucion]]:
        """Nodo ``analista``: recibe la instrucción y los aportes del investigador.

        No recibe sus propios aportes anteriores ni las decisiones del
        supervisor: si es un refinamiento, la instrucción dice qué corregir.
        """
        aporte = await ejecutar_especialista(
            analista_react,
            "analista",
            estado["instruccion"],
            _ronda(estado, "analista"),
            contexto=_aportes_de(estado, "investigador"),
        )
        return {"contribuciones": [aporte]}

    grafo = StateGraph(EstadoOrquestador)
    grafo.add_node("supervisor", crear_nodo_supervisor(modelo, max_decisiones))
    grafo.add_node("investigador", investigador)
    grafo.add_node("analista", analista)
    grafo.add_node("sintesis", crear_nodo_sintesis(modelo))

    grafo.add_edge(START, "supervisor")
    grafo.add_conditional_edges("supervisor", rutear)
    # Los especialistas siempre vuelven al supervisor: él decide qué sigue.
    grafo.add_edge("investigador", "supervisor")
    grafo.add_edge("analista", "supervisor")
    grafo.add_edge("sintesis", END)
    # El techo de pasos viaja con el grafo compilado: así corresponde siempre a
    # su max_decisiones, sin que quien lo invoca tenga que recalcularlo.
    return grafo.compile().with_config(recursion_limit=limite_de_pasos(max_decisiones))


def diagrama_mermaid(orquestador: Orquestador) -> str:
    """Devuelve el diagrama del grafo en sintaxis Mermaid (el que va en el README).

    Usa ``draw_mermaid`` (texto) y no ``draw_mermaid_png``, que manda el
    diagrama a un servicio externo para renderizarlo: GitHub renderiza el
    bloque Mermaid directamente.
    """
    return orquestador.get_graph().draw_mermaid()


async def orquestar(orquestador: Orquestador, consulta: str) -> ResultadoOrquestador:
    """Procesa una consulta con el equipo y devuelve la respuesta y su rastro.

    Registra en el log cada nodo a medida que termina, sin el contenido.

    Raises:
        ConsultaVaciaError: si la consulta está vacía.
        DecisionInvalidaError: si el supervisor devolvió una decisión inválida.
        OrquestadorSinConclusionError: si se alcanzó el techo de pasos del
            grafo (ver ``limite_de_pasos``).
        OrquestadorProveedorError: si falló la llamada a Anthropic.
    """
    if not consulta.strip():
        raise ConsultaVaciaError("La consulta no puede estar vacía")

    # Sin config propia: el recursion_limit lo trae el grafo (crear_orquestador).
    limite = (orquestador.config or {}).get("recursion_limit")
    logger.info("Consulta de %d caracteres", len(consulta))
    recorrido: list[str] = []
    estado: EstadoOrquestador | None = None
    try:
        async for modo, datos in orquestador.astream(
            {"messages": [HumanMessage(consulta)]}, stream_mode=["updates", "values"]
        ):
            if modo == "updates":
                recorrido.extend(datos)
            else:
                estado = cast(EstadoOrquestador, datos)
    except OrquestadorError:
        raise
    except GraphRecursionError as exc:
        logger.error("Se alcanzó el recursion_limit (%s)", limite)
        raise OrquestadorSinConclusionError(f"El orquestador no terminó en {limite} pasos") from exc
    except Exception as exc:
        error = traducir_error_anthropic(exc)
        if error is None:
            raise  # no es del SDK: es un bug y se propaga tal cual
        logger.error("Falló la llamada a Anthropic: %s", error.kind)
        raise OrquestadorProveedorError(error) from exc

    logger.info("Recorrido: %s", " -> ".join(recorrido))
    if estado is None:
        raise RuntimeError("El grafo terminó sin emitir estado")  # bug: no debería pasar
    return ResultadoOrquestador(
        respuesta=estado["messages"][-1].text,
        recorrido=recorrido,
        decisiones=list(estado.get("decisiones", [])),
        contribuciones=list(estado.get("contribuciones", [])),
        tarea_completa=estado.get("tarea_completa", False),
        limite_alcanzado=estado.get("limite_alcanzado", False),
    )
