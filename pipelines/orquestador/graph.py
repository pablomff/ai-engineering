"""Grafo del orquestador: topología jerárquica con un supervisor y dos especialistas.

Flujo::

    START -> supervisor --(rutear)--> investigador -> supervisor
                        \\-----------> analista     -> supervisor
                        \\-----------> operador -> aprobacion_humana -> supervisor
                        \\-----------> sintesis     -> END

- ``supervisor``: decide quién trabaja a continuación y valida los aportes con
  su rúbrica (ver ``supervisor.py``). Es el único nodo con salidas dinámicas.
- ``investigador`` y ``analista``: ejecutan la instrucción del supervisor y
  siempre le devuelven el control (aristas fijas).
- ``operador``: prepara una acción crítica (un rollback) sin ejecutarla, y
  ``aprobacion_humana`` pausa el grafo con ``interrupt()`` hasta que un humano
  la apruebe o rechace (ver ``aprobacion.py``).
- ``sintesis``: redacta la respuesta final cuando el supervisor elige
  ``FINALIZAR`` (ver ``sintesis.py``).

La pausa necesita un checkpointer: el grafo se compila siempre con uno
(``InMemorySaver`` por defecto, ``AsyncRedisSaver`` en la API) y cada
ejecución usa un ``thread_id``, con el que después se reanuda.

La arista condicional es ``rutear``, que devuelve un ``Literal`` con los
nombres de los nodos: LangGraph lo usa para validar las rutas y para dibujar
el diagrama sin un mapa aparte.
"""

import logging
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import cast

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command

from llm_client.providers.langchain_anthropic import (
    crear_chat_anthropic_desde_entorno,
    traducir_error_anthropic,
)
from pipelines.orquestador.agents.analyst_agent import crear_analista
from pipelines.orquestador.agents.especialista import AgenteEspecialista, ejecutar_especialista
from pipelines.orquestador.agents.operator_agent import crear_nodo_operador
from pipelines.orquestador.agents.research_agent import crear_investigador
from pipelines.orquestador.aprobacion import RespuestaAprobacion, crear_nodo_aprobacion
from pipelines.orquestador.exceptions import (
    ConsultaVaciaError,
    OrquestadorConfigError,
    OrquestadorError,
    OrquestadorProveedorError,
    OrquestadorSinConclusionError,
    SinAprobacionPendienteError,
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
    """Resultado de una consulta: la respuesta y el rastro de quién hizo qué.

    Si la ejecución quedó pausada esperando una aprobación humana,
    ``aprobacion_pendiente`` trae lo que hay que aprobar y ``respuesta`` está
    vacía; se continúa con ``reanudar`` y el mismo ``thread_id``.
    """

    thread_id: str
    respuesta: str
    recorrido: list[str]
    decisiones: list[Decision]
    contribuciones: list[Contribucion]
    tarea_completa: bool
    limite_alcanzado: bool
    aprobacion_pendiente: dict[str, object] | None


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


Nodo = Callable[[EstadoOrquestador], Awaitable[dict[str, object]]]
"""Un nodo del grafo: recibe el estado y devuelve lo que escribe en él."""


def _registrando(nombre: str, nodo: Callable[[EstadoOrquestador], Awaitable[object]]) -> Nodo:
    """Envuelve un nodo para que, al terminar, agregue su nombre al ``recorrido`` del estado.

    Si el nodo se pausa con ``interrupt()``, no llega a registrarse: se
    registra cuando termina de verdad, en la reanudación.
    """

    async def registrado(estado: EstadoOrquestador) -> dict[str, object]:
        """Ejecuta el nodo original y suma su nombre al recorrido."""
        salida = cast(dict[str, object], await nodo(estado))
        return {**salida, "recorrido": [nombre]}

    return registrado


def crear_orquestador(
    modelo: BaseChatModel,
    retriever: BaseRetriever,
    max_decisiones: int = MAX_DECISIONES,
    checkpointer: BaseCheckpointSaver | None = None,
) -> Orquestador:
    """Arma y compila el grafo con el modelo, el retriever y el checkpointer dados.

    Recibe todo en vez de crearlo para que los tests usen versiones falsas,
    sin red ni modelo de embeddings, y para que la API use Redis. Sin
    checkpointer usa uno en memoria: ``interrupt()`` lo necesita para poder
    pausar. El mismo modelo sirve a todos los roles: lo que cambia entre
    ellos es el prompt y las herramientas.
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

    nodos: dict[str, Callable[[EstadoOrquestador], Awaitable[object]]] = {
        "supervisor": crear_nodo_supervisor(modelo, max_decisiones),
        "investigador": investigador,
        "analista": analista,
        "operador": crear_nodo_operador(modelo),
        "aprobacion_humana": crear_nodo_aprobacion(),
        "sintesis": crear_nodo_sintesis(modelo),
    }
    grafo = StateGraph(EstadoOrquestador)
    for nombre, nodo in nodos.items():
        grafo.add_node(nombre, _registrando(nombre, nodo))

    grafo.add_edge(START, "supervisor")
    grafo.add_conditional_edges("supervisor", rutear)
    # Los especialistas siempre vuelven al supervisor: él decide qué sigue.
    grafo.add_edge("investigador", "supervisor")
    grafo.add_edge("analista", "supervisor")
    # La acción del operador pasa siempre por la aprobación humana: no hay
    # otra arista que salga de "operador".
    grafo.add_edge("operador", "aprobacion_humana")
    grafo.add_edge("aprobacion_humana", "supervisor")
    grafo.add_edge("sintesis", END)
    compilado = grafo.compile(checkpointer=checkpointer or InMemorySaver())
    # El techo de pasos viaja con el grafo compilado: así corresponde siempre a
    # su max_decisiones, sin que quien lo invoca tenga que recalcularlo.
    return compilado.with_config(recursion_limit=limite_de_pasos(max_decisiones))


def diagrama_mermaid(orquestador: Orquestador) -> str:
    """Devuelve el diagrama del grafo en sintaxis Mermaid (el que va en el README).

    Usa ``draw_mermaid`` (texto) y no ``draw_mermaid_png``, que manda el
    diagrama a un servicio externo para renderizarlo: GitHub renderiza el
    bloque Mermaid directamente.
    """
    return orquestador.get_graph().draw_mermaid()


def _config(thread_id: str) -> RunnableConfig:
    """Config de una ejecución: el hilo con el que se guarda y se reanuda en el checkpointer."""
    return {"configurable": {"thread_id": thread_id}}


async def _ejecutar(
    orquestador: Orquestador, entrada: dict[str, object] | Command, thread_id: str
) -> ResultadoOrquestador:
    """Ejecuta el grafo hasta que termina o se pausa, y arma el resultado desde el checkpoint.

    Traduce los errores a excepciones propias. El estado se lee del
    checkpoint y no de la salida de ``ainvoke``, porque también hay que
    saber si quedó una pausa pendiente.
    """
    config = _config(thread_id)
    limite = (orquestador.config or {}).get("recursion_limit")
    try:
        await orquestador.ainvoke(entrada, config)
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

    snapshot = await orquestador.aget_state(config)
    estado = cast(EstadoOrquestador, snapshot.values)
    pendiente = cast(dict[str, object], snapshot.interrupts[0].value) if snapshot.interrupts else None
    recorrido = list(estado.get("recorrido", []))
    if pendiente is not None:
        logger.info("Pausado esperando aprobación humana. Recorrido: %s", " -> ".join(recorrido))
        respuesta = ""
    else:
        logger.info("Recorrido: %s", " -> ".join(recorrido))
        respuesta = estado["messages"][-1].text
    return ResultadoOrquestador(
        thread_id=thread_id,
        respuesta=respuesta,
        recorrido=recorrido,
        decisiones=list(estado.get("decisiones", [])),
        contribuciones=list(estado.get("contribuciones", [])),
        tarea_completa=estado.get("tarea_completa", False),
        limite_alcanzado=estado.get("limite_alcanzado", False),
        aprobacion_pendiente=pendiente,
    )


async def orquestar(
    orquestador: Orquestador, consulta: str, thread_id: str | None = None
) -> ResultadoOrquestador:
    """Procesa una consulta con el equipo y devuelve la respuesta y su rastro.

    Si el equipo llega a una acción crítica, la ejecución se pausa y el
    resultado trae ``aprobacion_pendiente``: se continúa con ``reanudar``.

    Args:
        orquestador: el grafo de ``crear_orquestador``.
        consulta: la consulta del usuario.
        thread_id: identificador del hilo en el checkpointer (la API usa el
            ``job_id``). Si no se da, se genera uno.

    Raises:
        ConsultaVaciaError: si la consulta está vacía.
        DecisionInvalidaError: si el supervisor devolvió una decisión inválida.
        OrquestadorSinConclusionError: si se alcanzó el techo de pasos del
            grafo (ver ``limite_de_pasos``).
        OrquestadorProveedorError: si falló la llamada a Anthropic.
    """
    if not consulta.strip():
        raise ConsultaVaciaError("La consulta no puede estar vacía")
    hilo = thread_id or str(uuid.uuid4())
    logger.info("Consulta de %d caracteres (hilo %s)", len(consulta), hilo)
    return await _ejecutar(orquestador, {"messages": [HumanMessage(consulta)]}, hilo)


async def reanudar(
    orquestador: Orquestador, thread_id: str, respuesta: RespuestaAprobacion
) -> ResultadoOrquestador:
    """Continúa una ejecución pausada con la decisión del humano.

    El grafo vuelve al nodo ``aprobacion_humana``, que recibe ``respuesta``
    y ejecuta (o no) la acción; después el supervisor sigue como siempre.
    Funciona aunque la pausa la haya hecho otro proceso, mientras ambos
    usen el mismo checkpointer.

    Raises:
        SinAprobacionPendienteError: si ese hilo no está esperando una aprobación.
        Las mismas que ``orquestar`` para el resto de la ejecución.
    """
    snapshot = await orquestador.aget_state(_config(thread_id))
    if not snapshot.interrupts:
        raise SinAprobacionPendienteError(f"El hilo {thread_id} no tiene una aprobación pendiente")
    logger.info("Reanudando el hilo %s: acción %s", thread_id, "aprobada" if respuesta.aprobado else "rechazada")
    return await _ejecutar(orquestador, Command(resume=respuesta.model_dump()), thread_id)
