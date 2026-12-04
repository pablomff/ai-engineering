"""Grafo ReAct del agente de pedidos y su ejecución con memoria persistente.

Flujo::

    START -> agente --(tools_condition)--> tools -> agente -> ... -> END
                    \\-- sin tool_calls --> END

- ``agente``: el LLM, con las herramientas vinculadas (``bind_tools``), lee
  el historial y decide si llama a una herramienta o responde (razonar y
  actuar).
- ``tools``: un ``ToolNode`` ejecuta las llamadas pedidas y agrega un
  ``ToolMessage`` por cada resultado (observar). La arista ``tools -> agente``
  cierra el ciclo.
- ``tools_condition`` decide sin ``if/else`` propios: si el último mensaje
  del LLM pide herramientas va a ``tools``, si no, termina.

El estado hereda de ``MessagesState``: su reducer ``add_messages`` acumula los
mensajes de cada nodo en vez de reemplazarlos. El checkpointer guarda ese
estado después de cada nodo, indexado por ``thread_id``; con
``AsyncSqliteSaver`` queda en un archivo SQLite, así que la conversación
sobrevive a un reinicio del proceso.
"""

import asyncio
import json
import logging
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
    trim_messages,
)
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from llm_client.providers.langchain_anthropic import (
    crear_chat_anthropic_desde_entorno,
    traducir_error_anthropic,
)
from pipelines.agente.exceptions import (
    AgenteConfigError,
    AgenteProveedorError,
    AgenteSinConclusionError,
    PreguntaVaciaError,
)
from pipelines.agente.herramientas import HERRAMIENTAS

logger = logging.getLogger(__name__)

RECURSION_LIMIT = 10
"""Máximo de pasos (nodos ejecutados) por pregunta.

Cada vuelta del ciclo son dos pasos (``agente`` y ``tools``), así que 10
alcanza para 4 rondas de herramientas y la respuesta final. Es el techo que
evita que un agente que no converge haga llamadas a la API sin fin.
"""

MAX_MENSAJES_CONTEXTO = 40
"""Cantidad máxima de mensajes del historial que se le envían al modelo.

El estado guarda la conversación entera, pero mandarla completa en cada
llamada encarece y empeora las respuestas a medida que crece. Se envían solo
los últimos mensajes (ver ``recortar_historial``).
"""

MAX_TOKENS = 1024
"""Límite de tokens de cada respuesta del modelo. Sobra para una respuesta
breve o para pedir herramientas."""

SISTEMA = """\
Sos el asistente de consultas de pedidos de una distribuidora. Respondés \
preguntas sobre clientes y pedidos usando ÚNICAMENTE los datos que devuelven \
tus herramientas.

Reglas:
- Nunca inventes clientes, pedidos, montos ni fechas. Si un dato no salió de \
una herramienta, no lo afirmes.
- Antes de usar una herramienta, escribí en una frase breve qué vas a buscar \
y por qué (por ejemplo: "Necesito el número de cliente de Distribuidora Norte \
para buscar sus pedidos."). Esa frase queda en la traza del razonamiento.
- Si te falta un dato para usar una herramienta (por ejemplo, el cliente_id), \
conseguilo con otra herramienta antes de preguntarle al usuario.
- Si una herramienta devuelve "error", leé su "sugerencia" y probá otro enfoque. \
Si después de un segundo intento seguís sin el dato, explicá qué pasó y pedile \
al usuario que lo aclare.
- Si una herramienta devuelve un "aviso", tenelo en cuenta en la respuesta.
- Si la pregunta es ambigua (por ejemplo, hay dos clientes con el mismo nombre), \
no elijas por tu cuenta: preguntale al usuario.
- Las preguntas de seguimiento ("¿y el último?") se refieren a lo que se venía \
hablando en la conversación.
- Respondé en español, en forma breve, con los montos en pesos (por ejemplo, \
$14.500)."""

Agente = CompiledStateGraph
"""El grafo compilado, listo para invocar."""


class EstadoAgente(MessagesState):
    """Estado del agente: el historial de mensajes de la conversación.

    Hereda ``messages: Annotated[list[AnyMessage], add_messages]`` de
    ``MessagesState``. Que el reducer sea ``add_messages`` (y no
    ``operator.add``) importa: además de concatenar, reemplaza un mensaje si
    llega otro con el mismo id, en vez de duplicarlo.
    """


@dataclass(frozen=True)
class RespuestaAgente:
    """Resultado de una pregunta al agente.

    Además del texto final guarda los mensajes del turno, que son la traza
    ReAct de esa pregunta (ver ``traza.py``).
    """

    texto: str
    mensajes_turno: list[BaseMessage]
    llamadas_a_herramientas: int


def recortar_historial(mensajes: Sequence[BaseMessage]) -> list[BaseMessage]:
    """Devuelve los últimos ``MAX_MENSAJES_CONTEXTO`` mensajes del historial.

    El recorte empieza siempre en un mensaje del usuario: si cortara en medio
    de un ciclo, el modelo recibiría un resultado de herramienta sin la
    llamada que lo pidió, y la API lo rechaza. No modifica el estado: lo
    guardado en el checkpoint sigue completo.
    """
    return trim_messages(
        list(mensajes),
        max_tokens=MAX_MENSAJES_CONTEXTO,
        token_counter=len,  # cuenta mensajes, no tokens
        strategy="last",
        start_on="human",
    )


def crear_modelo() -> BaseChatModel:
    """Crea el ``ChatAnthropic`` con la configuración del entorno.

    Raises:
        AgenteConfigError: si la configuración es inválida (por ejemplo,
            falta ``ANTHROPIC_API_KEY``).
    """
    try:
        return crear_chat_anthropic_desde_entorno(max_tokens=MAX_TOKENS)
    except ValueError as exc:
        # El mensaje ya viene sin valores sensibles (ver providers/).
        raise AgenteConfigError(str(exc)) from exc


def crear_agente(modelo: BaseChatModel, checkpointer: BaseCheckpointSaver | None) -> Agente:
    """Arma y compila el grafo ReAct con el modelo y el checkpointer dados.

    Recibe el modelo y el checkpointer en vez de crearlos, para que los tests
    usen un modelo falso y una base temporal.
    """
    # bind_tools le envía al modelo el esquema de cada herramienta (nombre,
    # docstring y parámetros) en cada llamada.
    modelo_con_herramientas = modelo.bind_tools(HERRAMIENTAS)

    async def agente(estado: EstadoAgente) -> dict[str, list[BaseMessage]]:
        """Nodo del modelo: decide si usa una herramienta o responde.

        El mensaje de sistema se antepone en cada llamada y no se guarda en
        el estado: así no se repite en el historial ni ocupa el checkpoint.
        """
        mensajes = [SystemMessage(SISTEMA), *recortar_historial(estado["messages"])]
        respuesta = await modelo_con_herramientas.ainvoke(mensajes)
        return {"messages": [respuesta]}

    grafo = StateGraph(EstadoAgente)
    grafo.add_node("agente", agente)
    grafo.add_node("tools", ToolNode(HERRAMIENTAS))
    grafo.add_edge(START, "agente")
    grafo.add_conditional_edges("agente", tools_condition)
    grafo.add_edge("tools", "agente")
    return grafo.compile(checkpointer=checkpointer)


@asynccontextmanager
async def agente_persistente(modelo: BaseChatModel, ruta_db: Path) -> AsyncIterator[Agente]:
    """Abre la base SQLite de checkpoints y entrega el agente compilado con ella.

    Se usa la variante async de ``SqliteSaver`` porque el agente corre en un
    event loop: la versión síncrona bloquearía el loop en cada lectura o
    escritura. La conexión se cierra al salir del ``async with``; lo guardado
    queda en el archivo para la próxima ejecución.
    """
    # mkdir toca el disco: se corre en un hilo aparte para no bloquear el loop.
    await asyncio.to_thread(ruta_db.parent.mkdir, parents=True, exist_ok=True)
    async with AsyncSqliteSaver.from_conn_string(str(ruta_db)) as checkpointer:
        yield crear_agente(modelo, checkpointer)


def configuracion(thread_id: str) -> RunnableConfig:
    """Config de una ejecución: el hilo de la conversación y el techo de pasos."""
    return {"configurable": {"thread_id": thread_id}, "recursion_limit": RECURSION_LIMIT}


async def preguntar(agente: Agente, pregunta: str, thread_id: str) -> RespuestaAgente:
    """Envía una pregunta al agente en el hilo ``thread_id`` y devuelve su respuesta.

    Con el mismo ``thread_id``, el agente parte del historial guardado en el
    checkpoint, así entiende preguntas de seguimiento. Cada paso del ciclo
    ReAct se registra en el log a medida que ocurre.

    Antes de empezar repara el hilo si un turno anterior quedó cortado con
    llamadas a herramientas sin resultado (ver ``_reparar_llamadas_pendientes``).

    Raises:
        PreguntaVaciaError: si la pregunta está vacía.
        AgenteSinConclusionError: si se alcanzó el ``RECURSION_LIMIT``.
        AgenteProveedorError: si falló la llamada a Anthropic.
    """
    if not pregunta.strip():
        raise PreguntaVaciaError("La pregunta no puede estar vacía")

    config = configuracion(thread_id)
    await _reparar_llamadas_pendientes(agente, config)
    logger.info("Pregunta en el hilo %r (%d caracteres)", thread_id, len(pregunta))
    try:
        async for actualizacion in agente.astream(
            {"messages": [HumanMessage(pregunta)]}, config, stream_mode="updates"
        ):
            for salida in actualizacion.values():
                for mensaje in (salida or {}).get("messages", []):
                    _loguear_paso(mensaje)
    except GraphRecursionError as exc:
        logger.error("Se alcanzó el recursion_limit (%d) sin respuesta", RECURSION_LIMIT)
        try:
            await _cerrar_turno_inconcluso(agente, config)
        except Exception:
            # Si el cierre falla (por ejemplo, la base está bloqueada), quien
            # llama igual recibe el error documentado; las llamadas que hayan
            # quedado sin resultado se reparan al empezar el próximo turno.
            logger.exception("No se pudo cerrar el turno cortado por el recursion_limit")
        raise AgenteSinConclusionError(
            f"El agente no llegó a una respuesta en {RECURSION_LIMIT} pasos"
        ) from exc
    except Exception as exc:
        error = traducir_error_anthropic(exc)
        if error is None:
            raise  # no es del SDK: es un bug y se propaga tal cual
        logger.error("Falló la llamada a Anthropic: %s", error.kind)
        raise AgenteProveedorError(error) from exc

    estado = await agente.aget_state(config)
    mensajes_turno = _mensajes_del_ultimo_turno(estado.values["messages"])
    llamadas = sum(len(m.tool_calls) for m in mensajes_turno if isinstance(m, AIMessage))
    final = mensajes_turno[-1]
    logger.info("Turno terminado: %d llamada(s) a herramientas", llamadas)
    return RespuestaAgente(
        texto=final.text, mensajes_turno=mensajes_turno, llamadas_a_herramientas=llamadas
    )


def _loguear_paso(mensaje: BaseMessage) -> None:
    """Registra un paso del ciclo ReAct sin volcar el contenido de los mensajes.

    CLAUDE.md prohíbe loguear el contenido completo de los mensajes, y tanto
    los argumentos (que copian texto del usuario, como un nombre de cliente)
    como los resultados de las herramientas lo son. Por eso el log muestra
    solo la forma de cada paso: qué herramienta, con qué parámetros, qué
    claves devolvió y si trajo ``error`` o ``aviso``. El contenido completo
    queda en el JSON que arma ``traza.py``.
    """
    if isinstance(mensaje, AIMessage) and mensaje.tool_calls:
        for llamada in mensaje.tool_calls:
            parametros = ", ".join(llamada["args"])
            logger.info("→ Decide usar la herramienta: %s(%s)", llamada["name"], parametros)
    elif isinstance(mensaje, AIMessage):
        logger.info("→ Ya no pide herramientas: responde (%d caracteres)", len(mensaje.text))
    elif isinstance(mensaje, ToolMessage):
        logger.info("← %s devuelve %s", mensaje.name, _resumir_resultado(mensaje))


def _resumir_resultado(mensaje: ToolMessage) -> str:
    """Describe un resultado de herramienta sin su contenido: claves y señales.

    Ejemplo: ``claves [encontrados, error, sugerencia] (con error)``. Si el
    resultado no es un objeto JSON (por ejemplo, el error de ``ToolNode`` ante
    argumentos inválidos), solo informa el largo y el estado.
    """
    try:
        datos: object = json.loads(mensaje.text)
    except json.JSONDecodeError:
        datos = None
    if not isinstance(datos, dict):
        return f"un texto de {len(mensaje.text)} caracteres (estado: {mensaje.status})"
    senales = [clave for clave in ("error", "aviso") if clave in datos]
    resumen = f"claves [{', '.join(datos)}]"
    return f"{resumen} (con {' y '.join(senales)})" if senales else resumen


def _mensajes_del_ultimo_turno(mensajes: Sequence[BaseMessage]) -> list[BaseMessage]:
    """Devuelve los mensajes desde la última pregunta del usuario, inclusive."""
    for indice in range(len(mensajes) - 1, -1, -1):
        if isinstance(mensajes[indice], HumanMessage):
            return list(mensajes[indice:])
    return list(mensajes)


def _resultados_cancelados(mensajes: Sequence[BaseMessage], motivo: str) -> list[BaseMessage]:
    """Arma un resultado de "cancelado" por cada llamada a herramienta sin respuesta.

    Solo mira el último mensaje: ``ToolNode`` agrega todos los resultados de
    una vez, así que las llamadas pendientes solo pueden estar en un
    ``AIMessage`` que cierra el historial. Devuelve una lista vacía si no hay
    nada pendiente.
    """
    if not mensajes or not isinstance(mensajes[-1], AIMessage):
        return []
    return [
        ToolMessage(motivo, tool_call_id=llamada["id"], name=llamada["name"], status="error")
        for llamada in mensajes[-1].tool_calls
    ]


async def _reparar_llamadas_pendientes(agente: Agente, config: RunnableConfig) -> None:
    """Completa las llamadas a herramientas que un turno anterior dejó sin resultado.

    El checkpointer guarda el estado después de cada nodo. Si el proceso se
    corta entre ``agente`` y ``tools`` (Ctrl+C, una cancelación, una
    herramienta que lanza una excepción), el historial termina en un
    ``AIMessage`` con ``tool_calls`` sin su ``ToolMessage``, y Anthropic
    rechaza cualquier pregunta siguiente en ese hilo (cada ``tool_use`` exige
    su ``tool_result``). Revisarlo al empezar cada turno cubre todas esas
    causas con un solo mecanismo, aunque el proceso haya muerto sin poder
    limpiar.
    """
    estado = await agente.aget_state(config)
    pendientes = _resultados_cancelados(
        estado.values.get("messages", []),
        "Cancelado: el turno anterior se interrumpió antes de ejecutar la herramienta.",
    )
    if pendientes:
        logger.warning("El hilo tenía %d llamada(s) sin resultado: se marcan como canceladas", len(pendientes))
        await agente.aupdate_state(config, {"messages": pendientes}, as_node="agente")


async def _cerrar_turno_inconcluso(agente: Agente, config: RunnableConfig) -> None:
    """Deja el hilo en un estado válido después de cortar por ``recursion_limit``.

    Si el corte llegó justo después de que el modelo pidió herramientas, se
    agrega un resultado de "cancelado" por cada llamada pendiente (ver
    ``_reparar_llamadas_pendientes``). Además se agrega un cierre del
    asistente, para que el historial muestre que ese turno no tuvo respuesta.
    """
    estado = await agente.aget_state(config)
    cierre = _resultados_cancelados(
        estado.values.get("messages", []), "Cancelado: se alcanzó el límite de pasos."
    )
    cierre.append(AIMessage("No pude llegar a una respuesta dentro del límite de pasos."))
    await agente.aupdate_state(config, {"messages": cierre}, as_node="agente")
