"""Síntesis final: redacta la respuesta al usuario a partir de los aportes.

Es la última fase, después de que el supervisor elige ``FINALIZAR`` (o de que
se agotan sus decisiones). No usa herramientas ni agrega datos nuevos: une
lo que aportaron los especialistas en una respuesta para el usuario, con las
fuentes citadas, y avisa si algo quedó sin resolver.

Es un nodo aparte, y no una tarea más del supervisor, para separar las
responsabilidades: el supervisor coordina y valida, la síntesis redacta.
"""

import logging
from collections.abc import Awaitable, Callable

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

from pipelines.orquestador.agents.especialista import fue_truncada
from pipelines.orquestador.state import EstadoOrquestador
from pipelines.orquestador.supervisor import consulta_del_usuario, formatear_aportes

logger = logging.getLogger(__name__)

NOMBRE = "sintesis"

SISTEMA = """\
Redactás la respuesta final para el usuario a partir de los aportes de un \
equipo de especialistas (investigador y analista).

Reglas:
- Usá SOLO la información de los aportes. No agregues datos, umbrales ni \
cálculos que no estén ahí.
- Respondé primero la pregunta principal en una frase, y después el detalle \
que la justifica.
- Citá la fuente de cada regla de la documentación entre corchetes, tal como \
la dio el investigador.
- Si algo de la consulta quedó sin resolver (un dato que no se encontró, un \
aporte incompleto), decilo explícitamente.
- Respondé en español, en forma breve y clara."""

AVISO_LIMITE = (
    "ATENCIÓN: el supervisor agotó sus decisiones antes de validar el resultado. "
    "Aclarale al usuario que la respuesta puede estar incompleta."
)
"""Nota que se agrega a la entrada si el ciclo se cortó por el límite de pasos."""

NOTA_TRUNCADA = "_(La respuesta se cortó por el límite de longitud y puede estar incompleta.)_"
"""Nota que se agrega al final de la respuesta si el modelo la cortó por el límite de tokens."""

NodoSintesis = Callable[[EstadoOrquestador], Awaitable[dict[str, list[BaseMessage]]]]
"""El nodo de síntesis, listo para ``add_node``."""


def armar_entrada(estado: EstadoOrquestador) -> list[BaseMessage]:
    """Arma los mensajes para el LLM: sistema, consulta, aportes y el aviso de límite si aplica."""
    texto = (
        f"CONSULTA DEL USUARIO:\n{consulta_del_usuario(estado)}\n\n"
        f"APORTES DEL EQUIPO:\n{formatear_aportes(estado.get('contribuciones', []))}"
    )
    if estado.get("limite_alcanzado", False):
        texto += f"\n\n{AVISO_LIMITE}"
    return [SystemMessage(SISTEMA), HumanMessage(texto)]


def crear_nodo_sintesis(modelo: BaseChatModel) -> NodoSintesis:
    """Crea el nodo de síntesis con el modelo dado (uno falso en los tests)."""

    async def sintesis(estado: EstadoOrquestador) -> dict[str, list[BaseMessage]]:
        """Nodo ``sintesis``: agrega la respuesta final a ``messages``, firmada con su nombre.

        Si el modelo la cortó por el límite de tokens, se entrega igual (es lo
        mejor que hay) pero con una nota visible para el usuario: así el corte
        no pasa por una respuesta completa.
        """
        respuesta = await modelo.ainvoke(armar_entrada(estado))
        texto = respuesta.text
        if fue_truncada(respuesta):
            logger.warning("Síntesis: la respuesta final se cortó por el límite de tokens")
            texto = f"{texto}\n\n{NOTA_TRUNCADA}"
        logger.info("Síntesis: respuesta final de %d caracteres", len(texto))
        return {"messages": [AIMessage(texto, name=NOMBRE)]}

    return sintesis
