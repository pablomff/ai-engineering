"""Agente Operador: prepara acciones operativas con efectos secundarios.

Es el único especialista que **cambia** algo en la plataforma: hoy, un
rollback de un servicio. Por eso trabaja en dos tiempos:

1. El nodo ``operador`` (este módulo) convierte la instrucción del
   supervisor en una ``AccionPropuesta`` concreta, con salida estructurada:
   qué servicio y por qué. No ejecuta nada.
2. El nodo ``aprobacion_humana`` (``aprobacion.py``) pausa el grafo hasta que
   un humano apruebe o rechace **esa** acción, y solo entonces llama a
   ``ejecutar_rollback``.

No es un agente ReAct a propósito: si el modelo pudiera llamar a la
herramienta por su cuenta, los argumentos que se ejecutan podrían diferir de
los que el humano aprobó. Separar "proponer" de "ejecutar" garantiza que se
ejecute exactamente lo aprobado.

``ejecutar_rollback`` simula el sistema de despliegues de Lumen: registra la
operación en memoria en vez de llamar a un sistema real.
"""

import asyncio
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime

from langchain_core.exceptions import OutputParserException
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, Field, ValidationError

from pipelines.orquestador.state import AccionPropuesta, EstadoOrquestador

logger = logging.getLogger(__name__)

NOMBRE = "operador"

LATENCIA_DESPLIEGUE: float = 0.05
"""Latencia simulada del sistema de despliegues, en segundos. Los tests la ponen en 0."""

SISTEMA = """\
Sos el operador de la plataforma Lumen. Convertís la instrucción del \
supervisor en una acción operativa concreta. No la ejecutás: un humano la \
va a revisar y aprobar antes.

La única acción disponible es el rollback de un servicio, que devuelve el \
100% del tráfico a su versión anterior (comando `lumen deploy rollback \
<servicio>`).

Completá:
- servicio: el nombre exacto del servicio, tal como aparece en la \
instrucción (por ejemplo, servicio-pagos).
- motivo: una o dos frases con los datos que justifican el rollback, para \
que quien aprueba entienda por qué."""


class AccionRollback(BaseModel):
    """Salida estructurada del operador: el rollback a proponer."""

    servicio: str = Field(
        pattern=r"^[a-z0-9][a-z0-9-]{1,62}$",
        description="Nombre exacto del servicio, en minúsculas con guiones. Ejemplo: servicio-pagos.",
    )
    motivo: str = Field(min_length=1, description="Por qué corresponde el rollback, con los datos que lo justifican.")


@dataclass(frozen=True)
class RollbackEjecutado:
    """Constancia de un rollback ejecutado en el sistema de despliegues simulado."""

    servicio: str
    motivo: str
    ejecutado_en: str


REGISTRO_ROLLBACKS: list[RollbackEjecutado] = []
"""Rollbacks ejecutados por el sistema simulado. Es el "efecto secundario"
observable: los tests verifican que solo crezca con una aprobación."""


async def ejecutar_rollback(servicio: str, motivo: str) -> RollbackEjecutado:
    """Ejecuta (simula) el rollback del servicio: la acción crítica del sistema.

    Solo la llama el nodo de aprobación humana, después de un "sí" explícito.
    Es una corrutina porque un sistema de despliegues real se consultaría
    por red: con ``asyncio.sleep`` la espera no bloquea el event loop.
    """
    await asyncio.sleep(LATENCIA_DESPLIEGUE)
    constancia = RollbackEjecutado(
        servicio=servicio, motivo=motivo, ejecutado_en=datetime.now(UTC).isoformat(timespec="seconds")
    )
    REGISTRO_ROLLBACKS.append(constancia)
    logger.warning("Rollback ejecutado sobre %s", servicio)
    return constancia


NodoOperador = Callable[[EstadoOrquestador], Awaitable[dict[str, AccionPropuesta | None]]]
"""El nodo del operador, listo para ``add_node``."""


def crear_nodo_operador(modelo: BaseChatModel) -> NodoOperador:
    """Crea el nodo ``operador`` con el modelo dado (uno falso en los tests)."""
    # json_schema: salida estructurada nativa, igual que el supervisor.
    proponer = modelo.with_structured_output(AccionRollback, method="json_schema")

    async def operador(estado: EstadoOrquestador) -> dict[str, AccionPropuesta | None]:
        """Nodo ``operador``: deja en el estado la acción a aprobar, o ``None`` si no pudo armarla.

        Recibe solo la instrucción del supervisor, que tiene que nombrar el
        servicio y el motivo. Si la salida no cumple el esquema, no se lanza
        una excepción: la acción queda en ``None`` y el nodo de aprobación lo
        registra como un aporte incompleto, para que el supervisor decida.
        """
        mensajes: list[BaseMessage] = [
            SystemMessage(SISTEMA),
            HumanMessage(f"INSTRUCCIÓN DEL SUPERVISOR:\n{estado['instruccion']}"),
        ]
        try:
            respuesta = await proponer.ainvoke(mensajes)
        except (OutputParserException, ValidationError):
            respuesta = None
        if not isinstance(respuesta, AccionRollback):
            logger.warning("El operador no pudo armar una acción válida")
            return {"accion_propuesta": None}
        logger.info("Operador: propone un rollback de %s, pendiente de aprobación", respuesta.servicio)
        return {
            "accion_propuesta": AccionPropuesta(
                tipo="rollback", servicio=respuesta.servicio, motivo=respuesta.motivo
            )
        }

    return operador
