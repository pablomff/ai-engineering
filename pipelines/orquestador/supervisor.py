"""Supervisor: el router que decide quién trabaja y valida antes de terminar.

No investiga ni calcula. En cada paso lee la consulta del usuario y los
aportes de los especialistas (cada uno firmado), y le pide al LLM una salida
estructurada ``DecisionSupervisor``: a quién delegar (o ``FINALIZAR``) y con
qué instrucción.

Dos mecanismos evitan el "supervisor infinito":

1. **Rúbrica de suficiencia** en el prompt: cuatro criterios (cobertura,
   fuentes, cálculos, coherencia) que deben cumplirse para ``FINALIZAR``. Si
   alguno falla, el supervisor manda a refinar al especialista que
   corresponde, diciendo exactamente qué falta.
2. **Contador de decisiones**: el largo de ``decisiones`` en el estado.
   Cuando se agotan, el código decide ``FINALIZAR`` sin consultar al modelo y
   marca ``limite_alcanzado``, para que la síntesis lo informe.
"""

import logging
from collections.abc import Awaitable, Callable, Sequence
from typing import Self

from langchain_core.exceptions import OutputParserException
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field, ValidationError, model_validator

from pipelines.orquestador.exceptions import DecisionInvalidaError
from pipelines.orquestador.state import (
    Contribucion,
    Decision,
    Destino,
    EstadoOrquestador,
    OpcionSupervisor,
)

logger = logging.getLogger(__name__)

MAX_DECISIONES = 6
"""Máximo de decisiones del supervisor por consulta.

El flujo ideal usa 3 (investigador, analista, ``FINALIZAR``); 6 deja lugar
para dos o tres refinamientos. Al agotarse, se finaliza sin consultar al
modelo.
"""

SISTEMA = """\
Sos el supervisor de un equipo de análisis e investigación sobre la \
plataforma de pagos Lumen. No investigás ni calculás: decidís quién trabaja \
a continuación y validás lo que entregan antes de dar la tarea por terminada.

Equipo:
- investigador: busca en la documentación interna de Lumen (política de \
despliegues, runbook de incidentes, arquitectura, onboarding) y devuelve \
reglas, umbrales y procedimientos con su fuente. No hace cálculos.
- analista: hace cálculos y compara valores contra umbrales con sus \
herramientas. NO tiene acceso a la documentación: solo recibe tu instrucción \
y los aportes del investigador.
- operador: ejecuta acciones operativas sobre la plataforma; hoy, solo el \
rollback de un servicio. Es una acción crítica: antes de ejecutarse, un \
humano la aprueba o la rechaza. Solo recibe tu instrucción, que tiene que \
nombrar el servicio y el motivo con los datos que lo justifican.

Cuándo delegar en el operador: SOLO si el usuario pidió explícitamente \
ejecutar la acción (por ejemplo, "si corresponde, hacé el rollback") Y los \
aportes del investigador y del analista ya confirmaron que corresponde según \
la política. Nunca ejecutes una acción por iniciativa propia. Si un humano \
rechazó la acción, no la vuelvas a pedir: elegí FINALIZAR.

En cada turno recibís la consulta del usuario y los aportes hechos hasta \
ahora, cada uno firmado por su autor. Respondé con:
- evaluacion: una o dos frases sobre el estado de la tarea según la rúbrica \
(qué falta, o por qué ya está completa).
- siguiente: "investigador", "analista", "operador" o "FINALIZAR".
- instruccion: la tarea concreta para el especialista elegido. Tiene que ser \
autocontenida, porque el especialista NO ve la consulta del usuario: incluí \
los datos que necesite (por ejemplo, las métricas observadas, con sus \
valores). Si es un refinamiento, decí exactamente qué falta o qué corregir. \
Sé conciso: como máximo 6 líneas. Si elegís FINALIZAR, dejala vacía.

Rúbrica de suficiencia. Solo podés elegir FINALIZAR si se cumplen TODOS:
1. Cobertura: cada pregunta de la consulta tiene un aporte que la responde.
2. Fuentes: cada regla, umbral o dato de la documentación lo aportó el \
investigador, citando su fuente.
3. Cálculos: cada número derivado (diferencias, comparaciones contra \
umbrales) lo calculó el analista con sus herramientas, usando los umbrales \
que documentó el investigador.
4. Coherencia: no hay contradicciones entre los aportes ni con la consulta.
5. Acciones: si el usuario pidió ejecutar una acción y corresponde, hay un \
aporte del operador que dice si se ejecutó o si un humano la rechazó.
Si un criterio falla, mandá a refinar al especialista que corresponde.

Conflictos entre agentes:
- Si el analista usó un umbral o un dato distinto del que documentó el \
investigador, manda la documentación: pedile al analista que recalcule con \
el valor documentado, citándoselo.
- Si el investigador trajo datos contradictorios o incompletos, pedile que \
los aclare con otra búsqueda antes de pasarle nada al analista.
- Si un dato sigue sin aparecer después de un refinamiento, no insistas: \
elegí FINALIZAR y la respuesta final lo informará como faltante.

No repitas una delegación que ya se cumplió. Si la consulta no tiene nada \
que ver con Lumen, elegí FINALIZAR directamente."""


class DecisionSupervisor(BaseModel):
    """Salida estructurada que el supervisor le pide al LLM.

    ``siguiente`` es un ``Literal``: el esquema que recibe el modelo enumera
    las opciones válidas, así no puede inventar un nodo.
    """

    evaluacion: str = Field(
        description="Una o dos frases: qué falta según la rúbrica, o por qué la tarea está completa."
    )
    siguiente: OpcionSupervisor = Field(
        description=(
            'A quién delegar: "investigador", "analista", "operador" (acciones, con aprobación '
            'humana), o "FINALIZAR" si la rúbrica se cumple.'
        )
    )
    instruccion: str = Field(
        default="",
        description=(
            "Tarea autocontenida para el especialista, con los datos que necesite. "
            "Vacía si siguiente es FINALIZAR."
        ),
    )

    @model_validator(mode="after")
    def _exigir_instruccion(self) -> Self:
        """Una delegación sin instrucción dejaría al especialista sin saber qué hacer."""
        if self.siguiente != "FINALIZAR" and not self.instruccion.strip():
            raise ValueError(f"Falta la instrucción para {self.siguiente}")
        return self


NodoSupervisor = Callable[[EstadoOrquestador], Awaitable[dict[str, object]]]
"""El nodo del supervisor, listo para ``add_node``."""


def formatear_aportes(contribuciones: Sequence[Contribucion]) -> str:
    """Escribe los aportes como texto, cada uno firmado con su autor y ronda.

    Es lo que ven el supervisor y la síntesis. Incluye las herramientas que
    usó cada especialista con sus argumentos: es la evidencia para el
    criterio de "fuentes" y "cálculos" de la rúbrica.
    """
    if not contribuciones:
        return "(todavía no hay aportes)"
    bloques: list[str] = []
    for aporte in contribuciones:
        estado = "" if aporte["completa"] else " (INCOMPLETO)"
        herramientas = "; ".join(
            f"{h['nombre']}({', '.join(f'{k}={v!r}' for k, v in h['argumentos'].items())})"
            for h in aporte["herramientas"]
        )
        bloques.append(
            f"[{aporte['agente']} · ronda {aporte['ronda']}]{estado}\n"
            f"Instrucción recibida: {aporte['instruccion']}\n"
            f"Herramientas usadas: {herramientas or 'ninguna'}\n"
            f"Resultado:\n{aporte['contenido']}"
        )
    return "\n\n".join(bloques)


def consulta_del_usuario(estado: EstadoOrquestador) -> str:
    """Devuelve la consulta original: el primer mensaje del estado."""
    return estado["messages"][0].text


def armar_entrada(estado: EstadoOrquestador, restantes: int) -> list[SystemMessage | HumanMessage]:
    """Arma los mensajes para el LLM del supervisor: sistema, consulta, aportes y límite."""
    texto = (
        f"CONSULTA DEL USUARIO:\n{consulta_del_usuario(estado)}\n\n"
        f"APORTES HASTA AHORA:\n{formatear_aportes(estado.get('contribuciones', []))}\n\n"
        f"Te quedan {restantes} decisión(es), contando esta."
    )
    return [SystemMessage(SISTEMA), HumanMessage(texto)]


def _a_destino(opcion: OpcionSupervisor) -> Destino:
    """Traduce la opción del supervisor al nodo del grafo: ``FINALIZAR`` va a ``sintesis``."""
    return "sintesis" if opcion == "FINALIZAR" else opcion


def crear_nodo_supervisor(modelo: BaseChatModel, max_decisiones: int = MAX_DECISIONES) -> NodoSupervisor:
    """Crea el nodo del supervisor con el modelo dado y su techo de decisiones.

    Recibe el modelo en vez de crearlo para que los tests usen uno falso.
    """
    # json_schema usa la salida estructurada nativa de la API: la respuesta
    # sale restringida al esquema. El método por defecto (forzar una llamada a
    # herramienta) no está soportado en los modelos actuales de Anthropic.
    decisor = modelo.with_structured_output(DecisionSupervisor, method="json_schema")

    async def supervisor(estado: EstadoOrquestador) -> dict[str, object]:
        """Nodo ``supervisor``: decide el próximo paso y lo registra en el estado.

        No agrega mensajes a ``messages``: coordina, no produce contenido
        para el usuario.

        Raises:
            DecisionInvalidaError: si el modelo devuelve una decisión que no
                cumple el esquema.
        """
        paso = len(estado.get("decisiones", [])) + 1
        if paso > max_decisiones:
            logger.warning("Se alcanzó el máximo de decisiones (%d): se finaliza sin validar", max_decisiones)
            forzada = Decision(
                paso=paso,
                siguiente="FINALIZAR",
                evaluacion=f"Se alcanzó el máximo de decisiones permitidas ({max_decisiones}).",
                instruccion="",
                forzada=True,
            )
            return {
                "decisiones": [forzada],
                "siguiente": "sintesis",
                "instruccion": "",
                "tarea_completa": False,
                "limite_alcanzado": True,
            }

        try:
            respuesta = await decisor.ainvoke(armar_entrada(estado, max_decisiones - paso + 1))
        except (OutputParserException, ValidationError) as exc:
            logger.error("Decisión inválida del supervisor en el paso %d", paso)
            raise DecisionInvalidaError("El supervisor devolvió una decisión inválida") from exc
        if not isinstance(respuesta, DecisionSupervisor):
            # Pasa si el modelo responde texto en vez de usar la herramienta del esquema.
            raise DecisionInvalidaError("El supervisor no devolvió una decisión")

        logger.info("Supervisor (paso %d) → %s", paso, respuesta.siguiente)
        decision = Decision(
            paso=paso,
            siguiente=respuesta.siguiente,
            evaluacion=respuesta.evaluacion,
            instruccion=respuesta.instruccion,
            forzada=False,
        )
        return {
            "decisiones": [decision],
            "siguiente": _a_destino(respuesta.siguiente),
            "instruccion": respuesta.instruccion,
            "tarea_completa": respuesta.siguiente == "FINALIZAR",
            "limite_alcanzado": False,
        }

    return supervisor
