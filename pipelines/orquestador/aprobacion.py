"""Aprobación humana (Human-in-the-loop): la pausa obligatoria antes de una acción crítica.

Una tarea es **crítica** si ejecuta una herramienta con efectos secundarios:
hoy, el rollback que prepara el operador. Toda acción del operador pasa por
este nodo; no hay otro camino hacia ``ejecutar_rollback``.

Cómo funciona la pausa:

1. El nodo llama a ``interrupt()`` con la acción exacta a aprobar. LangGraph
   detiene el grafo y guarda el estado en el checkpointer (Redis en la API).
2. Quien ejecuta el grafo ve la pausa (``ResultadoOrquestador.aprobacion_pendiente``)
   y puede esperar todo lo que haga falta: el proceso puede incluso terminar.
3. Para seguir, se invoca el grafo con ``Command(resume=...)`` en el mismo
   ``thread_id`` (ver ``graph.reanudar``). LangGraph vuelve a ejecutar este
   nodo desde el principio, e ``interrupt()`` devuelve ahora la respuesta.

Por eso la acción se ejecuta **después** de ``interrupt()``: en la primera
pasada el nodo se detiene ahí, y solo en la reanudación llega a ejecutarla,
una sola vez.
"""

import logging
from collections.abc import Awaitable, Callable

from langgraph.types import interrupt
from pydantic import BaseModel, Field, ValidationError

from pipelines.orquestador.agents.operator_agent import ejecutar_rollback
from pipelines.orquestador.exceptions import AprobacionInvalidaError
from pipelines.orquestador.state import Contribucion, EstadoOrquestador, LlamadaHerramienta

logger = logging.getLogger(__name__)

NOMBRE = "aprobacion_humana"

SIN_ACCION = "No pude armar una acción válida a partir de la instrucción (falta el servicio o el motivo)."
"""Aporte del operador cuando no hubo acción que aprobar."""


class RespuestaAprobacion(BaseModel):
    """La decisión del humano sobre la acción pendiente."""

    aprobado: bool = Field(description="True para ejecutar la acción, False para rechazarla.")
    comentario: str = Field(default="", max_length=1000, description="Motivo de la decisión (opcional).")


class SolicitudAprobacion(BaseModel):
    """Lo que el grafo le muestra al humano al pausar: qué se va a ejecutar y por qué."""

    tipo: str = "aprobacion_requerida"
    accion: dict[str, str]
    instruccion: str


NodoAprobacion = Callable[[EstadoOrquestador], Awaitable[dict[str, object]]]
"""El nodo de aprobación, listo para ``add_node``."""


def _aporte(
    estado: EstadoOrquestador, contenido: str, herramientas: list[LlamadaHerramienta], completa: bool
) -> Contribucion:
    """Arma el aporte del operador con el resultado de la aprobación, en su ronda."""
    ronda = 1 + sum(1 for c in estado.get("contribuciones", []) if c["agente"] == "operador")
    return Contribucion(
        agente="operador",
        ronda=ronda,
        instruccion=estado["instruccion"],
        contenido=contenido,
        herramientas=herramientas,
        completa=completa,
    )


def crear_nodo_aprobacion() -> NodoAprobacion:
    """Crea el nodo ``aprobacion_humana``.

    No recibe modelo: decidir si se ejecuta una acción crítica es del
    humano, no de un LLM.
    """

    async def aprobacion_humana(estado: EstadoOrquestador) -> dict[str, object]:
        """Pausa hasta la decisión humana y, si aprueba, ejecuta la acción.

        Deja un aporte del operador con el resultado (ejecutada, rechazada o
        sin acción) y limpia ``accion_propuesta``, para que una acción
        resuelta no quede pendiente en el estado.

        Raises:
            AprobacionInvalidaError: si la reanudación trae una respuesta que
                no cumple ``RespuestaAprobacion``.
        """
        accion = estado.get("accion_propuesta")
        if accion is None:
            return {"contribuciones": [_aporte(estado, SIN_ACCION, [], completa=False)], "accion_propuesta": None}

        solicitud = SolicitudAprobacion(accion=dict(accion), instruccion=estado["instruccion"])
        logger.info("Aprobación humana: el grafo se pausa antes de un %s", accion["tipo"])
        valor = interrupt(solicitud.model_dump())

        try:
            respuesta = RespuestaAprobacion.model_validate(valor)
        except ValidationError as exc:
            raise AprobacionInvalidaError("La respuesta de aprobación no tiene el formato esperado") from exc

        llamada = LlamadaHerramienta(
            nombre="ejecutar_rollback",
            argumentos={"servicio": accion["servicio"], "motivo": accion["motivo"]},
        )
        herramientas: list[LlamadaHerramienta] = []
        if respuesta.aprobado:
            constancia = await ejecutar_rollback(accion["servicio"], accion["motivo"])
            contenido = (
                f"Un humano APROBÓ la acción. Rollback de {constancia.servicio} ejecutado "
                f"({constancia.ejecutado_en}): el 100% del tráfico volvió a la versión anterior."
            )
            herramientas = [llamada]
        else:
            contenido = f"Un humano RECHAZÓ el rollback de {accion['servicio']}: no se ejecutó."
        if respuesta.comentario:
            contenido += f" Comentario: {respuesta.comentario}"
        logger.info("Aprobación humana: %s", "aprobada" if respuesta.aprobado else "rechazada")
        return {
            "contribuciones": [_aporte(estado, contenido, herramientas, completa=True)],
            "accion_propuesta": None,
        }

    return aprobacion_humana
