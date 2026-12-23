"""Estado compartido del orquestador multi-agente.

Es el único canal entre los nodos del grafo: el supervisor, los especialistas
y la síntesis leen y escriben acá. Está pensado para que siempre se pueda
responder **qué agente aportó qué información**, aunque los nodos corran en
momentos distintos:

- ``contribuciones``: cada aporte de un especialista, firmado con su nombre,
  la ronda, la instrucción que recibió y las herramientas que usó. Se acumula
  (reducer ``operator.add``): un refinamiento agrega un aporte nuevo, no pisa
  el anterior.
- ``decisiones``: cada decisión del supervisor, con su evaluación. Su largo
  es el contador de pasos que corta el bucle del "supervisor infinito".
- ``siguiente`` e ``instruccion``: la última decisión, que lee la arista
  condicional y el especialista elegido.
- ``tarea_completa`` y ``limite_alcanzado``: cómo terminó el ciclo, para que
  la síntesis sepa si el supervisor validó el resultado o si se cortó por el
  límite de pasos.
- ``accion_propuesta``: la acción operativa que preparó el operador y que
  espera la aprobación humana (ver ``aprobacion.py``).
- ``recorrido``: los nodos en el orden en que terminaron. Vive en el estado,
  y no solo en quien ejecuta el grafo, porque una ejecución pausada para
  aprobación humana se reanuda más tarde (incluso en otro proceso) y el
  recorrido tiene que seguir completo.

Hereda de ``MessagesState``: ``messages`` guarda solo la conversación con el
usuario (la consulta y la respuesta final). El ida y vuelta interno de cada
especialista con sus herramientas no entra al estado: queda resumido en su
``Contribucion``, para no contaminar el contexto de los demás agentes.
"""

import operator
from typing import Annotated, Literal, TypedDict

from langgraph.graph import MessagesState

NombreEspecialista = Literal["investigador", "analista", "operador"]
"""Los especialistas del equipo. Son también los nombres de sus nodos."""

OpcionSupervisor = Literal["investigador", "analista", "operador", "FINALIZAR"]
"""Lo que puede responder el supervisor: delegar a un especialista o terminar."""

Destino = Literal["investigador", "analista", "operador", "sintesis"]
"""Los nodos a los que puede ir la arista condicional que sale del supervisor.

``FINALIZAR`` no es un nodo: lleva a ``sintesis``, que redacta la respuesta
final antes de ``END``.
"""


class LlamadaHerramienta(TypedDict):
    """Una herramienta que usó un especialista, con los argumentos que le pasó."""

    nombre: str
    argumentos: dict[str, object]


class Contribucion(TypedDict):
    """El aporte de un especialista en una ronda.

    ``completa`` es falso si el especialista no llegó a un resultado (por
    ejemplo, agotó su límite de pasos): el supervisor lo ve y decide si
    pedir un refinamiento o cerrar informando el faltante.
    """

    agente: NombreEspecialista
    ronda: int
    instruccion: str
    contenido: str
    herramientas: list[LlamadaHerramienta]
    completa: bool


class Decision(TypedDict):
    """Una decisión del supervisor, tal como quedó registrada.

    ``forzada`` es verdadero si no la tomó el modelo sino el código, porque se
    agotaron las decisiones permitidas.
    """

    paso: int
    siguiente: OpcionSupervisor
    evaluacion: str
    instruccion: str
    forzada: bool


class AccionPropuesta(TypedDict):
    """Una acción con efectos secundarios, lista para que un humano la apruebe.

    Es la acción **exacta** que se va a ejecutar: el humano aprueba estos
    argumentos, no una instrucción en lenguaje natural que después podría
    interpretarse distinto.
    """

    tipo: Literal["rollback"]
    servicio: str
    motivo: str


class EstadoOrquestador(MessagesState):
    """Estado compartido del grafo (ver el docstring del módulo).

    Las claves sin reducer se reemplazan con cada escritura; las listas con
    ``operator.add`` se acumulan y arrancan vacías.
    """

    contribuciones: Annotated[list[Contribucion], operator.add]
    decisiones: Annotated[list[Decision], operator.add]
    siguiente: Destino
    instruccion: str
    tarea_completa: bool
    limite_alcanzado: bool
    accion_propuesta: AccionPropuesta | None
    recorrido: Annotated[list[str], operator.add]
