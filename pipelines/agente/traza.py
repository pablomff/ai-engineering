"""Traza ReAct de un turno: los mensajes convertidos en pasos legibles.

Cada turno del agente deja en el estado una secuencia de mensajes. Este
módulo la traduce a los pasos del ciclo ReAct:

- ``usuario``: la pregunta (``HumanMessage``).
- ``decision``: el modelo pide una o más herramientas (``AIMessage`` con
  ``tool_calls``), con el texto que haya escrito antes, si lo hubo.
- ``observacion``: lo que devolvió cada herramienta (``ToolMessage``).
- ``respuesta``: el modelo ya no pide herramientas y responde.

Hay dos salidas: un JSON (``construir_traza``, para inspeccionar o
procesar) y un texto con el formato de la traza de ejemplo de la consigna
(``formatear_traza``, para leer).
"""

import json
from collections.abc import Sequence

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage

Paso = dict[str, object]
"""Un paso de la traza. Solo contiene tipos serializables a JSON."""


def _resultado(mensaje: ToolMessage) -> object:
    """Devuelve el resultado de la herramienta como objeto, si es JSON válido."""
    try:
        return json.loads(mensaje.text)
    except json.JSONDecodeError:
        # Por ejemplo, el mensaje de error de ToolNode ante argumentos inválidos.
        return mensaje.text


def construir_traza(mensajes: Sequence[BaseMessage]) -> list[Paso]:
    """Convierte los mensajes de un turno en la lista de pasos ReAct."""
    pasos: list[Paso] = []
    for mensaje in mensajes:
        if isinstance(mensaje, HumanMessage):
            pasos.append({"paso": "usuario", "texto": mensaje.text})
        elif isinstance(mensaje, AIMessage) and mensaje.tool_calls:
            pasos.append(
                {
                    "paso": "decision",
                    "razonamiento": mensaje.text or None,
                    "herramientas": [
                        {"nombre": llamada["name"], "argumentos": llamada["args"]}
                        for llamada in mensaje.tool_calls
                    ],
                }
            )
        elif isinstance(mensaje, AIMessage):
            pasos.append({"paso": "respuesta", "texto": mensaje.text})
        elif isinstance(mensaje, ToolMessage):
            pasos.append(
                {
                    "paso": "observacion",
                    "herramienta": mensaje.name,
                    "resultado": _resultado(mensaje),
                }
            )
    return pasos


def formatear_traza(mensajes: Sequence[BaseMessage]) -> str:
    """Escribe los mensajes de un turno como texto, con el formato de la traza de ejemplo."""
    lineas: list[str] = []
    for mensaje in mensajes:
        if isinstance(mensaje, HumanMessage):
            lineas.append(f'Usuario: "{mensaje.text}"')
        elif isinstance(mensaje, AIMessage) and mensaje.tool_calls:
            if mensaje.text:
                lineas.append(f"→ El agente razona: {mensaje.text}")
            for llamada in mensaje.tool_calls:
                argumentos = ", ".join(
                    f"{k}={json.dumps(v, ensure_ascii=False)}" for k, v in llamada["args"].items()
                )
                lineas.append(f"→ El agente decide usar la herramienta: {llamada['name']}({argumentos})")
        elif isinstance(mensaje, AIMessage):
            # Puede ser la respuesta con los datos o una pregunta de aclaración:
            # lo único seguro es que el modelo dejó de pedir herramientas.
            lineas.append("→ El agente no pide más herramientas → responde.")
            lineas.append(f'Respuesta: "{mensaje.text}"')
        elif isinstance(mensaje, ToolMessage):
            resultado = json.dumps(_resultado(mensaje), ensure_ascii=False)
            lineas.append(f"→ La herramienta {mensaje.name} devuelve: {resultado}")
    return "\n".join(lineas)
