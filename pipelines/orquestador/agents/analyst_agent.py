"""Agente de Análisis/Cómputo: procesa los datos que obtuvo el investigador.

Hace cálculos matemáticos y compara valores contra umbrales. Tiene dos
herramientas acotadas:

- ``calcular``: evalúa una expresión aritmética.
- ``evaluar_umbral``: compara un valor observado con un umbral y dice si lo
  supera y por cuánto.

Por qué herramientas y no "cuentas de cabeza": un LLM se equivoca con la
aritmética sin avisar. Con herramientas el resultado es exacto y además queda
registrado en la ``Contribucion`` qué se calculó, así el supervisor puede
verificar que cada número salió de una herramienta.

El analista no tiene acceso a la documentación: trabaja con la instrucción
del supervisor y los aportes del investigador que le pasa el grafo.
"""

import ast
import math
import operator
from collections.abc import Callable
from typing import Literal

from langchain.agents import create_agent
from langchain_core.language_models import BaseChatModel
from langchain_core.tools import BaseTool, tool

from pipelines.orquestador.agents.especialista import AgenteEspecialista

NOMBRE = "analista"

Resultado = dict[str, object]
"""Lo que devuelve cada herramienta. El ``ToolNode`` lo serializa a JSON."""

Operador = Literal[">", ">=", "<", "<="]
"""Cómo se compara el valor con el umbral en ``evaluar_umbral``."""

MAX_LARGO_EXPRESION = 200
"""Largo máximo de una expresión de ``calcular``: alcanza para cualquier
cuenta razonable y evita expresiones gigantes."""

MAX_EXPONENTE = 100
"""Exponente máximo de ``**``: ``9**9**9`` colgaría el proceso calculando."""

SISTEMA = """\
Sos el analista de datos de un equipo de análisis. Procesás los datos que te \
pasa el supervisor: hacés cálculos y comparás valores contra umbrales.

Reglas:
- Hacé TODOS los cálculos con calcular (diferencias, porcentajes, sumas) y \
TODAS las comparaciones con evaluar_umbral. Nunca hagas cuentas de cabeza.
- Usá solo los umbrales y datos que aparecen en la instrucción o en el \
contexto. Si falta un dato para un cálculo, decilo explícitamente en vez de \
suponerlo.
- Cuidado con las unidades: una caída "de 2 puntos" en una tasa es una \
diferencia absoluta entre porcentajes, no una variación relativa.
- Respondé en español con una lista breve: cada métrica, su valor, el umbral \
usado (con la fuente si la tenés), si lo supera y por cuánto."""

# Operaciones permitidas en ``calcular``. Cualquier otro nodo del AST (nombres,
# llamadas, atributos) se rechaza: así no se puede ejecutar código arbitrario.
_BINARIOS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
}
_UNARIOS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}

_COMPARADORES: dict[Operador, Callable[[float, float], bool]] = {
    ">": operator.gt,
    ">=": operator.ge,
    "<": operator.lt,
    "<=": operator.le,
}


def _evaluar(nodo: ast.AST) -> float:
    """Evalúa un nodo del AST de una expresión aritmética.

    Raises:
        ValueError: si la expresión tiene algo que no es un número o una
            operación permitida.
        ZeroDivisionError: si divide por cero.
    """
    if isinstance(nodo, ast.Expression):
        return _evaluar(nodo.body)
    if isinstance(nodo, ast.Constant) and type(nodo.value) in (int, float):
        return float(nodo.value)
    if isinstance(nodo, ast.BinOp) and type(nodo.op) in _BINARIOS:
        izquierda, derecha = _evaluar(nodo.left), _evaluar(nodo.right)
        if isinstance(nodo.op, ast.Pow) and abs(derecha) > MAX_EXPONENTE:
            raise ValueError(f"El exponente no puede superar {MAX_EXPONENTE}")
        resultado = _BINARIOS[type(nodo.op)](izquierda, derecha)
        # Un negativo elevado a un exponente fraccionario da un complejo (por
        # ejemplo (-8) ** 0.5): no es un resultado válido para estas cuentas.
        if isinstance(resultado, complex):
            raise ValueError("El resultado no es un número real")
        return resultado
    if isinstance(nodo, ast.UnaryOp) and type(nodo.op) in _UNARIOS:
        return _UNARIOS[type(nodo.op)](_evaluar(nodo.operand))
    raise ValueError(f"Elemento no permitido: {type(nodo).__name__}")


@tool(parse_docstring=True)
def calcular(expresion: str) -> Resultado:
    """Evalúa una expresión aritmética y devuelve el resultado exacto.

    Usala para cualquier cuenta: diferencias, porcentajes, promedios. Admite
    números con punto decimal, + - * / ** % y paréntesis. No admite
    variables, unidades ni el símbolo %, así que un porcentaje se escribe
    como número (1,3% es 1.3).

    Devuelve "resultado" (redondeado a 6 decimales). Si devuelve "error", la
    expresión es inválida: corregila según la "sugerencia".

    Args:
        expresion: La cuenta a resolver. Ejemplos: "97.1 - 94.6",
            "(1.3 - 1) / 1 * 100".
    """
    sugerencia = "Usá solo números con punto decimal, + - * / ** % y paréntesis."
    if len(expresion) > MAX_LARGO_EXPRESION:
        return {"error": f"La expresión supera los {MAX_LARGO_EXPRESION} caracteres.", "sugerencia": sugerencia}
    try:
        valor = _evaluar(ast.parse(expresion, mode="eval"))
    except ZeroDivisionError:
        return {"error": "División por cero.", "sugerencia": "Revisá el divisor."}
    except (SyntaxError, ValueError, OverflowError) as exc:
        return {"error": f"Expresión inválida: {exc}", "sugerencia": sugerencia}
    if not math.isfinite(valor):
        return {"error": "El resultado no es un número finito.", "sugerencia": sugerencia}
    return {"expresion": expresion, "resultado": round(valor, 6)}


@tool(parse_docstring=True)
def evaluar_umbral(metrica: str, valor: float, operador: Operador, umbral: float) -> Resultado:
    """Compara un valor observado con un umbral y dice si se cumple la condición.

    Usala para cada criterio del tipo "supera X" o "cae más de X". La
    condición se lee como "valor operador umbral": por ejemplo, para "la
    tasa de errores supera el 1%" usá valor=1.3, operador=">", umbral=1.

    Devuelve "se_cumple" (true o false) y "diferencia" (valor - umbral, en
    las mismas unidades): positiva si el valor está por encima del umbral.

    Args:
        metrica: Nombre de la métrica, para identificar el resultado. Ejemplo:
            "tasa de errores (%)".
        valor: Valor observado, en las mismas unidades que el umbral.
        operador: Comparación que define la condición: ">", ">=", "<" o "<=".
        umbral: Valor límite, tal como lo define la documentación.
    """
    return {
        "metrica": metrica,
        "condicion": f"{valor} {operador} {umbral}",
        "se_cumple": _COMPARADORES[operador](valor, umbral),
        "diferencia": round(valor - umbral, 6),
    }


HERRAMIENTAS: list[BaseTool] = [calcular, evaluar_umbral]
"""Las herramientas del analista. Ninguna consulta fuentes externas."""


def crear_analista(modelo: BaseChatModel) -> AgenteEspecialista:
    """Crea el agente ReAct del analista, con sus dos herramientas de cómputo.

    Usa ``create_agent`` de ``langchain.agents``, el reemplazo de
    ``create_react_agent`` (ver ``research_agent.crear_investigador``).
    """
    return create_agent(modelo, HERRAMIENTAS, system_prompt=SISTEMA, name=NOMBRE)
