"""Demo del orquestador: corre una consulta y muestra el flujo de delegación.

Uso::

    # Consulta de ejemplo: métricas de un canary contra los criterios de rollback
    uv run python -m pipelines.orquestador.demo

    # Una consulta propia
    uv run python -m pipelines.orquestador.demo "¿Qué severidad tiene una caída de 12 puntos en la aprobación de pagos?"

    # Una consulta que pide ejecutar la acción: el demo pausa y pide la aprobación por consola
    uv run python -m pipelines.orquestador.demo "Canary de servicio-pagos al 5% hace 12 min: errores 1,3%. Si la política lo indica, hacé el rollback."

La consulta de ejemplo obliga a usar los dos especialistas: los criterios de
rollback están en la documentación (investigador) y decidir si se cumplen
exige comparar las métricas contra esos umbrales (analista). Después el
supervisor valida y la síntesis redacta la respuesta.

Requiere ``ANTHROPIC_API_KEY`` y la base vectorial del RAG local
(``uv run python -m pipelines.rag.ingesta``).

Código de salida: 0 si hubo respuesta, 1 si hubo un error del orquestador o
la configuración es inválida.
"""

import argparse
import asyncio
import json
import logging
import sys
from collections.abc import Awaitable, Callable

from dotenv import load_dotenv

from pipelines.orquestador.agents.research_agent import crear_retriever_documentacion
from pipelines.orquestador.aprobacion import RespuestaAprobacion
from pipelines.orquestador.exceptions import OrquestadorConfigError, OrquestadorError
from pipelines.orquestador.graph import (
    Orquestador,
    ResultadoOrquestador,
    crear_modelo,
    crear_orquestador,
    orquestar,
    reanudar,
)

logger = logging.getLogger(__name__)

CONSULTA_EJEMPLO = (
    "Estamos desplegando una versión nueva de servicio-pagos y está en la etapa canary "
    "al 5% hace 12 minutos. Sus métricas: tasa de errores 1,3%, latencia p99 de 720 ms "
    "y tasa de aprobación de pagos de 94,6%, contra 97,1% de la versión anterior. "
    "¿Tenemos que hacer rollback según la política? ¿Qué criterios se cumplen y por "
    "cuánto se pasa o no cada métrica de su umbral?"
)
"""Consulta del demo: necesita investigación (los criterios) y análisis (las comparaciones)."""


def parse_args() -> argparse.Namespace:
    """Lee los argumentos de línea de comandos."""
    parser = argparse.ArgumentParser(description="Demo del orquestador multi-agente.")
    parser.add_argument("consulta", nargs="?", default=CONSULTA_EJEMPLO, help="Consulta a procesar.")
    return parser.parse_args()


def _sangrar(texto: str) -> str:
    """Sangra cada línea de ``texto`` para que se lea dentro de su paso."""
    return "\n".join(f"    {linea}" for linea in texto.splitlines())


def formatear_flujo(resultado: ResultadoOrquestador) -> str:
    """Escribe el flujo de delegación paso a paso: quién actuó, qué decidió y qué aportó.

    Recorre los nodos en el orden en que se ejecutaron y toma, para cada uno,
    la decisión o el aporte que dejó en el estado.
    """
    decisiones = iter(resultado.decisiones)
    aportes = iter(resultado.contribuciones)
    lineas: list[str] = []
    for numero, nodo in enumerate(resultado.recorrido, start=1):
        if nodo == "supervisor":
            decision = next(decisiones)
            forzada = " (forzada por el límite)" if decision["forzada"] else ""
            lineas.append(f"[{numero}] supervisor → {decision['siguiente']}{forzada}")
            lineas.append(_sangrar(f"Evaluación: {decision['evaluacion']}"))
            if decision["instruccion"]:
                lineas.append(_sangrar(f"Instrucción: {decision['instruccion']}"))
        elif nodo == "operador":
            lineas.append(f"[{numero}] operador → prepara la acción y la deja pendiente de aprobación")
        elif nodo in ("investigador", "analista", "aprobacion_humana"):
            aporte = next(aportes)
            # El aporte del operador lo deja la aprobación humana, con el resultado.
            autor = "aprobacion_humana (operador)" if nodo == "aprobacion_humana" else nodo
            lineas.append(f"[{numero}] {autor} (ronda {aporte['ronda']})")
            for llamada in aporte["herramientas"]:
                argumentos = ", ".join(
                    f"{k}={json.dumps(v, ensure_ascii=False)}" for k, v in llamada["argumentos"].items()
                )
                lineas.append(_sangrar(f"usa {llamada['nombre']}({argumentos})"))
            lineas.append(_sangrar(f"Aporte:\n{aporte['contenido']}"))
        else:
            lineas.append(f"[{numero}] {nodo} → respuesta final")
    if resultado.aprobacion_pendiente is not None:
        lineas.append(f"\nRecorrido: {' → '.join(resultado.recorrido)} → (pausado esperando aprobación humana)")
        return "\n".join(lineas)
    estado = "validada por el supervisor" if resultado.tarea_completa else "sin validar: se alcanzó el límite de decisiones"
    lineas.append(f"\nRecorrido: {' → '.join([*resultado.recorrido, 'fin'])} ({estado})")
    return "\n".join(lineas)


Aprobador = Callable[[dict[str, object]], Awaitable[RespuestaAprobacion]]
"""Quién decide una aprobación pendiente: la consola en el demo, una función falsa en los tests."""


async def preguntar_por_consola(solicitud: dict[str, object]) -> RespuestaAprobacion:
    """Muestra la acción pendiente y pide la decisión por la entrada estándar.

    ``input()`` bloquea, así que corre en un hilo aparte para no frenar el
    event loop mientras se espera al humano.
    """
    print("\n===== Aprobación humana requerida =====")
    print(json.dumps(solicitud, ensure_ascii=False, indent=2))
    texto = await asyncio.to_thread(input, "¿Aprobás la acción? [s/N]: ")
    aprobado = texto.strip().lower() in ("s", "si", "sí")
    comentario = await asyncio.to_thread(input, "Comentario (opcional): ")
    return RespuestaAprobacion(aprobado=aprobado, comentario=comentario.strip())


async def ejecutar(
    orquestador: Orquestador, consulta: str, aprobador: Aprobador = preguntar_por_consola
) -> int:
    """Corre la consulta, imprime el flujo y la respuesta, y devuelve el código de salida.

    Si el equipo llega a una acción crítica, le pide la decisión al
    ``aprobador`` y reanuda la ejecución con ella.
    """
    try:
        resultado = await orquestar(orquestador, consulta)
        while resultado.aprobacion_pendiente is not None:
            print(formatear_flujo(resultado))
            respuesta = await aprobador(resultado.aprobacion_pendiente)
            resultado = await reanudar(orquestador, resultado.thread_id, respuesta)
    except OrquestadorError as exc:
        # Cualquier otra excepción es un bug y se propaga con su traceback.
        print(f"ERROR ({type(exc).__name__}): {exc}", file=sys.stderr)
        return 1
    print(f"Consulta: {consulta}\n")
    print(formatear_flujo(resultado))
    print(f"\n===== Respuesta final =====\n{resultado.respuesta}")
    return 0


def main() -> int:
    """Punto de entrada: carga el entorno, arma el orquestador y corre la consulta.

    Es síncrona a propósito: abrir la base vectorial y cargar el modelo de
    embeddings bloquean, así que se hacen antes del event loop, y solo
    ``ejecutar`` corre dentro de ``asyncio.run``.
    """
    load_dotenv()
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    # Los logs HTTP del SDK (una línea por request) tapan los del orquestador.
    logging.getLogger("httpx2").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    try:
        orquestador = crear_orquestador(crear_modelo(), crear_retriever_documentacion())
    except OrquestadorConfigError as exc:
        print(exc, file=sys.stderr)
        return 1
    return asyncio.run(ejecutar(orquestador, args.consulta))


if __name__ == "__main__":
    sys.exit(main())
