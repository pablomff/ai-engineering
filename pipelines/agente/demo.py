"""Demo del agente de pedidos: escenario de ejemplo o una pregunta suelta.

Uso::

    # Escenario completo: 4 conversaciones, guarda la traza en pipelines/agente/trazas/
    uv run python -m pipelines.agente.demo

    # Una pregunta en un hilo. Se puede cortar el proceso y volver a preguntar
    # con el mismo --thread: el agente recuerda, porque el estado está en SQLite.
    uv run python -m pipelines.agente.demo --thread mi-sesion "¿Cuántos pedidos tuvo el cliente 102?"
    uv run python -m pipelines.agente.demo --thread mi-sesion "¿Y el último?"

El escenario cubre los criterios del agente, uno por conversación:

1. **El ejemplo de la consigna y memoria**: "¿Cuántos pedidos tuvo el
   cliente 102 y cuál fue el total?" y luego "¿Y el último?" en el mismo
   hilo, que solo se entiende recordando el turno anterior.
2. **Razonamiento multi-paso**: pregunta por un cliente por su nombre; el
   agente tiene que buscar el id y después los pedidos (dos herramientas).
3. **Aclaración**: "Pérez" coincide con dos clientes; el agente tiene que
   preguntar a cuál se refiere y seguir con la respuesta del usuario.
4. **Error y segundo intento**: "Ferretería Tornillo" no coincide con ningún
   nombre; el agente tiene que reintentar con otra palabra, y el cliente que
   encuentra no tiene pedidos (información incompleta).

Antes de cada herramienta el agente escribe en una frase qué busca y por qué
(lo pide ``SISTEMA``): en la traza aparece como "El agente razona".

La traza sale en tres formatos: el texto de cada turno por la salida
estándar, ``traza_ejemplo.json`` con los pasos estructurados y
``traza_ejemplo.log`` con el log de la corrida. Los dos archivos se
reemplazan solo si el escenario termina bien: una corrida fallida no pisa la
traza guardada en el repo.

Código de salida: 0 si todas las preguntas se respondieron, 1 si hubo un
error del agente o la configuración es inválida.
"""

import argparse
import asyncio
import json
import logging
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.language_models import BaseChatModel

from pipelines.agente.exceptions import AgenteConfigError, AgenteError
from pipelines.agente.grafo import (
    RECURSION_LIMIT,
    Agente,
    agente_persistente,
    crear_modelo,
    preguntar,
)
from pipelines.agente.traza import construir_traza, formatear_traza

logger = logging.getLogger(__name__)

DB_POR_DEFECTO = Path("checkpoints/agente.sqlite")
"""Archivo SQLite de los checkpoints (en ``.gitignore``)."""

DIRECTORIO_TRAZAS = Path(__file__).parent / "trazas"
"""Dónde se guardan ``traza_ejemplo.json`` y ``traza_ejemplo.log``."""


@dataclass(frozen=True)
class Conversacion:
    """Una conversación del escenario: un hilo con sus preguntas en orden."""

    nombre: str
    objetivo: str
    preguntas: tuple[str, ...]


ESCENARIO: tuple[Conversacion, ...] = (
    Conversacion(
        nombre="consigna",
        objetivo="El ejemplo de la consigna: pedidos del cliente 102 y memoria del hilo",
        preguntas=(
            "¿Cuántos pedidos tuvo el cliente 102 y cuál fue el total?",
            "¿Y el último?",
        ),
    ),
    Conversacion(
        nombre="multipaso",
        objetivo="Razonamiento multi-paso: nombre -> id -> pedidos",
        preguntas=("¿Cuántos pedidos tuvo el cliente Distribuidora Norte y cuál fue el total?",),
    ),
    Conversacion(
        nombre="aclaracion",
        objetivo="Nombre ambiguo: el agente pide una aclaración y sigue con la respuesta",
        preguntas=("¿Cuánto gastó Pérez en total?", "El de Rosario."),
    ),
    Conversacion(
        nombre="reintento",
        objetivo="La búsqueda falla, el agente reintenta y el cliente no tiene pedidos",
        preguntas=("¿Cuántos pedidos tiene Ferretería Tornillo?",),
    ),
)


def parse_args() -> argparse.Namespace:
    """Lee los argumentos de línea de comandos."""
    parser = argparse.ArgumentParser(description="Demo del agente ReAct de pedidos.")
    parser.add_argument("pregunta", nargs="?", help="Pregunta suelta. Sin ella, corre el escenario.")
    parser.add_argument("--thread", default="cli", help="thread_id de la conversación (por defecto: cli).")
    parser.add_argument("--db", type=Path, default=DB_POR_DEFECTO, help="Archivo SQLite de checkpoints.")
    parser.add_argument(
        "--trazas", type=Path, default=DIRECTORIO_TRAZAS, help="Directorio donde guardar la traza."
    )
    return parser.parse_args()


async def correr_escenario(agente: Agente, directorio: Path) -> None:
    """Corre las conversaciones del escenario y guarda la traza en JSON.

    Cada conversación usa un ``thread_id`` nuevo (con la fecha y hora), para
    no mezclarse con corridas anteriores guardadas en la misma base.
    """
    sufijo = datetime.now().strftime("%Y%m%d-%H%M%S")
    conversaciones: list[dict[str, object]] = []
    for conversacion in ESCENARIO:
        thread_id = f"{conversacion.nombre}-{sufijo}"
        print(f"\n===== {conversacion.objetivo} (thread_id={thread_id}) =====")
        turnos: list[dict[str, object]] = []
        for pregunta in conversacion.preguntas:
            respuesta = await preguntar(agente, pregunta, thread_id)
            print(f"\n{formatear_traza(respuesta.mensajes_turno)}")
            turnos.append(
                {
                    "pregunta": pregunta,
                    "llamadas_a_herramientas": respuesta.llamadas_a_herramientas,
                    "pasos": construir_traza(respuesta.mensajes_turno),
                }
            )
        conversaciones.append(
            {"thread_id": thread_id, "objetivo": conversacion.objetivo, "turnos": turnos}
        )

    ruta = directorio / "traza_ejemplo.json"
    contenido = {"recursion_limit": RECURSION_LIMIT, "conversaciones": conversaciones}
    texto = json.dumps(contenido, ensure_ascii=False, indent=2) + "\n"
    # Escribir en disco bloquea: se hace en un hilo aparte para no frenar el loop.
    await asyncio.to_thread(ruta.write_text, texto, encoding="utf-8")
    print(f"\nTraza guardada en {ruta}", file=sys.stderr)


async def correr_pregunta(agente: Agente, pregunta: str, thread_id: str) -> None:
    """Responde una pregunta suelta e imprime su traza."""
    respuesta = await preguntar(agente, pregunta, thread_id)
    print(formatear_traza(respuesta.mensajes_turno))


async def ejecutar(args: argparse.Namespace, modelo: BaseChatModel) -> int:
    """Abre el agente persistente, corre el modo pedido y devuelve el código de salida."""
    async with agente_persistente(modelo, args.db) as agente:
        try:
            if args.pregunta is None:
                await correr_escenario(agente, args.trazas)
            else:
                await correr_pregunta(agente, args.pregunta, args.thread)
        except AgenteError as exc:
            # Incluye PreguntaVaciaError. Cualquier otra excepción es un bug y
            # se propaga con su traceback.
            print(f"ERROR ({type(exc).__name__}): {exc}", file=sys.stderr)
            return 1
    return 0


def configurar_logging(archivo: Path | None) -> logging.FileHandler | None:
    """Logs a la salida de errores y, si se indica, también a un archivo.

    El archivo es el log parcial del escenario (ver ``publicar_log``).
    ``delay=True`` hace que no se cree hasta el primer registro. Devuelve su
    handler, o ``None`` si no se pidió archivo.
    """
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    archivo_handler: logging.FileHandler | None = None
    if archivo is not None:
        archivo.parent.mkdir(parents=True, exist_ok=True)
        archivo_handler = logging.FileHandler(archivo, mode="w", encoding="utf-8", delay=True)
        handlers.append(archivo_handler)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
        handlers=handlers,
        force=True,
    )
    # Los logs HTTP del SDK (una línea por request) tapan los del agente.
    logging.getLogger("httpx2").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    return archivo_handler


def publicar_log(handler: logging.FileHandler, destino: Path, exito: bool) -> None:
    """Cierra el log parcial y lo publica como ``destino`` solo si la corrida salió bien.

    El escenario loguea a un archivo aparte (``traza_ejemplo.log.parcial``)
    para que una corrida fallida (sin API key, o con un error a mitad de
    camino) no deje el ``traza_ejemplo.log`` del repo vacío o desparejo con
    ``traza_ejemplo.json``, que solo se escribe al final de una corrida exitosa.
    """
    logging.getLogger().removeHandler(handler)
    handler.close()
    parcial = Path(handler.baseFilename)
    if exito and parcial.exists():
        parcial.replace(destino)
    else:
        parcial.unlink(missing_ok=True)


def main() -> int:
    """Punto de entrada: carga el entorno, crea el modelo y corre el demo.

    Es síncrona a propósito: leer ``.env`` y preparar los archivos de log
    tocan el disco, así que se hacen antes y después del event loop, y solo
    ``ejecutar`` corre dentro de ``asyncio.run``.
    """
    load_dotenv()
    args = parse_args()
    destino_log = args.trazas / "traza_ejemplo.log"
    parcial = destino_log.with_name(destino_log.name + ".parcial")
    handler = configurar_logging(parcial if args.pregunta is None else None)
    codigo = 1
    try:
        modelo = crear_modelo()
        codigo = asyncio.run(ejecutar(args, modelo))
    except AgenteConfigError as exc:
        print(exc, file=sys.stderr)
    finally:
        if handler is not None:
            publicar_log(handler, destino_log, exito=codigo == 0)
    return codigo


if __name__ == "__main__":
    sys.exit(main())
