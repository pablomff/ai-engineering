"""Prueba de carga: 5 peticiones concurrentes contra la API y sus latencias.

Manda las consultas a la vez con ``POST /tasks``, consulta ``GET /tasks/{id}``
hasta que cada job termina y muestra, por job, el estado final y la latencia
de punta a punta (desde el POST hasta el estado final). Al final, la latencia
p50 y p95 del lado del cliente.

El costo por ejecución y la latencia p95 que pide la entrega salen del
dashboard de Phoenix, que los calcula a partir de las trazas de esta misma
corrida; este script es la forma reproducible de generarlas, y su p95 sirve
para contrastar.

Uso (con la API levantada)::

    uv run python scripts/prueba_carga.py
    uv run python scripts/prueba_carga.py --url http://localhost:8000 --timeout 300

Código de salida: 0 si todos los jobs terminaron en ``COMPLETED``, 1 si no.
"""

import argparse
import asyncio
import math
import sys
import time
from dataclasses import dataclass

import httpx

CONSULTAS: tuple[str, ...] = (
    "Canary de servicio-pagos al 5% hace 12 minutos: tasa de errores 1,3%, latencia p99 720 ms "
    "y aprobación 94,6% contra 97,1% de la versión anterior. ¿Corresponde rollback según la política?",
    "¿Qué severidad tiene un incidente en el que la aprobación de pagos cae 12 puntos y en cuánto "
    "tiempo hay que reconocer la alerta?",
    "La réplica de lectura de PostgreSQL tiene 8 minutos de retraso. ¿Qué dice el runbook que hay que "
    "hacer y cuántos minutos faltan para tener que reconstruirla?",
    "Quiero desplegar un hotfix para un SEV2 un viernes. ¿Puedo, y cuánto dura el canary en ese caso "
    "comparado con un despliegue normal?",
    "La cola de conciliación tiene 62.000 mensajes sin consumir. ¿Se dispara la alerta y por cuántos "
    "mensajes se pasa del umbral?",
)
"""Cinco consultas distintas que combinan documentación y cálculo, sin pedir acciones
(una acción crítica dejaría el job esperando aprobación y la carga no terminaría sola)."""

ESTADOS_QUE_CORTAN = {"COMPLETED", "FAILED", "WAITING_APPROVAL"}
"""Estados en los que el script deja de consultar un job."""


@dataclass(frozen=True)
class Medicion:
    """Resultado de un job de la prueba."""

    job_id: str
    estado: str
    segundos: float


def percentil(valores: list[float], p: float) -> float:
    """Percentil ``p`` (0-100) por el método del rango más cercano.

    Con 5 muestras, la p95 es la más lenta: así se reporta en general la
    p95 de pocas ejecuciones.
    """
    ordenados = sorted(valores)
    rango = max(1, math.ceil(p / 100 * len(ordenados)))
    return ordenados[rango - 1]


async def una_peticion(cliente: httpx.AsyncClient, consulta: str, timeout: float) -> Medicion:
    """Encola una consulta y espera a que su job termine; mide desde el POST."""
    inicio = time.perf_counter()
    respuesta = await cliente.post("/tasks", json={"consulta": consulta})
    respuesta.raise_for_status()
    job_id: str = respuesta.json()["job_id"]
    estado = "PENDING"
    while time.perf_counter() - inicio < timeout:
        await asyncio.sleep(1)
        estado = (await cliente.get(f"/tasks/{job_id}")).json()["estado"]
        if estado in ESTADOS_QUE_CORTAN:
            break
    return Medicion(job_id=job_id, estado=estado, segundos=time.perf_counter() - inicio)


async def correr(url: str, timeout: float) -> int:
    """Lanza las peticiones concurrentes, muestra la tabla y devuelve el código de salida."""
    async with httpx.AsyncClient(base_url=url, timeout=30) as cliente:
        inicio = time.perf_counter()
        mediciones = await asyncio.gather(*(una_peticion(cliente, c, timeout) for c in CONSULTAS))
        total = time.perf_counter() - inicio

    print(f"{'job_id':<38} {'estado':<17} {'segundos':>8}")
    for m in mediciones:
        print(f"{m.job_id:<38} {m.estado:<17} {m.segundos:>8.1f}")
    segundos = [m.segundos for m in mediciones]
    print(f"\n{len(mediciones)} peticiones concurrentes en {total:.1f} s")
    print(f"Latencia de punta a punta: p50 {percentil(segundos, 50):.1f} s · p95 {percentil(segundos, 95):.1f} s")
    return 0 if all(m.estado == "COMPLETED" for m in mediciones) else 1


def main() -> int:
    """Punto de entrada: lee los argumentos y corre la prueba."""
    parser = argparse.ArgumentParser(description="Prueba de carga: 5 peticiones concurrentes.")
    parser.add_argument("--url", default="http://localhost:8000", help="URL base de la API.")
    parser.add_argument("--timeout", type=float, default=300, help="Segundos máximos de espera por job.")
    args = parser.parse_args()
    try:
        return asyncio.run(correr(args.url, args.timeout))
    except httpx.HTTPError as exc:
        print(f"No se pudo hablar con la API en {args.url}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
