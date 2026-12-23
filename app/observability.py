"""Observabilidad: trazas de cada ejecución enviadas a Arize Phoenix.

Dos capas:

1. **Instrumentación automática** (``LangChainInstrumentor`` de
   OpenInference): cada nodo del grafo, cada agente, cada herramienta y cada
   llamada a Claude se convierte en un span, con sus tiempos y, en las
   llamadas al modelo, los tokens de entrada y salida. Con esos tokens y el
   nombre del modelo, Phoenix calcula el costo de cada traza.
2. **Span propio por job** (``span_de_job``): envuelve la ejecución completa
   en el worker, con el ``job_id`` como sesión. Así, en Phoenix, una consulta
   que se pausó para aprobación humana y se reanudó después aparece como una
   sola sesión con sus dos trazas.

Phoenix corre local (``uvx arize-phoenix serve``, o el ``docker-compose.yml``)
y las trazas no salen de la máquina. Las trazas sí incluyen el contenido de
los mensajes: para eso existen. Lo que no deben incluir son las API keys, y
OpenInference no las registra.
"""

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

from openinference.instrumentation import OITracer, TracerProvider, using_session
from openinference.instrumentation.langchain import LangChainInstrumentor
from openinference.semconv.trace import OpenInferenceSpanKindValues, SpanAttributes
from opentelemetry.trace import Span, Status, StatusCode

from app.config import ConfigAPI

logger = logging.getLogger(__name__)


@dataclass
class Observabilidad:
    """Lo que queda activo después de configurar la observabilidad."""

    proveedor: TracerProvider
    tracer: OITracer
    instrumentador: LangChainInstrumentor

    def cerrar(self) -> None:
        """Envía las trazas pendientes y desinstala la instrumentación.

        El exportador manda las trazas por lotes: sin este cierre, las
        últimas se perderían al apagar el proceso.
        """
        self.instrumentador.uninstrument()
        self.proveedor.force_flush()
        self.proveedor.shutdown()


def configurar_observabilidad(config: ConfigAPI) -> Observabilidad | None:
    """Registra el exportador hacia Phoenix e instrumenta LangChain/LangGraph.

    Devuelve ``None`` si está deshabilitada (``PHOENIX_HABILITADO=false``):
    la API funciona igual, sin trazas. Si Phoenix no está levantado, el
    exportador solo loguea errores al enviar: no frena las consultas.
    """
    if not config.phoenix_habilitado:
        logger.info("Observabilidad deshabilitada")
        return None
    # Import diferido: phoenix.otel solo hace falta si la observabilidad está activa.
    from phoenix.otel import register

    proveedor = register(
        project_name=config.phoenix_proyecto,
        endpoint=config.phoenix_endpoint,
        batch=True,  # exporta en segundo plano, sin sumar latencia a cada span
        set_global_tracer_provider=False,
        verbose=False,
    )
    instrumentador = LangChainInstrumentor()
    instrumentador.instrument(tracer_provider=proveedor)
    logger.info("Trazas hacia Phoenix, proyecto %r", config.phoenix_proyecto)
    return Observabilidad(proveedor=proveedor, tracer=proveedor.get_tracer(__name__), instrumentador=instrumentador)


@contextmanager
def span_de_job(
    observabilidad: Observabilidad | None, nombre: str, job_id: str, consulta: str
) -> Iterator[Span | None]:
    """Envuelve la ejecución de un job en un span propio, agrupado por sesión.

    ``using_session`` propaga el ``job_id`` como ``session.id`` a todos los
    spans hijos (los de LangChain incluidos). Si la observabilidad está
    deshabilitada, no hace nada y entrega ``None``. Entrega el span para que
    quien lo usa registre la salida (``registrar_salida``). Una excepción
    marca el span con error y se propaga.
    """
    if observabilidad is None:
        yield None
        return
    with (
        using_session(job_id),
        observabilidad.tracer.start_as_current_span(
            nombre, openinference_span_kind=OpenInferenceSpanKindValues.CHAIN
        ) as span,
    ):
        span.set_attribute(SpanAttributes.INPUT_VALUE, consulta)
        span.set_attribute("job.id", job_id)
        try:
            yield span
        except BaseException as exc:
            span.set_status(Status(StatusCode.ERROR, type(exc).__name__))
            raise
        span.set_status(Status(StatusCode.OK))


def registrar_salida(span: Span | None, salida: str) -> None:
    """Registra la salida del job en su span (la respuesta, o el estado si se pausó)."""
    if span is not None:
        span.set_attribute(SpanAttributes.OUTPUT_VALUE, salida)
