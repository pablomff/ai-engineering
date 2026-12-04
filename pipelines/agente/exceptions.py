"""Excepciones propias del agente de pedidos.

Quien usa el agente puede manejar cualquier falla con un solo
``except AgenteError``, sin conocer las excepciones de LangGraph ni del SDK
de Anthropic.
"""

from llm_client import LLMError


class AgenteError(Exception):
    """Error base del agente."""


class PreguntaVaciaError(AgenteError, ValueError):
    """La pregunta está vacía o tiene solo espacios.

    También es ``ValueError`` porque es un argumento inválido; ser
    ``AgenteError`` permite que el demo la maneje sin atrapar cualquier
    ``ValueError``, que podría venir de un bug.
    """


class AgenteConfigError(AgenteError):
    """La configuración no permite crear el modelo (por ejemplo, falta
    ``ANTHROPIC_API_KEY``)."""


class AgenteSinConclusionError(AgenteError):
    """El agente alcanzó el ``recursion_limit`` sin llegar a una respuesta.

    Es el techo que evita un bucle infinito de llamadas a herramientas (y a
    la API, que se paga por token). La conversación queda en un estado
    válido, así que el mismo ``thread_id`` se puede seguir usando.
    """


class AgenteProveedorError(AgenteError):
    """Falló la llamada a Anthropic después de los reintentos del SDK.

    Conserva la ``LLMError`` de ``llm_client`` en ``error``, con su ``kind``
    y si es reintentable más tarde.
    """

    def __init__(self, error: LLMError) -> None:
        """Guarda la ``LLMError`` traducida y usa su mensaje (sin datos sensibles)."""
        super().__init__(error.message)
        self.error: LLMError = error
