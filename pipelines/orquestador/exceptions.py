"""Excepciones propias del orquestador multi-agente.

Quien usa el orquestador puede manejar cualquier falla con un solo
``except OrquestadorError``, sin conocer las excepciones de LangGraph, de
ChromaDB ni del SDK de Anthropic.
"""

from llm_client import LLMError


class OrquestadorError(Exception):
    """Error base del orquestador."""


class ConsultaVaciaError(OrquestadorError, ValueError):
    """La consulta está vacía o tiene solo espacios.

    También es ``ValueError`` porque es un argumento inválido.
    """


class OrquestadorConfigError(OrquestadorError):
    """La configuración no permite armar el orquestador: falta
    ``ANTHROPIC_API_KEY``, la base vectorial no está indexada o no se pudo
    cargar el modelo de embeddings."""


class DecisionInvalidaError(OrquestadorError):
    """El supervisor devolvió una decisión que no cumple el esquema.

    Por ejemplo, delegó en un especialista sin darle una instrucción. No se
    reintenta: el grafo no puede seguir sin saber a quién delegar ni qué
    pedirle.
    """


class AprobacionInvalidaError(OrquestadorError, ValueError):
    """La respuesta a una aprobación humana no tiene el formato esperado
    (``aprobado`` y, opcionalmente, ``comentario``)."""


class SinAprobacionPendienteError(OrquestadorError):
    """Se intentó reanudar una ejecución que no está pausada esperando aprobación.

    Por ejemplo, porque ya se aprobó o rechazó, o porque terminó sin llegar
    a una acción crítica.
    """


class OrquestadorSinConclusionError(OrquestadorError):
    """El grafo alcanzó el ``recursion_limit`` sin terminar.

    Es una red de seguridad: el contador de decisiones del supervisor tendría
    que cortar el ciclo antes. Si se llega acá, hay un bug en ese corte.
    """


class OrquestadorProveedorError(OrquestadorError):
    """Falló la llamada a Anthropic después de los reintentos del SDK.

    Conserva la ``LLMError`` de ``llm_client`` en ``error``, con su ``kind``
    y si es reintentable más tarde.
    """

    def __init__(self, error: LLMError) -> None:
        """Guarda la ``LLMError`` traducida y usa su mensaje (sin datos sensibles)."""
        super().__init__(error.message)
        self.error: LLMError = error
