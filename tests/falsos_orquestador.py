"""Dobles de prueba del orquestador: modelo de chat y retriever falsos, y helpers de guion.

Los usan los tests del orquestador y los de la API. ``ModeloFalso`` sigue un
guion de respuestas y registra qué recibió en cada llamada; el mismo guion
sirve a todos los roles (supervisor, especialistas, operador y síntesis)
porque el grafo es secuencial.
"""

from collections.abc import Sequence

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import Runnable
from pydantic import Field


class ModeloFalso(BaseChatModel):
    """Chat model con respuestas guionadas que registra lo que recibe.

    ``bind_tools`` devuelve el mismo modelo, así lo pueden usar tanto
    ``create_agent`` (especialistas) como ``with_structured_output``
    (supervisor), que por debajo también vincula una herramienta. Si
    ``repetir_ultima`` es verdadero, al quedar una sola respuesta la repite
    siempre (con ids de llamada nuevos): simula un agente que no converge.
    """

    respuestas: list[AIMessage]
    repetir_ultima: bool = False
    llamadas: list[list[BaseMessage]] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        """Identificador del modelo, requerido por ``BaseChatModel``."""
        return "falso"

    def _generate(self, messages: list[BaseMessage], *args: object, **kwargs: object) -> ChatResult:
        """Registra los mensajes recibidos y devuelve la próxima respuesta del guion."""
        self.llamadas.append(list(messages))
        if self.repetir_ultima and len(self.respuestas) == 1:
            molde = self.respuestas[0]
            llamadas = [{**tc, "id": f"{tc['id']}-{len(self.llamadas)}"} for tc in molde.tool_calls]
            respuesta = AIMessage(content=molde.content, tool_calls=llamadas)
        else:
            respuesta = self.respuestas.pop(0)
        return ChatResult(generations=[ChatGeneration(message=respuesta)])

    def bind_tools(  # type: ignore[override]
        self, tools: Sequence[object], **kwargs: object
    ) -> Runnable[object, BaseMessage]:
        """Devuelve el mismo modelo: las herramientas solo importan al modelo real."""
        return self


class RetrieverFalso(BaseRetriever):
    """Retriever que devuelve siempre los mismos documentos y anota las consultas."""

    documentos: list[Document]
    consultas: list[str] = Field(default_factory=list)

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        """Anota la consulta y devuelve los documentos fijos."""
        self.consultas.append(query)
        return list(self.documentos)


def decide(siguiente: str, instruccion: str = "", evaluacion: str = "Evaluación.") -> AIMessage:
    """Arma la respuesta del supervisor: una llamada a la herramienta ``DecisionSupervisor``."""
    argumentos = {"evaluacion": evaluacion, "siguiente": siguiente, "instruccion": instruccion}
    return AIMessage(
        content="", tool_calls=[{"name": "DecisionSupervisor", "args": argumentos, "id": f"d-{siguiente}"}]
    )


def pide(herramienta: str, id_llamada: str, **argumentos: object) -> AIMessage:
    """Arma un ``AIMessage`` en el que un especialista pide una herramienta."""
    return AIMessage(content="", tool_calls=[{"name": herramienta, "args": argumentos, "id": id_llamada}])


def responde(texto: str) -> AIMessage:
    """Arma un ``AIMessage`` final, sin llamadas a herramientas."""
    return AIMessage(content=texto)


def propone(servicio: str, motivo: str = "Errores por encima del umbral.") -> AIMessage:
    """Arma la respuesta del operador: la acción de rollback a aprobar (salida estructurada)."""
    argumentos = {"servicio": servicio, "motivo": motivo}
    return AIMessage(content="", tool_calls=[{"name": "AccionRollback", "args": argumentos, "id": "a-1"}])
