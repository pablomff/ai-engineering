"""Agente de Investigación: busca datos en la documentación interna indexada.

Su fuente externa es la base vectorial ChromaDB del RAG local
(``pipelines/rag``), con las políticas, runbooks y guías de la plataforma
ficticia Lumen. Tiene una sola herramienta, ``buscar_documentacion``, y un
alcance acotado: encuentra reglas, umbrales y procedimientos, y los devuelve
con su fuente. No hace cálculos ni saca conclusiones sobre los datos del
usuario: eso es trabajo del analista.

La herramienta se arma con ``crear_herramienta_busqueda(retriever)`` en vez de
abrir la base por su cuenta, para que los tests usen un retriever falso, sin
cargar el modelo de embeddings.
"""

import logging

from chromadb.errors import ChromaError
from langchain.agents import create_agent
from langchain_core.language_models import BaseChatModel
from langchain_core.retrievers import BaseRetriever
from langchain_core.tools import BaseTool, tool

from pipelines.orquestador.agents.especialista import AgenteEspecialista
from pipelines.orquestador.exceptions import OrquestadorConfigError
from pipelines.rag.chain import crear_retriever
from pipelines.rag.exceptions import RAGConfigError
from pipelines.rag.vectorstore import (
    DIRECTORIO_POR_DEFECTO,
    MODELO_EMBEDDINGS,
    abrir_cliente_existente,
    abrir_para_consulta,
    crear_embeddings,
)

logger = logging.getLogger(__name__)

NOMBRE = "investigador"

Resultado = dict[str, object]
"""Lo que devuelve la herramienta. El ``ToolNode`` lo serializa a JSON."""

SISTEMA = """\
Sos el investigador de un equipo de análisis. Tu trabajo es encontrar en la \
documentación interna de la plataforma Lumen los datos que te pide el \
supervisor: reglas, umbrales, plazos y procedimientos.

Reglas:
- Usá buscar_documentacion. Si la primera búsqueda no trae lo que necesitás, \
probá con otras palabras (hasta 3 búsquedas en total).
- Devolvé SOLO datos que aparezcan en los fragmentos, con su número exacto y \
citando la fuente entre corchetes, por ejemplo [politica-despliegues.md#3].
- No hagas cálculos ni compares los datos del usuario con los umbrales: eso \
lo hace el analista. Vos aportás las reglas tal como están escritas.
- Si algo de lo pedido no está en la documentación, decilo explícitamente en \
vez de suponerlo.
- Respondé en español, con una lista breve de los datos encontrados."""


def crear_herramienta_busqueda(retriever: BaseRetriever) -> BaseTool:
    """Crea la herramienta ``buscar_documentacion`` sobre el ``retriever`` dado."""

    @tool(parse_docstring=True)
    async def buscar_documentacion(consulta: str) -> Resultado:
        """Busca en la documentación interna de Lumen y devuelve los fragmentos más relevantes.

        La documentación incluye la política de despliegues (ventanas,
        canary, criterios de rollback, hotfixes), el runbook de incidentes
        (severidades, guardias, procedimientos), la arquitectura de la
        plataforma y la guía de onboarding. La búsqueda es semántica: conviene
        describir el tema con palabras concretas.

        Devuelve "fragmentos", cada uno con su "fuente" (archivo#número, para
        citarla) y su "texto". Si devuelve "error", seguí su "sugerencia": si no
        hubo resultados, probá con otras palabras; si la base no está
        disponible, no reintentes e informalo.

        Args:
            consulta: Tema a buscar, en español. Ejemplos: "criterios de
                rollback del despliegue canary", "niveles de severidad de
                incidentes".
        """
        if not consulta.strip():
            return {"error": "La consulta está vacía.", "sugerencia": "Indicá qué tema buscar."}
        try:
            # El retriever de Chroma resuelve la búsqueda en un hilo aparte: no
            # bloquea el event loop mientras calcula el embedding de la consulta.
            documentos = await retriever.ainvoke(consulta)
        except (ChromaError, OSError) as exc:
            # La base se abrió bien al arrancar, pero falló después (archivo
            # bloqueado o dañado). Se devuelve como dato: el investigador lo
            # informa, el supervisor lo ve y la síntesis lo reporta como
            # faltante, en vez de que la excepción tire abajo toda la consulta.
            logger.error("buscar_documentacion: falló la base vectorial (%s)", type(exc).__name__)
            return {
                "error": f"La base de documentación no está disponible ({type(exc).__name__}).",
                "sugerencia": "No reintentes: informá que no se pudo consultar la documentación.",
            }
        logger.info("buscar_documentacion: %d fragmento(s)", len(documentos))
        if not documentos:
            return {
                "error": "No se encontraron fragmentos para esa consulta.",
                "sugerencia": "Probá con otras palabras o un tema más general.",
            }
        return {
            "fragmentos": [
                {
                    "fuente": f"{d.metadata.get('archivo', '?')}#{d.metadata.get('fragmento', '?')}",
                    "texto": d.page_content,
                }
                for d in documentos
            ]
        }

    return buscar_documentacion


def crear_investigador(modelo: BaseChatModel, retriever: BaseRetriever) -> AgenteEspecialista:
    """Crea el agente ReAct del investigador, con su única herramienta de búsqueda.

    Usa ``create_agent`` de ``langchain.agents``, el reemplazo de
    ``langgraph.prebuilt.create_react_agent`` (deprecado desde LangGraph 1.0):
    arma el mismo ciclo modelo → herramientas → modelo.
    """
    return create_agent(
        modelo, [crear_herramienta_busqueda(retriever)], system_prompt=SISTEMA, name=NOMBRE
    )


def crear_retriever_documentacion() -> BaseRetriever:
    """Abre la base vectorial del RAG local y devuelve su retriever.

    Es bloqueante (carga el modelo de embeddings y abre ChromaDB): desde
    código async se llama con ``asyncio.to_thread``.

    Raises:
        OrquestadorConfigError: si la base no está indexada, se indexó con
            otro modelo de embeddings o no se pudo cargar.
    """
    try:
        cliente = abrir_cliente_existente(DIRECTORIO_POR_DEFECTO)
        vectorstore = abrir_para_consulta(cliente, crear_embeddings(), MODELO_EMBEDDINGS)
    except RAGConfigError as exc:
        raise OrquestadorConfigError(str(exc)) from exc
    except (OSError, ChromaError) as exc:
        # OSError: modelo de embeddings sin descargar y sin conexión;
        # ChromaError: base persistida dañada o ilegible.
        raise OrquestadorConfigError(
            f"No se pudo cargar el modelo de embeddings o abrir la base ({type(exc).__name__})"
        ) from exc
    return crear_retriever(vectorstore)
