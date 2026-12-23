"""Tests del orquestador multi-agente: herramientas, estado, grafo, supervisor y flujo.

No llaman a la API ni cargan el modelo de embeddings. El LLM se reemplaza por
``ModeloFalso``, un chat model con un guion de respuestas que registra qué
mensajes recibió en cada llamada; el mismo guion sirve a los cuatro roles
porque el grafo es secuencial. La base vectorial se reemplaza por
``RetrieverFalso``. El grafo, los agentes ReAct de los especialistas, sus
herramientas y la salida estructurada del supervisor son los reales.
"""

import ast
import json
import logging
import re
import typing
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import get_args, get_type_hints

import anthropic
import httpx2
import pytest
from chromadb.errors import ChromaError
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.outputs import ChatResult
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import MessagesState
from langgraph.types import Command

from pipelines.orquestador import demo
from pipelines.orquestador.agents import especialista, operator_agent, research_agent
from pipelines.orquestador.agents.analyst_agent import calcular, evaluar_umbral
from pipelines.orquestador.agents.especialista import SIN_CONCLUSION
from pipelines.orquestador.agents.research_agent import (
    crear_herramienta_busqueda,
    crear_retriever_documentacion,
)
from pipelines.orquestador.aprobacion import SIN_ACCION, RespuestaAprobacion
from pipelines.orquestador.exceptions import (
    AprobacionInvalidaError,
    ConsultaVaciaError,
    DecisionInvalidaError,
    OrquestadorConfigError,
    OrquestadorProveedorError,
    SinAprobacionPendienteError,
)
from pipelines.orquestador.graph import (
    Orquestador,
    ResultadoOrquestador,
    crear_modelo,
    crear_orquestador,
    diagrama_mermaid,
    limite_de_pasos,
    orquestar,
    reanudar,
    rutear,
)
from pipelines.orquestador.sintesis import AVISO_LIMITE, NOTA_TRUNCADA
from pipelines.orquestador.state import Contribucion, Destino, EstadoOrquestador
from pipelines.orquestador.supervisor import SISTEMA as SISTEMA_SUPERVISOR
from pipelines.orquestador.supervisor import DecisionSupervisor
from tests.falsos_orquestador import ModeloFalso, RetrieverFalso, decide, pide, propone, responde


RAIZ = Path(__file__).parent.parent
CONSULTA = "Canary con tasa de errores 1,3% y aprobación 94,6% contra 97,1%. ¿Hay que hacer rollback?"
DOCUMENTOS = [
    Document(
        "Se hace rollback si la tasa de errores supera el 1% durante más de 5 minutos.",
        metadata={"archivo": "politica-despliegues.md", "fragmento": 4},
    ),
    Document(
        "La tasa de aprobación de pagos cae más de 2 puntos respecto de la versión anterior.",
        metadata={"archivo": "politica-despliegues.md", "fragmento": 5},
    ),
]


def guion_completo() -> list[AIMessage]:
    """El flujo de la consigna: investigador, analista, validación y síntesis."""
    return [
        decide("investigador", "Buscá los criterios de rollback del canary."),
        pide("buscar_documentacion", "b1", consulta="criterios de rollback"),
        responde("Errores > 1% [politica-despliegues.md#4]; aprobación cae > 2 puntos [#5]."),
        decide("analista", "Compará errores 1.3 vs umbral 1 y la caída 97.1 - 94.6 vs 2."),
        pide("calcular", "c1", expresion="97.1 - 94.6"),
        pide("evaluar_umbral", "c2", metrica="caída aprobación", valor=2.5, operador=">", umbral=2),
        responde("Caída de 2,5 puntos: supera el umbral de 2 por 0,5."),
        decide("FINALIZAR", evaluacion="La rúbrica se cumple."),
        responde("Sí, hay que hacer rollback."),
    ]


Armar = Callable[..., tuple[Orquestador, ModeloFalso, RetrieverFalso]]


@pytest.fixture
def armar() -> Armar:
    """Devuelve una función que arma el orquestador real con un modelo y un retriever falsos."""

    def _armar(
        *respuestas: AIMessage, repetir_ultima: bool = False, max_decisiones: int = 6
    ) -> tuple[Orquestador, ModeloFalso, RetrieverFalso]:
        modelo = ModeloFalso(respuestas=list(respuestas), repetir_ultima=repetir_ultima)
        retriever = RetrieverFalso(documentos=DOCUMENTOS)
        return crear_orquestador(modelo, retriever, max_decisiones=max_decisiones), modelo, retriever

    return _armar


def texto_de(mensajes: Sequence[BaseMessage]) -> str:
    """Une el texto de todos los mensajes de una llamada, para buscar en él."""
    return "\n".join(m.text for m in mensajes)


def llamadas_con(modelo: ModeloFalso, marca: str) -> list[list[BaseMessage]]:
    """Las llamadas al modelo cuyo mensaje de sistema contiene ``marca`` (identifica el rol)."""
    return [
        llamada
        for llamada in modelo.llamadas
        if isinstance(llamada[0], SystemMessage) and marca in llamada[0].text
    ]


# --- Herramientas del analista ----------------------------------------------


@pytest.mark.parametrize(
    ("expresion", "esperado"),
    [("97.1 - 94.6", 2.5), ("2 + 3 * 4", 14), ("(1.3 - 1) / 1 * 100", 30), ("-2 ** 2", -4), ("7 % 3", 1)],
)
def test_calcular_resuelve_expresiones_aritmeticas(expresion: str, esperado: float) -> None:
    resultado = calcular.invoke({"expresion": expresion})

    assert resultado["resultado"] == pytest.approx(esperado)


@pytest.mark.parametrize(
    "expresion",
    ["__import__('os').system('ls')", "x + 1", "abs(-1)", "1 +", "'a' * 3", "True + 1", "9 ** 999"],
)
def test_calcular_rechaza_lo_que_no_es_aritmetica(expresion: str) -> None:
    resultado = calcular.invoke({"expresion": expresion})

    assert "resultado" not in resultado
    assert {"error", "sugerencia"} <= resultado.keys()


def test_calcular_informa_division_por_cero_y_expresiones_largas() -> None:
    assert "cero" in calcular.invoke({"expresion": "1 / 0"})["error"]
    assert "caracteres" in calcular.invoke({"expresion": "1 + " * 100 + "1"})["error"]


def test_evaluar_umbral_dice_si_se_cumple_y_por_cuanto() -> None:
    supera = evaluar_umbral.invoke({"metrica": "errores", "valor": 1.3, "operador": ">", "umbral": 1})
    no_supera = evaluar_umbral.invoke({"metrica": "p99", "valor": 720, "operador": ">", "umbral": 800})

    assert supera["se_cumple"] is True
    assert supera["diferencia"] == pytest.approx(0.3)
    assert no_supera["se_cumple"] is False
    assert no_supera["diferencia"] == -80


# --- Herramienta del investigador -------------------------------------------


async def test_buscar_documentacion_devuelve_fragmentos_con_su_fuente() -> None:
    retriever = RetrieverFalso(documentos=DOCUMENTOS)
    herramienta = crear_herramienta_busqueda(retriever)

    resultado = await herramienta.ainvoke({"consulta": "rollback"})

    assert retriever.consultas == ["rollback"]
    assert resultado["fragmentos"][0] == {
        "fuente": "politica-despliegues.md#4",
        "texto": DOCUMENTOS[0].page_content,
    }


async def test_buscar_documentacion_sin_resultados_o_vacia_devuelve_error() -> None:
    herramienta = crear_herramienta_busqueda(RetrieverFalso(documentos=[]))

    assert "error" in await herramienta.ainvoke({"consulta": "algo"})
    assert "error" in await herramienta.ainvoke({"consulta": "   "})


def test_las_herramientas_tienen_docstring_y_estan_acotadas_por_rol() -> None:
    busqueda = crear_herramienta_busqueda(RetrieverFalso(documentos=[]))
    for herramienta in (busqueda, calcular, evaluar_umbral):
        assert isinstance(herramienta, BaseTool)
        assert len(herramienta.description) > 100
    assert busqueda.name == "buscar_documentacion"


def test_crear_retriever_sin_base_indexada_lanza_config_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(research_agent, "DIRECTORIO_POR_DEFECTO", tmp_path / "no-existe")

    with pytest.raises(OrquestadorConfigError, match="ingesta"):
        crear_retriever_documentacion()


# --- Estado y grafo -----------------------------------------------------------


def test_el_estado_hereda_de_messages_state_y_acumula_aportes_y_decisiones() -> None:
    hints = get_type_hints(EstadoOrquestador, include_extras=True)

    # MessagesState es un TypedDict: no admite issubclass, pero conserva sus
    # bases declaradas en __orig_bases__.
    assert MessagesState in EstadoOrquestador.__orig_bases__  # type: ignore[attr-defined]
    assert {"messages", "contribuciones", "decisiones", "siguiente", "tarea_completa"} <= hints.keys()
    # Las listas tienen reducer (Annotated): un refinamiento agrega, no pisa.
    assert typing.get_origin(hints["contribuciones"]) is typing.Annotated
    assert typing.get_origin(hints["decisiones"]) is typing.Annotated


def test_rutear_devuelve_un_literal_con_los_nodos_destino() -> None:
    assert get_type_hints(rutear)["return"] is Destino
    assert set(get_args(Destino)) == {"investigador", "analista", "operador", "sintesis"}


def test_el_grafo_es_jerarquico_con_el_supervisor_como_router(armar: Armar) -> None:
    orquestador, _, _ = armar()
    grafo = orquestador.get_graph()
    aristas = {(a.source, a.target, a.conditional) for a in grafo.edges}

    assert {"supervisor", "investigador", "analista", "sintesis"} <= grafo.nodes.keys()
    assert ("__start__", "supervisor", False) in aristas
    for destino in ("investigador", "analista", "sintesis"):
        assert ("supervisor", destino, True) in aristas
    assert ("investigador", "supervisor", False) in aristas
    assert ("analista", "supervisor", False) in aristas
    assert ("sintesis", "__end__", False) in aristas


def test_el_readme_tiene_el_diagrama_mermaid_actual_del_grafo(armar: Armar) -> None:
    orquestador, _, _ = armar()
    readme = (RAIZ / "README.md").read_text(encoding="utf-8")

    assert f"```mermaid\n{diagrama_mermaid(orquestador)}```" in readme


# --- Flujo de delegación ------------------------------------------------------


async def test_flujo_completo_investigador_analista_y_sintesis(armar: Armar) -> None:
    orquestador, modelo, retriever = armar(*guion_completo())

    resultado = await orquestar(orquestador, CONSULTA)

    assert resultado.recorrido == [
        "supervisor", "investigador", "supervisor", "analista", "supervisor", "sintesis"
    ]
    assert resultado.respuesta == "Sí, hay que hacer rollback."
    assert resultado.tarea_completa and not resultado.limite_alcanzado
    assert [d["siguiente"] for d in resultado.decisiones] == ["investigador", "analista", "FINALIZAR"]
    investigador, analista = resultado.contribuciones
    assert (investigador["agente"], investigador["ronda"], investigador["completa"]) == ("investigador", 1, True)
    assert investigador["herramientas"] == [
        {"nombre": "buscar_documentacion", "argumentos": {"consulta": "criterios de rollback"}}
    ]
    assert [h["nombre"] for h in analista["herramientas"]] == ["calcular", "evaluar_umbral"]
    assert retriever.consultas == ["criterios de rollback"]
    assert modelo.respuestas == []


async def test_la_respuesta_final_queda_en_messages_firmada_por_la_sintesis(armar: Armar) -> None:
    orquestador, _, _ = armar(*guion_completo())

    config: RunnableConfig = {"configurable": {"thread_id": "hilo-de-prueba"}}
    final = await orquestador.ainvoke({"messages": [HumanMessage(CONSULTA)]}, config)

    # Solo la conversación con el usuario: la consulta y la respuesta final.
    assert [type(m) for m in final["messages"]] == [HumanMessage, AIMessage]
    assert final["messages"][-1].name == "sintesis"


async def test_los_especialistas_reciben_solo_la_instruccion_y_el_contexto_necesario(armar: Armar) -> None:
    orquestador, modelo, _ = armar(*guion_completo())

    await orquestar(orquestador, CONSULTA)

    primera_investigador = llamadas_con(modelo, "Sos el investigador")[0]
    primera_analista = llamadas_con(modelo, "Sos el analista")[0]
    # Un solo mensaje del "usuario": la instrucción del supervisor, sin la consulta original.
    assert len(primera_investigador) == 2
    assert "Buscá los criterios de rollback" in primera_investigador[1].text
    assert CONSULTA not in texto_de(primera_investigador)
    # El analista recibe además los aportes del investigador como contexto.
    assert "Compará errores" in primera_analista[1].text
    assert "[politica-despliegues.md#4]" in primera_analista[1].text
    assert CONSULTA not in texto_de(primera_analista)


async def test_el_supervisor_ve_cada_aporte_firmado_con_su_autor(armar: Armar) -> None:
    orquestador, modelo, _ = armar(*guion_completo())

    await orquestar(orquestador, CONSULTA)

    entradas = llamadas_con(modelo, "Sos el supervisor")
    assert len(entradas) == 3
    assert CONSULTA in entradas[0][1].text
    assert "todavía no hay aportes" in entradas[0][1].text
    ultima = entradas[-1][1].text
    assert "[investigador · ronda 1]" in ultima and "[analista · ronda 1]" in ultima
    assert "evaluar_umbral(" in ultima  # la evidencia de que el cálculo salió de una herramienta
    assert "Te quedan 4 decisión(es)" in ultima


async def test_la_sintesis_recibe_la_consulta_y_todos_los_aportes(armar: Armar) -> None:
    orquestador, modelo, _ = armar(*guion_completo())

    await orquestar(orquestador, CONSULTA)

    (entrada,) = llamadas_con(modelo, "Redactás la respuesta final")
    assert CONSULTA in entrada[1].text
    assert "[investigador · ronda 1]" in entrada[1].text
    assert "[analista · ronda 1]" in entrada[1].text
    assert AVISO_LIMITE not in entrada[1].text


async def test_el_supervisor_puede_pedir_un_refinamiento(armar: Armar) -> None:
    orquestador, modelo, _ = armar(
        decide("investigador", "Buscá los criterios de rollback."),
        pide("buscar_documentacion", "b1", consulta="rollback"),
        responde("Errores > 1% [politica-despliegues.md#4]."),
        decide("analista", "Compará errores 1.3 contra 1."),
        responde("Supera el umbral."),  # sin herramientas: no cumple la rúbrica
        decide("analista", "Recalculá con evaluar_umbral: no usaste herramientas."),
        pide("evaluar_umbral", "c1", metrica="errores", valor=1.3, operador=">", umbral=1),
        responde("Errores 1,3% > 1%: supera por 0,3."),
        decide("FINALIZAR"),
        responde("Hay que hacer rollback."),
    )

    resultado = await orquestar(orquestador, CONSULTA)

    analista = [c for c in resultado.contribuciones if c["agente"] == "analista"]
    assert [c["ronda"] for c in analista] == [1, 2]
    assert analista[0]["herramientas"] == []
    assert "Recalculá" in analista[1]["instruccion"]
    # El refinamiento no recibe el aporte rechazado: solo la instrucción y lo del investigador.
    refinamiento = llamadas_con(modelo, "Sos el analista")[1]
    assert "Supera el umbral." not in texto_de(refinamiento)
    assert resultado.tarea_completa


async def test_el_contador_de_decisiones_corta_el_supervisor_infinito(armar: Armar) -> None:
    orquestador, modelo, _ = armar(
        decide("investigador", "Buscá otra vez."),
        responde("Nada nuevo."),
        decide("investigador", "Buscá otra vez."),
        responde("Nada nuevo."),
        responde("Respuesta con lo que hay."),
        max_decisiones=2,
    )

    resultado = await orquestar(orquestador, CONSULTA)

    assert resultado.recorrido == [
        "supervisor", "investigador", "supervisor", "investigador", "supervisor", "sintesis"
    ]
    assert resultado.limite_alcanzado and not resultado.tarea_completa
    assert resultado.decisiones[-1]["forzada"] is True
    assert len(llamadas_con(modelo, "Sos el supervisor")) == 2  # la tercera no consulta al modelo
    (entrada_sintesis,) = llamadas_con(modelo, "Redactás la respuesta final")
    assert AVISO_LIMITE in entrada_sintesis[1].text


async def test_un_especialista_que_no_converge_deja_un_aporte_incompleto(
    armar: Armar, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Con un techo de 4 pasos, el especialista alcanza a llamar 2 veces al
    # modelo (modelo, herramientas, modelo, herramientas) antes del corte.
    monkeypatch.setattr(especialista, "RECURSION_LIMIT_ESPECIALISTA", 4)
    respuestas = [
        decide("investigador", "Buscá los criterios."),
        pide("buscar_documentacion", "b1", consulta="x"),
        pide("buscar_documentacion", "b2", consulta="y"),
        decide("FINALIZAR", evaluacion="El investigador no encontró el dato."),
        responde("No se encontró el dato."),
    ]
    orquestador, _, _ = armar(*respuestas)

    resultado = await orquestar(orquestador, CONSULTA)

    (aporte,) = resultado.contribuciones
    assert aporte["completa"] is False
    assert aporte["contenido"] == SIN_CONCLUSION
    assert resultado.respuesta == "No se encontró el dato."


async def test_una_consulta_fuera_de_tema_puede_finalizar_sin_delegar(armar: Armar) -> None:
    orquestador, _, _ = armar(decide("FINALIZAR"), responde("No es un tema de Lumen."))

    resultado = await orquestar(orquestador, "¿Quién ganó el mundial?")

    assert resultado.recorrido == ["supervisor", "sintesis"]
    assert resultado.contribuciones == []


# --- Errores ------------------------------------------------------------------


async def test_una_delegacion_sin_instruccion_lanza_decision_invalida(armar: Armar) -> None:
    orquestador, _, _ = armar(decide("analista", instruccion=""))

    with pytest.raises(DecisionInvalidaError):
        await orquestar(orquestador, CONSULTA)


async def test_si_el_supervisor_responde_texto_lanza_decision_invalida(armar: Armar) -> None:
    orquestador, _, _ = armar(responde("Creo que debería ir el analista."))

    with pytest.raises(DecisionInvalidaError):
        await orquestar(orquestador, CONSULTA)


def test_la_decision_exige_instruccion_salvo_al_finalizar() -> None:
    assert DecisionSupervisor(evaluacion="ok", siguiente="FINALIZAR").instruccion == ""
    with pytest.raises(ValueError, match="instrucción"):
        DecisionSupervisor(evaluacion="ok", siguiente="investigador", instruccion="  ")


async def test_una_consulta_vacia_lanza_consulta_vacia_error(armar: Armar) -> None:
    orquestador, modelo, _ = armar()

    with pytest.raises(ConsultaVaciaError):
        await orquestar(orquestador, "   ")
    assert modelo.llamadas == []


async def test_un_error_del_sdk_se_traduce_a_orquestador_proveedor_error(
    armar: Armar, monkeypatch: pytest.MonkeyPatch
) -> None:
    orquestador, _, _ = armar()

    def fallar(*args: object, **kwargs: object) -> ChatResult:
        respuesta = httpx2.Response(429, request=httpx2.Request("POST", "https://api.example.com"))
        raise anthropic.RateLimitError("x", response=respuesta, body=None)

    monkeypatch.setattr(ModeloFalso, "_generate", fallar)

    with pytest.raises(OrquestadorProveedorError) as info:
        await orquestar(orquestador, CONSULTA)
    assert info.value.error.kind == "rate_limit"


def test_crear_modelo_sin_api_key_lanza_config_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

    with pytest.raises(OrquestadorConfigError, match="ANTHROPIC_API_KEY"):
        crear_modelo()


# --- Logs, demo y encapsulamiento ---------------------------------------------


async def test_el_log_no_vuelca_el_contenido_de_los_mensajes(
    armar: Armar, caplog: pytest.LogCaptureFixture
) -> None:
    orquestador, _, _ = armar(*guion_completo())

    with caplog.at_level(logging.INFO, logger="pipelines.orquestador"):
        await orquestar(orquestador, CONSULTA)

    log = caplog.text
    assert "Supervisor (paso 1) → investigador" in log
    for contenido in ("94,6%", "criterios de rollback", "supera el umbral", "hacer rollback"):
        assert contenido not in log


async def test_el_demo_muestra_el_flujo_de_delegacion(
    armar: Armar, capsys: pytest.CaptureFixture[str]
) -> None:
    orquestador, _, _ = armar(*guion_completo())

    codigo = await demo.ejecutar(orquestador, CONSULTA)

    salida = capsys.readouterr().out
    assert codigo == 0
    assert "[1] supervisor → investigador" in salida
    assert 'usa buscar_documentacion(consulta="criterios de rollback")' in salida
    assert "[4] analista (ronda 1)" in salida
    assert "[6] sintesis → respuesta final" in salida
    assert "validada por el supervisor" in salida
    assert "Sí, hay que hacer rollback." in salida


async def test_el_demo_devuelve_1_ante_un_error_del_orquestador(
    armar: Armar, capsys: pytest.CaptureFixture[str]
) -> None:
    orquestador, _, _ = armar(decide("analista", instruccion=""))

    assert await demo.ejecutar(orquestador, CONSULTA) == 1
    assert "DecisionInvalidaError" in capsys.readouterr().err


def test_formatear_flujo_marca_la_decision_forzada() -> None:
    aporte = Contribucion(
        agente="investigador", ronda=1, instruccion="i", contenido="c", herramientas=[], completa=True
    )
    resultado = ResultadoOrquestador(
        thread_id="t",
        respuesta="r",
        recorrido=["supervisor", "investigador", "supervisor", "sintesis"],
        decisiones=[
            {"paso": 1, "siguiente": "investigador", "evaluacion": "e", "instruccion": "i", "forzada": False},
            {"paso": 2, "siguiente": "FINALIZAR", "evaluacion": "límite", "instruccion": "", "forzada": True},
        ],
        contribuciones=[aporte],
        tarea_completa=False,
        limite_alcanzado=True,
        aprobacion_pendiente=None,
    )

    texto = demo.formatear_flujo(resultado)

    assert "[3] supervisor → FINALIZAR (forzada por el límite)" in texto
    assert "(sin validar: se alcanzó el límite de decisiones)" in texto


def test_el_orquestador_no_importa_los_sdks() -> None:
    """Encapsulamiento: ``anthropic`` y ``langchain_anthropic`` solo se importan en providers/."""
    for archivo in (RAIZ / "pipelines" / "orquestador").rglob("*.py"):
        arbol = ast.parse(archivo.read_text(encoding="utf-8"))
        importados = {alias.name for n in ast.walk(arbol) if isinstance(n, ast.Import) for alias in n.names}
        importados |= {n.module for n in ast.walk(arbol) if isinstance(n, ast.ImportFrom) and n.module}
        raices = {re.split(r"\.", nombre)[0] for nombre in importados}
        assert not raices & {"anthropic", "langchain_anthropic", "openai"}, archivo.name


def test_el_notebook_de_demo_esta_ejecutado_y_muestra_la_delegacion() -> None:
    """El notebook se guarda con las salidas de una corrida real: sin errores y con el recorrido."""
    ruta = RAIZ / "pipelines" / "orquestador" / "demo_delegacion.ipynb"
    notebook = json.loads(ruta.read_text(encoding="utf-8"))
    celdas = [c for c in notebook["cells"] if c["cell_type"] == "code"]
    salidas = [o for c in celdas for o in c["outputs"]]
    texto = "".join("".join(o.get("text", [])) for o in salidas)

    assert all(c["execution_count"] is not None for c in celdas)
    assert not [o for o in salidas if o["output_type"] == "error"]
    assert "supervisor → investigador → supervisor → analista → supervisor → sintesis → fin" in texto
    assert "limite_alcanzado: True" in texto


# --- Regresiones de la revisión -------------------------------------------------


def truncada(texto: str) -> AIMessage:
    """Arma una respuesta que el modelo cortó por el límite de tokens."""
    return AIMessage(content=texto, response_metadata={"stop_reason": "max_tokens"})


async def test_con_mas_decisiones_el_techo_de_pasos_no_corta_antes_que_el_contador(armar: Armar) -> None:
    max_decisiones = 10
    respuestas = [m for _ in range(max_decisiones) for m in (decide("investigador", "Buscá."), responde("x"))]
    orquestador, _, _ = armar(*respuestas, responde("Final."), max_decisiones=max_decisiones)

    resultado = await orquestar(orquestador, CONSULTA)

    # Con un techo fijo de 16 pasos esto terminaba en OrquestadorSinConclusionError.
    assert orquestador.config["recursion_limit"] == limite_de_pasos(max_decisiones)
    assert len(resultado.recorrido) == 2 * max_decisiones + 2
    assert resultado.limite_alcanzado and resultado.respuesta == "Final."


@pytest.mark.parametrize("expresion", ["(-8) ** 0.5", "-8 ** -0.5 * (-1) ** 0.5"])
def test_calcular_rechaza_resultados_complejos(expresion: str) -> None:
    resultado = calcular.invoke({"expresion": expresion})

    assert "real" in resultado["error"]


class RetrieverRoto(BaseRetriever):
    """Retriever cuya base falla al buscar, como un archivo de ChromaDB bloqueado o dañado."""

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        """Falla siempre con un error de ChromaDB."""
        raise ChromaError("base dañada")


async def test_si_chromadb_falla_al_buscar_la_herramienta_devuelve_error_y_la_consulta_sigue() -> None:
    modelo = ModeloFalso(
        respuestas=[
            decide("investigador", "Buscá los criterios."),
            pide("buscar_documentacion", "b1", consulta="rollback"),
            responde("No se pudo consultar la documentación."),
            decide("FINALIZAR", evaluacion="La documentación no está disponible."),
            responde("No pude consultar la documentación."),
        ]
    )
    orquestador = crear_orquestador(modelo, RetrieverRoto())

    resultado = await orquestar(orquestador, CONSULTA)

    observacion = llamadas_con(modelo, "Sos el investigador")[1][-1].text
    assert "no está disponible" in observacion
    assert resultado.respuesta == "No pude consultar la documentación."


async def test_un_aporte_cortado_por_max_tokens_queda_incompleto(armar: Armar) -> None:
    orquestador, modelo, _ = armar(
        decide("investigador", "Buscá los criterios."),
        truncada("Errores > 1%; latencia p99 >"),
        decide("FINALIZAR"),
        responde("Final."),
    )

    resultado = await orquestar(orquestador, CONSULTA)

    (aporte,) = resultado.contribuciones
    assert aporte["completa"] is False
    assert aporte["contenido"] == "Errores > 1%; latencia p99 >"
    assert "[investigador · ronda 1] (INCOMPLETO)" in llamadas_con(modelo, "Sos el supervisor")[-1][1].text


async def test_una_respuesta_final_cortada_por_max_tokens_lleva_una_nota(armar: Armar) -> None:
    orquestador, _, _ = armar(decide("FINALIZAR"), truncada("Sí, hay que hacer rollback porque"))

    resultado = await orquestar(orquestador, CONSULTA)

    assert resultado.respuesta == f"Sí, hay que hacer rollback porque\n\n{NOTA_TRUNCADA}"


# --- Human-in-the-loop: operador y aprobación humana ----------------------------

INSTRUCCION_ROLLBACK = "Hacé el rollback de servicio-pagos: errores 1,3% > 1% [politica-despliegues.md#2]."


@pytest.fixture(autouse=True)
def sistema_de_despliegues_limpio(monkeypatch: pytest.MonkeyPatch) -> None:
    """Vacía el registro de rollbacks simulados y elimina su latencia en cada test."""
    monkeypatch.setattr(operator_agent, "LATENCIA_DESPLIEGUE", 0.0)
    operator_agent.REGISTRO_ROLLBACKS.clear()


def guion_con_rollback() -> list[AIMessage]:
    """El supervisor delega en el operador, que propone el rollback; después se finaliza."""
    return [
        decide("operador", INSTRUCCION_ROLLBACK),
        propone("servicio-pagos", "Errores 1,3% superan el 1%."),
        decide("FINALIZAR", evaluacion="La acción quedó resuelta."),
        responde("Listo."),
    ]


async def test_una_accion_critica_pausa_el_grafo_antes_de_ejecutarse(armar: Armar) -> None:
    orquestador, _, _ = armar(*guion_con_rollback())

    resultado = await orquestar(orquestador, CONSULTA, thread_id="hitl-1")

    assert resultado.aprobacion_pendiente == {
        "tipo": "aprobacion_requerida",
        "accion": {"tipo": "rollback", "servicio": "servicio-pagos", "motivo": "Errores 1,3% superan el 1%."},
        "instruccion": INSTRUCCION_ROLLBACK,
    }
    assert resultado.recorrido == ["supervisor", "operador"]
    assert resultado.respuesta == ""
    assert operator_agent.REGISTRO_ROLLBACKS == []  # nada se ejecutó sin aprobación


async def test_al_aprobar_se_ejecuta_la_accion_y_el_flujo_termina(armar: Armar) -> None:
    orquestador, modelo, _ = armar(*guion_con_rollback())
    await orquestar(orquestador, CONSULTA, thread_id="hitl-2")

    resultado = await reanudar(orquestador, "hitl-2", RespuestaAprobacion(aprobado=True, comentario="Dale."))

    assert resultado.aprobacion_pendiente is None
    assert resultado.recorrido == ["supervisor", "operador", "aprobacion_humana", "supervisor", "sintesis"]
    assert [r.servicio for r in operator_agent.REGISTRO_ROLLBACKS] == ["servicio-pagos"]
    (aporte,) = resultado.contribuciones
    assert aporte["agente"] == "operador" and "APROBÓ" in aporte["contenido"] and "Dale." in aporte["contenido"]
    assert aporte["herramientas"] == [
        {"nombre": "ejecutar_rollback", "argumentos": {"servicio": "servicio-pagos", "motivo": "Errores 1,3% superan el 1%."}}
    ]
    # El supervisor ve el resultado de la aprobación para decidir cómo seguir.
    assert "APROBÓ" in llamadas_con(modelo, "Sos el supervisor")[-1][1].text
    assert resultado.respuesta == "Listo."


async def test_al_rechazar_la_accion_no_se_ejecuta(armar: Armar) -> None:
    orquestador, _, _ = armar(*guion_con_rollback())
    await orquestar(orquestador, CONSULTA, thread_id="hitl-3")

    resultado = await reanudar(orquestador, "hitl-3", RespuestaAprobacion(aprobado=False, comentario="Esperemos."))

    assert operator_agent.REGISTRO_ROLLBACKS == []
    (aporte,) = resultado.contribuciones
    assert "RECHAZÓ" in aporte["contenido"] and aporte["herramientas"] == []
    assert resultado.respuesta == "Listo."


async def test_la_pausa_se_reanuda_desde_otra_instancia_del_grafo() -> None:
    """Como en la API: un worker pausa, otro reanuda, compartiendo solo el checkpointer."""
    checkpointer = InMemorySaver()
    modelo = ModeloFalso(respuestas=guion_con_rollback())
    retriever = RetrieverFalso(documentos=DOCUMENTOS)
    await orquestar(crear_orquestador(modelo, retriever, checkpointer=checkpointer), CONSULTA, thread_id="hitl-4")

    otra = crear_orquestador(modelo, retriever, checkpointer=checkpointer)
    resultado = await reanudar(otra, "hitl-4", RespuestaAprobacion(aprobado=True))

    assert resultado.recorrido[-1] == "sintesis"
    assert len(operator_agent.REGISTRO_ROLLBACKS) == 1


async def test_reanudar_un_hilo_sin_pausa_lanza_error(armar: Armar) -> None:
    orquestador, _, _ = armar(*guion_completo())
    await orquestar(orquestador, CONSULTA, thread_id="hitl-5")

    with pytest.raises(SinAprobacionPendienteError):
        await reanudar(orquestador, "hitl-5", RespuestaAprobacion(aprobado=True))


async def test_una_respuesta_de_aprobacion_invalida_lanza_error(armar: Armar) -> None:
    orquestador, _, _ = armar(*guion_con_rollback())
    await orquestar(orquestador, CONSULTA, thread_id="hitl-6")

    with pytest.raises(AprobacionInvalidaError):
        await orquestador.ainvoke(Command(resume={"ok": "tal vez"}), {"configurable": {"thread_id": "hitl-6"}})
    assert operator_agent.REGISTRO_ROLLBACKS == []


async def test_si_el_operador_no_arma_una_accion_valida_no_hay_pausa(armar: Armar) -> None:
    orquestador, _, _ = armar(
        decide("operador", "Hacé un rollback."),
        responde("No sé qué servicio."),  # sin salida estructurada
        decide("FINALIZAR"),
        responde("No se pudo ejecutar."),
    )

    resultado = await orquestar(orquestador, CONSULTA)

    assert resultado.aprobacion_pendiente is None
    (aporte,) = resultado.contribuciones
    assert (aporte["contenido"], aporte["completa"]) == (SIN_ACCION, False)
    assert operator_agent.REGISTRO_ROLLBACKS == []


def test_el_supervisor_solo_delega_acciones_pedidas_y_confirmadas() -> None:
    assert "SOLO si el usuario pidió explícitamente" in SISTEMA_SUPERVISOR
    assert "Nunca ejecutes una acción por iniciativa propia" in SISTEMA_SUPERVISOR


async def test_el_demo_pide_la_aprobacion_y_reanuda(
    armar: Armar, capsys: pytest.CaptureFixture[str]
) -> None:
    orquestador, _, _ = armar(*guion_con_rollback())
    solicitudes: list[dict[str, object]] = []

    async def aprobar(solicitud: dict[str, object]) -> RespuestaAprobacion:
        solicitudes.append(solicitud)
        return RespuestaAprobacion(aprobado=True)

    codigo = await demo.ejecutar(orquestador, CONSULTA, aprobador=aprobar)

    salida = capsys.readouterr().out
    assert codigo == 0 and len(solicitudes) == 1
    assert "(pausado esperando aprobación humana)" in salida
    assert "aprobacion_humana (operador) (ronda 1)" in salida
    assert "usa ejecutar_rollback(" in salida
