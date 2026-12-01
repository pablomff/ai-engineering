"""Herramientas del agente: consultas a la base simulada de clientes y pedidos.

El LLM no ve este código: decide qué herramienta usar, y con qué argumentos,
leyendo solo el nombre, el docstring y la descripción de cada parámetro. Por
eso los docstrings son largos y explícitos: dicen cuándo usar cada
herramienta, qué devuelve y qué hacer con cada error. Con
``parse_docstring=True``, la sección ``Args`` se convierte en la descripción
de cada parámetro del esquema que recibe el modelo.

Los errores de negocio (cliente inexistente, nombre ambiguo, cliente sin
pedidos) no se lanzan como excepciones: se devuelven como datos, con una
``sugerencia`` de cómo seguir. Así llegan al modelo como una observación más
y el agente puede reintentar con otro enfoque o pedirle una aclaración al
usuario. Una excepción es un bug y debe propagarse.

Son corrutinas porque simulan una consulta de red a una base de datos: con
``asyncio.sleep`` la espera no bloquea el event loop.
"""

import asyncio
import unicodedata

from langchain_core.tools import BaseTool, tool

from pipelines.agente.base_datos import CLIENTES, PEDIDOS, Pedido

Resultado = dict[str, object]
"""Lo que devuelve cada herramienta. ``ToolNode`` lo serializa a JSON."""

LATENCIA_DB: float = 0.05
"""Latencia simulada de cada consulta, en segundos. Los tests la ponen en 0."""


def _normalizar(texto: str) -> str:
    """Pasa a minúsculas y quita los acentos, para que "perez" encuentre "Pérez"."""
    descompuesto = unicodedata.normalize("NFD", texto.casefold().strip())
    return "".join(c for c in descompuesto if unicodedata.category(c) != "Mn")


def _pedidos_de(cliente_id: int) -> list[Pedido]:
    """Pedidos del cliente, del más viejo al más nuevo."""
    pedidos = [p for p in PEDIDOS.values() if p["cliente_id"] == cliente_id]
    return sorted(pedidos, key=lambda p: p["fecha"])


@tool(parse_docstring=True)
async def buscar_cliente(nombre: str) -> Resultado:
    """Busca clientes por nombre y devuelve su cliente_id, nombre completo y ciudad.

    Usala SIEMPRE que el usuario mencione a un cliente por su nombre (o parte
    de él) en vez de por su número: las demás herramientas necesitan el
    cliente_id. La búsqueda no distingue mayúsculas ni acentos y encuentra los
    clientes cuyo nombre CONTIENE el texto buscado.

    Posibles resultados:
    - "encontrados": 1 -> usá el cliente_id de "clientes" para seguir.
    - "encontrados" mayor a 1 -> el nombre es ambiguo. NO elijas uno por tu
      cuenta: mostrale las opciones al usuario (nombre y ciudad) y preguntale
      a cuál se refiere.
    - "error" -> no hubo coincidencias. Probá UNA vez más con una sola
      palabra distintiva del nombre (por ejemplo, el apellido o la marca); si
      tampoco aparece, pedile al usuario el nombre exacto.

    Args:
        nombre: Nombre del cliente o una parte de él, tal como lo escribió el
            usuario. Ejemplos: "Distribuidora Norte", "Pérez", "Tornillo".
    """
    await asyncio.sleep(LATENCIA_DB)
    buscado = _normalizar(nombre)
    if not buscado:
        return {
            "error": "El nombre a buscar está vacío.",
            "sugerencia": "Preguntale al usuario el nombre del cliente.",
        }

    coincidencias = [c for c in CLIENTES.values() if buscado in _normalizar(c["nombre"])]
    if not coincidencias:
        return {
            "encontrados": 0,
            "error": f"No hay ningún cliente cuyo nombre contenga {nombre!r}.",
            "sugerencia": (
                "Buscá de nuevo con una sola palabra distintiva del nombre. Si "
                "tampoco aparece, pedile al usuario el nombre exacto."
            ),
        }

    resultado: Resultado = {"encontrados": len(coincidencias), "clientes": coincidencias}
    if len(coincidencias) > 1:
        resultado["aviso"] = (
            "Hay más de un cliente con ese nombre. No elijas uno: preguntale al "
            "usuario a cuál se refiere, mostrando el nombre y la ciudad de cada uno."
        )
    return resultado


@tool(parse_docstring=True)
async def buscar_pedidos(cliente_id: int) -> Resultado:
    """Resume los pedidos de un cliente: cantidad, total gastado y los ids de sus pedidos.

    Usala para preguntas como "¿cuántos pedidos tuvo?", "¿cuánto gastó?" o
    "¿cuál fue el total?", y para obtener el id de un pedido puntual (por
    ejemplo el último) antes de pedir su detalle con detalle_pedido.

    Devuelve "pedidos" (cantidad), "total" (suma de los montos, en pesos),
    "ids_pedidos" (ordenados del más viejo al más nuevo) y "ultimo_pedido_id".
    Si el cliente no tiene pedidos, "pedidos" es 0 y viene un "aviso": decíselo
    al usuario tal cual, sin inventar montos.

    Si devuelve "error", el cliente_id no existe: si el usuario había dado un
    nombre, buscá el id correcto con buscar_cliente; si dio un número,
    confirmalo con él.

    Args:
        cliente_id: Número de cliente, por ejemplo 102. Si solo tenés el
            nombre del cliente, obtené este número antes con buscar_cliente.
    """
    await asyncio.sleep(LATENCIA_DB)
    cliente = CLIENTES.get(cliente_id)
    if cliente is None:
        return {
            "error": f"No existe un cliente con id {cliente_id}.",
            "sugerencia": (
                "Si el usuario dio un nombre, buscá el id con buscar_cliente. "
                "Si dio un número, confirmalo con él."
            ),
        }

    pedidos = _pedidos_de(cliente_id)
    resultado: Resultado = {
        "cliente_id": cliente_id,
        "cliente": cliente["nombre"],
        "pedidos": len(pedidos),
        "total": sum(p["monto"] for p in pedidos),
        "ids_pedidos": [p["pedido_id"] for p in pedidos],
        "ultimo_pedido_id": pedidos[-1]["pedido_id"] if pedidos else None,
    }
    if not pedidos:
        resultado["aviso"] = "El cliente no tiene pedidos registrados."
    return resultado


@tool(parse_docstring=True)
async def detalle_pedido(pedido_id: int) -> Resultado:
    """Devuelve el detalle de un pedido: fecha, monto, estado de entrega y productos.

    Usala cuando el usuario pregunte por un pedido puntual: su fecha, cuánto
    costó, si ya se entregó o qué productos incluía. Si el usuario habla del
    "último" o del "primer" pedido de un cliente, obtené antes el id con
    buscar_pedidos ("ultimo_pedido_id" o "ids_pedidos").

    Si devuelve "error", el pedido no existe: usá buscar_pedidos para ver los
    ids de pedidos válidos del cliente.

    Args:
        pedido_id: Número de pedido, por ejemplo 1008.
    """
    await asyncio.sleep(LATENCIA_DB)
    pedido = PEDIDOS.get(pedido_id)
    if pedido is None:
        return {
            "error": f"No existe un pedido con id {pedido_id}.",
            "sugerencia": "Usá buscar_pedidos para ver los ids de pedidos del cliente.",
        }
    return dict(pedido)


HERRAMIENTAS: list[BaseTool] = [buscar_cliente, buscar_pedidos, detalle_pedido]
"""Las herramientas que se vinculan al modelo y que ejecuta el ``ToolNode``."""
