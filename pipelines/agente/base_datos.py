"""Base de datos simulada de clientes y pedidos de una distribuidora ficticia.

Vive en memoria porque el objetivo del agente es el ciclo de razonamiento y
la persistencia del estado, no el acceso a una base real. Los datos están
pensados para ejercitar los casos que el agente tiene que resolver:

- un cliente con varios pedidos (Distribuidora Norte, id 102: 3 pedidos que
  suman $14.500, como en la traza de ejemplo de la consigna);
- dos clientes con el mismo apellido (Pérez), para obligar al agente a pedir
  una aclaración en vez de elegir uno por su cuenta;
- un cliente sin pedidos (Ferretería El Tornillo), una respuesta incompleta
  que el agente tiene que informar sin inventar datos.
"""

from typing import TypedDict


class Cliente(TypedDict):
    """Un cliente de la distribuidora."""

    cliente_id: int
    nombre: str
    ciudad: str


class Pedido(TypedDict):
    """Un pedido de un cliente. ``monto`` está en pesos, sin decimales."""

    pedido_id: int
    cliente_id: int
    fecha: str  # ISO 8601 (AAAA-MM-DD): se ordena bien como texto
    monto: int
    estado: str
    productos: list[str]


CLIENTES: dict[int, Cliente] = {
    101: {"cliente_id": 101, "nombre": "Ana Pérez", "ciudad": "Córdoba"},
    102: {"cliente_id": 102, "nombre": "Distribuidora Norte", "ciudad": "Salta"},
    103: {"cliente_id": 103, "nombre": "Juan Pérez", "ciudad": "Rosario"},
    104: {"cliente_id": 104, "nombre": "Ferretería El Tornillo", "ciudad": "Mendoza"},
}

PEDIDOS: dict[int, Pedido] = {
    1001: {
        "pedido_id": 1001,
        "cliente_id": 101,
        "fecha": "2026-09-02",
        "monto": 2300,
        "estado": "entregado",
        "productos": ["Cinta aisladora x10"],
    },
    1002: {
        "pedido_id": 1002,
        "cliente_id": 103,
        "fecha": "2026-09-15",
        "monto": 12800,
        "estado": "entregado",
        "productos": ["Amoladora angular", "Discos de corte x25"],
    },
    1003: {
        "pedido_id": 1003,
        "cliente_id": 102,
        "fecha": "2026-09-21",
        "monto": 4000,
        "estado": "entregado",
        "productos": ["Guantes de trabajo x20"],
    },
    1005: {
        "pedido_id": 1005,
        "cliente_id": 102,
        "fecha": "2026-10-11",
        "monto": 6000,
        "estado": "entregado",
        "productos": ["Escalera de aluminio", "Casco de seguridad x4"],
    },
    1006: {
        "pedido_id": 1006,
        "cliente_id": 101,
        "fecha": "2026-10-30",
        "monto": 5200,
        "estado": "entregado",
        "productos": ["Taladro inalámbrico"],
    },
    1008: {
        "pedido_id": 1008,
        "cliente_id": 102,
        "fecha": "2026-11-20",
        "monto": 4500,
        "estado": "en camino",
        "productos": ["Caja de tornillos x500", "Mechas para metal x10"],
    },
}
