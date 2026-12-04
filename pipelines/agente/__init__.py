"""Agente ReAct de consultas de pedidos, con memoria persistente en SQLite.

El agente responde preguntas sobre los clientes y pedidos de una distribuidora
ficticia. Decide solo qué herramienta usar y cuántas veces (ciclo ReAct:
razonar, actuar, observar), y recuerda la conversación de cada ``thread_id``
aunque el proceso se reinicie, porque el estado se guarda en SQLite.

Piezas, en el orden en que se usan:

1. **Base simulada** (``base_datos.py``): clientes y pedidos en memoria.
2. **Herramientas** (``herramientas.py``): tres funciones ``@tool`` que
   consultan esa base. El LLM elige cuál usar leyendo sus docstrings.
3. **Grafo** (``grafo.py``): ``StateGraph`` con un nodo del modelo, un
   ``ToolNode`` y la arista condicional ``tools_condition``; se compila con
   un ``AsyncSqliteSaver`` como checkpointer.
4. **Traza** (``traza.py``): convierte los mensajes de un turno en la traza
   ReAct, como JSON y como texto.
5. **Demo** (``demo.py``): corre el escenario de ejemplo y guarda la traza en
   ``trazas/``, o responde una pregunta suelta en un ``thread_id``.
"""
