"""Orquestador multi-agente de análisis e investigación (LangGraph).

Procesa una consulta que necesita dos especialidades distintas y una
síntesis final, con una topología jerárquica: un supervisor coordina a dos
especialistas y valida sus aportes antes de dar la respuesta.

Piezas, en el orden en que se usan:

1. **Estado** (``state.py``): esquema compartido que registra qué agente
   aportó qué información y cada decisión del supervisor.
2. **Especialistas** (``agents/``): el investigador (``research_agent.py``)
   busca en la base vectorial del RAG local; el analista
   (``analyst_agent.py``) calcula y compara contra umbrales. Cada uno es un
   agente ReAct con herramientas acotadas.
3. **Supervisor** (``supervisor.py``): elige quién trabaja con salida
   estructurada y valida con una rúbrica; un contador de decisiones evita
   el bucle infinito.
4. **Síntesis** (``sintesis.py``): redacta la respuesta final con los aportes.
5. **Grafo** (``graph.py``): ``StateGraph`` con la arista condicional del
   supervisor, y ``orquestar()`` para ejecutar una consulta.
6. **Demo** (``demo.py``): corre la consulta de ejemplo y muestra el flujo
   de delegación.
"""
