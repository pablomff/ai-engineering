"""Especialistas del orquestador: investigación (``research_agent``) y análisis (``analyst_agent``).

Cada uno es un agente ReAct con sus propias herramientas y su propio prompt;
``especialista.py`` tiene lo que comparten: cómo se les pasa la instrucción y
cómo se convierte su resultado en una ``Contribucion``.
"""
