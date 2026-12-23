"""API de producción del orquestador multi-agente.

Expone el orquestador de ``pipelines.orquestador`` como una API REST
asíncrona, con estado en Redis, observabilidad y aprobación humana:

- ``main.py``: la app FastAPI (``POST /tasks``, ``GET /tasks/{id}``, ``/health``).
- ``jobs.py``: estado de los jobs y cola de trabajo en Redis.
- ``worker.py``: ejecuta los jobs en segundo plano y los pasa a ``FAILED`` ante un error.
- ``graph.py``: el orquestador con sus checkpoints en Redis (``AsyncRedisSaver``).
- ``hitl.py``: ``POST /tasks/{id}/approve``, la aprobación humana de acciones críticas.
- ``observability.py``: trazas hacia Arize Phoenix con OpenInference.
- ``config.py``: configuración leída del entorno.
"""
