"""Configuración de la API, leída de variables de entorno y validada al arrancar.

Igual que ``llm_client.settings``: un único objeto validado, para fallar
rápido con un mensaje claro si algo está mal configurado. Este módulo no
carga el ``.env``; eso lo hace el punto de entrada (``main.py``, ``worker.py``).

La configuración del modelo (API key, modelo, timeout y reintentos) no está
acá: la sigue leyendo ``llm_client.settings``, como en el resto del proyecto.
"""

import os
from typing import Self

from pydantic import BaseModel, ConfigDict, Field

# Variable de entorno -> campo. Son las documentadas en .env.example.
_ENV_VARS: dict[str, str] = {
    "REDIS_URL": "redis_url",
    "WORKER_EMBEBIDO": "worker_embebido",
    "WORKER_CONCURRENCIA": "worker_concurrencia",
    "JOB_TTL_SEGUNDOS": "ttl_jobs_segundos",
    "PHOENIX_HABILITADO": "phoenix_habilitado",
    "PHOENIX_COLLECTOR_ENDPOINT": "phoenix_endpoint",
    "PHOENIX_PROJECT_NAME": "phoenix_proyecto",
}


class ConfigAPI(BaseModel):
    """Configuración validada e inmutable de la API y del worker.

    ``redis_url`` puede incluir una contraseña: nunca se loguea.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    redis_url: str = "redis://localhost:6379/0"
    worker_embebido: bool = True
    """Si es verdadero, la API corre el worker en su propio proceso (un task
    asíncrono). Si es falso, hay que levantar ``python -m app.worker`` aparte."""
    worker_concurrencia: int = Field(default=5, ge=1, le=50)
    """Cuántos jobs procesa el worker a la vez."""
    ttl_jobs_segundos: int = Field(default=7 * 24 * 3600, ge=60)
    """Cuánto viven en Redis los jobs y sus checkpoints. Sin TTL, Redis
    crecería sin límite con cada consulta."""
    phoenix_habilitado: bool = True
    phoenix_endpoint: str = "http://localhost:6006/v1/traces"
    phoenix_proyecto: str = "orquestador-lumen"

    @classmethod
    def from_env(cls) -> Self:
        """Construye la configuración desde ``os.environ``.

        Las variables ausentes o vacías se omiten para que apliquen los
        valores por defecto; Pydantic convierte "true"/"5" a ``bool``/``int``.
        """
        valores = {
            campo: valor
            for variable, campo in _ENV_VARS.items()
            if (valor := os.environ.get(variable, "").strip())
        }
        return cls.model_validate(valores)
