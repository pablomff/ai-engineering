# Capturas de la API y del dashboard de Phoenix

Evidencia de observabilidad de la prueba de carga (5 peticiones concurrentes con `scripts/prueba_carga.py`) y del flujo con aprobación humana. Las capturas de Phoenix son de `http://localhost:6006`, proyecto `orquestador-lumen`. Las de la prueba de carga usan el rango de tiempo de esa corrida (22:17 a 22:19, GMT-3), para que no se mezclen otros jobs.

| Archivo | Qué muestra |
|---|---|
| `01-trazas.png` | Las 5 trazas de la prueba de carga, una por job (`job.ejecutar`), todas OK |
| `02-traza-detalle.png` | Una traza abierta: el árbol de spans del grafo (supervisor, investigador con sus herramientas y su búsqueda en el vector store, y las llamadas a Claude con tokens y costo). Costo de ese job: USD 0,18; latencia: 31 s |
| `03-costo-y-latencia-p95.png` | Métricas de la prueba de carga: 5 trazas sin errores, **latencia p95 de 43,73 s** (p50 de 34,93 s) y **costo total de USD 0,94** (0,57 de entrada y 0,37 de salida), unos USD 0,19 por ejecución |
| `04-hitl-sesion.png` | La sesión de un job con aprobación humana: el primer turno termina en `WAITING_APPROVAL` y el segundo (`job.reanudar`, después del `approve`) ejecuta el rollback |
| `05-api-docs.png` | La documentación interactiva de la API (`/docs`), con sus endpoints |
| `06-hitl-resultado-job.png` | El resultado del mismo job (`GET /tasks/{id}`): `COMPLETED`, el recorrido con `operador` y `aprobacion_humana`, y el aporte "Un humano APROBÓ la acción" |
