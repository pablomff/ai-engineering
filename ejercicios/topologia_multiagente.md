# Propuesta de arquitectura: análisis de sentimiento y respuesta automatizada

**Escenario.** Una empresa de e-commerce recibe quejas de clientes por Twitter (X). El sistema tiene que leer cada queja, analizar el sentimiento, verificar el estado del pedido en la base de datos y publicar una respuesta personalizada.

**Propuesta.** Una topología **jerárquica**: un agente supervisor que coordina a cuatro agentes especialistas y es el único que puede publicar.

| Sección | Qué responde |
|---|---|
| [1. Identificación de agentes](#1-identificación-de-agentes) | Quiénes son los agentes |
| [2. Responsabilidades y herramientas](#2-definición-de-responsabilidades) | Qué hace cada uno y con qué herramientas |
| [3. Flujo lógico](#3-diagrama-de-flujo-lógico) | Cómo viaja la información desde el tweet hasta la respuesta |
| [4. Justificación de la topología](#4-justificación-de-la-topología) | Por qué jerárquica y no cooperativa |
| [5. Cómo se construiría](#5-cómo-se-construiría-con-lo-que-ya-tenemos) | Qué piezas del proyecto se reutilizan |

---

## 1. Identificación de agentes

```mermaid
flowchart LR
  TW["Tweet de queja"] --> SUP["Supervisor<br/>(orquestador)"]
  SUP -.->|"delega"| SEN["Analista de sentimiento"]
  SUP -.->|"delega"| PED["Verificador de pedidos"]
  SUP -.->|"delega"| RED["Redactor de respuestas"]
  SUP -.->|"delega"| CUM["Revisor de cumplimiento"]
  SUP -->|"publica"| X["Respuesta en X"]
  SUP -->|"escala"| HUM["Equipo de atención<br/>(humanos)"]
```

| Agente | Rol en una frase |
|---|---|
| **Supervisor** | Recibe cada tweet, decide a qué especialista llamar y en qué orden, y es el único que publica o escala a una persona. |
| **Analista de sentimiento** | Convierte el tweet en datos: sentimiento, intensidad, motivo de la queja, número de pedido y señales de riesgo. |
| **Verificador de pedidos** | Busca al cliente y su pedido en la base de datos y consulta el estado del envío. Solo lee, nunca modifica. |
| **Redactor de respuestas** | Escribe la respuesta pública (corta y sin datos personales) y el mensaje directo con el detalle, en la voz de la marca. |
| **Revisor de cumplimiento** | Controla el borrador antes de publicarlo: que no tenga datos personales, que no prometa algo que la política no permite y que el tono sea correcto. |

La consigna pide al menos tres especialistas; hay cuatro. Es un rol más, pero el que más riesgo saca: la respuesta es **pública y no se puede deshacer**, así que nadie revisa su propio texto.

---

## 2. Definición de responsabilidades

Las herramientas siguen la misma regla que el agente de pedidos del proyecto: **los errores de negocio se devuelven como datos**, con una `sugerencia`, y no como excepciones. Así, un pedido inexistente o un cliente que no aparece vuelven al agente como una observación más, y el agente decide qué hacer. Cada herramienta tiene un docstring que dice cuándo usarla, qué devuelve y qué hacer con cada resultado raro, porque el modelo solo ve eso.

### Supervisor (orquestador)

**Qué hace.**

- Recibe el tweet, lo asocia a una conversación (`thread_id` = el id de la conversación de X) y arma el estado del caso.
- Decide el camino. Llama a los especialistas en orden, pero se saltea los que sobran: si el tweet no es una queja, no hace falta buscar un pedido.
- Aplica las reglas que **no se le dejan al modelo** (más abajo).
- Es el único agente con herramientas que tienen efectos hacia afuera: publicar, mandar un mensaje directo, abrir un ticket.
- Pone los límites: cantidad máxima de pasos por caso (`recursion_limit`), cantidad de vueltas entre el redactor y el revisor, y tiempo máximo.

**Herramientas.**

| Herramienta | Qué hace |
|---|---|
| `delegar_a_analista(tweet)` | Llama al analista de sentimiento |
| `delegar_a_verificador(handle, pedido_id)` | Llama al verificador de pedidos |
| `delegar_a_redactor(caso)` | Llama al redactor con todo lo que se sabe del caso |
| `delegar_a_revisor(borrador, caso)` | Llama al revisor de cumplimiento |
| `publicar_respuesta(tweet_id, texto)` | Responde el tweet en público |
| `enviar_mensaje_directo(usuario_id, texto)` | Manda el detalle por mensaje privado |
| `escalar_a_humano(caso, motivo)` | Abre un ticket (por ejemplo en Zendesk) con todo el contexto y prioridad |
| `registrar_caso(caso)` | Guarda el resultado para métricas y auditoría |

**Reglas fijas del supervisor (código, no prompt).** Hay decisiones que tienen que dar siempre lo mismo, así que no dependen de lo que el modelo decida en el momento:

| Si el analista detecta… | El supervisor… |
|---|---|
| Amenaza legal, mención de un organismo de defensa del consumidor o insultos graves | Escala a humano y no responde en automático |
| Una cuenta con muchos seguidores (riesgo de que se viralice) e intensidad alta | Escala a humano, con el borrador listo para que lo revise |
| Que no es una queja (un elogio, spam, una pregunta general) | No sigue el flujo de quejas: registra el caso o lo manda a otra cola |
| Que el revisor rechazó el borrador dos veces | Escala a humano |

### Analista de sentimiento

**Qué hace.** Lee el texto del tweet y devuelve un objeto validado. Es la misma idea del pipeline de extracción del proyecto: texto libre a datos con un esquema, validados con Pydantic, con reintento solo si la salida está mal formada.

```json
{
  "es_queja": true,
  "sentimiento": "negativo",
  "intensidad": "alta",
  "motivo": "demora_en_entrega",
  "pedido_id": "48213",
  "senales_de_riesgo": [],
  "idioma": "es"
}
```

| Campo | Valores posibles |
|---|---|
| `sentimiento` | `positivo`, `neutro`, `negativo` |
| `intensidad` | `baja`, `media`, `alta` |
| `motivo` | `demora_en_entrega`, `producto_danado`, `producto_equivocado`, `reembolso`, `atencion`, `otro` |
| `senales_de_riesgo` | `amenaza_legal`, `insultos`, `datos_personales_publicados`, `cuenta_influyente` |

**Herramientas.**

| Herramienta | Qué hace |
|---|---|
| `extraer_numero_de_pedido(texto)` | Busca un número de pedido con una expresión regular. Un número exacto no se le pide a un LLM: lo puede inventar o cambiar un dígito. |
| `perfil_publico_del_autor(usuario_id)` | Cantidad de seguidores y si la cuenta está verificada, para la señal `cuenta_influyente` |
| `historial_de_la_conversacion(conversacion_id)` | Los tweets anteriores del hilo, para entender una respuesta como "¿y?" o "sigo esperando" |

### Verificador de pedidos

**Qué hace.** Es un agente ReAct como el agente de pedidos del proyecto: decide qué consultas encadenar hasta tener el estado del pedido. Si el tweet trae el número de pedido, va directo. Si no lo trae, busca al cliente por su cuenta de X y mira sus pedidos recientes. Si encuentra más de uno posible, no elige: lo informa, y la respuesta le va a pedir el número al cliente por mensaje directo. **Solo lee:** no cancela, no reembolsa y no cambia nada.

**Herramientas.**

| Herramienta | Qué devuelve |
|---|---|
| `buscar_cliente_por_cuenta(handle)` | El `cliente_id` vinculado a esa cuenta de X, o un `error` con la sugerencia de pedir el número de pedido por mensaje directo |
| `buscar_pedido(pedido_id)` | Fecha, monto, productos, estado y número de seguimiento. Si el pedido es de otro cliente, devuelve un `error` (no se le muestra a nadie el pedido de otro) |
| `pedidos_recientes(cliente_id)` | Los pedidos de los últimos 60 días, del más nuevo al más viejo |
| `consultar_envio(tracking)` | La API del operador logístico: dónde está el paquete y la fecha estimada de entrega |

Salida para el supervisor:

```json
{
  "pedido_id": "48213",
  "estado": "en_camino",
  "fecha_compra": "2026-11-28",
  "fecha_estimada_original": "2026-12-03",
  "ultima_novedad": "Demorado en el centro de distribución de Córdoba",
  "nueva_fecha_estimada": "2026-12-17",
  "dias_de_demora": 14
}
```

### Redactor de respuestas

**Qué hace.** Escribe dos textos con todo lo que juntaron los demás:

- **Respuesta pública:** hasta 280 caracteres, empática y sin datos del pedido. En público solo se reconoce el problema y se invita al mensaje directo.
- **Mensaje directo:** el detalle concreto (estado del envío, nueva fecha, qué se le ofrece) y los próximos pasos.

Responde solo con datos que vinieron de las herramientas, como el agente de pedidos ("nunca inventes fechas ni montos"). Si el revisor le rechaza el borrador, recibe el motivo y escribe otra versión.

**Herramientas.**

| Herramienta | Qué hace |
|---|---|
| `buscar_politica(tema)` | Un RAG sobre las políticas de la empresa (envíos, devoluciones, compensaciones): devuelve el fragmento y su referencia, como el pipeline RAG del proyecto. Así la respuesta ofrece lo que la política permite y no lo que el modelo supone. |
| `guia_de_marca()` | Tono, palabras que se usan y que no, y cómo se firma |
| `contar_caracteres(texto)` | El límite de 280 se verifica con código, no a ojo |

### Revisor de cumplimiento

**Qué hace.** Es el control antes de algo que no se puede deshacer. Devuelve `aprobado` o `rechazado`, con los motivos. No reescribe: si escribiera él, nadie revisaría ese texto.

**Herramientas.**

| Herramienta | Qué controla |
|---|---|
| `detectar_datos_personales(texto)` | Que la respuesta pública no tenga mails, teléfonos, direcciones, DNI ni números de pedido |
| `validar_compensacion(oferta, politica)` | Que un cupón, reembolso o envío gratis no supere lo que permite la política para ese motivo y esa demora |
| `verificar_datos_contra_el_caso(borrador, caso)` | Que cada fecha, monto y estado del texto coincida con lo que devolvió el verificador |
| `evaluar_tono(texto)` | Que no sea defensivo, irónico ni culpe al cliente |

```json
{
  "veredicto": "rechazado",
  "motivos": ["La respuesta pública menciona el número de pedido 48213"],
  "sugerencia": "Sacá el número de la respuesta pública; dejalo solo en el mensaje directo."
}
```

---

## 3. Diagrama de flujo lógico

### El flujo completo

```mermaid
flowchart TD
  A["Llega un tweet que menciona a la marca"] --> B["Cola de entrada<br/>se descartan duplicados por tweet_id"]
  B --> C["Supervisor: abre el caso<br/>thread_id = conversación de X"]
  C --> D["Analista de sentimiento"]
  D --> E{"¿Es una queja?"}
  E -->|"no"| Z1["Registrar y terminar"]
  E -->|"sí"| F{"¿Hay señales de riesgo?"}
  F -->|"sí"| H["Escalar a humano<br/>con el contexto"]
  F -->|"no"| G["Verificador de pedidos"]
  G --> R["Redactor de respuestas"]
  R --> V["Revisor de cumplimiento"]
  V -->|"rechazado, menos de 2 veces"| R
  V -->|"rechazado 2 veces"| H
  V -->|"aprobado"| P["Supervisor publica la respuesta<br/>y manda el mensaje directo"]
  P --> L["Registrar caso, traza y métricas"]
  H --> L
```

### Paso a paso

1. **Llega el tweet.** Una integración con la API de X recibe en tiempo real las menciones a la cuenta de la marca (o las consulta cada pocos minutos). Cada tweet entra a una **cola**. La parte que recibe responde enseguida y no hace trabajo pesado, así un pico de quejas no tira el sistema. Un tweet repetido (mismo `tweet_id`) se descarta, para no responder dos veces.

2. **El supervisor abre el caso.** Un worker saca el tweet de la cola y se lo da al supervisor. El supervisor arma el estado (el tweet, el autor, la hora) y usa el id de la conversación de X como `thread_id`. Si el cliente ya había escrito en ese hilo, el checkpointer recupera todo lo anterior: el agente sigue la conversación en vez de empezar de cero.

3. **El analista convierte el texto en datos.** El supervisor le pasa el tweet y recibe el objeto validado: sentimiento, intensidad, motivo, número de pedido y señales de riesgo.

4. **El supervisor decide con reglas fijas.** Si no es una queja, registra y termina. Si hay una señal de riesgo (amenaza legal, insultos graves, una cuenta muy influyente y enojada), escala a una persona con el análisis adjunto y no publica nada automático. Si no, sigue.

5. **El verificador busca el pedido.** Con el número del tweet, o buscando al cliente por su cuenta, consulta el pedido y el envío. Si no puede identificar el pedido, lo informa como dato: no es un error del sistema, y la respuesta le va a pedir el número al cliente por mensaje directo.

6. **El redactor escribe.** Con el análisis, el estado del pedido y la política que corresponde (por ejemplo, "con más de 10 días de demora se ofrece envío gratis en la próxima compra"), escribe la respuesta pública y el mensaje directo.

7. **El revisor controla.** Si rechaza, el supervisor le devuelve el borrador al redactor con los motivos. Puede pasar hasta dos veces; si el borrador vuelve a fallar, el caso va a una persona. Es el mismo criterio del proyecto: un techo que evita que dos agentes se pasen la pelota para siempre.

8. **El supervisor publica.** Responde el tweet en público y manda el mensaje directo. Al principio conviene un "modo sombra": el supervisor se detiene antes de publicar (en LangGraph, con un `interrupt`), una persona aprueba con un clic y se mide cuántos borradores se aprueban sin cambios. Cuando ese número es alto, se publica en automático.

9. **Se registra todo.** El caso completo (tweet, análisis, pedido consultado, borradores, veredictos y respuesta) queda guardado como traza, como el `traza_ejemplo.json` del agente de pedidos. Si un cliente se queja de la respuesta, se puede ver exactamente por qué el sistema contestó eso.

### Un caso de punta a punta

*Los valores son ilustrativos.*

```text
Tweet de @martina_g:
  "@TiendaX llevo 10 días esperando el pedido 48213 y nadie me responde. Pésimo servicio 😡"

→ Supervisor: abre el caso, thread_id = conversacion-1867
→ Analista: es_queja=true, negativo, intensidad alta, motivo=demora_en_entrega,
            pedido_id=48213, sin señales de riesgo
→ Supervisor: sin riesgo → sigue con el verificador
→ Verificador: buscar_pedido(48213) → en camino, tracking AR778
               consultar_envio(AR778) → demorado en Córdoba, nueva fecha 17/12
→ Redactor: buscar_politica("demora mayor a 10 días") → envío gratis en la próxima compra
            borrador público + borrador de mensaje directo
→ Revisor: rechazado: "la respuesta pública menciona el número de pedido"
→ Redactor: segunda versión, sin el número en la respuesta pública
→ Revisor: aprobado
→ Supervisor publica:
    Público: "Martina, tenés toda la razón en estar molesta y te pedimos disculpas por la demora.
              Ya revisamos tu compra: te escribimos por mensaje directo con el detalle."
    Mensaje directo: "Tu pedido 48213 está demorado en el centro de Córdoba. La nueva fecha de
                      entrega es el 17/12. Por la demora, tu próximo envío es gratis…"
→ Registro: caso resuelto en 2 vueltas de revisión, 9 pasos de 25 permitidos
```

### Qué pasa cuando algo falla

| Falla | Qué hace el sistema |
|---|---|
| El tweet no trae el número y la cuenta no está vinculada a ningún cliente | Responde en público invitando al mensaje directo y, en el mensaje directo, pide el número de pedido. Cuando el cliente contesta, el mismo `thread_id` retoma el caso. |
| La API del operador logístico no responde | Los reintentos los hace el cliente HTTP. Si sigue fallando, la herramienta devuelve un `error`: el redactor responde con lo que sí sabe y promete una novedad, y el caso queda marcado para revisión. |
| El modelo entra en un bucle | El `recursion_limit` del supervisor corta el caso y lo escala. |
| Se cae un worker a mitad del caso | El estado está en el checkpointer y el tweet sigue en la cola: otro worker retoma. Como en el agente de pedidos, el supervisor revisa al empezar que no haya quedado una herramienta pedida sin resultado. |
| Llegan 2.000 quejas en una hora (por ejemplo, una caída del sitio) | La cola absorbe el pico y los workers procesan en paralelo, con un límite de llamadas simultáneas a la API del modelo. Si muchas quejas tienen el mismo motivo, conviene un aviso general y escalar: no son 2.000 problemas, es uno. |

---

## 4. Justificación de la topología

### Las dos opciones, aplicadas a este caso

En una **topología jerárquica**, un supervisor asigna tareas y los especialistas responden solo a él. En una **cooperativa**, los agentes son pares que se comunican, negocian y deciden en conjunto.

```mermaid
flowchart LR
  subgraph J["Jerárquica (la propuesta)"]
    S1["Supervisor"] --> A1["Analista"]
    S1 --> V1["Verificador"]
    S1 --> R1["Redactor"]
    S1 --> C1["Revisor"]
  end
  subgraph C["Cooperativa"]
    A2["Analista"] <--> V2["Verificador"]
    V2 <--> R2["Redactor"]
    R2 <--> C2["Revisor"]
    C2 <--> A2
    A2 <--> R2
  end
```

### Por qué jerárquica

**1. La respuesta es pública e irreversible: tiene que haber un solo responsable.** Un tweet publicado no se borra del todo: alguien le puede sacar una captura. Con un supervisor que es el único con permiso para publicar, nunca hay dos respuestas al mismo cliente ni una respuesta que salió sin pasar por el revisor. En una red de pares, cualquier agente con acceso a "publicar" podría hacerlo por su cuenta, y evitar eso exige un protocolo de acuerdo que es justamente lo difícil de la cooperativa.

**2. El problema tiene un orden natural.** No se puede escribir la respuesta antes de saber el estado del pedido, ni buscar el pedido antes de saber cuál es. Las dependencias son una línea, con algunos desvíos (escalar, pedir el número). Una red de pares tiene sentido cuando los agentes necesitan negociar porque no se sabe de antemano quién aporta qué. Acá se sabe.

**3. Cumplimiento y trazabilidad.** En atención al cliente hay que poder responder "¿por qué le contestamos eso a este cliente?". Con un supervisor, cada caso tiene una sola traza ordenada: qué se analizó, qué se consultó, qué se rechazó y quién aprobó. En una red de pares, la misma pregunta exige reconstruir una conversación entre cuatro agentes. Es la ventaja que la infografía resume como "ideal para cumplimiento y trazabilidad".

**4. Costo y tiempo predecibles.** Cada mensaje entre agentes es una llamada a un modelo, y se paga por token. En la jerárquica, un caso normal hace unas 5 delegaciones y el supervisor le pone techo a la cantidad de vueltas. En una cooperativa, el redactor y el revisor podrían discutir sin un árbitro, y un "bucle de comunicación" se convierte en una factura. Es el mismo problema que en el agente de pedidos resuelve el `recursion_limit`, pero multiplicado por cada par de agentes que puede hablar con otro.

**5. Las reglas de negocio quedan en un solo lugar.** "Si hay amenaza legal, no responder en automático" vive en el supervisor. En una red de pares, cada agente tendría que conocer y respetar esa regla, y alcanza con que uno no lo haga.

**6. Es más fácil de depurar y de mejorar por partes.** Si las respuestas suenan mal, se mira el redactor. Si se escapan datos personales, el revisor. Cada especialista se puede probar solo, con un modelo falso, como los tests del proyecto, y se puede cambiar por otro (un modelo más chico y barato para el analista, por ejemplo) sin tocar a los demás.

### Los desafíos de la jerárquica, y cómo se mitigan

La infografía marca cuatro desafíos. No desaparecen, pero en este caso se pueden controlar:

| Desafío | Mitigación |
|---|---|
| **Punto único de falla** | El supervisor no guarda nada en memoria: el estado está en el checkpointer y los tweets en la cola. Si se cae una instancia, otra retoma el caso. Corren varias instancias a la vez. |
| **Cuello de botella** | Hay un supervisor **por caso**, no uno para todo el sistema. Las quejas se procesan en paralelo; lo secuencial es solo el orden dentro de un caso, que de todos modos tiene dependencias. |
| **Menos flexible ante cambios** | El supervisor decide el camino con un modelo y no con un `if/else` cerrado, así que puede saltear pasos (por ejemplo, sin verificador si no es una queja). Lo que no reconoce, lo escala a una persona. |
| **Requiere un buen diseño del orquestador** | Se separa lo que decide el modelo (a quién llamar, en qué orden) de lo que decide el código (umbrales de riesgo, límite de vueltas, permiso para publicar). Las reglas críticas no dependen de un prompt. |

### Cuándo convendría una cooperativa

No existe una topología "mejor": depende del problema. Una cooperativa tendría sentido para otra tarea de la misma empresa, por ejemplo **investigar por qué subieron las quejas esta semana**. Ahí no hay un orden fijo, cada agente (logística, ventas, redes) aporta hipótesis y las discute con los otros, y no hay una acción irreversible al final, sino un informe. Para responder a un cliente en público, en cambio, importan más el control y la trazabilidad que la flexibilidad.

---

## 5. Cómo se construiría con lo que ya tenemos

*Esta sección es una propuesta de diseño: nada de esto está construido.*

| Pieza | Cómo se haría | Qué se reutiliza del proyecto |
|---|---|---|
| Supervisor | Un `StateGraph` de LangGraph. El estado tiene el tweet, el análisis, el pedido, el borrador, los veredictos y la cantidad de vueltas. | El agente de pedidos: `StateGraph`, `recursion_limit`, la reparación del hilo al empezar |
| Delegación | Cada especialista es un nodo o un subgrafo. El supervisor lo llama como si fuera una herramienta ("agentes como herramientas"), con un docstring que dice cuándo llamarlo. | La idea de que "el docstring es la interfaz" |
| Analista de sentimiento | Una cadena LCEL con `with_structured_output` y un esquema de Pydantic | `pipelines/extraccion`, con otro esquema |
| Verificador de pedidos | Un agente ReAct con herramientas de solo lectura | `pipelines/agente`, casi sin cambios |
| Redactor | Una cadena con el RAG de políticas como herramienta | `pipelines/rag` sobre los documentos de políticas |
| Revisor | Una cadena con salida estructurada (veredicto, motivos, sugerencia) y herramientas deterministas | Los validadores de Pydantic, para lo que se puede verificar con código |
| Memoria | Checkpointer por `thread_id` = conversación de X. En producción, Postgres en lugar de SQLite (misma interfaz). | `AsyncSqliteSaver` en desarrollo |
| Proveedor del modelo | Todos los agentes crean su modelo con `llm_client/providers/` | El encapsulamiento del SDK |
| Entrada y salida | Webhook o consulta a la API de X, cola y workers | El "Cómo se implementa" del cuaderno: webhooks, colas y Cloud Run |

### Cómo se mediría que funciona

| Métrica | Para qué sirve |
|---|---|
| Porcentaje de borradores aprobados sin cambios en modo sombra | Decidir cuándo publicar en automático |
| Porcentaje de casos escalados a una persona, por motivo | Detectar si las reglas de riesgo son demasiado estrictas o demasiado laxas |
| Tiempo desde el tweet hasta la respuesta | La promesa de servicio (por ejemplo, menos de 15 minutos) |
| Rechazos del revisor por tipo | Si el redactor falla siempre en lo mismo, se corrige su prompt o su guía |
| Llamadas al modelo y costo por caso | Que la cantidad de vueltas no crezca sin que nadie lo note |
| Sentimiento del siguiente tweet del cliente | Si la respuesta calmó o empeoró la situación |
