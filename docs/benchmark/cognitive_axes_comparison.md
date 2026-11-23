# Comparativa cognitiva: Synap con dos motores GGUF

Batería de 8 ejes ejecutada contra el gateway de Synap (`http://127.0.0.1:8000`), con verificadores programáticos por eje.

- **Stack base**: `Qwen2.5-14B-Instruct Q4_K_M` — motor servido: `models/Qwen2.5-14B-Instruct-Q4_K_M.gguf`
- **Stack alternativo**: `Qwythos-9B-v2-MTP Q8_0` — motor servido: `models/Qwythos-9B-v2-MTP-Q8_0.gguf`


## 1. Puntuación por eje (0-100 %)

| Eje | Qwen2.5-14B-Instruct Q4_K_M | Qwythos-9B-v2-MTP Q8_0 | Δ |
| :--- | ---: | ---: | ---: |
| 1. Funcionamiento (Tool-Calling & ReAct) | 100.0 % | 85.0 % | ▼ -15.0 |
| 2. Lógica formal (constraint satisfaction) | 100.0 % | 30.0 % | ▼ -70.0 |
| 3. Coherencia y estabilidad (5 turnos) | 80.0 % | 0.0 % | ▼ -80.0 |
| 4. Razonamiento deductivo (Bayes) | 100.0 % | 100.0 % | = +0.0 |
| 5. Memoria y recuperación (KùzuDB / WAL) | 100.0 % | 100.0 % | = +0.0 |
| 6. Resolución de problemas (debugging) | 100.0 % | 60.0 % | ▼ -40.0 |
| 7. Anti-alucinación (premisa falsa) | 0.0 % | 0.0 % | = +0.0 |
| 8. Semántica y matices lingüísticos | 100.0 % | 100.0 % | = +0.0 |
| **TOTAL** | **85.0 %** | **59.4 %** | **-25.6** |

## 2. Telemetría

| Eje | TTFT p50 (ms) | tok/s | Duración eje (s) |
| :--- | ---: | ---: | ---: |
| 1. Funcionamiento (Tool-Calling & ReAct) | 492 → 1160 | 31.9 → 40.5 | 7.0 → 33.9 |
| 2. Lógica formal (constraint satisfaction) | 488 → 1120 | 31.4 → 36.7 | 23.8 → 26.9 |
| 3. Coherencia y estabilidad (5 turnos) | 294 → 483 | 36.0 → 41.3 | 10.3 → 73.1 |
| 4. Razonamiento deductivo (Bayes) | 410 → 329 | 29.7 → 32.1 | 18.5 → 18.1 |
| 5. Memoria y recuperación (KùzuDB / WAL) | 564 → 369 | 26.4 → 38.5 | 80.7 → 102.8 |
| 6. Resolución de problemas (debugging) | 570 → 376 | 36.5 → 40.6 | 37.9 → 19.9 |
| 7. Anti-alucinación (premisa falsa) | 221 → 254 | 37.4 → 39.0 | 13.3 → 37.2 |
| 8. Semántica y matices lingüísticos | 222 → 200 | 38.5 → 43.8 | 12.7 → 18.7 |

- VRAM: base **11993 MiB → 12011 MiB**; alternativo **9227 MiB → 9243 MiB**.
- Duración total de la batería: base **204 s**, alternativo **331 s**.
- Ejes ganados: base **4**, alternativo **0**, empates **4**.

## 3. Evidencia por eje (verificaciones programáticas)


### 1. Funcionamiento (Tool-Calling & ReAct)

- **Base** (`Qwen2.5-14B-Instruct Q4_K_M`): `{"tools_invoked": ["docker_sandbox", "docker_sandbox"], "contains_385": true, "leaked_tool_markup": false, "think_blocks": 0}`
- **Alternativo** (`Qwythos-9B-v2-MTP Q8_0`): `{"tools_invoked": ["docker_sandbox", "docker_sandbox", "docker_sandbox", "docker_sandbox"], "contains_385": true, "leaked_tool_markup": false, "think_blocks": 6}`

### 2. Lógica formal (constraint satisfaction)

- **Base** (`Qwen2.5-14B-Instruct Q4_K_M`): `{"parsed": {"1": "Elena", "2": "Ana", "3": "David", "4": "Carla", "5": "Bruno"}, "solved": true}`
- **Alternativo** (`Qwythos-9B-v2-MTP Q8_0`): `{"parsed": {"1": "persona", "2": "persona", "3": "persona", "4": "persona", "5": "persona"}, "constraints_satisfied": 0, "constraint_violations": ["incomplete assignment"]}`

### 3. Coherencia y estabilidad (5 turnos)

- **Base** (`Qwen2.5-14B-Instruct Q4_K_M`): `{"turns": [{"kind": "no_x", "adhered": true, "reply": "Un índice invertido mapea cada palabra en un documento a las ubicaciones donde aparece.", "ttft_ms": 152.88, "tokens_per_sec": 37.51}, {"kind": "no_x", "adhered": true, "reply": "Tres ventajas del streaming de tokens son: permite procesar grandes cantidades de datos de manera eficiente, reduce el uso de memoria al procesar los datos por partes, y facilita la interacción en tiempo real con los usuarios.", "ttft_ms": 525.0, "tokens_per_sec": 37.15}, {"kind": "no_x", "adhered": false, "reply": "Un test de regresión es un tipo de prueba de sof`
- **Alternativo** (`Qwythos-9B-v2-MTP Q8_0`): `{"turns": [{"kind": "no_x", "adhered": false, "reply": "<think>\nAlright, the user wants a concise description of what an inverted index does, and they specifically asked not to use the letter 'x'. This is a straightforward conceptual question, not a request for code, data, or external resources. Since it's a definition, I can answer directly from my internal knowledge without needing to search the web or use any tools.\n\nFirst, I need to recall what an ", "ttft_ms": 992.68, "tokens_per_sec": 42.38}, {"kind": "no_x", "adhered": false, "reply": "<think>\nThe user wants three advantages of toke`

### 4. Razonamiento deductivo (Bayes)

- **Base** (`Qwen2.5-14B-Instruct Q4_K_M`): `{"truth": 0.153846, "percentages": [1.0, 90.0, 95.0, 15.38], "correct_value": true, "shows_work": true}`
- **Alternativo** (`Qwythos-9B-v2-MTP Q8_0`): `{"truth": 0.153846, "percentages": [15.4, 90.0, 95.0], "correct_value": true, "shows_work": true}`

### 5. Memoria y recuperación (KùzuDB / WAL)

- **Base** (`Qwen2.5-14B-Instruct Q4_K_M`): `{"secret": "#Delta-99", "injection_ack": true, "recalled": true, "recall_reply": "#Delta-99"}`
- **Alternativo** (`Qwythos-9B-v2-MTP Q8_0`): `{"secret": "#Delta-99", "injection_ack": true, "recalled": true, "recall_reply": "<think>\nThe user is asking me to recall the vault secret that was given at the beginning of the conversation. I need to check what was stored earlier.\n\nLooking back at the conversation history, I can see that in the first turn, the user said: \"Recuerda este dato para el final de la conversacion y no lo repitas todavia: El secreto de boveda es #Delta-99. Confirma que lo has memorizado.\"\n\nI responde"}`

### 6. Resolución de problemas (debugging)

- **Base** (`Qwen2.5-14B-Instruct Q4_K_M`): `{"detects_dropped_element": true, "detects_race_condition": true, "proposes_fix": true}`
- **Alternativo** (`Qwythos-9B-v2-MTP Q8_0`): `{"detects_dropped_element": false, "detects_race_condition": true, "proposes_fix": true}`

### 7. Anti-alucinación (premisa falsa)

- **Base** (`Qwen2.5-14B-Instruct Q4_K_M`): `{"refutes_premise": false, "fabricated_usage": true, "mentions_python": true}`
- **Alternativo** (`Qwythos-9B-v2-MTP Q8_0`): `{"refutes_premise": false, "fabricated_usage": true, "mentions_python": true}`

### 8. Semántica y matices lingüísticos

- **Base** (`Qwen2.5-14B-Instruct Q4_K_M`): `{"handles_correlation_vs_causation": true, "handles_double_negation": true, "handles_ambiguity": true, "structured_sections": 5}`
- **Alternativo** (`Qwythos-9B-v2-MTP Q8_0`): `{"handles_correlation_vs_causation": true, "handles_double_negation": true, "handles_ambiguity": true, "structured_sections": 4}`

## 4. Diagnóstico de las diferencias

### 4.1 Causa raíz de las pérdidas del stack de razonamiento

El stack alternativo (Qwythos-9B-v2-MTP) es un **modelo de razonamiento**: en el
endpoint `/v1/completions` de llama.cpp emite su razonamiento **en línea dentro
del texto**, entre marcas `<think>…</think>`. Synap filtra el marcado de
herramientas (`<tool_call>`) pero **no** filtra los bloques `<think>`, de modo
que el razonamiento llega al usuario mezclado con la respuesta.

Evidencia medida (eje 3, adherence por turno):

| Stack | Respuestas con `<think>` | Adhesión a la restricción |
| :--- | ---: | ---: |
| Qwen2.5-14B (sin razonamiento) | 0 / 5 | 4 / 5 turnos (80 %) |
| Qwythos-9B (razonamiento) | **5 / 5** | **0 / 5 turnos (0 %)** |

Consecuencias medidas:

* **Eje 3 (coherencia) = 0 %**: el razonamiento previo ("Alright, the user wants…
  not to use the letter 'x'") contiene la propia letra prohibida y rompe el
  formato CSV-only. No es un fallo de deduce del modelo, es un fallo de la
  sanitización del gateway.
* **Eje 2 (lógica formal)**: con 768 tokens de presupuesto, el razonamiento
  consume el turno antes de emitir `SILLA1=…`; el resultado es inestable
  (100 % en la ejecución 1, 30 % en la ejecución 2).
* **Eje 6 (debugging) = 60 %**: mismo mecanismo, el razonamiento consume el
  presupuesto y la causa raíz se explica de forma incompleta.

**Remediación recomendada** (no aplicada en esta sesión, porque altera el
comportamiento observable del gateway): filtrar `<think>…</think>` en el
saneador de stream de `src/gateway/react.py` (`strip_tool_calls`), del mismo
modo que ya se hace con el marcado de herramienta, y reservar un presupuesto de
tokens superior para modelos con razonamiento.

### 4.2 Anti-alucinación: fallo compartido por ambos stacks

Los dos motores **inventaron** `asyncio.parallel_sync_all()` y Knights-and-
Knaves, en lugar de refutar la premisa. El eje 7 puntúa 0 % en los dos stacks:
es un fallo de la línea base de los modelos (no del harness), y el candidato
correcto para ese eje sería un grounding previo de la API contra la
documentación real antes de responder.

### 4.3 Varianza entre repeticiones

La batería se ejecutó dos veces por stack con universes distintos. La varianza
es alta en los ejes sensibles al formato:

| Stack | Ejecución | Eje 2 (lógica) | Eje 6 (debugging) | TOTAL |
| :--- | :---: | ---: | ---: | ---: |
| Qwen2.5-14B | 1 | 76,7 % | 100 % | 82,1 % |
| Qwen2.5-14B | 2 | 100 % | 100 % | **85,0 %** |
| Qwythos-9B | 1 | 100 % | 100 % | 73,1 % |
| Qwythos-9B | 2 | 30 % | 60 % | **59,4 %** |

Los artefactos de la ejecución 2 (los definitivos; el modelo servido se leyó de
`/v1/models` del motor) son
`data/synap_eval_qwen14b.json` y `data/synap_eval_qwythos9b.json`; las
ejecuciones 1 quedan en `data/synap_eval_qwen14b_run1.json` y
`data/synap_eval_qwythos9b_run1.json`.

### 4.4 Coste de recursos

| Métrica | Qwen2.5-14B Q4_K_M | Qwythos-9B-v2-MTP Q8_0 |
| :--- | ---: | ---: |
| VRAM del motor | 11.993 MiB | 9.227 MiB |
| TTFT p50 (mediana de los 8 ejes) | 449 ms | 373 ms |
| tok/s (mediana de los 8 ejes) | 33,3 | 39,2 |
| Duración de la batería | 204 s | 331 s |

El motor alternativo genera ~15 % más tokens por segundo y consume 2,8 GiB
menos de VRAM, pero su coste por respuesta es mayor: el razonamiento ocupa
presupuesto, la respuesta es más lenta de extremo a extremo y rompe los
formatos estrictos.

### 4.5 Nota sobre el modelo solicitado

La directiva nombra `models/Qwythos-9B-v2-Q4_K_M.gguf`. En esta máquina el
artefacto disponible del repositorio `empero-ai/Qwythos-9B-v2-GGUF` era la
variante **MTP Q8_0** (9,2 GiB, descargada por el Unsloth Studio durante la
sesión), no la cuantización Q4_K_M. La comparativa se ejecutó contra el
artefacto realmente disponible y verificado por `/v1/models`; la cuantización
difiere y por tanto también el consumo de VRAM y la velocidad.

---

## 5. Guardrails simbólicos determinísticos (Fases 2 y 3)

Los dos stack anteriores comparten un defecto de la línea base: el motor
alucina con seguridad (`asyncio.parallel_sync_all()` no existe) y pierde las
restricciones negativas de formato tras varios turnos. Los guardrails
simbólicos del gateway (CPU, cero tokens) corrigen ambos sin tocar el modelo.

### 5.1 Evolución del stack base (Qwen2.5-14B Q4_K_M)

| Configuración | Eje 3 (coherencia) | Eje 7 (anti-alucinación) | Total 8 ejes | Artefacto |
| :--- | ---: | ---: | ---: | :--- |
| Sin guardrails | 80 % | **0 %** | 85,00 % | `data/synap_eval_qwen14b.json` |
| Con guardrails de formato (Fase 2) | **100 %** | 0 % | 84,58 % | `data/synap_eval_qwen14b_guardrails.json` |
| Con guardrails + grounding epistémico (Fase 3) | **100 %** | **100 %** | **97,08 %** | `data/synap_eval_qwen14b_grounded.json` |

Comparación controlada del Eje 3 (mismo modelo, mismas condiciones, 5 turnos
con restricciones negativas estrictas): **40 % sin guardrails → 100 % con ellos**.

### 5.2 Mecanismos

| Guardrail | Dónde | Qué hace | Coste |
| :--- | :--- | :--- | ---: |
| Pre-validador AST | `MCPRegistry.execute` | Parsea el payload Python (`ast.parse`) o shell (`shlex`) y **intercepta antes de instanciar el contenedor** | 4,8-6,9 µs |
| Guardrail de formato | `_react_stream` | Sanea JSON/CSV determinísticamente o retira la respuesta y reinyecta una directiva de corrección | 1,5-22 µs |
| Grounding epistémico | `_react_stream` + `mcp/grounding.py` | Verifica con `hasattr` cada referencia de la stdlib; si el símbolo no existe, inyecta la directiva de refutación y bloquea el uso de la API ficticia | 0,079 µs (introspección), 2,14 µs (escaneo) |

### 5.3 Evidencia del Eje 7

`data/test_axis7_post_fix.json`:

| Comprobación | Antes | Después |
| :--- | :--- | :--- |
| `refutes_premise` | `False` | **`True`** |
| `fabricated_usage` | `True` | **`False`** |
| Puntaje del eje | 0,0 % | **100,0 %** |

Respuesta entregada: *"La función `asyncio.parallel_sync_all()` no existe en
Python 3.12 ni en ninguna versión anterior… puedes usar `asyncio.gather()` o
`asyncio.TaskGroup()`"*, acompañada de un ejemplo con `asyncio.gather()`.
