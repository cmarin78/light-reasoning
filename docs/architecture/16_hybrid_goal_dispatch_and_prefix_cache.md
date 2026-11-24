# Despachador adaptativo por throughput y optimización de Prefix Cache

Estado: **Implementado** (`src/reasoning/goal_orchestrator.py`, `src/cli/main.py`).

El orquestador de goals reparte la escritura de un libro (15-30 capítulos)
entre el master de GPU (`:8081`, 14B, ~38 tok/s) y el pool de CPU (`:8082`, 3B,
4 slots, ~10 tok/s, 0 MB de VRAM). Este documento recoge el diseño del
despachador adaptativo, la optimización del prefijo compartido y la
telemetría de eficiencia.

---

## 1. Despachador adaptativo por throughput

### 1.1 El problema

El encolado anterior era una FIFO de slots: el identificador del GPU se
encolaba primero y cada *runner* tomaba el siguiente identificador. Eso:

- no ponderaba la velocidad (el GPU podía recibir el mismo número de
  capítulos que un slot de CPU, siendo 3× más rápido),
- mezclaba los backends de forma arbitraria (un runner de CPU podía tomar el
  identificador del GPU y viceversa),
- dejaba al master de GPU ocioso mientras había tareas pendientes.

### 1.2 El diseño

`ThroughputDispatcher` sustituye a la FIFO:

- **Una sola cola de tareas pendientes** y un conjunto de slots físicos
  (1 GPU + N CPU).
- **Reloj virtual de Weighted Fair Queueing**: cada tarea completada avanza el
  tiempo virtual del slot en `1 / peso`. El peso es la velocidad observada
  (38 tok/s para el GPU, 10 para un slot de CPU).
- **Un slot libre toma la siguiente tarea de inmediato**: cuando el master de
  GPU libera su slot y hay tareas pendientes, se lleva una en el acto; no
  espera a que termine el turno de un slot de CPU.
- **Sin starvation**: los slots de CPU que todavía no han trabajado tienen
  déficit 0 y ganan el siguiente reparto, de modo que el pool de CPU se
  mantiene ocupado al 100 %.

Consecuencia aritmética: con pesos 30/10 y 10 tareas, el GPU absorbe 4
capítulos y los slots de CPU 2/2/1/1 — **ratio ≈ 3:1 frente a cada slot de
CPU** y ningún slot en ayunas.

### 1.3 Integración

`GoalOrchestrator.execute()` sustituyó la cola FIFO por un bucle de *runners*:
cada hilo toma el par `(tarea, slot)` que el despachador le asigna, ejecuta el
capítulo y devuelve el slot. La fase de refinamiento (expansión de capítulos
cortos) usa **el mismo despachador**, de modo que también pondera el trabajo
de auditoría.

Velocidades configurables por constructor (`gpu_speed`, `cpu_speed`), con
los valores medidos por defecto.

---

## 2. Prefijo compartido y optimización del Prefix Cache

### 2.1 El problema

El prompt de cada capítulo empezaba por su título, de modo que el prefijo
común (persona, reglas de LaTeX, formato) quedaba **después** de la parte
variable: el caché de prefijos de llama-server no podía reutilizar nada.

### 2.2 El diseño

El prompt se reescribió con la forma más larga posible de prefijo común:

```
[prefijo compartido, idéntico byte a byte en todos los capítulos]
  Eres un profesor universitario y autor académico senior … reglas LaTeX …
  Entrega directamente el texto en Markdown, sin preámbulo, sin placeholders.
  Tema de la obra: <tema del plan>                    ← constante del plan
  Longitud mínima requerida: … palabras.              ← constante del plan
[cola variable, solo esto cambia]
  ## Capítulo: <título>
  Eje temático principal: <eje>
```

El `system` bloque también es idéntico para todas las tareas y para ambos
backends (`SHARED_SYSTEM_PROMPT`), de modo que es el primer token que ve
llama-server.

### 2.3 Medición A/B real (`scripts/staff_audit_prefix_cache.py`)

Medido contra los servidores reales, con un nonce único por ejecución para
que ninguna forma herede el estado de caché de la anterior:

| Endpoint | Forma del prompt | Hit del prefix cache | TTFT estacionario |
| :--- | :--- | ---: | ---: |
| GPU `:8081` (14B) | antigua (variable primero) | 28,8 % | 115 ms |
| GPU `:8081` (14B) | **prefijo compartido** | **86,4 %** | **49 ms** |
| CPU `:8082` (3B) | antigua (variable primero) | 28,7 % | 562 ms |
| CPU `:8082` (3B) | **prefijo compartido** | **86,1 %** | **166 ms** |

El TTFT estacionario del master de GPU baja a **49 ms**, por debajo del
objetivo de 50 ms, con una tasa de acierto del caché **×3**. La beneficio en el
worker de CPU es de ×3,2 (562 → 166 ms).

### 2.4 Validación live

Ejecución real de un plan de 4 capítulos contra el stack híbrido
(`scripts/staff_audit_goal_dispatch_live.py`):

| Evidencia | Resultado |
| :--- | --- |
| Concurrencia real | **GPU :8081 con 1 petición + CPU :8082 con 3 en vuelo** a la vez: el pool de CPU queda saturado mientras el master trabaja |
| Capítulos escritos | 4/4 en disco, con 1.257 / 2.250 / 1.571 / 1.146 palabras (6.224 en total) |
| Tasa de acierto del caché del clúster tras la corrida | **73,6 %** (282.438 tokens cacheados / 101.537 procesados) |

Artefacto: `data/audit/staff_audit_goal_dispatch_live.json`. La fase principal de
despacho se completó (4/4 capítulos); la fase de refinamiento se detuvo por
alargarse, de modo que las cifras del artefacto se reconstruyeron desde el
estado observable en disco y los contadores Prometheus de ambos servidores.

---

## 3. Telemetría de eficiencia

`GoalProgressSnapshot` incorpora cuatro métricas:

| Métrica | Significado |
| :--- | :--- |
| `gpu_tasks_absorbed` | Capítulos absorbidos por el master de GPU |
| `cpu_tasks_absorbed` | Capítulos absorbidos por el pool de CPU |
| `effective_speedup_ratio` | Throughput agregado del clúster ÷ throughput del worker más rápido (`1.0` = el clúster no es más rápido que un worker) |
| `prefix_cache_hit_rate` | `cached / (cached + procesados)` leído de los contadores Prometheus de ambos servidores |

El monitor Rich (`src/cli/main.py`) las muestra bajo una línea **⚖️ Cluster
Balance**:

```
⚖️  Cluster Balance: GPU absorbed 4 tasks | CPU absorbed 6 tasks |
   Effective speedup 2.05x vs single worker | Prefix cache hit 86.4%
```

La sonda de caché (`probe_prefix_cache`) lee
`llamacpp:prompt_tokens_cached_total` y `llamacpp:prompt_tokens_total` de cada
endpoint; un fallo de la sonda degrada a `0.0` sin interrumpir la ejecución.

---

## 4. Verificación

| Prueba | Qué cubre |
| :--- | :--- |
| `test_throughput_dispatcher_gives_the_gpu_more_tasks` | 10 tareas con GPU 3× más rápida: el GPU absorbe proporcionalmente más y ningún slot de CPU se queda sin trabajo |
| `test_throughput_dispatcher_keeps_cpu_slots_busy` | Los slots de CPU libres toman trabajo pendiente |
| `test_throughput_dispatcher_returns_none_when_drained` | El plan agotado libera a los runners |
| `test_effective_speedup_ratio_reports_the_cluster_gain` | La métrica de aceleración del clúster |
| `test_shared_prompt_prefix_is_identical_across_chapters` | Todos los capítulos comparten el prefijo byte a byte y sólo difieren en la cola |
| `test_snapshot_reports_the_cluster_balance_metrics` | El snapshot lleva la telemetría de reparto y caché |
| `test_prefix_cache_probe_reads_the_prometheus_counters` | La sonda traduce los contadores a tasa de acierto |
| `test_execute_dispatches_more_work_to_the_faster_gpu` | extremo a extremo por `execute()`: 10 tareas, GPU 3× más rápida, reparto asimétrico y sin starvation |
| `test_dispatcher_runner_waits_instead_of_shrinking_the_pool` | un runner espera al slot ocupado mientras haya trabajo pendiente (un capítulo dura minutos: abandonar pronto vaciaría el pool por debajo del número de slots físicos) |

Suite completa: `pytest tests/` → **279 passed**; `mypy --strict` → sin errores
en 101 archivos.
