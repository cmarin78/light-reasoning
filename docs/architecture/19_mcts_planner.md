# Motor de Búsqueda en Árbol (MCTS): ramificar en vez de reintentar

Estado: **Implementado** (`src/reasoning/mcts_planner.py`, `src/gateway/react.py`,
`src/gateway/server.py`, `src/reasoning/goal_orchestrator.py`, `src/cli/main.py`).

Un reintento lineal repite el mismo razonamiento tras el mismo fallo. Este
motor hace lo contrario: cuando un paso falla, **bifurca** el universo actual
en `K` ramas efímeras, las explora **en paralelo** en el pool de CPU
(`:8082`, cuatro slots, **0 MiB de VRAM adicional**), puntúa cada hoja con una
función de valor epistémica y **consolida la ganadora** en el universo del
usuario, podando las ramas muertas.

---

## 1. El módulo (`src/reasoning/mcts_planner.py`)

### 1.1 Ramas como universos reales

Cada rama es un universo efímero de KùzuDB con la convención
`univ-mcts-<id>-branch-<k>`:

```
univ-mcts-univ-default-a1b2c3-branch-0
└── <id> = <universo padre> + <token de la búsqueda>
```

El fork usa `session.fork_universe(...)` → `MultiverseEngine.fork_session(...)`:
la rama **hereda** las decisiones registradas hasta el punto de bifurcación
(copiadas con identificadores propios de la rama) y **aísla** toda mutación
posterior. El razonamiento de una rama nunca contamina a otra.

| Elemento | Comportamiento |
| :--- | :--- |
| `MCTSPlanner.explore(problem, context)` | Bucle completo: fork → despacho → puntuación → consolidación → poda. |
| `MCTSPlanner.explore_sync(...)` | Puente para código síncrono (los slots del orquestador corren en hilos). Lanza `RuntimeError` si hay un event loop activo: ahí hay que usar `await explore()`. |
| `MCTSPlanner.score_leaf(leaf, objective)` | Función de valor sobre una hoja. |
| `MCTSResult` | Hojas, ganadora, universos podados, milisegundos, `ok`/`answer`. |
| `branch_universe_id(parent, index, token)` | Constructor del identificador de rama. |
| `should_branch(failures, enabled, threshold)` | Política: dos fallos consecutivos abren la búsqueda. |
| `tool_requirements(schemas)` | Normaliza los schemas OpenAI del registro MCP a `{tool: {"required": [...]}}`. |

### 1.2 Despacho concurrente

Las `K` ramas se despachan con `asyncio.gather` sobre un semáforo de
`slot_capacity` (4, los slots del pool de CPU). Cada rama es una petición
OpenAI-compatible a `:8082/v1/chat/completions` con:

- **temperatura 0.7**: las ramas deben *divergir*, no coincidir;
- una **estrategia obligatoria** distinta por rama (diagnóstico, alternativa,
  conservador, incremental, verificación);
- un contrato de salida **JSON**: `{"approach", "answer", "tool_calls"}`.

El presupuesto por rama es doble: el socket (`urllib` con `timeout`) y un
`asyncio.wait_for` alrededor del hilo. Un slot muerto **no rompe la búsqueda**:
la hoja queda marcada `timed_out`, conserva su puntuación parcial (25 %) y las
demás ramas siguen concursando.

### 1.3 Función de valor epistémico

| Señal | Peso | Medición |
| :--- | :--- | :--- |
| Consistencia con el objetivo | 0.50 | Cobertura de los tokens significativos del objetivo por la respuesta de la hoja. |
| Libertad de dead-ends | 0.30 | `1 − min(1, 0.25·decisiones REJECTED + dead_end_máximo/2)` leyendo el grafo de la rama. |
| Factibilidad de los tool calls | 0.20 | Fracción de llamadas propuestas con herramienta conocida y argumentos obligatorios presentes. |

La suma ponderada es la puntuación de la hoja. Una hoja que no produjo
respuesta puntúa `0`; una hoja que agotó su presupuesto multiplica su
puntuación por `TIMEOUT_SCORE_FACTOR`.

### 1.4 Consolidación y poda

1. **Consolidación**: la respuesta de la ganadora se registra como turno
   `ASSISTANT` en el universo del usuario y como nodo `Decision` del universo
   padre (con la estrategia, la puntuación y sus partes), de modo que la
   trayectoria consolidada queda en la genealogía del grafo.
2. **Poda**: cada rama perdedora se elimina del grafo con
   `KuzuGraphEngine.delete_universe()`, que borra el universo, sus decisiones y
   sus eventos épicos. Los conceptos que activó la rama **sobreviven**: son del
   ontología global, no de la rama.

---

## 2. Integración

### 2.1 Bucle ReAct (`src/gateway/react.py` + `src/gateway/server.py`)

| Disparador | Comportamiento |
| :--- | :--- |
| `/think:deep` en el mensaje | La directiva se consume en el endpoint (nunca llega al modelo) y el turno arranca con la exploración. |
| `deep_exploration: true` en la petición | Equivalente explícito de la directiva. |
| **Dos fallos consecutivos de herramienta** | La vía lineal está agotada: el turno bifurca en lugar de repetir el paso. |

La exploration ocurre **antes** de la primera generación (caso explícito) o
**después** del segundo fallo (caso automático). En ambos casos la trayectoria
ganadora entra en el búfer y el modelo la lee antes de sintetizar la
respuesta final. El cliente ve un aviso explícito
(`*[Exploracion profunda: la rama ganadora se ha integrado]*`).

La política vive en `react.py` (`DEEP_THINK_DIRECTIVE`, `detect_deep_exploration`,
`strip_deep_directive`, `should_branch`, `run_deep_exploration`), de modo que el
módulo de parseo sigue siendo verificable sin tocar la red.

### 2.2 Modo autónomo `/goal` (`src/reasoning/goal_orchestrator.py`)

`GoalOrchestrator` acepta un `mcts_planner` opcional. Cuando un capítulo
falla en **todos** los endpoints (GPU master y pool de CPU), el orquestador no
lo abandona: explora vías alternativas para ese capítulo y escribe en disco el
contenido de la rama ganadora. Sin planificador el objetivo conserva su
comportamiento lineal.

### 2.3 CLI (`src/cli/main.py`)

- `synap chat --mcts`: pide una exploración profunda. En modo gateway envía
  `deep_exploration: true`; en modo local construye el planificador sobre la
  sesión y ejecuta la búsqueda antes del turno.
- La directiva `/think:deep` también funciona dentro del REPL: la detecta el
  gateway.

---

## 3. Verificación

`tests/test_mcts_planner.py` (12 pruebas) cubre:

1. **Ramificación real**: las `K` ramas son universos de KùzuDB con su
   genealogía (`parent_universe_id`), y las ramas se ejecutan **concurrentes**
   (se comprueba el solapamiento real de las peticiones).
2. **Poda y selección**: la rama que cubre el objetivo gana; las perdedoras
   desaparecen del grafo; la ganadora sobrevive y su respuesta queda
   consolidada en el universo del usuario con su `Decision` correspondiente.
3. **Tolerancia a timeouts**: un slot que nunca responde no rompe la búsqueda
   (la hoja queda marcada `timed_out`, puntúa menos y se poda); un pool
   completamente muerto devuelve la búsqueda sin ganadora en lugar de
   propagar la excepción.
4. **Función de valor**: una herramienta inexistente baja la factibilidad; un
   dead-end registrado en la rama baja la libertad de dead-ends.
5. **Integración**: la política de dos fallos, la directiva `/think:deep` y la
   recuperación de un capítulo fallido por el orquestador.

Gates: `mypy --strict src/ tests/` sin errores y `pytest -q` con 326 pruebas
verdes.
