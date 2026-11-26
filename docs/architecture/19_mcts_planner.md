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

El presupuesto por rama es de **120 s** (`DEFAULT_BRANCH_TIMEOUT_SEC`): el pool
de CPU es compartido y una rama puede tardar 45 s con el pool cargado frente a
los ~20 s con el pool libre. Un presupuesto corto perdería la exploración
entera (sin scaffold) por una carga transitoria del pool.

### 1.3 Función de valor epistémico

| Señal | Peso | Medición |
| :--- | :--- | :--- |
| Consistencia con el objetivo | 0.50 | Cobertura de los tokens significativos del objetivo por la respuesta de la hoja. |
| Libertad de dead-ends | 0.30 | `1 − min(1, 0.25·decisiones REJECTED + dead_end_máximo/2)` leyendo el grafo de la rama. |
| Factibilidad de los tool calls | 0.20 | Fracción de llamadas propuestas con herramienta conocida y argumentos obligatorios presentes. |

La suma ponderada es la puntuación de la hoja. Una hoja que no produjo
respuesta puntúa `0`; una hoja que agotó su presupuesto multiplica su
puntuación por `TIMEOUT_SCORE_FACTOR`.

### 1.3.b Anti-Fluff Gate (penalización por evasivas)

Una rama que responde *"te recomiendo buscar en línea guías y ejemplos"* no ha
resuelto nada: es una evasión vestida de respuesta. La función de valor la
detecta y la penaliza severamente.

| Elemento | Valor |
| :--- | :--- |
| `COP_OUT_PATTERNS` | «buscar en línea», «buscar en internet», «consultar la documentación», «depende de tu caso», «depende del caso», «para obtener más detalles», «busca en la web», «como modelo de lenguaje». |
| `COP_OUT_PENALTY` | `0.7` **restado** al total (el máximo posible es `1.0`, así que una evasiva con cobertura perfecta del objetivo queda en `0.3`). |
| Comparación | Sin distinguir mayúsculas y **sin distinguir acentos**: «buscar en linea» es tan evasiva como «buscar en línea». |
| Contrato de la rama | `BRANCH_SYSTEM_PROMPT` prohíbe explícitamente las respuestas elusivas y exige *arquitecturas, primitivas y mecanismos concretos*. |

El resultado aparece en `BranchScore.cop_out` y en `leaf.score_parts`, así que
la penalización es observable en la telemetría de la búsqueda.

### 1.4 Consolidación y poda

1. **Consolidación**: la **genealogía** de la ganadora se registra como nodo
   `Decision` del universo padre (con la estrategia, la puntuación y sus
   partes). El **borrador crudo del 3B no se graba** como turno `ASSISTANT`:
   anclaría al master a un borrador superficial (ver §2.1).
2. **Poda**: cada rama perdedora se elimina del grafo con
   `KuzuGraphEngine.delete_universe()`, que borra el universo, sus decisiones y
   sus eventos épicos. Los conceptos que activó la rama **sobreviven**: son del
   ontología global, no de la rama.

---

## 2. Integración

### 2.1 El MCTS como scaffold epistémico (`src/gateway/server.py`)

El resultado de la rama ganadora **no** se entrega al master como respuesta
grabada: se entrega como *scaffold epistémico*, una directiva de contexto que
el master 14B debe desarrollar:

```
[Exploración MCTS previa - Estrategia ganadora: DIAGNOSTICO]
Hipótesis evaluada: el cuello de botella es el prefill del contexto
Puntos clave explorados: usa un buffer lock-free con DMA y barreras de memoria
Directiva de síntesis: Desarrolla la respuesta definitiva con máximo rigor
técnico, primitivas exactas de hardware/código y justificación causal.
Prohibido usar evasivas o recomendar buscar en la web.
```

El scaffold se registra como turno `USER` (una directiva), nunca como turno
`ASSISTANT`: el historial del usuario queda **sin borradores espurios del 3B**
y el master sintetiza desde cero con la hipótesis como material.

El cliente ve el avance de la exploración:

```
*[Exploración profunda MCTS: rama 'DIAGNOSTICO' ganadora evaluada en CPU
(1234ms) · Sintetizando en GPU Master...]*
```

### 2.2 Bucle ReAct (`src/gateway/react.py` + `src/gateway/server.py`)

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

### 2.3 Modo autónomo `/goal` (`src/reasoning/goal_orchestrator.py`)

`GoalOrchestrator` acepta un `mcts_planner` opcional. Cuando un capítulo
falla en **todos** los endpoints (GPU master y pool de CPU), el orquestador no
lo abandona: explora vías alternativas para ese capítulo y escribe en disco el
contenido de la rama ganadora. Sin planificador el objetivo conserva su
comportamiento lineal.

### 2.4 CLI (`src/cli/main.py`)

- `synap chat --mcts`: pide una exploración profunda. En modo gateway envía
  `deep_exploration: true`; en modo local construye el planificador sobre la
  sesión y ejecuta la búsqueda antes del turno.
- La directiva `/think:deep` también funciona dentro del REPL: la detecta el
  gateway.

---

## 3. Verificación

`tests/test_mcts_planner.py` (17 pruebas) cubre:

1. **Ramificación real**: las `K` ramas son universos de KùzuDB con su
   genealogía (`parent_universe_id`), y las ramas se ejecutan **concurrentes**
   (se comprueba el solapamiento real de las peticiones). Nada de lo que ocurre
   en una rama llega al universo del usuario.
2. **Poda y selección**: la rama que cubre el objetivo gana; las perdedoras
   desaparecen del grafo; la ganadora sobrevive y su **genealogía** queda
   consolidada en el universo del usuario con su `Decision` correspondiente
   (su borrador crudo **no** se graba).
3. **Tolerancia a timeouts**: un slot que nunca responde no rompe la búsqueda
   (la hoja queda marcada `timed_out`, puntúa menos y se poda); un pool
   completamente muerto devuelve la búsqueda sin ganadora en lugar de
   propagar la excepción.
4. **Función de valor**: una herramienta inexistente baja la factibilidad; un
   dead-end registrado en la rama baja la libertad de dead-ends.
5. **Anti-Fluff Gate**: una rama evasiva («te recomiendo buscar en línea») es
   penalizada con `0.7` y queda por debajo de `0.1` frente a una rama con
   solución técnica concreta (> 0.5 de diferencia); la detección ignora
   mayúsculas y acentos; el contrato de la rama prohíbe las evasivas.
6. **Scaffold epistémico**: el borrador del 3B **no** aparece como turno
   `ASSISTANT` en el historial; el scaffold llega al master **exactamente
   una vez** como directiva `USER`, con la estrategia, la hipótesis, los
   puntos clave y la directiva de síntesis; el cliente recibe el banner de
   «Sintetizando en GPU Master».
7. **Integración**: la política de dos fallos, las directivas `/think:deep` y
   `/think`, y la recuperación de un capítulo fallido por el orquestador.

Gates: `mypy --strict src/ tests/` sin errores y `pytest -q` con 343 pruebas
verdes.
