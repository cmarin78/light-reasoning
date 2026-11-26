# Crítico Adversarial: revisión determinista antes de actuar

Estado: **Implementado** (`src/reasoning/adversarial_critic.py`, `src/gateway/server.py`,
`src/reasoning/goal_orchestrator.py`).

El crítico actúa como *Abogado del Diablo* del stack: revisa en el **pool de
CPU** (`:8082`, cuatro slots, **0 MiB de VRAM**) cualquier propuesta
destructiva o conclusión antes de que salga del gateway.

---

## 1. El módulo (`src/reasoning/adversarial_critic.py`)

### Contrato estructurado

```json
{"verdict": "APPROVE" | "CHALLENGE", "risk_score": 0.0,
 "critique": "...", "alternative": "..." | null}
```

| Elemento | Comportamiento |
| :--- | :--- |
| `verdict` | `APPROVE` o `CHALLENGE`. Un veredicto ilegible **aprueba** (fail-open): un crítico roto no puede vetar. |
| `risk_score` | Normalizado a `[0, 1]`. Los modelos pequeños responden en escala 0-10, así que un valor > 1 se reescala (`8.5 → 0.85`). |
| `critique` | Objeción concreta: inconsistencia lógica, alucinación de parámetros o riesgo. |
| `alternative` | Propuesta más segura, si el crítico la ofrece. |

El *system prompt* exige tres revisiones explícitas: **consistencia lógica**,
**alucinaciones de parámetros** (APIs, flags, rutas o modelos inexistentes) y
**riesgo** (acciones destructivas, irreversibles o desproporcionadas).

### API

| Método | Uso |
| :--- | :--- |
| `review(proposal, context)` | Revisión síncrona (thread seguro). Nunca lanza: un fallo aprueba. |
| `review_async(proposal, context)` | Revisión sin bloquear el event loop: el socket y un `asyncio.wait_for` acotan la espera al presupuesto. |
| `parse(raw)` | Parser tolerante: fences ```` ```json ````, texto alrededor, objeto mal formado → aprobación con el error registrado. |

---

## 2. Integración

### 2.1 Bucle ReAct (`src/gateway/server.py`)

La revisión ocurre **antes** de que la llamada salga del gateway, tanto si se
ejecuta localmente como si se reenvía a un orquestador externo (Hermes):

1. Se revisan todas las llamadas **salvo las de solo lectura**
   (`CRITIC_EXEMPT_TOOLS`: `web_search`, `workspace_map`, `workspace_query`,
   `workspace_inspect`, `git_inspect`, `ocr`, `record_dead_end`,
   `deep_reasoning`, `spawn_subagent`). Cualquier herramienta desconocida se
   revisa: la regla es *fail-safe*.
2. Si `verdict == "CHALLENGE"` y `risk_score >= 0.7` → la llamada **no se
   entrega ni se ejecuta**, la crítica entra en el scratchpad (Zona 3) del
   master y el bucle regenera para que rectifique o justifique.
3. El cliente ve un aviso explícito: `*[El critico ha objetado la accion;
   revisando antes de continuar...]*`.

### 2.2 Modo autónomo `/goal` (`src/reasoning/goal_orchestrator.py`)

El plan se revisa **antes** de despachar un solo capítulo:

- Sin objeción → el plan se ejecuta tal cual.
- Con objeción → el master GPU **rectifica**: se vuelve a planificar con la
  crítica inyectada en su contexto (`decompose(objective, critique=...)`), y el
  plan revisado se vuelve a revisar.
- Dos objeciones seguidas → `GoalCriticRejection`: la ejecución se aborta con
  un error explicativo.

---

## 3. Degradación elegante

| Situación | Comportamiento | Medido |
| :--- | :--- | ---: |
| Pool ocupado o lento | Se aprueba por timeout, sin bloquear el stream | **803 ms** (presupuesto de 800 ms) |
| Pool inalcanzable | Se aprueba, se registra el error | < 10 ms |
| Respuesta ilegible | Se aprueba | < 1 ms |
| Revisión con presupuesto amplio | El veto llega y la llamada se retiene | **6.890 ms** (worker 3B) |

**Presupuesto por defecto: 800 ms** (`SYNAP_CRITIC_TIMEOUT_SEC` lo ajusta). Con
ese presupuesto el worker 3B (que necesita ~7 s para un veredicto) **nunca
llega a tiempo**: el veto del stream en vivo queda desactivado por diseño, y el
camino `/goal` (trabajo por lotes, no stream) usa un presupuesto amplio
(`DEFAULT_GOAL_CRITIC_TIMEOUT_SEC = 15 s`) donde el veto sí se aplica.

**VRAM**: 12.011 → 12.011 MiB durante una revisión real → **0 MiB de consumo
de GPU** (el crítico vive íntegro en el pool de CPU).

---

## 4. Verificación

| Prueba | Qué cubre |
| :--- | :--- |
| `test_parse_reads_the_structured_verdict` | El contrato JSON se parsea |
| `test_parse_tolerates_fences_and_surrounding_prose` | Fences y prosa alrededor |
| `test_parse_normalises_a_ten_point_risk_scale` | `8.5 → 0.85` |
| `test_parse_fails_open_on_unreadable_answers` | Una respuesta ilegible aprueba |
| `test_risk_score_is_clamped` | Los valores fuera de rango se acotan |
| `test_unreachable_pool_approves_without_raising` | Pool muerto: aprueba, no lanza |
| `test_slow_pool_approves_on_timeout` | Pool lento: aprueba y el llamador vuelve |
| `test_async_review_is_bounded` | La revisión asíncrona respeta el presupuesto |
| `test_only_a_high_risk_challenge_vetoes` | Sólo `CHALLENGE` con riesgo ≥ 0.7 veta |
| `test_directive_carries_the_objection_and_the_alternative` | La directiva lleva crítica y alternativa |
| `test_review_against_the_worker_reads_the_verdict` | La respuesta del worker se convierte en veredicto |
| `test_vetoed_plan_is_rectified_by_the_master` | El plan objetado se replanifica con la objeción |
| `test_a_second_veto_aborts_the_execution` | Dos objeciones abortan con error explicativo |
| `test_an_approved_plan_is_not_touched` | Un plan limpio pasa intacto |
| `test_a_broken_critic_never_blocks_the_execution` | Un crítico que explota aprueba |
| `test_react_loop_withholds_an_objected_tool_call` | La llamada objetada **no se ejecuta** |

Suite: `pytest tests/` → **314 passed**; `mypy --strict` → 0 errores en 104
archivos.
