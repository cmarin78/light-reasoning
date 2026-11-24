# Goal Orchestrator: grounding semántico, perfiles de dominio y puerta semántica

Estado: **Implementado** (`src/reasoning/goal_orchestrator.py`, `src/cli/main.py`).

Principio rector: **cero soluciones forzadas**. El planificador decide la
materia y el perfil de redacción a partir del objetivo completo del usuario;
el ejecutor no inventa moldes ni rellena plantillas.

---

## 1. Grounding semántico holístico

### 1.1 Lo que había

`_strip_directory_clause()` eliminaba la ruta de destino **antes** de analizar la
intención. Con «teoria de curdas en ~/Documents/Astrofisica» la única señal
temática era la frase rota: la ruta, que es el nombre que el propio usuario dio
a la obra, se descartaba.

### 1.2 Lo que hay ahora

- El objetivo llega **completo** al GPU Master, ruta incluida.
- La ruta es un **ancla contextual de primer nivel**: el planner la usa para
  desambiguar el tema y corregir erratas.
- La extracción determinista ya no mutila el texto: conserva la ruta como
  `_path_anchor()` y la usa sólo cuando el texto no nombra una materia.

Verificación en vivo contra el master (14B):

| Objetivo | Tema resuelto |
| :--- | :--- |
| «teoria de curdas» en `~/Documents/Astrofisica` | **Teoría de Cuerdas** |
| «manual de python para backend» en `~/Documents/Python` | Manual de Python para Desarrollo Backend |
| «ensayo sobre historia de la economia» en `~/Documents/Historia` | Historia de la Economía |

---

## 2. Perfiles de autoría por dominio

El molde anterior (`SHARED_AUTHOR_PREFIX`) exigía teoremas, demostraciones y
LaTeX en bloque **para cualquier disciplina**: un manual de software recibía
pseudomatemática y un ensayo humanístico recibía formalismo.

Ahora el plan lleva un `domain_profile` y cada perfil trae sus directivas:

| Perfil | Directivas | Sin LaTeX |
| :--- | :--- | :--- |
| `stem` | Notación formal, propiedades, teoremas y demostraciones, ejercicios resueltos, aplicaciones de laboratorio | — (lo exige) |
| `software` | Arquitectura, **código ejecutable** con tipos explícitos, contratos de API y manejo de errores, casos reales, pruebas automatizadas, operación y despliegue | ✅ |
| `humanities` | Contexto histórico e intelectual, tesis en contraste, **fuentes** citadas, casos de estudio, bibliografía verificable | ✅ |
| `general` | Conceptos precisos, explicaciones conceptuales, ejemplos y ejercicios resueltos, aplicaciones prácticas | ✅ |

El perfil lo decide el planner (campo `domain_profile` del JSON) y, si falta,
lo deduce `detect_domain_profile()` sobre el objetivo y el tema. La comparación
de marcadores usa **límites de palabra** (`\b`), de modo que «api» ya no se
confunde dentro de «capítulos».

El bloque de directivas es **idéntico en todos los capítulos del plan** (junto
con el tema y el presupuesto de longitud), de modo que el prefix cache de
llama-server sigue acertando.

---

## 3. Puerta de coherencia semántica

Antes de despachar nada (y antes de devolver un plan), `_assert_plan_semantics()`
verifica que el plan nombra una materia real:

| Regla | Ejemplo rechazado |
| :--- | :--- |
| El tema no es un meta-rótulo | «Desarrollo Temático y Especializado», «Tema General», «Libro general» |
| El tema tiene una palabra sustantiva | un tema formado sólo por «libro», «documento», «general», «desarrollo» |
| El tema es verificable frente al objetivo o la ruta | «Biotecnología Molecular» para un objetivo sobre otro asunto |

Si falla, la ejecución se aborta con un error explicativo
(`SemanticSanityError`) **sin quemar cómputo del pool**. La comprobación exige
un objetivo con sustancia (≥ 4 tokens con significado): sobre objetivos
mínimos no hay evidencia semántica que comparar y sólo aplica la regla de
meta-rótulo.

La CLI presenta el rechazo en un panel explícito
(«Plan rejected by the semantic gate») en lugar de una traza.

---

## 4. Robustez de red e inferencia

| Aspecto | Antes | Ahora |
| :--- | :--- | ---: |
| Timeout de planificación (GPU Master) | 45 s | **120 s** (mínimo 45 s, configurable) |
| Timeout de la generación del esquema | 10 s | **120 s** |
| Nº de capítulos respetado | el del planner o el listado | el **pedido por el usuario**: si el planner escribe menos capítulos de los solicitados, el esquema se completa con las etapas deterministas |
| Fallback determinista | rótulo abstracto («Desarrollo Temático y Especializado») | el **texto literal del usuario** (o su ancla de ruta); si no hay materia, la puerta aborta |

`MIN_PLANNING_TIMEOUT_SEC = 45` es el suelo: una petición con timeout menor se
eleva automáticamente, de modo que la planificación nunca degrada en silencio
por un recorte de red.

---

## 5. Verificación

| Prueba | Qué cubre |
| :--- | :--- |
| `test_planner_receives_the_complete_objective_with_the_destination` | El planner recibe la ruta como ancla contextual |
| `test_domain_profile_directives_are_not_forced_across_domains` | Ningún perfil recibe un formalismo ajeno |
| `test_plan_uses_the_domain_profile_selected_by_the_planner` | Los workers reciben las directivas del perfil |
| `test_domain_profile_is_deduced_when_the_planner_omits_it` | El perfil se deduce del objetivo si el planner no lo declara |
| `test_semantic_gate_aborts_a_meta_placeholder_topic` | La puerta aborta un meta-rótulo |
| `test_semantic_gate_rejects_a_topic_without_evidence` | La puerta aborta un tema no verificable (en descomposición **y** en ejecución) |
| `test_deterministic_fallback_mirrors_the_literal_objective` | El fallback refleja el texto literal, sin rótulos |
| `test_deterministic_fallback_uses_the_destination_as_anchor` | La ruta ancla al tema cuando el texto es ambiguo |
| `test_planning_timeout_is_generous` | El timeout de planificación nunca baja de 45 s |

La batería de descomposición se volvió **determinista**: el contrato del planner
se simula, así que los tests no dependen del modelo vivo (la suite del
orquestador pasó de ~4 min 45 s a **1,4 s**).

Suite completa: `pytest tests/` → **294 passed**; `mypy --strict` → 0 errores en
102 archivos.
