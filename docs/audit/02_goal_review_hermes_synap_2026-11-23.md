# Revisión del goal inconcluso Hermes + Synap (2026-11-23)

**Síntoma.** Un `/goal` de Hermes (libro de álgebra lineal, ≥15 capítulos y ≥300
páginas en `.md`) se relanzó **6 veces** en sesiones distintas y cada intento
produjo:

| Sesión (inicio) | Turnos del goal | Artefactos producidos |
| :--- | ---: | :--- |
| `local-292179da…` | — | 2 mensajes (sin tool-call) |
| `local-0e56040c…` | — | 8 mensajes |
| `local-05b94fd0…` | — | 8 mensajes |
| `local-f7b3b1c9…` | — | 2 mensajes |
| `local-8585d411…` | — | 8 mensajes |
| `local-890a3a53…` (el adjuntado) | **0 / 20** | 8 mensajes |

Resultado en disco tras el último intento: **2 ficheros, 71 y 39 palabras**
(`esquema.md` y `Introduccion/introduccion.md`), 16 KB en total → **0 % del
objetivo** (faltaban 15 capítulos y ~300 páginas).

---

## 1. Evidencia recogida

| Fuente | Hallazgo |
| :--- | --- |
| `~/Documents/Algebra_Lineal1` | 2 ficheros, 110 palabras en total |
| `state_meta` del perfil `synap` | `goal:local-890a3a53…` → `status: active`, **`turns_used: 0`**, `last_turn_at: 0.0`, `last_verdict: None` |
| `messages` de las 6 sesiones | el turno final del agente termina con «¿Deseas que continúe generando los capítulos uno por uno o prefieres que genere un script que automatice este proceso?» |
| `api/universes` de Synap | 13 universos `univ-hermes-gwk-<hash>` → **Synap sí estaba en el bucle** y el aislamiento funcionó |
| Prompt construido por Synap para ese goal | contiene `[AVAILABLE TOOLS]` con el esquema de `terminal` **y** las recetas `recipe_stateful_long_form_authoring` + `recipe_conversational_stalling_deadend` |
| `auxiliary.goal_judge` del perfil | `timeout: 180` **sin `provider`/`model`** → el juez no tiene destino alcanzable |
| `~/.hermes/.env` | 11 variables, **ninguna credencial de proveedor** → ningún juez externo es alcanzable |

`last_turn_at: 0.0` junto con `turns_used: 0` prueba que **el juez del goal
nunca llegó a evaluarse**: el turno terminó sin que Hermes lo considerara
evaluable, y sin judge no hay continuación, sin continuación no se consume
turno, y el goal queda activo para siempre.

---

## 2. Causas raíz

### C1 — El anti-stall de Synap estaba desactivado para clientes externos

La Fase 5 desactivó `_is_premature_conversational_stall` cuando el cliente es
externo, bajo el supuesto de que «el orquestador externo gestiona su propio
presupuesto». La evidencia lo refuta: **Hermes no vuelve a preguntar al
modelo** cuando el turno termina con una pregunta; el juez ni siquiera llega a
evaluarse. La frase que el modelo produjo («¿Deseas que continúe…?») casa
exactamente con el patrón del guard de Synap
(`_STALL_PATTERNS`: `¿(?:deseas|quieres|…)\b`).

**Fix.** El guard vuelve a estar activo para clientes externos, con dos
matices: nunca ejecuta herramientas (la propiedad de las herramientas la
conserva el orquestador) y está **acotado a 2 correcciones por turno**
(`MAX_STALL_GUARDS`), para que un modelo que no coopera no queme todo el
presupuesto del turno girando.

### C2 — El juez del goal no tenía dónde llamar

Sin `provider`/`model` en `auxiliary.goal_judge` y sin credenciales externas en
`.env`, el juez cae en un proveedor por defecto inalcanzable: Hermes cuenta
los fallos de transporte y **auto-pausa el goal** tras 5 turnos consecutivos
(`"judge API unreachable 5 turns in a row"` — el modo de fallo ya registrado en
goals anteriores de esta misma máquina).

**Fix.** El juez se enruta al **pool de CPU** (`:8082`, 4 slots, 0 MB de
VRAM), no al master de GPU: así nunca se encola detrás de un turno largo del
GPU y responde en segundos. Verificado: el juez 3B devuelve JSON válido
(`verdict: "continue"`) en **5,5 s**.

### C3 — El master de GPU sirve un solo slot: bloqueo head-of-line

`--parallel 1` en `llama-server` (el master de GPU) mientras el worker de CPU
usa `--parallel 4`. Consecuencia medida: un turno de 300 s **bloqueó** todas
las peticiones posteriores (juez, CLI, otras sesiones) — durante la auditoría,
cuatro sondas successive quedaron encoladas 5 minutos cada una.

**Mitigaciones.** (a) el juez ya no depende del master de GPU; (b) el deadline
de turno acota la ventana de bloqueo; (c) el guard acotado impide que un
modelo que no coopera ocupe el slot durante minutos.

### C4 — La escala (300 páginas) exige un script generador

El modelo intentó `mkdir` + `echo` por capítulo: 300 páginas no caben en un
turno ni en 20 turnos de contexto. La receta `recipe_stateful_long_form_authoring`
ya instruye «chain consecutive tool calls or execute an automated generation
script», y el prompt de Synap la entrega en Zona 2 (verificado). El camino
correcto es: **escribir un script generador y ejecutarlo** (`python3
generar_libro.py`), no escribir el libro a mano.

---

## 3. Fixes aplicados

| # | Capa | Fix | Archivo |
| :--- | :--- | :--- | :--- |
| F1 | Synap | Anti-stall activo también para clientes externos, **acotado a 2 correcciones por turno** | `src/gateway/server.py` (`MAX_STALL_GUARDS`) |
| F2 | Hermes | Juez del goal enrutado al worker de CPU (alcanzable, JSON válido, fuera del camino crítico de la GPU) | `scripts/setup_hermes_synap_provider.py` (`wire_goal_judge`) |
| F3 | Hermes | Verificación del judge contra Synap + backup + idempotencia | idem |

### Verificaciones

| Comprobación | Resultado |
| :--- | --- |
| El juez responde JSON parseable | ✅ `{verdict: "continue", reason: "Falta completar 14 capitulos…"}` en 5,5 s (3B en CPU) |
| El prompt del goal lleva el catálogo de herramientas del cliente | ✅ `[AVAILABLE TOOLS]` con el esquema de `terminal` |
| El prompt del goal lleva la receta de autoría larga | ✅ `recipe_stateful_long_form_authoring` en Zona 2 |
| El aislamiento de universos funcionó | ✅ 13 universos `univ-hermes-gwk-*`, `univ-default` sin contaminar |

---

## 4. Verificación en vivo

### 4.1 El turno del goal converge

`scripts/staff_audit_goal_convergence.py` reproduce el turno tal como Hermes lo
hace (streaming + herramienta externa `terminal` + cabecera de afinidad) y exige,
a la vez, que el modelo invoque herramientas sin preguntar al usuario y que el
juez devuelva JSON parseable.

| Medición | Resultado |
| :--- | ---: |
| Tool-calls reenviadas al cliente | **1** (`terminal` → `mkdir -p ~/Documents/Algebra_Lineal1 && touch …/esquema_libro.md`) |
| ¿Preguntó al usuario? | **no** |
| TTFT | **58,9 ms** (segunda medición: 224,8 ms) |
| Duración del turno | 6,6 s |
| Juez (worker CPU 3B) | JSON válido `{"verdict": "continue", …}` en **6,7 s** |

El razonamiento del propio modelo confirma que la receta procedimental actúa:
*«puedo generar un esquema básico para el libro y luego **ejecutar un script
que genere automáticamente el contenido**»*.

**Trampa metodológica detectada:** con `max_tokens` reducidos (200-300) el
modelo se corta **antes** de emitir la tool-call y el turno parece estancarse
(300 s y cero llamadas). Con el presupuesto real de Hermes (`max_tokens:
1024+`) emite la llamada en 6,6 s. Un probe con presupuesto recortado falsifica
el diagnóstico.

### 4.2 La pila completa responde

Ejecución real de Hermes con el perfil `synap` (una sola consulta, herramientas
activas):

```
$ HERMES_PROFILE=synap hermes -z "Ejecuta el comando 'echo HOLA_DESDE_HERMES'
    en el terminal y responde solo con el texto que imprima ese comando." --yolo
HOLA_DESDE_HERMES
```

7,59 s de extremo a extremo: Hermes → Synap (Qwen 14B) → tool-call `terminal`
reenviada → Hermes ejecuta → observación → respuesta final sin prosa añadida.

### 4.3 El juez debe apuntar al worker, no al gateway

El juez se enruta a `:8082` (worker de CPU) y **no** al gateway de Synap: el
gateway inyecta el prompt cognitivo (Zonas 1-4) y el modelo responde como
*agente* («Vamos a crear el directorio…») en lugar de juzgar. Medido: juez vía
gateway → JSON inválido; juez vía worker → JSON válido en 6,7 s. La misma
razón lleva el juez al worker: no compite por el único slot del master de GPU
(`--parallel 1`), donde una medición dio **187 s** frente a **5,0 s** en CPU.

### 4.4 Regresión cubierta

`tests/test_react_loop.py::test_anti_stall_guard_continues_an_external_orchestrator`:
con un turno que estalla («¿Deseas que continue…?»), el guard debe **continuar**
y reenviar la tool-call al cliente, sin ejecutarla en el registro local.
