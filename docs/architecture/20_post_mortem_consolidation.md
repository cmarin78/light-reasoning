# Consolidación Post-Mortem: de la trayectoria a la heurística

Estado: **Implementado** (`src/reasoning/post_mortem_consolidator.py`,
`src/storage/procedural_memory.py`, `src/storage/kuzu_graph.py`,
`src/core/session.py`, `src/inference/context_assembler.py`, `src/cli/main.py`,
`src/gateway/server.py`).

Una sesión que termina es una **trayectoria**. Este módulo la relee, extrae lo
que se aprendió y lo convierte en **heurísticas procedimentales** reutilizables:
la memoria que hace que el siguiente turno no vuelva a tropezar con lo que ya
se resolvió.

---

## 1. El módulo (`src/reasoning/post_mortem_consolidator.py`)

### 1.1 Extracción determinista

La extracción no depende de la red: siempre funciona y siempre es la misma
para la misma trayectoria.

| Señal | Detección | Heurística resultante |
| :--- | :--- | :--- |
| **Error rectificado** | Una llamada `TOOL` con `status != success` seguida de una llamada correcta de la **misma** herramienta | `trigger`: «cuando la herramienta X falla y hay que reintentarla»; `avoid`: el error extraído de la observación; `action`: reintentar con los argumentos corregidos (confianza 0.65) |
| **Patrón de éxito** | Una racha de llamadas `TOOL` con `status == success` | `trigger`/`action`: la secuencia ordenada `a -> b -> c` (confianza 0.55) |
| **Corrección del usuario** | Un turno `USER` con marcadores de corrección (*«no, en realidad…»*, *«usa…»*, *«actually…»*, *«the path is…»*) | `trigger`/`action`: la corrección literal del usuario (confianza 0.80) |

La corrección del usuario es la señal de mayor peso: es la única fuente que
viene de quien sabe.

### 1.2 Síntesis asíncrona en el pool de CPU

La síntesis de las lecciones la hace el **pool de CPU** (`:8082`, Qwen 2.5 3B)
con una llamada **asíncrona** (`asyncio.wait_for` + `asyncio.to_thread`) a
**0 MiB de VRAM de GPU**. El contrato de salida es JSON:

```json
{"heuristics": [{"trigger": "...", "lesson": "...", "avoid": "...",
                 "action": "...", "confidence": 0.9}]}
```

Si el pool está caído o responde algo ilegible, **no se inventa ninguna
lección**: la extracción determinista es el suelo, y la síntesis solo refina lo
que ya estaba ahí (subiendo la confianza y la redacción).

### 1.3 Contrato de la heurística

```python
{"trigger": str, "lesson": str, "avoid": str, "action": str, "confidence": float}
```

---

## 2. Persistencia e indexación

### 2.1 KùzuDB (`ProceduralHeuristic`)

| Campo | Contenido |
| :--- | :--- |
| `id` | `heur:<sha256(trigger\|lesson\|action)[:16]>` — la identidad **es** el contenido: la misma lección aprendida dos veces es la misma heurística. |
| `trigger` / `lesson` / `avoid` / `action` | Las cuatro caras de la experiencia. |
| `confidence` | Cuán firme es la lección (`[0, 1]`). |
| `universe_id` / `source` | Procedencia (`post-mortem`). |
| `usage_count` | Cuántos turnos la han recibido. |

Operaciones en `KuzuGraphEngine`: `upsert_procedural_heuristic`,
`fetch_procedural_heuristics`, `get_procedural_heuristic`,
`mark_procedural_heuristic_used`.

### 2.2 Índice semántico (USearch HNSW)

`ProceduralMemoryEngine` mantiene **su propio** índice HNSW (384 dimensiones,
índice de conceptos aparte): el de los conceptos responde *«qué sé»*, este
responde *«qué funcionó la última vez que pasó esto»*.

- `store_heuristic(...)` escribe en KùzuDB **y** añade el embedding
  (`LocalHashEmbedder` por defecto) al índice.
- `retrieve_experiences(query)` embebe la consulta, busca en el HNSW y filtra
  por similitud (≥ 0.25) y confianza (≥ 0.35). Con el embedder de producción,
  una pregunta relacionado puntúa ~0.58-0.75 y una no relacionada ~0.07.
- El índice se persiste en `<db>.usearch.heuristics` al cerrar la sesión.

---

## 3. Inyección pre-turno (grounding proactivo)

`ChatSession.prepare_turn` recupera las experiencias que coinciden con la
pregunta y las pasa al ensamblador, que las renderiza en la **Zona 2** (sin
alterar el orden de las zonas ni el presupuesto de 32k):

```
### 🧠 CONSOLIDATED EXPERIENCE (PROCEDURAL MEMORY)
[EXPERIENCIA PREVIA CONSOLIDADA: En situaciones similares anteriores, la accion
«reintentar el workspace_query sin reindexar antes» fallo; se recomienda
«reindexar el workspace con workspace_index y volver a consultar».
Leccion: el indice del workspace estaba obsoleto. Confianza: 0.90.]
```

La directiva declara **qué falló**, **qué hacer en su lugar** y **cuánto
confía el motor en la lección**, para que el modelo la pese antes de actuar.

---

## 4. Integración

| Punto | Comportamiento |
| :--- | :--- |
| `POST /api/reflect` (gateway) | Consolida la trayectoria de un universo bajo demanda y devuelve el informe. |
| `GET /api/experiences` (gateway) | Lista las heurísticas almacenadas o las que coinciden con una consulta. |
| `/reflect` (`synap chat`) | Fuerza la reflexión y la consolidación. En modo gateway llama a `/api/reflect`; en modo local consolida la sesión en el proceso. |
| `/exit` y `/quit` | La sesión que termina **es** una trayectoria: se consolida antes de cerrar. |
| `/goal` exitoso (gateway) | El goal ya terminado se consolida en el hilo del worker, sin bloquear el stream. |

---

## 5. Verificación

`tests/test_post_mortem_consolidator.py` (12 pruebas) cubre:

1. **Extracción**: error rectificado (con el error extraído de la
   observación), patrón de éxito (con la secuencia ordenada) y corrección del
   usuario; una sesión limpia no produce ninguna heurística.
2. **Síntesis**: el pool refina las lecciones; un pool inalcanzable deja la
   extracción determinista como resultado completo (cero lecciones inventadas);
   una síntesis ilegible se descarta.
3. **Persistencia y similitud**: la heurística llega a KùzuDB y se recupera
   por similitud semántica (0.58+ con el embedder de producción); una pregunta
   sin solapamiento no la arrastra.
4. **Inyección**: la directiva llega al prompt del turno siguiente y declara
   el fallo, la recomendación y la confianza.

Gates: `mypy --strict src/ tests/` sin errores y `pytest -q` con 338 pruebas
verdes.

### Verificación en vivo

Con el gateway, el pool de CPU y el master reales: un turno que usó
`host_cli` produjo 6 eventos; la consolidación sintetizó 1 heurística en 12.3 s
(`synthesized: true`), la guardó en KùzuDB (`heur:58cd96c7a1fa0468`) y la
recuperación por similitud la devolvió con 0.75 de puntuación para la consulta
«listar el directorio tmp con host_cli».
