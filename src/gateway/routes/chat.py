"""Chat and ReAct route group: OpenAI chat, goal streaming and model listing."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import threading
import time
import uuid
from datetime import datetime
from typing import Any, AsyncGenerator

from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse

from gateway.react import (
    detect_deep_exploration,
    resolve_max_tool_iterations,
    strip_deep_directive,
)
from gateway.routing import DEFAULT_UNIVERSE, EXTERNAL_UNIVERSE_PREFIX, derive_universe
from gateway.session_manager import SessionManager
from gateway.server import ChatCompletionRequest, GoalRequest
from inference import config as inference_config
from mcp.guardrails import OutputConstraints
from mcp.registry import default_registry
from reasoning.goal_orchestrator import (
    DEFAULT_MASTER_URL,
    DEFAULT_WORKER_URL,
    GoalOrchestrator,
    GoalProgressSnapshot,
    SemanticSanityError,
)

logger = logging.getLogger("synap.gateway")


def _resolve_user_identity(requested_name: str | None) -> tuple[str, str, bool]:
    """Resolve a request identity to ``(name, user_id, anonymous)``.

    The explicit request identity wins; otherwise the deployment default
    (``SYNAP_DEFAULT_USER_NAME``) applies. An empty result is anonymous,
    which suppresses recognition and user-state writes instead of inventing
    a person.
    """
    name = (requested_name or inference_config.DEFAULT_USER_NAME).strip()
    if not name:
        return "", "anonymous", True
    return name, name.lower().replace(" ", "_"), False


def register_chat_routes(app: FastAPI, session_manager: SessionManager) -> None:
    """Register the chat and ReAct endpoints on ``app``.

    The routes are the verbatim handlers that used to live in
    ``gateway/server.py``. Their helpers are imported here, at registration
    time, because ``gateway.server`` defines them after importing this module.
    """
    from gateway.server import (
        DEFAULT_MODEL_NAME,
        MAX_REACT_TURN_SECONDS,
        MAX_TURN_TIMEOUT_SECONDS,
        MIN_TURN_TIMEOUT_SECONDS,
        _GROUNDER,
        _NIGHT_OR_STATE_RE,
        _USER_LEARNING,
        _build_dream_awareness_block,
        _build_mcts_planner,
        _enrich_with_ocr_if_needed,
        _react_stream,
        _sync_incoming_history,
    )

    @app.post("/api/goal")
    async def run_goal_stream(request: GoalRequest) -> StreamingResponse:
        """Stream autonomous goal execution progress via Server-Sent Events (SSE)."""
        orchestrator = GoalOrchestrator(
            master_url=request.master_url or DEFAULT_MASTER_URL,
            worker_url=request.worker_url or DEFAULT_WORKER_URL,
            # A chapter that fails on every endpoint is explored in parallel
            # branches instead of being given up.
            mcts_planner=_build_mcts_planner(session_manager.session()),
        )

        try:
            plan = orchestrator.decompose(request.objective)
        except SemanticSanityError as exc:
            raise HTTPException(
                status_code=422,
                detail={"error": "SemanticSanityError", "message": str(exc)},
            ) from exc
        event_queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
        loop = asyncio.get_running_loop()

        def safe_put(item: dict[str, Any] | None) -> None:
            if not loop.is_closed():
                loop.call_soon_threadsafe(event_queue.put_nowait, item)

        def on_progress(snapshot_or_task: Any, *args: Any) -> None:
            if isinstance(snapshot_or_task, GoalProgressSnapshot):
                data = {
                    "type": "snapshot",
                    "plan": {
                        "objective": plan.objective,
                        "topic": plan.topic,
                        "target_dir": plan.target_dir,
                        "min_total_files": plan.min_total_files,
                        "min_total_words": plan.min_total_words,
                        "estimated_pages": plan.estimated_pages,
                        "tasks": [
                            {
                                "task_id": t.task_id,
                                "title": t.title,
                                "filename": t.filename,
                                "min_words": t.min_words,
                                "status": t.status,
                                "words_written": t.words_written,
                                "assigned_worker": t.assigned_worker,
                            }
                            for t in plan.tasks
                        ],
                    },
                    "completed_tasks": snapshot_or_task.completed_tasks,
                    "total_tasks": snapshot_or_task.total_tasks,
                    "percent_complete": round(
                        (snapshot_or_task.completed_tasks / max(1, snapshot_or_task.total_tasks)) * 100.0,
                        1,
                    ),
                    "total_words_written": snapshot_or_task.total_words_written,
                    "total_tokens_consumed": snapshot_or_task.total_tokens_consumed,
                    "current_speed_tok_s": snapshot_or_task.current_speed_tok_s,
                    "latest_event": snapshot_or_task.latest_event,
                    "gpu_tasks_absorbed": getattr(snapshot_or_task, "gpu_tasks_absorbed", 0),
                    "cpu_tasks_absorbed": getattr(snapshot_or_task, "cpu_tasks_absorbed", 0),
                    "effective_speedup_ratio": getattr(snapshot_or_task, "effective_speedup_ratio", 1.0),
                    "prefix_cache_hit_rate": getattr(snapshot_or_task, "prefix_cache_hit_rate", 0.0),
                    "worker_slots": [
                        {
                            "slot_id": s.slot_id,
                            "name": s.name,
                            "state": s.state,
                            "current_task": s.current_task,
                            "tokens_processed": s.tokens_processed,
                            "speed_tok_s": s.speed_tok_s,
                        }
                        for s in snapshot_or_task.worker_slots
                    ],
                }
                safe_put(data)

        def worker_runner() -> None:
            try:
                res = orchestrator.execute(
                    plan, progress_callback=on_progress, cancel_event=cancel_event
                )
                if res.success and plan.target_dir:
                    try:
                        from workspace.indexer import default_workspace_indexer

                        default_workspace_indexer.index_workspace(plan.target_dir)
                    except Exception:
                        pass
                    # Post-mortem: the goal that just succeeded is a completed
                    # trajectory, so its lessons are consolidated into the
                    # procedural memory of the engine.
                    try:
                        from reasoning.post_mortem_consolidator import (
                            PostMortemConsolidator,
                        )

                        consolidator = PostMortemConsolidator(
                            session=session_manager.session()
                        )
                        report = asyncio.run(
                            consolidator.consolidate(
                                universe_id=session_manager.session().universe_id
                            )
                        )
                        logger.info(
                            "post-mortem consolidated %d experiences of the goal",
                            report.count,
                        )
                    except Exception as exc:  # noqa: BLE001 - the goal is already done
                        logger.warning(
                            "the post-mortem consolidation of the goal failed: %s", exc
                        )
                complete_data = {
                    "type": "complete",
                    "success": res.success,
                    "total_words": res.verification.total_words,
                    "total_bytes": res.verification.total_bytes,
                    "estimated_pages": res.verification.estimated_pages,
                    "elapsed_sec": round(res.elapsed_sec, 1),
                    "tasks_completed": res.tasks_completed,
                    "total_tokens": res.total_tokens,
                    "verification": {
                        "passed": res.verification.passed,
                        "files_checked": res.verification.files_checked,
                        "files_present": res.verification.files_present,
                        "empty_files": res.verification.empty_files,
                        "under_length_files": res.verification.under_length_files,
                        "details": res.verification.details,
                    },
                }
                safe_put(complete_data)
            except Exception as exc:
                safe_put({"type": "error", "error": str(exc)})
            finally:
                safe_put(None)

        cancel_event = threading.Event()
        goal_thread = threading.Thread(target=worker_runner, daemon=True)
        session_manager.track_goal_worker(goal_thread, cancel_event)
        goal_thread.start()

        async def sse_generator() -> AsyncGenerator[str, None]:
            init_data = {
                "type": "plan",
                "plan": {
                    "objective": plan.objective,
                    "topic": plan.topic,
                    "target_dir": plan.target_dir,
                    "min_total_files": plan.min_total_files,
                    "min_total_words": plan.min_total_words,
                    "estimated_pages": plan.estimated_pages,
                    "tasks": [
                        {
                            "task_id": t.task_id,
                            "title": t.title,
                            "filename": t.filename,
                            "min_words": t.min_words,
                            "status": t.status,
                        }
                        for t in plan.tasks
                    ],
                },
            }
            yield f"data: {json.dumps(init_data)}\n\n"

            while True:
                item = await event_queue.get()
                if item is None:
                    break
                yield f"data: {json.dumps(item)}\n\n"

        return StreamingResponse(
            sse_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @app.get("/v1/models")
    async def list_models() -> dict[str, Any]:
        created = int(time.time())
        active_model = os.getenv(
            "SYNAP_MODEL", "models/Qwen2.5-14B-Instruct-Q4_K_M.gguf"
        )
        return {
            "object": "list",
            "data": [
                {
                    "id": DEFAULT_MODEL_NAME,
                    "object": "model",
                    "created": created,
                    "owned_by": "synap",
                    "permission": [],
                },
                {
                    "id": active_model,
                    "object": "model",
                    "created": created,
                    "owned_by": "synap",
                    "permission": [],
                },
            ],
        }

    @app.post("/v1/chat/completions")
    async def chat_completions(
        request: ChatCompletionRequest,
        x_synap_universe: str | None = Header(default=None),
        x_synap_turn_timeout: str | None = Header(default=None),
        x_synap_user_name: str | None = Header(default=None),
    ) -> Any:
        loop = getattr(app.state, "dream_loop", None)
        if loop is not None:
            loop.record_activity()

        if not request.messages:
            raise HTTPException(status_code=400, detail="messages list cannot be empty")

        # Resolve the target universe. An external client that identifies its
        # conversation (session-affinity header or ``user`` field) gets its own
        # isolated universe; a bare identifier is sanitised into a slug.
        target_universe = derive_universe(
            x_synap_universe or request.user or DEFAULT_UNIVERSE
        )
        session = session_manager.get_or_create(target_universe)

        # Extract the latest user message.
        last_user_msg = ""
        for msg in reversed(request.messages):
            if msg.role.lower() == "user":
                last_user_msg = msg.content
                break

        if not last_user_msg:
            raise HTTPException(status_code=400, detail="no user message found in request")

        last_user_msg = await _enrich_with_ocr_if_needed(last_user_msg)

        active_user_name, active_user_id, anonymous = _resolve_user_identity(x_synap_user_name)

        # Camera recognition is only written for an explicit request identity:
        # an anonymous turn must never invent a person.
        if x_synap_user_name and x_synap_user_name.strip():
            clean_user = x_synap_user_name.strip()
            last_user_msg = f"[PERCEPCIÓN VISUAL: Usuario identificado frente a cámara: {clean_user}]\n{last_user_msg}"
            try:
                session.graph.record_user_recognition(
                    user_id=clean_user.lower().replace(" ", "_"),
                    universe_id=target_universe,
                )
            except Exception:
                pass

        if not anonymous:
            # 1. Process and persist any behavioral feedback / mandates given by the user
            _USER_LEARNING.process_and_persist(
                last_user_msg,
                user_id=active_user_id,
                user_name=active_user_name,
                session=session,
            )

            # 2. Inject active user behavioral mandates if present
            user_directives = _USER_LEARNING.get_user_directives_prompt(active_user_id, session)
            if user_directives:
                last_user_msg = f"{user_directives}\n{last_user_msg}"

        # 3. Inject nocturnal self-awareness if user asks about the night, greetings or state
        if _NIGHT_OR_STATE_RE.search(last_user_msg):
            dream_block = _build_dream_awareness_block(app.state)
            if dream_block:
                last_user_msg = f"{dream_block}\n{last_user_msg}"

        # 4. Inject live temporal ground-truth anchor
        now_dt = datetime.now()
        date_str = now_dt.strftime("%A %d de %B de %Y")
        time_str = now_dt.strftime("%H:%M")
        temporal_anchor = (
            f"[ANCLAJE TEMPORAL: Hoy es {date_str}, {time_str} ART (Buenos Aires, Argentina). "
            f"Fecha de ejecución real del sistema: {now_dt.strftime('%Y-%m-%d')}. "
            f"El año actual es {now_dt.year}. Cualquier referencia a {now_dt.year} es el PRESENTE ABSOLUTO, NO es el futuro. "
            f"Tus datos, herramientas y análisis operan en tiempo real sobre esta fecha.]"
        )
        last_user_msg = f"{temporal_anchor}\n{last_user_msg}"

        # Deep exploration: the '/think:deep' directive (or the explicit flag)
        # asks the turn to branch instead of retrying linearly. The directive
        # never reaches the model: it is consumed here.
        deep_exploration = bool(request.deep_exploration) or detect_deep_exploration(
            last_user_msg
        )
        if deep_exploration:
            last_user_msg = strip_deep_directive(last_user_msg)

        # Sync any preceding history that is not yet in the rolling buffer.
        if len(request.messages) > 1:
            _sync_incoming_history(session, request.messages[:-1], target_universe)

        prepared = session.prepare_turn(last_user_msg, target_universe)
        completion_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        created_time = int(time.time())
        model_name = request.model or DEFAULT_MODEL_NAME
        # A negative budget means "unbounded": the server stops on the model's
        # end-of-sequence token instead of a token limit.
        max_tokens = request.max_tokens if request.max_tokens < 0 else min(request.max_tokens, 32768)
        # The model is told which tools exist so it can request them. The
        # catalogue is bounded to the capabilities this turn asks for: it is
        # part of the prompt prefix and advertising all sixteen tools on every
        # turn dilutes the instruction. A request that brings its own tools
        # (external orchestrator) keeps them untouched.
        tool_schemas = request.tools or default_registry.select_tools(last_user_msg)
        # The ReAct budget is dynamic per request (repository audits need more
        # rounds) but always clamped by the hard safety ceiling.
        max_iterations = resolve_max_tool_iterations(request.max_tool_iterations)
        # The output rules of the universe are merged with the ones declared
        # in this request: the request adds to the session rules.
        universe_constraints = session_manager.get_output_constraints(target_universe)
        request_constraints = OutputConstraints.from_mapping(
            request.output_constraints.model_dump() if request.output_constraints else None
        )
        output_constraints = universe_constraints.merged(request_constraints)
        # Epistemic grounding: the dotted stdlib references of the question are
        # verified with introspection. A fictional API produces a priority
        # directive for the model and a no-fabrication rule for the answer.
        # An external orchestrator (Hermes or any OpenAI-compatible agent)
        # owns its own tools and its own budget: the gateway only forwards the
        # calls and never hijacks the turn.
        external_orchestration = bool(request.tools) or target_universe.startswith(
            EXTERNAL_UNIVERSE_PREFIX
        )
        turn_timeout = MAX_REACT_TURN_SECONDS
        raw_timeout = x_synap_turn_timeout.strip() if x_synap_turn_timeout else ""
        if raw_timeout:
            try:
                requested = float(raw_timeout)
            except ValueError:
                requested = MAX_REACT_TURN_SECONDS
            turn_timeout = max(
                MIN_TURN_TIMEOUT_SECONDS,
                min(MAX_TURN_TIMEOUT_SECONDS, requested),
            )
        grounding_directive = ""
        grounding_findings = _GROUNDER.fictitious(last_user_msg)
        if grounding_findings:
            grounding_directive = _GROUNDER.build_directive(grounding_findings)
            output_constraints = output_constraints.merged(
                OutputConstraints(
                    fictitious_symbols=tuple(
                        finding.qualified for finding in grounding_findings
                    ),
                    verify_stdlib_symbols=True,
                )
            )

        if request.stream:
            async def sse_stream() -> AsyncGenerator[str, None]:
                initial_chunk = {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created_time,
                    "model": model_name,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"role": "assistant", "content": ""},
                            "finish_reason": None,
                        }
                    ],
                    "synap": {
                        "universe_id": target_universe,
                        "warnings": prepared.warnings,
                        "zone_counts": prepared.zone_counts,
                        "fast_path_ms": round(prepared.fast_path_ms, 3),
                    },
                }
                yield f"data: {json.dumps(initial_chunk)}\n\n"

                async for frame in _react_stream(
                    session,
                    prepared,
                    target_universe,
                    model_name,
                    completion_id,
                    created_time,
                    max_tokens,
                    request.temperature,
                    tool_schemas,
                    max_iterations,
                    output_constraints,
                    grounding_directive,
                    external_orchestration,
                    turn_timeout,
                    deep_exploration,
                ):
                    yield frame

                metrics = session.client.last_metrics
                finish_reason = metrics.finish_reason if metrics else "stop"
                final_chunk = {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created_time,
                    "model": model_name,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {},
                            "finish_reason": finish_reason,
                        }
                    ],
                    "synap": {
                        "universe_id": target_universe,
                        "ttft_ms": round(metrics.ttft_ms, 2) if metrics else 0.0,
                        "tokens_per_sec": (
                            round(metrics.tokens_per_sec, 2) if metrics else 0.0
                        ),
                        "total_tokens": metrics.total_tokens if metrics else 0,
                        "prefix_cached": metrics.prefix_cached if metrics else False,
                        "finish_reason": finish_reason,
                        "unbounded": max_tokens < 0,
                        "zone_counts": prepared.zone_counts,
                        "fast_path_ms": round(prepared.fast_path_ms, 3),
                    },
                }
                yield f"data: {json.dumps(final_chunk)}\n\n"
                yield "data: [DONE]\n\n"

            return StreamingResponse(sse_stream(), media_type="text/event-stream")

        # Non-streaming mode: the ReAct loop runs identically, the frames are
        # collected and the tool telemetry is returned in the response.
        collected_chunks: list[str] = []
        tool_events: list[dict[str, Any]] = []
        forwarded_calls: list[dict[str, Any]] = []
        async for frame in _react_stream(
            session,
            prepared,
            target_universe,
            model_name,
            completion_id,
            created_time,
            max_tokens,
            request.temperature,
            tool_schemas,
            max_iterations,
            output_constraints,
            grounding_directive,
            external_orchestration,
            turn_timeout,
            deep_exploration,
        ):
            payload = frame[len("data: ") :].strip()
            try:
                event = json.loads(payload)
            except json.JSONDecodeError:
                continue
            if event.get("type"):
                tool_events.append(event)
                continue
            choices = event.get("choices") or []
            if choices:
                delta = choices[0].get("delta", {}) or {}
                if delta.get("reset") is True:
                    # A reset frame drops the text streamed so far.
                    collected_chunks.clear()
                    continue
                content = delta.get("content")
                if content:
                    collected_chunks.append(str(content))
                forwarded = delta.get("tool_calls")
                if isinstance(forwarded, list):
                    forwarded_calls.extend(
                        call for call in forwarded if isinstance(call, dict)
                    )

        full_content = "".join(collected_chunks)
        metrics = session.client.last_metrics
        completion_tokens = metrics.total_tokens if metrics else len(full_content.split())
        prompt_tokens = int(prepared.zone_counts.get("total_tokens", 0))
        finish_reason = metrics.finish_reason if metrics else "stop"
        message: dict[str, Any] = {"role": "assistant", "content": full_content}
        if forwarded_calls:
            # The client owns the tools: the calls travel back untouched.
            message["tool_calls"] = forwarded_calls
            message["content"] = full_content or None
            finish_reason = "tool_calls"

        response_body = {
            "id": completion_id,
            "object": "chat.completion",
            "created": created_time,
            "model": model_name,
            "choices": [
                {
                    "index": 0,
                    "message": message,
                    "finish_reason": finish_reason,
                }
            ],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
            "synap": {
                "universe_id": target_universe,
                "warnings": prepared.warnings,
                "ttft_ms": round(metrics.ttft_ms, 2) if metrics else 0.0,
                "tokens_per_sec": (
                    round(metrics.tokens_per_sec, 2) if metrics else 0.0
                ),
                "prefix_cached": metrics.prefix_cached if metrics else False,
                "finish_reason": finish_reason,
                "unbounded": max_tokens < 0,
                "tool_events": tool_events,
            },
        }
        return JSONResponse(content=response_body)
