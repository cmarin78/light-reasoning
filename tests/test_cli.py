#!/usr/bin/env python3
"""Tests for the Synap command line interface.

Run with ``python tests/test_cli.py`` (no test runner required) or with
``pytest tests/test_cli.py``.
"""

from __future__ import annotations

import io
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Callable, Any

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from rich.console import Console  # noqa: E402
from typer.testing import CliRunner  # noqa: E402

from cli.chat_session import ChatSession, LocalHashEmbedder  # noqa: E402
from cli.display import (
    render_metrics,
    render_tool_call_result,
    render_tool_call_start,
    render_warning_banner,
)  # noqa: E402
from cli.main import app  # noqa: E402
from inference.client import InferenceMetrics  # noqa: E402

_FAILURES: list[str] = []
runner = CliRunner()


def check(condition: bool, message: str) -> None:
    """Assert a check; failures surface both in pytest and in script mode."""
    if not condition:
        raise AssertionError(message)


def _paths(workdir: str) -> dict[str, str]:
    return {
        "db": os.path.join(workdir, "graph"),
        "wal": os.path.join(workdir, "wal.duckdb"),
    }


def _console_text(console: Any) -> str:
    """Return the text captured by a Rich test console."""
    buffer = getattr(console, "file", None)
    if buffer is None or not hasattr(buffer, "getvalue"):
        return ""
    return str(buffer.getvalue())


def test_cli_chat_single_turn(workdir: str) -> None:
    """A single simulated turn must stream a reply and print the telemetry."""
    paths = _paths(workdir)
    result = runner.invoke(
        app,
        [
            "chat",
            "-m",
            "How does the spreading activation traverse the graph?",
            "--simulated",
            "--universe-id",
            "univ-cli",
            "--db-path",
            paths["db"],
            "--wal-path",
            paths["wal"],
        ],
    )
    check(result.exit_code == 0, f"chat exited with {result.exit_code}: {result.output}")
    check("SYNAP" in result.output.upper(), "the banner must be rendered")
    check("TTFT:" in result.output, "the telemetry badge must be printed")
    check("tok/s" in result.output, "the telemetry badge must report the speed")
    check("Universe: univ-cli" in result.output, "the badge must name the universe")


def test_cli_session_list_and_fork(workdir: str) -> None:
    """`session list` must show the universe and `session fork` must branch it."""
    paths = _paths(workdir)
    chat = runner.invoke(
        app,
        [
            "chat",
            "-m",
            "seed the graph",
            "--simulated",
            "--universe-id",
            "univ-cli",
            "--db-path",
            paths["db"],
            "--wal-path",
            paths["wal"],
        ],
    )
    check(chat.exit_code == 0, f"chat exited with {chat.exit_code}: {chat.output}")

    listed = runner.invoke(app, ["session", "list", "--db-path", paths["db"], "--wal-path", paths["wal"]])
    check(listed.exit_code == 0, f"session list exited with {listed.exit_code}")
    check("univ-cli" in listed.output, "session list must show the universe")
    check("Parent" in listed.output, "session list must show the lineage column")

    forked = runner.invoke(
        app,
        [
            "session",
            "fork",
            "univ-cli",
            "univ-cli-child",
            "--db-path",
            paths["db"],
            "--wal-path",
            paths["wal"],
        ],
    )
    check(forked.exit_code == 0, f"session fork exited with {forked.exit_code}: {forked.output}")
    check("univ-cli-child" in forked.output, "the fork must report the child universe")

    relisted = runner.invoke(app, ["session", "list", "--db-path", paths["db"], "--wal-path", paths["wal"]])
    check("univ-cli-child" in relisted.output, "the child universe must be listed")
    check(
        relisted.output.count("univ-cli") >= 2,
        "the lineage must show both universes",
    )

    invalid = runner.invoke(
        app,
        ["session", "fork", "univ-missing", "univ-child", "--db-path", paths["db"], "--wal-path", paths["wal"]],
    )
    check(invalid.exit_code != 0, "forking an unknown universe must fail")


def test_cli_graph_stats_and_dead_ends(workdir: str) -> None:
    """`graph stats` and `graph dead-ends` must render their tables."""
    paths = _paths(workdir)
    result = runner.invoke(app, ["graph", "stats", "--db-path", paths["db"]])
    check(result.exit_code == 0, f"graph stats exited with {result.exit_code}")
    check("Concepts" in result.output, "graph stats must report the concept count")
    check("Correlation edges" in result.output, "graph stats must report the edge count")
    check("Active universes" in result.output, "graph stats must report the universes")
    check("Known dead ends" in result.output, "graph stats must report the dead ends")
    check(
        "Stale dead ends" in result.output,
        "graph stats must report the stale dead ends",
    )
    check(
        "Revalidated dead ends" in result.output,
        "graph stats must report the revalidated dead ends",
    )
    check(
        "Superseded dead ends" in result.output,
        "graph stats must report the superseded dead ends",
    )

    scoped = runner.invoke(
        app, ["graph", "stats", "--domain", "engineering", "--db-path", paths["db"]]
    )
    check(scoped.exit_code == 0, "the domain filter must not break the command")
    check("engineering" in scoped.output, "the domain filter must be reported")

    dead_ends = runner.invoke(app, ["graph", "dead-ends", "--db-path", paths["db"]])
    check(dead_ends.exit_code == 0, f"graph dead-ends exited with {dead_ends.exit_code}")
    check(
        "no dead ends recorded" in dead_ends.output or "Known dead ends" in dead_ends.output,
        "graph dead-ends must render either the empty state or the table",
    )

    revalidated = runner.invoke(
        app, ["graph", "revalidate", "--limit", "3", "--db-path", paths["db"]]
    )
    check(
        revalidated.exit_code == 0,
        f"graph revalidate exited with {revalidated.exit_code}: {revalidated.output}",
    )
    check(
        "Dead-end revalidation" in revalidated.output,
        "graph revalidate must render its report table",
    )
    check("Limit" in revalidated.output, "the report must honour the bounded limit")


def test_cli_server_status(workdir: str) -> None:
    """`server status` must render without a supervised server."""
    cwd = os.getcwd()
    os.chdir(workdir)
    try:
        result = runner.invoke(app, ["server", "status"])
        check(result.exit_code == 0, f"server status exited with {result.exit_code}")
        check(
            "not supervised" in result.output or "llama-server" in result.output,
            "server status must describe the server state",
        )
    finally:
        os.chdir(cwd)


def test_chat_session_lifecycle(workdir: str) -> None:
    """The session must expose statistics, fork universes and close cleanly."""
    paths = _paths(workdir)
    session = ChatSession(
        universe_id="univ-session",
        db_path=paths["db"],
        wal_path=paths["wal"],
        offline_simulation=True,
    )
    try:
        stats = session.get_session_stats()
        check(stats["universe_id"] == "univ-session", "the stats must name the universe")
        check(stats["offline_simulation"] is True, "the stats must report the simulator")
        check(stats["concepts"] == 0, "a fresh session starts without concepts")

        prepared = session.prepare_turn("hello graph")
        check(prepared.fast_path_ms < 50.0, "the fast path must stay under 50 ms")
        check(prepared.zone_counts["total_tokens"] > 0, "the context must be assembled")
        check(
            prepared.zone_counts["within_budget"] == 1,
            "the assembled context must respect the budget",
        )

        child = session.fork_universe("univ-session-child", "Child")
        check(child == "univ-session-child", "the fork must return the child id")
        lineages = session.multiverse.list_universes()
        check("univ-session-child" in lineages, "the child universe must exist")
    finally:
        session.close()


def test_display_helpers() -> None:
    """The display helpers must render the documented shapes."""
    metrics = InferenceMetrics(
        ttft_ms=640.0, tokens_per_sec=38.0, total_tokens=128, prefix_cached=True
    )
    badge = render_metrics(metrics, {"total_tokens": 52000}, "univ-001")
    check("TTFT: 640ms" in badge, "the badge must report the TTFT")
    check("Speed: 38 tok/s" in badge, "the badge must report the speed")
    check("Prefix Cache: HIT" in badge, "the badge must report the cache state")
    check("Universe: univ-001" in badge, "the badge must report the universe")

    panel = render_warning_banner(
        [
            {
                "concept_id": "concept:q2_k_on_14b",
                "origin_universe_id": "univ-001",
                "penalty_weight": 1.8,
                "rationale": "perplexity explosion",
            }
        ]
    )
    check(panel is not None, "a warning must render a panel")
    check(
        render_warning_banner([]) is None,
        "an empty warning list must not render a panel",
    )

    # Tool call rendering: ensure string, dict error, and None output do not raise
    test_console = Console(file=io.StringIO())
    render_tool_call_result("host_cli", "success", 12.5, "ok output", test_console)
    render_tool_call_result(
        "host_cli",
        "error",
        43.7,
        {"error": "Security boundary: not allowed", "status": "error"},
        test_console,
    )
    render_tool_call_result("terminal", "error", 10.0, None, test_console)
    out_rendered = _console_text(test_console)
    check("host_cli" in out_rendered, "tool name must be rendered in output")
    check("Security boundary" in out_rendered, "dict error message must be formatted cleanly")

    embedder = LocalHashEmbedder(dimensions=32)
    vector = embedder.embed("spreading activation over the graph")
    check(vector.shape == (32,), "the embedder must honour the dimensionality")
    check(
        abs(float((vector**2).sum()) - 1.0) < 1e-5,
        "the embedding must be L2 normalised",
    )
    check(
        bool((embedder.embed("spreading activation over the graph") == vector).all()),
        "the embedder must be deterministic",
    )


def test_cli_cluster_status(workdir: str) -> None:
    """`synap status` must render the cluster table without failing."""
    paths = _paths(workdir)
    result = runner.invoke(app, ["status", "--db-path", paths["db"]])
    check(result.exit_code == 0, f"synap status exited with {result.exit_code}: {result.output}")
    check("Synap Cognitive Cluster Status" in result.output, "status must display header")
    check("GPU Master Server" in result.output, "status must show GPU server")
    check("Cognitive Storage" in result.output, "status must show storage")


def test_cli_cluster_status_reports_an_existing_database_file(workdir: str) -> None:
    """An existing KùzuDB database file must be reported as present, not absent."""
    paths = _paths(workdir)
    db_file = Path(paths["db"])
    db_file.parent.mkdir(parents=True, exist_ok=True)
    db_file.write_bytes(b"kuzu-database-placeholder")
    result = runner.invoke(app, ["status", "--db-path", paths["db"]])
    check(result.exit_code == 0, f"synap status exited with {result.exit_code}: {result.output}")
    check(
        "KùzuDB: absent" not in result.output,
        "an existing database file must not be reported as absent",
    )
    check("KùzuDB: present" in result.output, "the database must be reported as present")


def test_hermes_tui_integration(tmp_path: Any = None) -> None:
    """Ensure Hermes profile provisioning and launch invocation work."""
    from unittest.mock import patch
    from cli.main import ensure_hermes_synap_profile

    # Test profile provisioning into temporary directory
    target_dir = Path(tempfile.mkdtemp(prefix="hermes_test_"))
    try:
        with patch("pathlib.Path.home", return_value=target_dir):
            cfg_file = ensure_hermes_synap_profile(
                gateway_url="http://127.0.0.1:8000",
                profile="test-synap",
            )
            check(cfg_file.is_file(), "config file must be created")
            text = cfg_file.read_text(encoding="utf-8")
            check("synap-reasoning-engine" in text, "must specify synap-reasoning-engine")
            check("http://127.0.0.1:8000/v1" in text, "must configure gateway v1 base URL")
    finally:
        shutil.rmtree(target_dir, ignore_errors=True)

    # Test CLI invocation --help
    res = runner.invoke(app, ["tui", "--help"])
    check(res.exit_code == 0, "synap tui --help must succeed")
    check("Launch the Hermes interactive TUI" in res.output, "help text must match")

    # Test launch execution delegating to subprocess.run
    with patch("shutil.which", return_value="/bin/hermes"), \
         patch("urllib.request.urlopen") as mock_url, \
         patch("subprocess.run") as mock_subproc:
        mock_url.return_value.__enter__.return_value.status = 200
        run_res = runner.invoke(app, ["tui", "--profile", "mock-profile", "--yolo"])
        check(run_res.exit_code == 0, f"tui run failed: {run_res.output}")
        check(mock_subproc.called, "subprocess.run must be called")
        call_args = mock_subproc.call_args[0][0]
        check(call_args == ["/bin/hermes", "-p", "mock-profile", "--tui", "--yolo"], "must call hermes with correct flags")


def test_omp_integration(tmp_path: Any = None) -> None:
    """Ensure Oh My Pi profile provisioning and launch invocation work."""
    from unittest.mock import patch
    from cli.main import ensure_omp_synap_profile

    target_dir = Path(tempfile.mkdtemp(prefix="omp_test_"))
    try:
        with patch("pathlib.Path.home", return_value=target_dir):
            models_file = ensure_omp_synap_profile(
                gateway_url="http://127.0.0.1:8000",
                profile="test-synap",
            )
            check(models_file.is_file(), "models.json file must be created")
            text = models_file.read_text(encoding="utf-8")
            check("synap-reasoning-engine" in text, "must specify synap-reasoning-engine")
            check("http://127.0.0.1:8000/v1" in text, "must configure gateway v1 base URL")

            cfg_file = target_dir / ".omp" / "profiles" / "test-synap" / "agent" / "config.yml"
            check(cfg_file.is_file(), "config.yml must be created")
            check("synap/synap-reasoning-engine" in cfg_file.read_text(encoding="utf-8"), "config must set default modelRole")
    finally:
        shutil.rmtree(target_dir, ignore_errors=True)

    # Test CLI invocation --help
    res = runner.invoke(app, ["omp", "--help"])
    check(res.exit_code == 0, "synap omp --help must succeed")
    check("Launch the Oh My Pi" in res.output, "help text must match")

    # Test launch execution delegating to subprocess.run
    with patch("shutil.which", return_value="/bin/omp"), \
         patch("urllib.request.urlopen") as mock_url, \
         patch("subprocess.run") as mock_subproc:
        mock_url.return_value.__enter__.return_value.status = 200
        run_res = runner.invoke(app, ["omp", "--profile", "mock-synap", "-m", "hello"])
        check(run_res.exit_code == 0, f"omp run failed: {run_res.output}")
        check(mock_subproc.called, "subprocess.run must be called")
        call_args = mock_subproc.call_args[0][0]
        check(call_args == ["/bin/omp", "--profile", "mock-synap", "-p", "hello"], "must call omp with correct flags")


def test_cli_start_stop_restart() -> None:
    """Test start, stop, and restart CLI commands."""
    from unittest.mock import patch

    # 1. Help outputs
    for cmd in ["start", "stop", "restart"]:
        res = runner.invoke(app, [cmd, "--help"])
        check(res.exit_code == 0, f"synap {cmd} --help must succeed")
        check(f"Synap cognitive services" in res.output, f"synap {cmd} --help output must match")

    # 2. Invalid target
    bad_res = runner.invoke(app, ["start", "bogus"])
    check(bad_res.exit_code == 2, "start bogus target must fail with code 2")
    check("unknown target: 'bogus'" in bad_res.output, "error message must report unknown target")

    # 3. Invocation with mocks
    with patch("cli.commands.service._server_start") as mock_srv_start, \
         patch("cli.commands.service._worker_start") as mock_wrk_start, \
         patch("cli.commands.service._gateway_start", return_value=True) as mock_gw_start, \
         patch("cli.commands.service._render_status") as mock_status, \
         patch("cli.commands.service._server_stop") as mock_srv_stop, \
         patch("cli.commands.service._worker_stop") as mock_wrk_stop, \
         patch("cli.commands.service._gateway_stop") as mock_gw_stop:

        # start gateway
        res_gw = runner.invoke(app, ["start", "gateway", "--api-port", "8005"])
        check(res_gw.exit_code == 0, f"start gateway failed: {res_gw.output}")
        check(mock_gw_start.called, "_gateway_start must be called")
        check(not mock_srv_start.called, "_server_start must NOT be called for gateway target")
        check(not mock_wrk_start.called, "_worker_start must NOT be called for gateway target")
        check(mock_status.called, "status must be called after start")

        mock_gw_start.reset_mock()
        mock_srv_start.reset_mock()
        mock_wrk_start.reset_mock()
        mock_status.reset_mock()

        # stop server
        res_stop = runner.invoke(app, ["stop", "server"])
        check(res_stop.exit_code == 0, f"stop server failed: {res_stop.output}")
        check(mock_srv_stop.called, "_server_stop must be called")
        check(not mock_gw_stop.called, "_gateway_stop must NOT be called for server target")
        check(not mock_wrk_stop.called, "_worker_stop must NOT be called for server target")

        mock_srv_stop.reset_mock()
        mock_gw_stop.reset_mock()
        mock_wrk_stop.reset_mock()

        # restart all
        res_restart = runner.invoke(app, ["restart", "all"])
        check(res_restart.exit_code == 0, f"restart all failed: {res_restart.output}")
        check(mock_gw_stop.called, "_gateway_stop must be called on restart all")
        check(mock_srv_stop.called, "_server_stop must be called on restart all")
        check(mock_wrk_stop.called, "_worker_stop must be called on restart all")
        check(mock_srv_start.called, "_server_start must be called on restart all")
        check(mock_wrk_start.called, "_worker_start must be called on restart all")
        check(mock_gw_start.called, "_gateway_start must be called on restart all")


def test_cli_slash_commands() -> None:
    """Ensure /command and /think commands execute and route properly in the REPL."""
    from unittest.mock import patch
    from cli.main import _execute_host_command, _run_gateway_repl

    buf = io.StringIO()
    console = Console(file=buf)

    # 1. Test _execute_host_command with allowlisted command
    _execute_host_command("pwd", console)
    out = buf.getvalue()
    check("host_cli" in out, "must render host_cli tool badge")
    check("$ pwd" in out, "must render command banner")

    # 2. Test _execute_host_command with blocked / invalid command
    buf_err = io.StringIO()
    console_err = Console(file=buf_err)
    _execute_host_command("rm -rf /", console_err)
    out_err = buf_err.getvalue()
    check("error" in out_err.lower(), "must render error panel for blocked command")

    # 3. Test _run_gateway_repl dispatch for /command and /think
    inputs = [
        "/command echo synap_test",
        "/think ¿cómo optimizar el grafo?",
        "/exit",
    ]
    with patch("cli.commands.chat.read_user_input", side_effect=inputs), \
         patch("cli.repl.commands._execute_host_command") as mock_exec, \
         patch("cli.commands.chat._stream_gateway_turn") as mock_stream, \
         patch("cli.commands.chat._consolidate_via_gateway"):

        _run_gateway_repl("univ-test", console, "http://127.0.0.1:8000")

        check(mock_exec.called, "_execute_host_command must be called for /command")
        check(mock_exec.call_args[0][0] == "echo synap_test", "must pass command arguments")

        check(mock_stream.called, "_stream_gateway_turn must be called for /think")
        call_kwargs = mock_stream.call_args
        check(call_kwargs[0][0] == "¿cómo optimizar el grafo?", "must pass query to turn")
        check(call_kwargs[1].get("deep_exploration") is True, "must pass deep_exploration=True")

    # 4. Test /abort exits without calling consolidation
    with patch("cli.commands.chat.read_user_input", side_effect=["/abort"]), \
         patch("cli.commands.chat._consolidate_via_gateway") as mock_consolidate:
        _run_gateway_repl("univ-test", console, "http://127.0.0.1:8000")
        check(not mock_consolidate.called, "/abort must NOT call consolidation")

    # 5. Test /purge and /reject route to gateway API
    purge_inputs = [
        "/purge",
        "/purge mutex",
        "/reject sugerir mutex entre cpu y gpu",
        "/abort",
    ]
    with patch("cli.commands.chat.read_user_input", side_effect=purge_inputs), \
         patch("cli.repl.commands._gateway_json", return_value={"removed_turns": 2, "purged_count": 1}) as mock_gw_json:
        _run_gateway_repl("univ-test", console, "http://127.0.0.1:8000")
        check(mock_gw_json.called, "_gateway_json must be called for /purge and /reject")



# -- REPL command parity ------------------------------------------------


class _ParityProcedural:
    def purge_heuristics(self, _target: str) -> int:
        return 0


class _ParityGraph:
    def fetch_curiosity_cues(self, limit: int = 20) -> list[dict[str, Any]]:
        return []


class _ParityMonitor:
    def get_active_buffer(self) -> list[Any]:
        return []


class _ParitySession:
    """The subset of ``ChatSession`` the local REPL handlers touch."""

    universe_id = "univ-test"
    server_url = "http://127.0.0.1:8081"
    last_prepared: Any = None
    procedural = _ParityProcedural()
    graph = _ParityGraph()

    def monitor_for(self, _universe: str) -> _ParityMonitor:
        return _ParityMonitor()

    def rollback_last_exchange(self, _universe: str) -> list[Any]:
        return []

    def record_dead_end(self, _reason: str, _universe: str) -> None:
        return None

    def fork_universe(self, new_id: str, _name: str) -> str:
        return new_id

    def get_session_stats(self) -> dict[str, Any]:
        return {}

    def record_turn(self, *_args: Any) -> None:
        return None


class _FakeCuriosityBackend:
    """Stand-in for both curiosity backends: no graph or gateway access."""

    def __init__(self, *_args: Any, **_kwargs: Any) -> None:
        pass

    def harvest(self) -> int:
        return 0

    def explore(self, _cue_id: str) -> dict[str, Any]:
        return {"ok": False, "error": "no pending cue"}

    def cues(self) -> list[dict[str, Any]]:
        return []


def _drive_repl(mode: str, inputs: list[str]) -> dict[str, list[Any]]:
    """Run one REPL loop with the same inputs and record its dispatch decisions."""
    from contextlib import ExitStack
    from unittest.mock import patch

    from cli.commands import chat

    dispatch_log: list[tuple[str, Any]] = []
    model_log: list[tuple[str, str, bool]] = []
    original_dispatch = chat.SlashCommandRouter.dispatch

    def recording_dispatch(router: Any, user_input: str, console: Console) -> Any:
        outcome = original_dispatch(router, user_input, console)
        dispatch_log.append((user_input, outcome))
        return outcome

    def record_gateway_turn(
        message: str,
        _universe: str,
        _console: Console,
        _gateway_url: str,
        deep_exploration: bool = False,
    ) -> None:
        model_log.append(("gateway", message, deep_exploration))

    def record_local_turn(
        _session: Any,
        message: str,
        _console: Console,
        deep_exploration: bool = False,
    ) -> None:
        model_log.append(("local", message, deep_exploration))

    console = Console(file=io.StringIO())
    with ExitStack() as stack:
        stack.enter_context(patch.object(chat, "read_user_input", side_effect=list(inputs)))
        stack.enter_context(patch.object(chat, "create_interactive_prompt_session", return_value=None))
        stack.enter_context(patch.object(chat.SlashCommandRouter, "dispatch", recording_dispatch))
        stack.enter_context(patch.object(chat, "_execute_host_command"))
        stack.enter_context(patch.object(chat, "_execute_goal_command", return_value=None))
        stack.enter_context(patch.object(chat, "GatewayCuriosityBackend", _FakeCuriosityBackend))
        stack.enter_context(patch.object(chat, "SessionCuriosityBackend", _FakeCuriosityBackend))
        if mode == "gateway":
            stack.enter_context(
                patch.object(chat, "_stream_gateway_turn", side_effect=record_gateway_turn)
            )
            stack.enter_context(patch.object(chat, "_gateway_json", return_value={}))
            stack.enter_context(
                patch("cli.repl.commands._gateway_json", return_value={})
            )
            stack.enter_context(patch.object(chat, "_consolidate_via_gateway"))
            chat._run_gateway_repl("univ-test", console, "http://127.0.0.1:8000")
        else:
            stack.enter_context(
                patch.object(chat, "_run_single_turn", side_effect=record_local_turn)
            )
            stack.enter_context(patch.object(chat, "_consolidate_session"))
            chat._run_repl(_ParitySession(), console)  # type: ignore[arg-type]
    return {"dispatch": dispatch_log, "model": model_log}


def test_both_repls_dispatch_the_same_common_command_set() -> None:
    """Every shared command must be consumed identically by both loops."""
    from cli.commands.chat import CommandOutcome

    common = [
        "/help",
        "/clear",
        "/command echo hi",
        "/think question",
        "/think:deep deep question",
        "/purge",
        "/purge topic",
        "/reject reason",
        "/curiosity",
        "/curiosity harvest",
        "/curiosity explore cue-1",
        "/stats",
        "/reflect",
        "/goal objective",
        "/fork univ-next",
        "hello model",
        "/exit",
    ]
    gateway = _drive_repl("gateway", common)["dispatch"]
    local = _drive_repl("local", common)["dispatch"]
    check(gateway == local, f"both REPLs must dispatch the same commands:\n{gateway}\n{local}")

    for terminator in ("/exit", "/quit", "/exit --drop", "/quit --drop", "/abort"):
        gateway = _drive_repl("gateway", [terminator])["dispatch"]
        local = _drive_repl("local", [terminator])["dispatch"]
        check(gateway == local, f"{terminator} must leave both REPLs the same way")
        check(gateway == [(terminator, CommandOutcome.EXIT)], f"{terminator}: {gateway}")


def test_think_deep_runs_deep_exploration_in_both_repls() -> None:
    """`/think:deep` is advertised, so both loops must strip it and run deep."""
    for mode in ("gateway", "local"):
        result = _drive_repl(mode, ["/think:deep deep question", "/exit"])
        check(
            result["model"] == [(mode, "deep question", True)],
            f"{mode}: /think:deep must run one deep turn with the stripped query: {result['model']}",
        )


def test_mode_specific_commands_are_the_only_divergence() -> None:
    """The documented gateway-only and local-only commands keep their side."""
    from cli.commands.chat import CommandOutcome

    probes = ["/dialectic problem", "/dream", "/warnings"]
    gateway = dict(_drive_repl("gateway", probes + ["/exit"])["dispatch"])
    local = dict(_drive_repl("local", probes + ["/exit"])["dispatch"])
    expected = {
        "/dialectic problem": (CommandOutcome.HANDLED, CommandOutcome.MESSAGE),
        "/dream": (CommandOutcome.HANDLED, CommandOutcome.MESSAGE),
        "/warnings": (CommandOutcome.MESSAGE, CommandOutcome.HANDLED),
    }
    for probe, (gateway_outcome, local_outcome) in expected.items():
        check(gateway[probe] is gateway_outcome, f"gateway {probe}: {gateway[probe]}")
        check(local[probe] is local_outcome, f"local {probe}: {local[probe]}")


def test_dialectic_approach_flag_is_sent_to_the_gateway() -> None:
    """`/dialectic --approach <name>` selects the approach in the request payload."""
    from unittest.mock import patch

    from cli.commands import chat

    console = Console(file=io.StringIO())
    handler = chat._make_dialectic_handler("http://gw", lambda: "univ-test")
    with patch("cli.repl.commands._gateway_json", return_value={}) as gateway:
        handler("--approach socratic ¿cuál es la premisa?", console)

    data = gateway.call_args.kwargs["data"]
    check(data["approach"] == "socratic", f"approach must be sent: {data}")
    check(data["problem"] == "¿cuál es la premisa?", f"problem must drop the flag: {data}")
    check(data["universe_id"] == "univ-test", f"universe must be sent: {data}")


def test_dialectic_approach_flag_accepts_a_trailing_position() -> None:
    """The option is parsed wherever it appears in the argument string."""
    from unittest.mock import patch

    from cli.commands import chat

    console = Console(file=io.StringIO())
    handler = chat._make_dialectic_handler("http://gw", lambda: "univ-test")
    with patch("cli.repl.commands._gateway_json", return_value={}) as gateway:
        handler("problema hegeliano --approach=hegelian", console)

    data = gateway.call_args.kwargs["data"]
    check(data["approach"] == "hegelian", f"approach must be parsed: {data}")
    check(data["problem"] == "problema hegeliano", f"problem must be clean: {data}")


def test_dialectic_unknown_approach_warns_and_falls_back() -> None:
    """An unknown approach prints a clear message and is not sent."""
    from unittest.mock import patch

    from cli.commands import chat

    buffer = io.StringIO()
    console = Console(file=buffer)
    handler = chat._make_dialectic_handler("http://gw", lambda: "univ-test")
    with patch("cli.repl.commands._gateway_json", return_value={}) as gateway:
        handler("--approach inventado problema", console)

    output = buffer.getvalue()
    check("Enfoque desconocido" in output, f"the fallback must be announced: {output}")
    check("standard" in output, f"the fallback target must be named: {output}")
    data = gateway.call_args.kwargs["data"]
    check("approach" not in data, f"the unknown approach must not be sent: {data}")


def test_stream_interrupt_stops_the_stream_without_raising() -> None:
    """Ctrl+C during a streamed reply must stop it and return to the prompt."""
    import urllib.request
    from unittest.mock import patch

    from cli.commands import chat

    buf = io.StringIO()
    console = Console(file=buf)

    class _InterruptingResponse:
        def __iter__(self) -> Any:
            yield b'data: {"choices": [{"delta": {"content": "hola"}}]}\n'
            raise KeyboardInterrupt

    with patch.object(urllib.request, "urlopen", return_value=_InterruptingResponse()):
        chat._stream_gateway_turn("hola", "univ-test", console)

    out = buf.getvalue()
    check("interrumpida" in out.lower(), f"the interrupt must be announced: {out!r}")
    check("hola" in out, "the partial reply must be flushed before returning")


def test_history_persists_across_prompt_constructions() -> None:
    """The file-backed history must survive two prompt constructions."""
    from unittest.mock import patch

    from cli import prompt as prompt_module

    base = Path(tempfile.mkdtemp(prefix="synap_history_"))
    try:
        history_path = base / "synap_history"
        histories: list[Any] = []

        class _Tty(io.StringIO):
            def isatty(self) -> bool:
                return True

        class _CapturingPromptSession:
            def __init__(self, **kwargs: Any) -> None:
                histories.append(kwargs["history"])

        with patch("sys.stdin", _Tty()), patch(
            "cli.prompt.PromptSession", _CapturingPromptSession
        ):
            prompt_module.create_interactive_prompt_session(history_path=history_path)
            histories[0].append_string("first question")
            prompt_module.create_interactive_prompt_session(history_path=history_path)

        check(history_path.is_file(), "the history must be written to disk")
        check(
            list(histories[1].load_history_strings()) == ["first question"],
            "the second prompt must load the first prompt's history",
        )
    finally:
        shutil.rmtree(base, ignore_errors=True)


def _run_checks(checks: "list[Callable[[], None]]") -> None:
    """Run the checks, collecting the failures for the script-mode summary."""
    for check_call in checks:
        try:
            check_call()
        except AssertionError as error:
            _FAILURES.append(str(error))


def main() -> int:
    workdir = tempfile.mkdtemp(prefix="synap_cli_tests_")
    try:
        _run_checks(
            [
                lambda: test_cli_chat_single_turn(workdir),
                lambda: test_cli_session_list_and_fork(workdir),
                lambda: test_cli_graph_stats_and_dead_ends(workdir),
                lambda: test_cli_server_status(workdir),
                lambda: test_chat_session_lifecycle(workdir),
                test_display_helpers,
                test_hermes_tui_integration,
                test_omp_integration,
                test_cli_start_stop_restart,
                test_cli_slash_commands,
                test_both_repls_dispatch_the_same_common_command_set,
                test_think_deep_runs_deep_exploration_in_both_repls,
                test_mode_specific_commands_are_the_only_divergence,
                test_stream_interrupt_stops_the_stream_without_raising,
                test_history_persists_across_prompt_constructions,
            ]
        )
    finally:
        shutil.rmtree(workdir, ignore_errors=True)

    if _FAILURES:
        print("FAILED:")
        for failure in _FAILURES:
            print(f"  - {failure}")
        return 1
    print("all synap CLI checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


def test_cli_entrypoint_imports_without_a_circular_import() -> None:
    """The console-script entry point must import in a fresh interpreter."""
    import subprocess
    import sys

    result = subprocess.run(
        [sys.executable, "-c", "import cli.main"], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr[-600:]
