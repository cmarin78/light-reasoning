"""Interactive prompt with predictive auto-completion and syntax highlighting.

Provides real-time command suggestions upon typing '/' with parameter descriptions,
Fish-style history ghost suggestions, and live terminal syntax highlighting
for slash commands in Synap chat REPL.
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Any, Callable, Final, Iterable

from inference import config as inference_config
from prompt_toolkit import PromptSession
from prompt_toolkit.auto_suggest import AutoSuggestFromHistory
from prompt_toolkit.completion import CompleteEvent, Completer, Completion
from prompt_toolkit.document import Document
from prompt_toolkit.history import FileHistory
from prompt_toolkit.key_binding import KeyBindings, KeyPressEvent
from prompt_toolkit.lexers import Lexer
from prompt_toolkit.mouse_events import MouseEvent
from prompt_toolkit.styles import Style
import rich.box
from rich.console import Console
from rich.table import Table

logger = logging.getLogger("synap.cli.prompt")

__all__ = [
    "DEFAULT_HISTORY_PATH",
    "DEFAULT_IDENTITY_PATH",
    "ask_for_user_name",
    "clear_stored_user_name",
    "load_stored_user_name",
    "resolve_user_name",
    "save_stored_user_name",
    "SLASH_COMMANDS",
    "SLASH_COMMAND_EXAMPLES",
    "SlashCommandCompleter",
    "SlashCommandLexer",
    "SYNAP_PROMPT_STYLE",
    "create_interactive_prompt_session",
    "create_prompt_key_bindings",
    "read_user_input",
    "print_command_help",
]

#: Persistent REPL history file. It lives in the CLI state directory
#: (``SYNAP_STATE_DIR`` or the XDG default) so an installed CLI never writes
#: into the checkout; ``SYNAP_STATE_DIR=./data`` restores the old local file.
DEFAULT_HISTORY_PATH: Final[str] = str(inference_config.STATE_DIR / "synap_cli_history")

#: Optional local identity of the CLI, kept next to the prompt history in the
#: CLI state directory (``SYNAP_STATE_DIR`` or the XDG default). The file is
#: only written after the person answers the name prompt; ``synap identity
#: --clear`` (or deleting it) forgets it and returns the CLI to anonymity.
DEFAULT_IDENTITY_PATH: Final[str] = str(
    inference_config.STATE_DIR / "synap_cli_identity.json"
)

#: Available slash commands and descriptions for predictive suggestions.
SLASH_COMMANDS: Final[dict[str, str]] = {
    "/goal": "Ejecutar objetivo autónomo con verificación física en disco",
    "/think": "Exploración y razonamiento profundo MCTS multi-hipótesis",
    "/think:deep": "Búsqueda MCTS exhaustiva con bifurcación de universos",
    "/command": "Ejecutar comando de diagnóstico del sistema en el host local",
    "/purge": "Purgar último intercambio del buffer activo o heurísticas de KùzuDB",
    "/abort": "Salir de la sesión inmediatamente SIN consolidar trayectoria",
    "/reject": "Rechazar último intercambio y registrar callejón sin salida (FAILED_DEAD_END)",
    "/curiosity": "Motor de curiosidad epistémica: cosechar brechas o investigar en background",
    "/dialectic": "Debate dialéctico interno (Tesis, Antítesis, Árbitro) en universo efímero",
    "/dream": "Inspeccionar o disparar ciclo autónomo de ensueño cognitivo en reposo",
    "/fork": "Bifurcar universo a una nueva rama de razonamiento",
    "/stats": "Inspeccionar telemetría y métricas de universos",
    "/warnings": "Ver advertencias y restricciones del último turno",
    "/reflect": "Consolidar la sesión en heurísticas procedimentales reutilizables",
    "/help": "Mostrar lista de comandos interactivos disponibles",
    "/clear": "Limpiar la pantalla de la terminal",
    "/exit": "Salir de la sesión interactiva con consolidación",
    "/quit": "Salir de la sesión interactiva con consolidación",
}

#: Examples of command usage for documentation and help display.
SLASH_COMMAND_EXAMPLES: Final[dict[str, str]] = {
    "/goal": "/goal escribir un libro de algebra lineal de 15 capitulos en ~/Documents/Algebra",
    "/think": "/think ¿cuál es la mejor arquitectura de base de datos para Synap?",
    "/think:deep": "/think:deep balancear partición GPU/CPU para modelos de 14B",
    "/command": "/command git status",
    "/purge": "/purge  (descartar último turno)  ·  /purge mutex  (eliminar heurística)",
    "/abort": "/abort  (salir sin guardar/aprender)",
    "/reject": "/reject no sugerir mutexes de OS entre CPU y GPU",
    "/curiosity": "/curiosity  (ver semillas) · /curiosity explore · /curiosity harvest",
    "/dialectic": "/dialectic ¿cómo resolver una condición de carrera entre CPU y GPU?",
    "/dream": "/dream status · /dream cycle",
    "/fork": "/fork univ-experimento-2 [nombre opcional]",
    "/stats": "/stats",
    "/warnings": "/warnings",
    "/reflect": "/reflect",
    "/help": "/help",
    "/clear": "/clear",
    "/exit": "/exit",
    "/quit": "/quit",
}


class SlashCommandCompleter(Completer):
    """Predictive completer that displays suggestions and descriptions as user types '/'."""

    def get_completions(
        self,
        document: Document,
        complete_event: CompleteEvent,
    ) -> Iterable[Completion]:
        text = document.text_before_cursor

        # Trigger suggestions when text starts with '/' before any argument spaces
        if text.startswith("/") and " " not in text:
            word = text.strip()
            for cmd, desc in SLASH_COMMANDS.items():
                if cmd.startswith(word) and cmd != word:
                    yield Completion(
                        text=cmd,
                        start_position=-len(word),
                        display=cmd,
                        display_meta=desc,
                    )


class SlashCommandLexer(Lexer):
    """Dynamic syntax highlighter for commands and arguments in the terminal prompt."""

    def lex_document(self, document: Document) -> Any:
        def get_line(lineno: int) -> list[tuple[str, str]]:
            line = document.lines[lineno]
            if line.startswith("/"):
                parts = line.split(maxsplit=1)
                cmd = parts[0]
                tokens: list[tuple[str, str]] = []

                if cmd in SLASH_COMMANDS:
                    # Highlight recognized command in bold magenta
                    tokens.append(("class:synap.command", cmd))
                else:
                    # Unrecognized command in italic red
                    tokens.append(("class:synap.command.unknown", cmd))

                if len(parts) > 1:
                    tokens.append(("", " "))
                    # Highlight command arguments in bright white
                    tokens.append(("class:synap.args", parts[1]))
                return tokens

            # Standard chat prompt message in clean neutral text
            return [("class:synap.text", line)]

        return get_line


#: Color styling for terminal prompt, commands, arguments, and completion dropdown
SYNAP_PROMPT_STYLE: Final[Style] = Style.from_dict({
    "prompt": "bold #00d7ff",
    "prompt.frame": "#6272a4",
    "prompt.icon": "bold #50fa7b",
    "prompt.user": "bold #f8f8f2",
    "prompt.dim": "#6272a4",
    "prompt.arrow": "bold #ff79c6",
    "synap.command": "bold #ff79c6",
    "synap.command.unknown": "#ff5f5f italic",
    "synap.args": "#f8f8f2",
    "synap.text": "#f8f8f2",
    "auto-suggestion": "#6272a4 italic",
    "completion-menu.completion": "bg:#282a36 #f8f8f2",
    "completion-menu.completion.current": "bg:#bd93f9 #282a36 bold",
    "completion-menu.meta.completion": "bg:#21222c #6272a4 italic",
    "completion-menu.meta.completion.current": "bg:#bd93f9 #282a36 italic",
    "scrollbar.background": "bg:#21222c",
    "scrollbar.button": "bg:#44475a",
})


def create_prompt_key_bindings() -> KeyBindings:
    """Return the small, documented editing shortcuts of the Synap prompt.

    - ``Ctrl+L`` clears the screen and redraws the prompt.
    - ``Ctrl+U`` clears the current line.
    - ``Alt+Enter`` (``Escape`` then ``Enter``) inserts a newline.

    ``Ctrl+C`` keeps its native meaning (cancel the prompt or interrupt the
    running stream), so it is deliberately not rebound. ``Shift+Enter`` cannot
    be bound because most terminals report it as a plain ``Enter``.
    """
    bindings = KeyBindings()

    @bindings.add("c-l")
    def _clear_screen(event: KeyPressEvent) -> None:
        event.app.renderer.clear()
        event.app.invalidate()

    @bindings.add("c-u")
    def _clear_line(event: KeyPressEvent) -> None:
        event.current_buffer.reset()

    @bindings.add("escape", "enter")
    def _insert_newline(event: KeyPressEvent) -> None:
        event.current_buffer.insert_text("\n")

    return bindings


def _build_history(history_path: str | Path | None = None) -> FileHistory:
    """Return the file-backed prompt history, creating its directory first.

    ``FileHistory`` loads the previous lines lazily the first time the prompt
    asks for them, so a restart continues where the last session stopped.
    """
    path = Path(DEFAULT_HISTORY_PATH if history_path is None else history_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return FileHistory(str(path))


def _identity_path(path: str | Path | None = None) -> Path:
    return Path(DEFAULT_IDENTITY_PATH if path is None else path)


def load_stored_user_name(path: str | Path | None = None) -> str:
    """Return the locally stored name, or ``""`` when none was stored."""
    try:
        data = json.loads(_identity_path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ""
    if not isinstance(data, dict):
        return ""
    return str(data.get("name", "")).strip()


def save_stored_user_name(name: str, path: str | Path | None = None) -> str:
    """Store a non-empty name locally and return it; an empty answer stores nothing."""
    clean = str(name or "").strip()
    if not clean:
        return ""
    file = _identity_path(path)
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(json.dumps({"name": clean}, ensure_ascii=False), encoding="utf-8")
    return clean


def clear_stored_user_name(path: str | Path | None = None) -> bool:
    """Forget the stored name. Returns whether a file was actually removed."""
    try:
        _identity_path(path).unlink()
        return True
    except FileNotFoundError:
        return False
    except OSError:
        return False


def resolve_user_name(path: str | Path | None = None) -> str:
    """Resolve the CLI identity: stored name, configured default, else anonymous."""
    return load_stored_user_name(path) or inference_config.DEFAULT_USER_NAME


def ask_for_user_name(
    input_fn: Callable[[str], str], path: str | Path | None = None
) -> str:
    """Ask for an optional name when nothing identifies the user.

    The question is skippable: an empty answer keeps the CLI anonymous and
    writes nothing. A non-empty answer is stored locally and returned.
    """
    current = resolve_user_name(path)
    if current:
        return current
    answer = input_fn(
        "¿Cómo te llamás? (opcional, dejá vacío para seguir como usuario anónimo): "
    )
    return save_stored_user_name(answer, path)


#: Within one process the optional identity is asked at most once, so a
#: skipped answer is respected instead of nagging on every prompt.
_IDENTITY_ASKED = False


def _maybe_ask_identity(
    session: PromptSession[str], path: str | Path | None = None
) -> str:
    global _IDENTITY_ASKED
    current = resolve_user_name(path)
    if current or _IDENTITY_ASKED:
        return current
    _IDENTITY_ASKED = True
    try:
        answer = session.prompt(
            "¿Cómo te llamás? (opcional, Enter para seguir como usuario anónimo) › "
        )
    except (KeyboardInterrupt, EOFError):
        return ""
    return save_stored_user_name(answer, path)


def create_interactive_prompt_session(
    history_path: str | Path | None = None,
) -> PromptSession[str] | None:
    """Create a prompt_toolkit PromptSession with autocomplete and syntax coloring.

    ``history_path`` overrides the persistent history file (defaults to
    :data:`DEFAULT_HISTORY_PATH`). Returns None if running non-interactively
    (e.g. piped stdin or automated testing).
    """
    if not sys.stdin.isatty():
        return None
    try:
        return PromptSession(
            completer=SlashCommandCompleter(),
            lexer=SlashCommandLexer(),
            style=SYNAP_PROMPT_STYLE,
            auto_suggest=AutoSuggestFromHistory(),
            history=_build_history(history_path),
            key_bindings=create_prompt_key_bindings(),
            complete_while_typing=True,
            reserve_space_for_menu=0,
        )
    except (OSError, RuntimeError, ValueError) as exc:
        # A terminal that cannot host prompt_toolkit falls back to plain input.
        logger.debug("interactive prompt unavailable, falling back: %s", exc)
        return None


def read_user_input(
    session: PromptSession[str] | None,
    console: Console,
    prompt_text: str = "you › ",
    universe_id: str = "",
) -> str:
    """Read a line of user input, using prompt_toolkit if interactive, or fallback to standard input."""
    if session is not None and sys.stdin.isatty():
        try:
            _maybe_ask_identity(session)
            if universe_id:
                console.print(
                    f"\n[bold #6272a4]╭─[/] [bold #50fa7b] [/][bold #f8f8f2]you[/] [dim #6272a4]· {universe_id} ─╮[/]"
                )
                tokens: list[tuple[str, str] | tuple[str, str, Callable[[MouseEvent], object]]] = [
                    ("class:prompt.arrow", "╰─❯ ")
                ]
            else:
                tokens = [("class:prompt", prompt_text)]
            return session.prompt(tokens).strip()
        except KeyboardInterrupt:
            raise
        except EOFError:
            raise

    # Non-interactive / pipe fallback
    return console.input(f"[bold cyan]{prompt_text}[/bold cyan] ").strip()


def print_command_help(console: Console) -> None:
    """Print an aesthetic Rich table listing all available slash commands."""
    table = Table(
        title="Synap Interactive Commands",
        box=rich.box.ROUNDED,
        header_style="bold cyan",
    )
    table.add_column("Command", style="bold magenta", width=14)
    table.add_column("Description", style="white")
    table.add_column("Example Usage", style="dim cyan")

    for cmd, desc in SLASH_COMMANDS.items():
        example = SLASH_COMMAND_EXAMPLES.get(cmd, cmd)
        table.add_row(cmd, desc, example)

    console.print()
    console.print(table)
    console.print()
