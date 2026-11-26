"""Tests for Synap interactive prompt auto-completion, lexer, and help display."""

from __future__ import annotations

import io
from unittest.mock import MagicMock, patch

from prompt_toolkit.completion import CompleteEvent
from prompt_toolkit.document import Document
from rich.console import Console

from cli.prompt import (
    SLASH_COMMANDS,
    SlashCommandCompleter,
    SlashCommandLexer,
    print_command_help,
    read_user_input,
)


def test_completer_triggers_on_slash() -> None:
    """Typing '/' must list all available slash commands."""
    completer = SlashCommandCompleter()
    doc = Document("/")
    event = MagicMock(spec=CompleteEvent)
    completions = list(completer.get_completions(doc, event))

    assert len(completions) == len(SLASH_COMMANDS)
    cmds = [c.text for c in completions]
    assert "/goal" in cmds
    assert "/think" in cmds
    assert "/think:deep" in cmds
    assert "/command" in cmds
    assert "/purge" in cmds
    assert "/abort" in cmds
    assert "/reject" in cmds
    assert "/fork" in cmds
    assert "/stats" in cmds
    assert "/help" in cmds

    # Verify display meta (descriptions) are attached
    for c in completions:
        assert c.display_meta_text == SLASH_COMMANDS[c.text]


def test_completer_filters_prefix() -> None:
    """Typing a partial command must filter matching completions."""
    completer = SlashCommandCompleter()
    event = MagicMock(spec=CompleteEvent)

    # Prefix '/g' -> '/goal'
    completions_g = list(completer.get_completions(Document("/g"), event))
    assert len(completions_g) == 1
    assert completions_g[0].text == "/goal"

    # Prefix '/f' -> '/fork'
    completions_f = list(completer.get_completions(Document("/f"), event))
    assert len(completions_f) == 1
    assert completions_f[0].text == "/fork"

    # Prefix '/w' -> '/warnings'
    completions_w = list(completer.get_completions(Document("/w"), event))
    assert len(completions_w) == 1
    assert completions_w[0].text == "/warnings"

    # Prefix '/c' -> '/command', '/clear'
    completions_c = [c.text for c in completer.get_completions(Document("/c"), event)]
    assert set(completions_c) == {"/command", "/clear"}

    # Prefix '/t' -> '/think', '/think:deep'
    completions_t = [c.text for c in completer.get_completions(Document("/t"), event)]
    assert set(completions_t) == {"/think", "/think:deep"}


def test_completer_suppressed_after_space() -> None:
    """Once a space is typed, completion popup must not obstruct prompt typing."""
    completer = SlashCommandCompleter()
    event = MagicMock(spec=CompleteEvent)

    completions = list(completer.get_completions(Document("/goal escribir un libro"), event))
    assert len(completions) == 0


def test_lexer_tokenizes_command_and_args() -> None:
    """Lexer must color recognized command, space, and arguments distinctively."""
    lexer = SlashCommandLexer()

    # Recognized command with arguments
    line_func = lexer.lex_document(Document("/goal escribir libro de algebra"))
    tokens = line_func(0)
    assert tokens[0] == ("class:synap.command", "/goal")
    assert tokens[1] == ("", " ")
    assert tokens[2] == ("class:synap.args", "escribir libro de algebra")

    # Unrecognized slash command
    line_func_unk = lexer.lex_document(Document("/foobar testing"))
    tokens_unk = line_func_unk(0)
    assert tokens_unk[0] == ("class:synap.command.unknown", "/foobar")
    assert tokens_unk[1] == ("", " ")
    assert tokens_unk[2] == ("class:synap.args", "testing")

    # Regular conversational message
    line_func_txt = lexer.lex_document(Document("Hola, como funciona el grafo de razonamiento?"))
    tokens_txt = line_func_txt(0)
    assert tokens_txt[0] == ("class:synap.text", "Hola, como funciona el grafo de razonamiento?")


def test_read_user_input_non_interactive_fallback() -> None:
    """read_user_input must fallback to console.input when stdin is not a tty."""
    console = Console(file=io.StringIO())
    with patch("sys.stdin.isatty", return_value=False):
        with patch.object(console, "input", return_value="/help") as mock_input:
            val = read_user_input(None, console)
            assert val == "/help"
            mock_input.assert_called_once()


def test_print_command_help() -> None:
    """print_command_help must render all commands cleanly without errors."""
    output = io.StringIO()
    console = Console(file=output)
    print_command_help(console)

    rendered = output.getvalue()
    assert "Synap Interactive Commands" in rendered
    assert "/goal" in rendered
    assert "/fork" in rendered
    assert "/stats" in rendered
    assert "/help" in rendered
