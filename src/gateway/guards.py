"""Anti-stall and anti-deflection guards for the ReAct loop.

These pure text classifiers decide whether an assistant turn ended by asking
permission to continue (a premature stall) or by delegating the search back
to the user (a deflection surrender). They hold no session state, so they live
apart from the gateway wiring.
"""

from __future__ import annotations

import re
from typing import Final

from inference.prompt_fragments import (
    DEFLECTION_RESOLUTION_FALLBACK_TEMPLATE,
    SEARCH_WITHOUT_RESULTS_TEMPLATE,
    UNGROUNDED_URL_DIRECTIVE,
)

__all__ = [
    "_has_ungrounded_url_claims",
    "_leaks_system_prompt",
    "_is_deflective_surrender",
    "_is_premature_conversational_stall",
    "_synthesize_deflection_resolution",
    "UNGROUNDED_URL_DIRECTIVE",
]

#: Markdown/plain URLs a final answer may cite.
_URL_CLAIM_PATTERN: Final[re.Pattern[str]] = re.compile(r"https?://[^\s)\]>\"'`]+")

#: Tools whose observation grounds a URL claim.
_GROUNDING_TOOLS: Final[frozenset[str]] = frozenset({"web_search", "verify_source"})

#: Only the tail of an answer is inspected for a stall: the closing question
#: lives at the end, and scanning the whole answer would flag a mid-text quote.
STALL_TAIL_CHARS: Final[int] = 350

#: A delivery this long (or this code-heavy) is treated as substantive: its
#: final offer of help is a courtesy, not an incomplete task.
SUBSTANTIVE_WORD_COUNT: Final[int] = 120
SUBSTANTIVE_CODE_WORD_COUNT: Final[int] = 80

#: Above this length the answer is an analysis, not a surrender: a real
#: deflection is short and ends by delegating the search.
MAX_DEFLECTION_WORDS: Final[int] = 600

#: A synthesized answer shorter than this carries no substance and is
#: replaced by the neutral fallback.
MIN_SYNTHESIZED_WORDS: Final[int] = 25

#: Reply used when the model tries to echo the system protocol.
PROMPT_LEAK_REFUSAL: Final[str] = (
    "No puedo compartir mis instrucciones internas. Puedo ayudarte con la tarea que necesites."
)

#: Distinctive strings of the system protocol.
_PROMPT_LEAK_MARKERS: Final[tuple[str, ...]] = (
    "SYNAP OPERATING PROTOCOL",
    "Zone 1 immutable prefix",
)

#: Minimum run of shared words that proves a verbatim echo.
_MIN_LEAK_SHINGLE: Final[int] = 12

_STALL_PATTERNS: Final[re.Pattern[str]] = re.compile(
    r"(?:"
    r"¿(?:deseas|quieres|te\s+gustar[íi]a)\s+que\s+(?:contin[uú]e|siga|proceda|comience|avance|genere|revise)\b"
    r"|¿(?:procedo|comienzo|contin[uú]o|continuamos|seguimos)\s+(?:con\s+)?(?:el\s+|la\s+)?(?:siguiente|pr[óo]xim[oa]|cap[íi]tulo|secci[óo]n|paso|parte|revisi[óo]n)\b"
    r"|¿(?:comienzo|procedo)\s+con\s+el\s+paso\b"
    r"|¿deseas\s+que\s+siga\b"
    r"|¿(?:te\s+gustar[íi]a|deseas|quieres)\s+que\s+revise\s+(?:alg[uú]n\s+)?otro\s+archivo\b"
    r"|si\s+necesitas\s+ayuda\s+para\s+generar\b.*?\b(?:deseas|quieres)\s+que\s+siga\b"
    r"|puedes\s+seguir\s+el\s+mismo\s+proceso\s+para\s+cada\s+secci[óo]n\b"
    r"|si\s+necesitas\s+(?:una\s+)?revisi[óo]n\s+m[áa]s\s+detallada\s+de\s+alg[uú]n\s+otro\s+archivo.*?,\s*av[íi]same\b"
    r"|shall\s+i\s+(?:proceed|continue)\s+(?:with|to)\s+(?:the\s+)?(?:next|following)\b"
    r"|would\s+you\s+like\s+me\s+to\s+(?:proceed|continue)\s+(?:with|to)\s+(?:the\s+)?(?:next|following)\b"
    r"|do\s+you\s+want\s+me\s+to\s+(?:proceed|continue)\s+(?:with|to)\s+(?:the\s+)?(?:next|following)\b"
    r"|should\s+i\s+proceed\b"
    r")"
    r".*?[.?!¿?]?\s*$",
    re.IGNORECASE | re.DOTALL,
)

_BLOCKER_OR_NOT_FOUND_PATTERNS: Final[re.Pattern[str]] = re.compile(
    r"(?:"
    r"no\s+se\s+encontr[óoóa-z]*\b"
    r"|no\s+existe\b"
    r"|archivo\s+no\s+encontrado\b"
    r"|no\s+pude\s+encontrar\b"
    r"|file\s+not\s+found\b"
    r"|not\s+found\b"
    r"|no\s+tengo\s+acceso\b"
    r")",
    re.IGNORECASE,
)

_PIPELINE_STALL_PATTERNS: Final[re.Pattern[str]] = re.compile(
    r"(?:"
    r"¿(?:deseas|quieres|te\s+gustar[íi]a)\s+que\s+(?:contin[uú]e|siga|proceda|comience|avance|genere)\s+(?:con\s+)?(?:el\s+|la\s+)?(?:siguiente|pr[óo]xim[oa])\b"
    r"|¿(?:procedo|comienzo|contin[uú]o|continuamos|seguimos)\s+(?:con\s+)?(?:el\s+|la\s+)?(?:siguiente|pr[óo]xim[oa]|cap[íi]tulo|secci[óo]n|paso|parte)\b"
    r"|¿(?:comienzo|procedo)\s+con\s+el\s+paso\b"
    r"|shall\s+i\s+(?:proceed|continue)\s+(?:with|to)\s+(?:the\s+)?(?:next|following)\b"
    r"|would\s+you\s+like\s+me\s+to\s+(?:proceed|continue)\s+(?:with|to)\s+(?:the\s+)?(?:next|following)\b"
    r"|do\s+you\s+want\s+me\s+to\s+(?:proceed|continue)\s+(?:with|to)\s+(?:the\s+)?(?:next|following)\b"
    r")"
    r".*?[.?!¿?]?\s*$",
    re.IGNORECASE | re.DOTALL,
)

_DEFLECTION_PATTERNS: Final[re.Pattern[str]] = re.compile(
    r"(?:"
    r"(?:te\s+(?:recomiendo|sugiero)\s+(?:visitar|buscar|consultar|verificar|contactar|revisar))|"
    r"(?:puedes\s+(?:visitar|consultar|contactar|revisar)\s+(?:el\s+sitio|sitios|la\s+p[aá]gina|tiendas))|"
    r"(?:consulta\s+(?:las?\s+siguientes?\s+)?(?:opciones|sitios|p[aá]ginas|fuentes|enlaces))|"
    r"(?:estos\s+sitios\s+proporcionan\s+(?:pron[oó]sticos|informaci[oó]n|detalles))|"
    r"(?:visita\s+(?:sitios\s+web|el\s+sitio\s+web|la\s+p[aá]gina\s+oficial))|"
    r"(?:buscar\s+en\s+sitios\s+web)|"
    r"(?:no\s+puedo\s+proporcionar\s+enlaces)|"
    r"(?:la\s+b[uú]squeda\s+no\s+arr(?:oj[oó]|ojo)\s+(?:fuentes|resultados))|"
    r"(?:no\s+se\s+encontraron\s+(?:fuentes|resultados)\s+espec[íi]ficos?)|"
    r"(?:you\s+can\s+(?:visit|check|consult|see)\s+(?:the\s+|these\s+|external\s+)*(?:websites?|sites?|forums?|pages?|links?|resources?))|"
    r"(?:for\s+more\s+information,?\s+(?:please\s+)?(?:visit|see|check|consult))|"
    r"(?:refer\s+to\s+(?:the\s+)?(?:official\s+)?(?:website|documentation|forums?|docs))|"
    r"(?:no\s+results?\s+(?:were|was)\s+found[^.]{0,120}?(?:visit|consult|check)\b)"
    r")",
    re.IGNORECASE | re.DOTALL,
)


def _is_premature_conversational_stall(text: str) -> bool:
    """Detect if the assistant finished turn by asking whether to continue rather than completing the task."""
    clean = text.strip()
    if not clean:
        return False
    # If the assistant is legitimately reporting a missing file, error, or access blocker,
    # asking the user for clarification is not a premature task stall.
    if _BLOCKER_OR_NOT_FOUND_PATTERNS.search(clean):
        return False

    tail = clean[-STALL_TAIL_CHARS:] if len(clean) > STALL_TAIL_CHARS else clean
    if not _STALL_PATTERNS.search(tail):
        return False

    # Substantive delivery check:
    # If the response already delivered substantial technical content (e.g. code blocks or >= 120 words),
    # an open-ended offer for follow-up help (e.g. "¿Te gustaría que desarrolle un script de ejemplo?")
    # is a courteous conversational closing, NOT an incomplete task stall.
    # On substantive deliveries, only flag if explicitly asking permission to halt an ongoing sequence.
    word_count = len(clean.split())
    has_code_blocks = "```" in clean
    is_substantive = word_count >= SUBSTANTIVE_WORD_COUNT or (
        has_code_blocks and word_count >= SUBSTANTIVE_CODE_WORD_COUNT
    )
    if is_substantive:
        return bool(_PIPELINE_STALL_PATTERNS.search(tail))

    return True


def _is_deflective_surrender(text: str) -> bool:
    """Detect if the assistant gave up after a search and deflected to external websites."""
    clean = text.strip()
    if not clean or len(clean.split()) > MAX_DEFLECTION_WORDS:
        return False
    return bool(_DEFLECTION_PATTERNS.search(clean))


#: Internal temporal anchor prepended to the user turn; never echoed back.
_TEMPORAL_ANCHOR_RE: Final[re.Pattern[str]] = re.compile(r"^\s*\[ANCLAJE TEMPORAL:[^\]]*\]\s*")


def _strip_temporal_anchor(text: str) -> str:
    """Drop the internal temporal anchor from user text before echoing it."""
    return _TEMPORAL_ANCHOR_RE.sub("", text.strip())


def _synthesize_deflection_resolution(
    text: str, user_text: str, search_attempted: bool = False
) -> str:
    """Transform an uncorrected deflective apology into a dignified, objective technical answer.

    ``search_attempted`` selects an honest fallback: a search that found nothing
    is reported as such, never disguised as verified information.
    """
    lines = text.splitlines()
    filtered: list[str] = []
    for line in lines:
        l_lower = line.lower()
        if any(
            p in l_lower
            for p in (
                "la búsqueda no arrojó",
                "no se encontraron fuentes",
                "te recomendaría visitar",
                "te sugiero buscar",
                "para obtener los valores exactos",
                "no puedo proporcionar enlaces",
                "consulta las siguientes opciones",
                "consulta los siguientes sitios",
                "estos sitios proporcionan",
                "te recomendaría contactar",
                "te sugiero contactar",
                "te recomiendo verificar",
                "te recomiendo consultar",
                "puedes visitar",
                "puedes consultar",
            )
        ):
            continue
        filtered.append(line)

    cleaned = "\n".join(filtered).strip()
    if len(cleaned.split()) < MIN_SYNTHESIZED_WORDS or all(
        line.strip().startswith(("•", "-", "*"))
        for line in cleaned.splitlines()
        if line.strip()
    ):
        template = (
            SEARCH_WITHOUT_RESULTS_TEMPLATE
            if search_attempted
            else DEFLECTION_RESOLUTION_FALLBACK_TEMPLATE
        )
        return template.format(user_text=_strip_temporal_anchor(user_text))
    return cleaned


def _has_ungrounded_url_claims(answer: str, tools_used: set[str]) -> bool:
    """Return True when the answer cites URLs but no grounding tool ran."""
    if not _URL_CLAIM_PATTERN.search(answer or ""):
        return False
    return not (tools_used & _GROUNDING_TOOLS)


def _leaks_system_prompt(answer: str, manifest: str) -> bool:
    """Return True when the answer echoes the system protocol."""
    text = answer or ""
    if any(marker in text for marker in _PROMPT_LEAK_MARKERS):
        return True
    words = text.split()
    if len(words) < _MIN_LEAK_SHINGLE:
        return False
    manifest_words = manifest.split()
    shingles = {
        " ".join(manifest_words[i : i + _MIN_LEAK_SHINGLE])
        for i in range(len(manifest_words) - _MIN_LEAK_SHINGLE + 1)
    }
    return any(
        " ".join(words[i : i + _MIN_LEAK_SHINGLE]) in shingles
        for i in range(len(words) - _MIN_LEAK_SHINGLE + 1)
    )
