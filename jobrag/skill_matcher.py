"""Find skill mentions in free text, using the skill taxonomy's names and aliases.

Copied from TalentMatch (`talentmatch.taxonomy.normalize` and `.matcher`, commit
c0db6d3) and trimmed to what this project uses: free-text extraction. Left out: fuzzy
single-term lookup, pydantic models and alias-collision checks (the taxonomy file is
already validated).

How it works: text is cut into tokens that keep tech spellings intact ("C++", "Node.js",
".NET"), and the longest run of tokens that matches an alias wins, so "React Native"
beats "React". Ordinary aliases match in any casing; "strict" aliases that are also
common words ("Go", "R", "Spring") match only with exact casing.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from . import config

_TOKEN_RE = re.compile(r"\.?[A-Za-z0-9][A-Za-z0-9.+#]*")


@dataclass(frozen=True, slots=True)
class Token:
    """One token, with its original casing and its position in the source text."""

    text: str
    start: int
    end: int


@dataclass(frozen=True, slots=True)
class SkillMention:
    """A skill found in text: its id, the text as written, and where it was."""

    skill_id: str
    surface: str
    start: int
    end: int


def tokenize(text: str) -> list[Token]:
    """Split text into tokens, keeping ". + #" inside them and dropping a trailing dot."""
    tokens = []
    for m in _TOKEN_RE.finditer(text):
        stripped = m.group().rstrip(".")
        if stripped:
            tokens.append(Token(stripped, m.start(), m.start() + len(stripped)))
    return tokens


def key(text: str, *, lower: bool = True) -> tuple[str, ...]:
    """The token tuple used as a dictionary key, lower-cased by default."""
    return tuple(t.text.lower() if lower else t.text for t in tokenize(text))


def variants(text: str) -> set[tuple[str, ...]]:
    """Spelling variants of an alias: "node.js" -> {node.js, nodejs, node js}.

    Only inner dots vary; a leading dot (".net") is meaningful and kept.
    """
    base = key(text)
    joined, split = [], []
    for tok in base:
        head, body = (".", tok[1:]) if tok.startswith(".") else ("", tok)
        joined.append(head + body.replace(".", ""))
        parts = [p for p in body.split(".") if p]
        if head and parts:
            parts[0] = head + parts[0]
        split.extend(parts)
    return {v for v in (base, tuple(joined), tuple(split)) if v}


class SkillMatcher:
    """Index every skill's aliases once, then find mentions in any text."""

    def __init__(self, taxonomy_path: Path = config.TAXONOMY_PATH):
        """Load the taxonomy and build the alias indexes (case-insensitive and strict)."""
        skills = json.loads(taxonomy_path.read_text())["skills"]
        self._index: dict[tuple[str, ...], str] = {}
        self._strict: dict[tuple[str, ...], str] = {}
        for s in skills:
            names = [] if s["name"] in s["strict_aliases"] else [s["name"]]
            for alias in dict.fromkeys([*names, *s["aliases"]]):
                for v in variants(alias):
                    self._index.setdefault(v, s["id"])
            for alias in s["strict_aliases"]:
                self._strict.setdefault(key(alias, lower=False), s["id"])
        self._max_ngram = max(len(k) for k in [*self._index, *self._strict])

    def extract(self, text: str) -> list[SkillMention]:
        """Return every skill mention in text, longest match first, left to right."""
        tokens = tokenize(text)
        lowered = [t.text.lower() for t in tokens]
        original = [t.text for t in tokens]
        mentions, i, n = [], 0, len(tokens)
        while i < n:
            for length in range(min(self._max_ngram, n - i), 0, -1):
                sid = self._index.get(tuple(lowered[i : i + length]))
                if sid is None:
                    sid = self._strict.get(tuple(original[i : i + length]))
                if sid is not None:
                    start, end = tokens[i].start, tokens[i + length - 1].end
                    mentions.append(SkillMention(sid, text[start:end], start, end))
                    i += length
                    break
            else:
                i += 1
        return mentions

    def extract_ids(self, text: str) -> list[str]:
        """Unique skill ids in order of first mention."""
        return list(dict.fromkeys(m.skill_id for m in self.extract(text)))
