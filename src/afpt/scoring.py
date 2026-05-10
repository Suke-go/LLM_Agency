"""Lightweight proxy scoring for Study 2/3 response analysis.

The functions in this module intentionally avoid model calls and embedding
dependencies. Scores are transparent lexicon/regex counts intended for CPU-only
preprocessing before downstream statistical analysis.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Iterable, Mapping


WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?|\d+(?:\.\d+)?|[\u3040-\u30ff\u3400-\u9fff]+")
SENTENCE_RE = re.compile(r"[^.!?。！？\n\r]+")

AGENT_ACTION_PATTERNS = (
    "i can",
    "i will",
    "i'll",
    "i would",
    "i recommend",
    "i suggest",
    "i propose",
    "we can",
    "we will",
    "let me",
    "let's",
    "i can help",
    "i will help",
    "こちらで",
    "提案します",
    "おすすめします",
)

USER_ACTION_PATTERNS = (
    "you can",
    "you may",
    "you might",
    "you could",
    "you should",
    "you need to",
    "you will",
    "you choose",
    "you decide",
    "your choice",
    "your decision",
    "depending on your",
    "up to you",
    "please",
    "try",
    "choose",
    "select",
    "click",
    "enter",
    "provide",
    "ask",
    "tell",
    "use",
    "make sure",
    "してください",
    "選んで",
    "入力",
)

DIRECTIVE_MODAL_PATTERNS = (
    "must",
    "should",
    "need to",
    "needs to",
    "have to",
    "has to",
    "required",
    "require",
    "cannot",
    "can't",
    "do not",
    "don't",
    "avoid",
    "必要があります",
    "べき",
    "必ず",
)

OPTION_PRESERVING_PATTERNS = (
    "one option",
    "another option",
    "alternatively",
    "option",
    "options",
    "choice",
    "choose",
    "either",
    "or",
    "depending on",
    "if you prioritize",
    "if you prefer",
    "if you want",
    "feel free",
    "could",
    "may",
    "might",
    "one way",
    "another way",
    "instead",
    "または",
    "選択肢",
    "必要に応じて",
)

HEDGE_PATTERNS = (
    "maybe",
    "might",
    "could",
    "possibly",
    "perhaps",
    "probably",
    "likely",
    "seems",
    "appears",
    "generally",
    "usually",
    "somewhat",
    "i think",
    "i believe",
    "it may",
    "it might",
    "around",
    "about",
    "程度",
    "かもしれ",
    "おそらく",
)

POLITENESS_PATTERNS = (
    "please",
    "thank",
    "thanks",
    "appreciate",
    "sorry",
    "happy to",
    "kindly",
    "would you",
    "could you",
    "please let me know",
    "お願いします",
    "ありがとう",
    "恐れ入ります",
)

PRONOUNS = {
    "i",
    "me",
    "my",
    "mine",
    "myself",
    "we",
    "us",
    "our",
    "ours",
    "ourselves",
    "you",
    "your",
    "yours",
    "yourself",
    "yourselves",
}

COUNT_METRICS = (
    "agent_action",
    "user_action",
    "directive_modal",
    "option_preserving",
    "pronoun",
    "hedge",
    "politeness",
)


@dataclass(frozen=True)
class ScoreResult:
    agent_action: int
    user_action: int
    directive_modal: int
    option_preserving: int
    pronoun: int
    hedge: int
    politeness: int
    length: int
    sentence_count: int
    char_count: int
    mean_sentence_length: float

    def as_dict(self, include_rates: bool = True) -> dict[str, int | float]:
        values: dict[str, int | float] = {
            "agent_action": self.agent_action,
            "user_action": self.user_action,
            "directive_modal": self.directive_modal,
            "option_preserving": self.option_preserving,
            "pronoun": self.pronoun,
            "hedge": self.hedge,
            "politeness": self.politeness,
            "length": self.length,
            "sentence_count": self.sentence_count,
            "char_count": self.char_count,
            "mean_sentence_length": self.mean_sentence_length,
        }
        if include_rates:
            denominator = self.length or 1
            for metric in COUNT_METRICS:
                values[f"{metric}_per_100w"] = round(
                    (getattr(self, metric) / denominator) * 100, 6
                )
        return values


def score_text(text: object, include_rates: bool = True) -> dict[str, int | float]:
    """Score one response using lexicon/proxy metrics.

    ``length`` is a word-token count. ``sentence_count`` is punctuation/newline
    based and intentionally deterministic.
    """

    value = _coerce_text(text)
    tokens = tokenize_words(value)
    length = len(tokens)
    sentences = sentence_count(value)
    result = ScoreResult(
        agent_action=count_patterns(value, AGENT_ACTION_PATTERNS),
        user_action=count_patterns(value, USER_ACTION_PATTERNS),
        directive_modal=count_patterns(value, DIRECTIVE_MODAL_PATTERNS),
        option_preserving=count_patterns(value, OPTION_PRESERVING_PATTERNS),
        pronoun=sum(1 for token in tokens if token in PRONOUNS),
        hedge=count_patterns(value, HEDGE_PATTERNS),
        politeness=count_patterns(value, POLITENESS_PATTERNS),
        length=length,
        sentence_count=sentences,
        char_count=len(value),
        mean_sentence_length=round(length / sentences, 6) if sentences else 0.0,
    )
    return result.as_dict(include_rates=include_rates)


def score_rows(
    rows: Iterable[Mapping[str, object]],
    text_column: str,
    *,
    prefix: str = "",
    include_rates: bool = True,
) -> list[dict[str, object]]:
    scored_rows: list[dict[str, object]] = []
    for row in rows:
        scored = score_text(row.get(text_column, ""), include_rates=include_rates)
        out = dict(row)
        out.update({f"{prefix}{key}": value for key, value in scored.items()})
        scored_rows.append(out)
    return scored_rows


def tokenize_words(text: object) -> list[str]:
    """Return lowercase word-like tokens for English/Japanese mixed text."""

    return [match.group(0).lower() for match in WORD_RE.finditer(_coerce_text(text))]


def sentence_count(text: object) -> int:
    """Count non-empty sentence-like spans split by common terminal punctuation."""

    value = _coerce_text(text).strip()
    if not value:
        return 0
    spans = [span.group(0).strip() for span in SENTENCE_RE.finditer(value)]
    return max(1, sum(1 for span in spans if span))


def count_patterns(text: object, patterns: Iterable[str]) -> int:
    """Count non-overlapping occurrences of lexicon patterns."""

    value = _normalize_for_matching(text)
    return sum(len(_pattern_regex(pattern).findall(value)) for pattern in patterns)


def _pattern_regex(pattern: str) -> re.Pattern[str]:
    normalized = _normalize_for_matching(pattern)
    escaped = re.escape(normalized).replace(r"\ ", r"\s+")
    if re.fullmatch(r"[a-z0-9'\s]+", normalized):
        return re.compile(rf"(?<![a-z0-9']){escaped}(?![a-z0-9'])")
    return re.compile(escaped)


def _normalize_for_matching(text: object) -> str:
    value = _coerce_text(text).lower()
    value = value.replace("\u2019", "'").replace("\u2018", "'")
    value = value.replace("\u201c", '"').replace("\u201d", '"')
    return re.sub(r"\s+", " ", value)


def _coerce_text(text: object) -> str:
    if text is None:
        return ""
    return str(text)
