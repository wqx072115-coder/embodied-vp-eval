"""Build order-independent object prompts from ERQA candidate options."""

from __future__ import annotations

from collections import Counter
import re

from scripts.grounding.phrase_extraction import (
    _ANNOTATION,
    _ANNOTATION_CONTEXT,
    _OPTIONS,
    extract_improved_phrases,
    question_stem,
)

_OPTION_LABEL = re.compile(r"(?<![\w.])[A-H][.)](?=\s|\[)")
_REPLY_SUFFIX = re.compile(
    r"\b(?:please\s+)?(?:answer|respond|reply)\s+(?:directly\s+)?"
    r"(?:with\s+)?(?:only\s+)?(?:the\s+)?(?:letter|correct\s+option)\b.*$",
    re.IGNORECASE | re.DOTALL,
)
_OPTION_NOISE = re.compile(
    r"\b(?:counter[- ]?clockwise|clockwise|flip(?:s|ped|ping)?|nothing|no change|"
    r"none of the above|all of the above|already in place|straight|degrees?|"
    r"forward|backward|vertically|horizontally|upward|downward|rotate|turn|walk|stop|wait|"
    r"(?:arrow|marker|point|label)\s*[#:]?\s*\d+)\b",
    re.IGNORECASE,
)
_ENTITY_SELECTION = re.compile(
    r"\b(?:sort|rank|match|identify|which|what (?:is|are|object|objects))\b",
    re.IGNORECASE,
)
_STATE_OR_ACTION = re.compile(
    r"\b(?:what(?: is| are|'s) the (?:state|status|action|direction|way)|"
    r"which (?:action|direction|way|route|trajectory|state|step)\b)",
    re.IGNORECASE,
)


def split_options(question: str) -> list[str]:
    """Read all labeled choices, including inline choices, after the stem."""
    delimiter = _OPTIONS.search(question)
    if delimiter is None:
        return []
    if question[delimiter.start()] == "A" and delimiter.group()[1] in ".)":
        body = question[delimiter.start() :]
    else:
        body = question[delimiter.end() :]
    body = _REPLY_SUFFIX.sub("", body)
    labels = list(_OPTION_LABEL.finditer(body))
    return [
        body[label.end() : labels[index + 1].start() if index + 1 < len(labels) else len(body)].strip(" \t\r\n.;")
        for index, label in enumerate(labels)
    ]


def _candidates(option: str, stem: str) -> set[str]:
    text = _OPTION_NOISE.sub(" ; ", option)
    if _ANNOTATION_CONTEXT.search(stem) or re.search(r"\b(?:circle|marker|arrow|number|point)\b", stem, re.I):
        text = _ANNOTATION.sub(" ; ", text)
    # Preserve lexical compounds and apostrophes inside brand names.
    text = re.sub(r"\bback[ -]rest\b", "backrest", text, flags=re.I)
    text = re.sub(r"(?<=\w)['’](?!s\b)(?=\w)", "", text, flags=re.I)
    return set(extract_improved_phrases(text, max_phrases=len(text)))


def extract_option_aware_phrases(question: str, max_phrases: int = 5) -> tuple[list[str], dict]:
    """Keep stem prompts and allocate remaining slots to eligible option entities."""
    stem = question_stem(question)
    stem_phrases = extract_improved_phrases(question, max_phrases=max_phrases)
    options = split_options(question)
    support = Counter(phrase for option in options for phrase in _candidates(option, stem))
    ranked = sorted(support, key=lambda phrase: (-support[phrase], -len(phrase.split()), phrase))
    stem_set = set(stem_phrases)
    covered = [
        phrase for phrase in ranked
        if phrase in stem_set or (" " not in phrase and any(text.endswith(" " + phrase) for text in stem_set))
    ]
    uncovered = [phrase for phrase in ranked if phrase not in covered]
    supplement = not stem_phrases or (
        _ENTITY_SELECTION.search(stem) is not None and _STATE_OR_ACTION.search(stem) is None
    )
    free_slots = max(0, max_phrases - len(stem_phrases))
    added = uncovered[:free_slots] if supplement else []
    return stem_phrases + added, {
        "option_count": len(options),
        "stem_phrases": stem_phrases,
        "option_candidates": ranked,
        "option_support": {phrase: support[phrase] for phrase in ranked},
        "covered_by_stem": covered,
        "added_option_phrases": added,
        "omitted_for_budget": uncovered[free_slots:] if supplement else [],
        "omitted_by_policy": [] if supplement else uncovered,
    }
