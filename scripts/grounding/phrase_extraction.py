"""Deterministic English noun-phrase heuristics for visual grounding."""

from __future__ import annotations

import re

# Option delimiters used by ERQA, including inline pointing choices.
_OPTIONS = re.compile(r"\b(?i:choices|options)\s*:|(?<!\S)A[.)]\s+")
_TOKEN = re.compile(r"[a-z0-9]+(?:-[a-z]+)*|[^\w\s]")
_COORDINATE_CLAUSE = re.compile(
    r"\b(?:image point coordinates|(?:the\s+)?(?:2d\s+)?coordinates)\s+"
    r"(?:are|use|range)\b[^.!?]*",
    re.IGNORECASE,
)
_VIEWPOINT = re.compile(
    r"\b(?:in relation to (?:the )?camera|(?:the )?camera['’]s (?:position|view)|"
    r"(?:first|second|third|fourth|last|previous|next|following) (?:image|frame|view)|"
    r"(?:image|frame|view)\s*\d+)\b",
    re.IGNORECASE,
)
_ANNOTATION = re.compile(
    r"\b(?:red |blue |green |yellow |pink |purple |orange |white |black )?"
    r"(?:arrows?|circles?|dots?|markers?|crosshairs?)\b",
    re.IGNORECASE,
)
_ANNOTATION_CONTEXT = re.compile(
    r"\b(?:mark(?:s|ed|ing)?|highlight(?:s|ed|ing)?|indicat(?:e|es|ed|ing))\b|"
    r"\b(?:matches?|same as)\b.*\b(?:image|frame|view)\b",
    re.IGNORECASE,
)
_MATERIAL = set("""
    wood wooden metal metallic plastic glass paper rubber ceramic steel stone cardboard fabric leather
""".split())
_VISUAL_MODIFIER = _MATERIAL | set("""
    red blue green yellow black white orange purple pink brown gray grey silver gold
    circular round square triangular rectangular striped dotted small large big tiny toy
    electrical vertical horizontal left right upper lower closed empty full
    washing cutting cooking dining lifting
""".split())
_BOUNDARY = set("""
    a an the and or but if then as than although because of in on at to for from under
    over above below beside before after behind around through across within into with without
    between towards toward out up down back off by about along against
    are is was were been be being will would can could should shall may might must do does did
    have has had having it its he she they their them his her you your i we our me my
    this that these those there here all any each both same other none only someone anyone how what which
    where when why who whose identify describe choose select determine tell show shows shown
    ask need needs want wants like help please answer directly letter correct option
    next previous following first second third fourth fifth last two three four several
    many few most more less far near closest closer optimal better best top bottom
    image images picture photo frame frames view views angles camera cameras
    point points coordinate coordinates correspondence format axis axes normalized top-left
    bottom-right corner corners center location position route direction directions magnitude
    numbers values number degree degrees way order progress task action step movement
    state object objects thing things part parts area region side contact color colour
    meaningful semantically spatial relation medium heat possible approximately closely taken given
""".split())
_INTERACTION = set("""
    stir rotate fit open close place placing put pick grab grasp lift reach push pull
    hold move carry turn tighten loosen plug insert take remove connect touch press
    cut sort slide pour set use visit encounter
""".split())
_VERBS = _INTERACTION | set("""
    trying try make making accomplish completing complete match matches marked marks
    picked reaches pushes standing stand sitting sit turned turns turned get goes going
    go become means corresponds used happens occur assumed assuming align switch change indicated
""".split())
_VERBS |= {f"{verb}{suffix}" for verb in _VERBS for suffix in ("s", "es", "ed")}
_GENERIC_HEAD = {"person", "robot", "room", "device", "tool", "surface"}
_ING_NOUNS = {"ceiling", "flooring", "clothing", "ring", "spring", "string", "railing", "lighting", "building", "painting"}


def question_stem(question_text: str) -> str:
    """Return the full question before the multiple-choice options."""
    return _OPTIONS.split(question_text, maxsplit=1)[0].strip()


def extract_improved_phrases(question_text: str, max_phrases: int = 5) -> list[str]:
    """Rank noun-like spans using interaction cues and explicit visual attributes."""
    stem = question_stem(question_text)
    # A shape being made out of other objects is a desired outcome, not a source object.
    stem = re.sub(r"\b(?:make|making|form|forming)\s+(?:an?\s+|the\s+)?[^,.!?]+?\s+out of\b", " out of ", stem, flags=re.I)
    if _ANNOTATION_CONTEXT.search(stem):
        stem = _ANNOTATION.sub(" ", stem)
    stem = _COORDINATE_CLAUSE.sub(" ", stem)
    stem = _VIEWPOINT.sub(" ", stem)
    stem = re.sub(r"\[[^\]]*\]", " ", stem.lower())
    stem = re.sub(r"['’]s\b", " of ", stem)

    candidates: dict[str, int] = {}
    span: list[str] = []
    interaction = 0
    for token in (*_TOKEN.findall(stem), "."):
        modifier = token in _VISUAL_MODIFIER
        verb = token in _VERBS or (
            token.endswith("ing") and token not in _ING_NOUNS and not modifier
        )
        # Spatial/language scaffolding terminates a span. The remaining adjacent
        # content words can form a compound, including a hyphenated token.
        if token[0].isalpha() and not verb and (token not in _BOUNDARY or modifier):
            span.append(token)
            continue

        nouns = [word for word in span if word not in _VISUAL_MODIFIER or word in _MATERIAL]
        if nouns:
            phrase = " ".join(span)
            compound = len(span) > 1 or "-" in phrase
            score = 2 * (nouns[-1] not in _GENERIC_HEAD) + compound + (interaction > 0)
            candidates[phrase] = max(candidates.get(phrase, 0), score)
        span.clear()
        if token in _INTERACTION:
            interaction = 3
        elif not token[0].isalpha():
            interaction = 0
        else:
            interaction = max(0, interaction - 1)

    # Prefer a modified mention over a second bare mention of the same final noun.
    qualified = {phrase.split()[-1] for phrase in candidates if " " in phrase}
    ranked = sorted(candidates, key=candidates.__getitem__, reverse=True)
    return [phrase for phrase in ranked if phrase not in qualified][:max_phrases]
