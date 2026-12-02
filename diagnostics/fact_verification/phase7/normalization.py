"""Conservative, traceable normalizations for the Phase 7 diagnostic only."""

from dataclasses import dataclass
from decimal import Decimal, localcontext
import re

NUMBER = r"(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)"
# Reject numeric ranges, group separators, exponents, and ambiguous compound units.
START = r"(?<![\w.,+\-–−])(?<![0-9][ \t])"
DOSE = re.compile(
    rf"{START}(?P<number>{NUMBER})[ \t]*(?P<unit>milligrams?|grams?|mg|g)"
    r"[ \t]*(?:/[ \t]*(?:day|d)|[ \t]+per[ \t]+day)\b(?![ \t]*(?:[/·^]|per\b))", re.I
)
MASS_WORD = re.compile(rf"{START}(?P<number>{NUMBER})[ \t]+(?P<unit>grams?)\b(?![ \t]*(?:[/·^\-]|per\b))", re.I)
PVALUE = re.compile(rf"\b[pP][ \t]*(?P<op><=|>=|[=<>≤≥])[ \t]*(?P<n>{NUMBER})(?![\w.,]*[0-9]|[eE])")
PERCENT = re.compile(r"(?<=[0-9])[ \t]+%(?![\w])")
VERSUS = re.compile(r"(?<=\s)vs\.(?=[ \t]+\S)", re.I)
DURATION = re.compile(rf"{START}(?P<n>{NUMBER})[ \t]+(?P<unit>yrs?|wks?|mos?)\b(?![ \t]*[/·^])", re.I)
LEADING_ZERO = re.compile(rf"{START}\.(?=[0-9]+\b)(?![0-9]+[eE])")
RANGE_PREFIX = re.compile(r"[0-9][ \t]*(?:[-–−,±]|to)[ \t]*$", re.I)
DOSE_PREFIX = re.compile(r"\b(?:dose|dosage) of[ \t]+$", re.I)


@dataclass(frozen=True)
class Transformation:
    rule: str
    start: int
    end: int
    before: str
    after: str


@dataclass(frozen=True)
class Normalization:
    original: str
    text: str
    transformations: tuple[Transformation, ...]


def milligrams(match):
    number = match["number"]
    if match["unit"].lower() in {"g", "gram", "grams"}:
        with localcontext() as exact:
            exact.prec = len(number) + 3
            number = format(Decimal(number).scaleb(3), "f")
    elif number.startswith("."):
        number = "0" + number
    return number


def duration(match):
    unit = {"yr": "year", "wk": "week", "mo": "month"}[match["unit"].lower()[:2]]
    number = match["n"]
    return f"{number} {unit}{'' if Decimal(number) == 1 else 's'}"


def normalize(text: str) -> Normalization:
    """Apply fixed rules and log offsets in the text immediately before each edit."""
    original = text
    events = []
    rules = (
        ("daily_mass_dose", DOSE, lambda m: f"{milligrams(m)} mg/day"),
        ("explicit_gram_mass", MASS_WORD, lambda m: f"{milligrams(m)} mg"),
        ("p_value_format", PVALUE, lambda m: f"P {m['op']} {m['n'].zfill(len(m['n']) + m['n'].startswith('.'))}"),
        ("percent_spacing", PERCENT, lambda _: "%"),
        ("versus_abbreviation", VERSUS, lambda _: "versus"),
        ("duration_abbreviation", DURATION, duration),
        ("decimal_leading_zero", LEADING_ZERO, lambda _: "0."),
    )
    for rule, pattern, replacement in rules:
        delta = 0
        pieces, cursor = [], 0
        for match in pattern.finditer(text):
            if rule == "explicit_gram_mass" and not DOSE_PREFIX.search(text[:match.start()]):
                continue
            if rule in ("daily_mass_dose", "explicit_gram_mass", "duration_abbreviation") and RANGE_PREFIX.search(
                text[:match.start()]
            ):
                continue
            before, after = match[0], replacement(match)
            if before == after:
                continue
            start, end = match.span()
            pieces.extend((text[cursor:start], after))
            cursor = end
            events.append(Transformation(rule, start + delta, end + delta, before, after))
            delta += len(after) - len(before)
        if pieces:
            text = "".join([*pieces, text[cursor:]])
    return Normalization(original, text, tuple(events))
