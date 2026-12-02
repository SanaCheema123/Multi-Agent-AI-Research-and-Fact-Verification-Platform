import pytest

from diagnostics.fact_verification.phase7.normalization import normalize


@pytest.mark.parametrize(("before", "expected"), [
    ("5 mg/d", "5 mg/day"),
    ("5 mg per day", "5 mg/day"),
    ("5 milligrams per day", "5 mg/day"),
    ("0.0050 g/day", "5.0 mg/day"),
    ("a dose of 2 grams", "a dose of 2000 mg"),
    ("dose .005 mg/d and 41 % vs. placebo over 3 yrs", "dose 0.005 mg/day and 41% versus placebo over 3 years"),
    ("p<.003 and P ≥ .002; P= .01", "P < 0.003 and P ≥ 0.002; P = 0.01"),
    ("1 wk and 2 mos", "1 week and 2 months"),
    ("not superior at .25 yr in elderly adults", "not superior at 0.25 years in elderly adults"),
    ("0.1234567890123456789012345678901 g/day", "123.4567890123456789012345678901 mg/day"),
])
def test_normalization_preserves_value_and_replays_each_edit(before, expected):
    result = normalize(before)
    assert result.original == before and result.text == expected
    replay = before
    for event in result.transformations:
        assert replay[event.start:event.end] == event.before
        replay = replay[:event.start] + event.after + replay[event.end:]
    assert replay == expected
    assert not normalize(expected).transformations


@pytest.mark.parametrize("text", [
    "5 mg/kg/day", "5 g/day/kg", "5 g per day per kg", "5 g/day^2", "5 mg twice daily",
    "5 mg once weekly", "5-10 g/d", "5 - 10 g/d", "5 to 10 grams", "5 ± 2 grams",
    "1,000 g/day", "1e3 g/day", "9.8 g acceleration", "2 grams per liter", "p=3e-3",
    "P = .0030e-2", "3 m/s", "3 mg/mL", "5 mcg/day", "5 d", "3 m", "P != 0.003",
])
def test_ambiguous_and_dimensionally_incompatible_forms_are_unchanged(text):
    assert normalize(text).text == text
    assert not normalize(text).transformations
