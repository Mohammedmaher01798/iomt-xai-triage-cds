"""
Removes a patient's age and gender from free text before it is sent to the LLM.

Used by report_engine.build_llm_messages() for clinician questions and chat history. The case JSON never
contains these fields, so it does not pass through this filter. Rules cover explicit statements in English
and common Arabic words. Indirect hints (for example "pregnant" or "her husband") are not detected.
"""

from __future__ import annotations

import re

TOKEN = "[redacted]"

_UNITS = "one|two|three|four|five|six|seven|eight|nine"
_TENS = "twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety"
_WORD_NUM = (rf"(?:(?:{_TENS})(?:[\s-]+(?:{_UNITS}))?|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|"
             rf"seventeen|eighteen|nineteen|{_UNITS})")
_NUM = rf"(?:\d{{1,3}}|{_WORD_NUM})"
_SEX = r"(?:females?|males?|wom[ae]n|m[ae]n|lady|ladies|gentlem[ae]n|girls?|boys?)"
_DECADE = r"(?:teens|twenties|thirties|forties|fifties|sixties|seventies|eighties|nineties|\d0\s*['’]?s)"
# A sex letter after an age: "58F", "58 yo M", "58/F" (case-sensitive, so "58 m" stays a distance)
_LETTER = r"(?:\s*[,/(]?\s*(?-i:[MF])\b\)?)"
# A number followed by one of these is a reading, not an age
_NOT_UNIT = r"(?!\s*(?:%|mm|bpm|beats|/|°|percent|c\b|f\b)|\.?\d)"

_AGE = [
    # date or year of birth
    r"\b(?:dob|d\.o\.b\.?|date\s+of\s+birth|birth\s*date|born)\b[^,;?!\n]{0,20}?\d{4}(?:[/.-]\d{1,2}){0,2}",
    r"\b(?:dob|d\.o\.b\.?|date\s+of\s+birth|birth\s*date|born)\b[^,;?!\n]{0,10}?\d{1,2}[/.-]\d{1,2}[/.-]\d{2}\b",
    # "58-year-old", "58 years old", "58 years of age", "18-month-old", "58 yo F", "58 y/o"
    rf"\b{_NUM}[\s-]*(?:years?|yrs?|months?|weeks?|days?|y)[\s-]*(?:old|of\s+age)\b{_LETTER}?",
    rf"\b{_NUM}[\s-]*(?:y\s*/\s*o|y\.\s?o\.?|yo)(?:{_LETTER}|(?![A-Za-z]))",
    # "age 58", "aged 58", "age is 58", "ages 50-60", "58 years, F"
    rf"\bage[ds]?\b\s*(?:is|was|of|:|=|~|about|around)?\s*{_NUM}(?:\s*(?:-|–|to)\s*\d{{1,3}})?(?:\s*(?:years?|yrs?|y)\b)?{_LETTER}?",
    rf"\b{_NUM}\s*(?:years?|yrs?)\s*[,/(]?\s*(?:(?-i:[MF])\b\)?|{_SEX}\b)",
    # "58F", "58/M", "F58", "58 y F". From 90 up, "99F" is read as a Fahrenheit temperature
    r"(?<![\d./])\b[1-8]?\d\s*y?\s*/?\s*(?-i:[MF])\b",
    r"\b(?-i:[MF])\s*[,/]?\s*[1-8]?\d\b(?![\d/%]|\.\d)",
    # "in the patient's late fifties" (pronouns are already replaced)
    rf"(?<=patient's)\s+(?:early|mid|late)?[\s-]*{_DECADE}\b",
    # age groups
    r"\b(?:elderly|geriatric|middle[\s-]aged|teen[\s-]?aged?r?|adolescent|(?:sexa|septua|octo|nona)genarian)\b",
    # Arabic: "58 سنة", "عمرها 58"
    r"(?:عمر(?:ه|ها)?|العمر)\s*[:=]?\s*\d{1,3}(?:\s*(?:سنة|سنه|عام(?:ا|اً)?|سنوات))?",
    r"\d{1,3}\s*(?:سنة|سنه|عاما|عاماً|عام)(?!\w)",
]
_GENDER = [
    r"\b(?:sex|gender)\b\s*(?:is|was|:|=)?\s*(?:(?-i:[MF])\b|(?:fe)?male\b)",
    rf"\b(?:(?:young|old|older|younger)\s+)?{_SEX}\b",
    r"\b(?:mr|mrs)\b\.?",
    r"(?-i:\b(?:Ms|Miss)\b\.?(?=\s+[A-Z]))",               # "Ms Hassan", but not "ms" or "Miss any signs?"
    r"\b(?:ms|miss)\b\.?(?=\s+(?:\[redacted\]|anon-))",     # "miss [redacted]" once the name is removed
    r"(?<!\w)(?:ال)?(?:أنثى|انثى|سيدة|سيده|امرأة|امراة|رجل|بنت|ولد)(?!\w)",
    r"(?<=الجنس)\s*[:=]?\s*ذكر(?!\w)",
]
# Gendered pronouns become "the patient" / "the patient's"
_PRONOUNS = [
    (r"\b(?:his|hers)\b", "the patient's"),
    (r"\bher\b(?=\s+(?!(?:that|to|the|a|an|and|or|if|when|now|today|tonight|about|for|in|on|at|with|is|again)\b)[A-Za-z])",
     "the patient's"),
    (r"\b(?:he|she|him|her|himself|herself)\b(?:/(?:he|she|him|her)\b)?", "the patient"),
]
# "The patient is 58" (a bare number after "is")
_BARE_AGE = rf"(\b(?:the\s+patient|patient|pt)(?:'s\s+age)?\s+(?:is|was|turned|just\s+turned)\s+(?:only\s+|about\s+|around\s+|now\s+)?)\d{{1,3}}\b{_NOT_UNIT}"

_AGE_RE = [re.compile(p, re.I) for p in _AGE]
_GENDER_RE = [re.compile(p, re.I) for p in _GENDER]
_PRONOUN_RE = [(re.compile(p, re.I), r) for p, r in _PRONOUNS]
_BARE_AGE_RE = re.compile(_BARE_AGE, re.I)
_REPEATED = re.compile(r"\[redacted\](?:[\s,/-]*\[redacted\])+")


def strip_demographics(text: str) -> str:
    out = text or ""
    for rx, repl in _PRONOUN_RE:
        out = rx.sub(lambda m, r=repl: r[0].upper() + r[1:] if m.group(0)[0].isupper() else r, out)
    for rx in _AGE_RE:
        out = rx.sub(lambda m: (" " if m.group(0)[0].isspace() else "") + TOKEN, out)
    out = _BARE_AGE_RE.sub(lambda m: m.group(1) + TOKEN, out)
    for rx in _GENDER_RE:
        out = rx.sub(TOKEN, out)
    return _REPEATED.sub(TOKEN, out)
