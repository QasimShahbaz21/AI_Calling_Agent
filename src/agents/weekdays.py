"""Recognize weekday names and common observed Whisper spellings."""

import re

DAY_PATTERNS = (
    ("پیر", r"monday|mondays|munde|monday|mnde|onde|peer|pir|پیر"),
    ("منگل", r"tuesday|tues|mangal|منگل"),
    ("بدھ", r"wednesday|weds|budh|بدھ"),
    ("جمعرات", r"thursday|thurs|jumeraat|جمعرات"),
    ("جمعہ", r"friday|jumma|jummah|جمعہ|جمعے"),
    ("ہفتہ", r"saturday|hafta|hafte|ہفتہ|ہفتے"),
    ("اتوار", r"sunday|itwaar|اتوار"),
)
# Hafta/ہفتہ also means "week": "agle hafte" is next week, not Saturday.
WEEK_QUALIFIER = re.compile(
    r"(?:agle|agla|is|iss|pichle|har|ek|aik|do|teen|اگلے|اگلا|اس|پچھلے|ہر|ایک|دو|تین)\s+$", re.I,
)


def spoken_weekday(text: str) -> str | None:
    """Return the last named day, allowing 'Friday nahi Monday' corrections."""
    matches = []
    for day, pattern in DAY_PATTERNS:
        for match in re.finditer(r"(?<![\w؀-ۿ])(?:" + pattern + r")(?![\w؀-ۿ])", text, re.I):
            if day == "ہفتہ" and WEEK_QUALIFIER.search(text[:match.start()]):
                continue
            matches.append((match.start(), day))
    return max(matches)[1] if matches else None
