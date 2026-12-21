"""Find the payment days a caller offers or refuses."""

import re

from src.understanding.amounts import SMALL_NUMBERS

# Includes spellings Whisper often writes for English day names, such as "mnde".
WEEKDAYS = {
    "پیر": r"monday|mondays|munde|mnde|onde|peer|pir|somwar|somvar|پیر|سوموار",
    "منگل": r"tuesday|tues|mangal|منگل",
    "بدھ": r"wednesday|weds|budh|بدھ",
    "جمعرات": r"thursday|thurs|jumeraat|جمعرات",
    "جمعہ": r"friday|jumma|jummah|jumme|جمعہ|جمعے",
    "ہفتہ": r"saturday|hafta|hafte|ہفتہ|ہفتے",
    "اتوار": r"sunday|itwaar|itwar|اتوار",
}
RELATIVE_DAYS = {
    "آج": r"aaj|today|آج",
    "کل": r"(?:kal|tomorrow|کل)(?!\s+(?:raqam|رقم|قرض|ملا))",  # کل رقم is "total amount".
    "پرسوں": r"parson|parso|پرسوں|پرسو",
}
_DATE_NUMBER = r"(?:\d{1,2}|پہلی|دوسری|تیسری|چوتھی|یکم|pehli|\w+ویں|" + "|".join(SMALL_NUMBERS[1:32]) + ")"
_MONTH = "جنوری|فروری|مارچ|اپریل|مئی|جون|جولائی|اگست|ستمبر|اکتوبر|نومبر|دسمبر"
# "پانچ تاریخ", "اگلے مہینے کی پانچ تاریخ", "بیس دسمبر" or "دس دن بعد"
CALENDAR_DATE = re.compile(
    rf"\b(?:(?:اگلے|اس)\s+(?:مہینے|ماہ)\s+(?:کی\s+)?)?{_DATE_NUMBER}\s+"
    rf"(?:تاریخ|tareekh|tarikh|{_MONTH}|دن\s+بعد|din\s+baad)\b", re.I)

# ہفتہ also means "week": "agle hafte" is next week, not Saturday.
WEEK_BEFORE = re.compile(
    r"(?:agle|agla|is|iss|pichle|har|ek|aik|do|teen|kis|اگلے|اگلا|اس|پچھلے|ہر|ایک|دو|تین|کس)\s+$", re.I)
WEEK_AFTER = re.compile(r"\s+(?:baad|mein|main|بعد|میں)\b", re.I)
NEXT_BEFORE = re.compile(r"(?:agle|agli|next|اگلے|اگلی)\s+$", re.I)
NOWADAYS = re.compile(r"\b(?:aaj\s*kal|آج\s*کل)\b", re.I)
# Whisper may hear "kal to" as "call to" when the caller talks about a day or paying.
MISHEARD_KAL = re.compile(r"(^|\s)کال تو\b(?=.*\b(?:چھٹی|دن|ادا|ادائیگی)\b)")

REFUSED = re.compile(r"\b(?:nahi|nahin|nai|nhi|no|not|نہیں|مت)\b", re.I)
# "Peer ko doon ga, pehle nahi" still offers Monday: the verb settles the day first.
OFFERED = re.compile(r"\b(?:doon|dunga|doonga|karunga|karoonga|دوں|دونگا|کروں|کرونگا)\b", re.I)
EVEN_THEN = re.compile(r"\s*(?:ko|کو)?\s*(?:bhi|بھی)\b", re.I)
NOT_CERTAIN = re.compile(r"(?:pakka|پکا)\s+(?:nahi|nahin|نہیں)", re.I)


def fix_misheard_day(text: str) -> str:
    return MISHEARD_KAL.sub(r"\1کل تو", text)


def _find_days(text: str) -> list[tuple[int, int, str]]:
    """Return (start, end, day) for every day in the text, in spoken order."""
    found = [(match.start(), match.end(), match.group()) for match in CALENDAR_DATE.finditer(text)]
    for day, pattern in (WEEKDAYS | RELATIVE_DAYS).items():
        for match in re.finditer(rf"\b(?:{pattern})\b", text, re.I):
            before, after = text[:match.start()], text[match.end():]
            if day == "ہفتہ" and (WEEK_BEFORE.search(before) or WEEK_AFTER.match(after)):
                continue
            found.append((match.start(), match.end(), day))
    return sorted(found)


def mentioned_days(text: str) -> set[str]:
    """Return every day named in the text, whether offered or refused."""
    return {day for _, _, day in _find_days(NOWADAYS.sub(" ", text))}


def offered_day(text: str) -> str | None:
    """Return the last day the caller offers, skipping refused ones like 'Friday nahi'."""
    days = offered_days(text)
    return days[-1] if days else None


def offered_days(text: str) -> list[str]:
    """Return every day the caller offers, in spoken order, skipping refused ones."""
    text = NOWADAYS.sub(" ", text)
    days = _find_days(text)
    offered = []
    for index, (start, end, day) in enumerate(days):
        next_day = days[index + 1][0] if index + 1 < len(days) else len(text)
        clause = NOT_CERTAIN.sub("", text[end:next_day])
        if EVEN_THEN.match(clause) and REFUSED.search(text[:start]):
            continue  # "Wapas nahi karunga, peer ko bhi" refuses Monday too.
        refused = REFUSED.search(clause)
        if not refused or OFFERED.search(clause[:refused.start()]):
            is_next_week = day in WEEKDAYS and NEXT_BEFORE.search(text[:start])
            offered.append(f"اگلے {day}" if is_next_week else day)
        elif offered and offered[-1] == day:
            offered.pop()  # "Kal chhutti hai, kal nahi doon ga"
    return offered


def is_exact_day(day: str) -> bool:
    """'پیر' is exact; 'اگلے ہفتے' and 'تنخواہ آنے پر' are not."""
    return bool(mentioned_days(day))


def is_far_away(day: str) -> bool:
    """'Agle saal' is too far away to ask for an exact date."""
    return bool(re.search(r"\b(?:saal|sal|year|سال)\b", day, re.I))


def on_day(day: str) -> str:
    """Add کو where Urdu needs it: 'پیر کو', but 'کل'."""
    if day in RELATIVE_DAYS or day.endswith(("بعد", "baad")) or not is_exact_day(day):
        return day
    return f"{day} کو"
