"""Turn rupee amounts into Urdu words, and find amounts inside spoken text."""

import re

SMALL_NUMBERS = (
    "صفر،ایک،دو،تین،چار،پانچ،چھ،سات،آٹھ،نو،دس،گیارہ،بارہ،تیرہ،چودہ،پندرہ،سولہ،سترہ،اٹھارہ،انیس،"
    "بیس،اکیس،بائیس،تئیس،چوبیس،پچیس،چھبیس،ستائیس،اٹھائیس،انتیس،"
    "تیس،اکتیس،بتیس،تینتیس،چونتیس،پینتیس،چھتیس،سینتیس،اڑتیس،انتالیس،"
    "چالیس،اکتالیس،بیالیس،تینتالیس،چوالیس،پینتالیس،چھیالیس،سینتالیس،اڑتالیس،انچاس،"
    "پچاس،اکیاون،باون،ترپن،چون،پچپن،چھپن،ستاون،اٹھاون،انسٹھ،"
    "ساٹھ،اکسٹھ،باسٹھ،تریسٹھ،چونسٹھ،پینسٹھ،چھیاسٹھ،سڑسٹھ،اڑسٹھ،انہتر،"
    "ستر،اکہتر،بہتر،تہتر،چوہتر،پچھتر،چھہتر،ستتر،اٹھہتر،اناسی،"
    "اسی،اکیاسی،بیاسی،تراسی،چوراسی،پچاسی،چھیاسی،ستاسی،اٹھاسی،نواسی،"
    "نوے،اکانوے،بانوے،ترانوے،چورانوے،پچانوے،چھیانوے،ستانوے،اٹھانوے،ننانوے"
).split("،")
SCALES = ((10000000, "کروڑ"), (100000, "لاکھ"), (1000, "ہزار"), (100, "سو"))

NUMBER_WORDS = {word: value for value, word in enumerate(SMALL_NUMBERS)} | {
    "ek": 1, "aik": 1, "do": 2, "teen": 3, "char": 4, "chaar": 4, "panch": 5, "paanch": 5, "che": 6, "chay": 6,
    "saat": 7, "aath": 8, "nau": 9, "das": 10, "gyarah": 11, "barah": 12, "pandrah": 15, "bees": 20,
    "pachees": 25, "tees": 30, "chalees": 40, "pachas": 50,
    "ڈیڑھ": 1.5, "ڈھائی": 2.5, "dedh": 1.5, "dhai": 2.5,
}
SCALE_WORDS = {word: value for value, word in SCALES} | {
    "sau": 100, "hazar": 1000, "hazaar": 1000, "thousand": 1000, "lakh": 100000,
}
AND_A_HALF = {"ساڑھے", "sarhe", "saadhe"}
GIVE_OR_TWO = {"دو", "do"}  # "paanch hazar do" means "give five thousand", not 5002.
FULL = r"\b(poor[aei]|pura|pure|saar[aei]|full|پورا|پوری|پورے|سارا|ساری|سارے|مکمل)\b"
HALF = r"\b(aadh[aei]|half|آدھا|آدھی|آدھے|نصف)\b"
LARGEST_AMOUNT = 100_000_000  # Longer digit strings are phone or account numbers.
# Speech recognition joins a number and "hazar": "dozar", "dohzar", "teenhazar".
FUSED_THOUSAND = re.compile(r"^([a-z]+?)h?a?[zj]+a*r$")
MISHEARD_SCALES = {"hzar": "hazar", "hazr": "hazar", "hajar": "hazar", "hazaar": "hazar", "hazaron": "hazar"}


def urdu_amount(value: int) -> str:
    """12000 -> بارہ ہزار"""
    if value < 100:
        return SMALL_NUMBERS[value]
    for scale, label in SCALES:
        if value >= scale:
            count, rest = divmod(value, scale)
            words = f"{urdu_amount(count)} {label}"
            return f"{words} {urdu_amount(rest)}" if rest else words
    raise ValueError("Unsupported amount")


def find_amounts(text: str) -> list[int]:
    """Return every rupee amount in the text: digits, Urdu words or Roman Urdu.

    Small numbers without "hundred" or "thousand" are skipped, because they are
    usually times, dates or instalment counts.
    """
    amounts = []
    total, number, number_word = 0, None, ""
    add_half = has_scale = False
    tokens = _split_fused(re.findall(r"\d[\d,]*|[^\W\d_]+", text.casefold()))
    for token in [*tokens, ""]:  # The empty token closes an amount at the end of the text.
        if token[:1].isdigit() or token in NUMBER_WORDS:
            number = int(token.replace(",", "")) if token[:1].isdigit() else NUMBER_WORDS[token]
            number += 0.5 if add_half else 0
            number_word, add_half = token, False
        elif token in SCALE_WORDS and number is not None:
            total += int(number * SCALE_WORDS[token])
            number, has_scale = None, True
        elif token in AND_A_HALF:
            add_half = True
        else:
            if number is not None and not (has_scale and number_word in GIVE_OR_TWO):
                total += int(number)
            if (has_scale or total >= 100) and total < LARGEST_AMOUNT:
                amounts.append(total)
            total, number, number_word, add_half, has_scale = 0, None, "", False, False
    return amounts


def _split_fused(tokens: list[str]) -> list[str]:
    """["dozar"] -> ["do", "hazar"]"""
    result = []
    for token in tokens:
        token = MISHEARD_SCALES.get(token, token)
        fused = FUSED_THOUSAND.match(token)
        if token not in SCALE_WORDS and fused and fused.group(1) in NUMBER_WORDS:
            result += [fused.group(1), "hazar"]
        else:
            result.append(token)
    return result


def names_several_amounts(text: str) -> bool:
    """True for "7000 Monday and 5000 Friday" or "half now, half later"."""
    return len(set(find_amounts(text))) > 1 or len(re.findall(HALF, text, re.I)) > 1


def offered_amount(text: str, loan_left: int | None) -> int | None:
    """Return the one amount the caller named, or None when it is missing or ambiguous."""
    amounts = set(find_amounts(text))
    if len(amounts) == 1:
        return amounts.pop()
    if not amounts and loan_left:
        if re.search(HALF, text, re.I):
            return loan_left // 2
        if re.search(FULL, text, re.I):
            return loan_left
    return None
