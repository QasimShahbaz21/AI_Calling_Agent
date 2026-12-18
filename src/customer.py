"""Load the single customer used by a local call simulation."""

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Customer:
    name: str
    loan_left: int
    loan_borrowed: int
    spoken_name: str = ""

    def loan_context(self) -> dict:
        return {
            "name": self.name, "spoken_name": self.spoken_name or self.name,
            "loan_left": self.loan_left, "loan_borrowed": self.loan_borrowed,
        }

    @classmethod
    def load(cls, path: Path) -> "Customer":
        record = json.loads(path.read_text(encoding="utf-8-sig"))
        name = record.get("name", "")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Customer data must include a name")
        spoken_name = record.get("spoken_name", "")
        if not isinstance(spoken_name, str):
            raise ValueError("spoken_name must be text")
        for field in ("loan_left", "loan_borrowed"):
            value = record.get(field)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{field} must be a nonnegative whole number of rupees")
        if record["loan_left"] > record["loan_borrowed"]:
            raise ValueError("loan_left exceeds loan_borrowed")
        return cls(name.strip(), record["loan_left"], record["loan_borrowed"], spoken_name.strip())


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


def urdu_amount(value: int) -> str:
    if value < 100:
        return SMALL_NUMBERS[value]
    for scale, label in ((10000000, "کروڑ"), (100000, "لاکھ"), (1000, "ہزار"), (100, "سو")):
        if value >= scale:
            quotient, remainder = divmod(value, scale)
            words = f"{urdu_amount(quotient)} {label}"
            return f"{words} {urdu_amount(remainder)}" if remainder else words
    raise ValueError("Unsupported amount")
