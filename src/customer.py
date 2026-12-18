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
