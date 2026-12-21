"""Load the customer for a local call simulation from a JSON file holding one record or a list."""

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Customer:
    name: str
    loan_left: int
    loan_borrowed: int
    spoken_name: str = ""
    id: str = ""
    due_date: str = ""
    days_overdue: int | None = None

    def loan_context(self) -> dict:
        return {
            "name": self.name, "spoken_name": self.spoken_name or self.name,
            "loan_left": self.loan_left, "loan_borrowed": self.loan_borrowed,
        }

    @classmethod
    def load(cls, path: Path, customer_id: str | None = None) -> "Customer":
        """Read one customer. A file with several records needs customer_id to pick one."""
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        if isinstance(data, dict):
            return cls.from_record(data)
        if not isinstance(data, list) or not data:
            raise ValueError("Customer data must be one record or a non-empty list of records")
        records = {str(record.get("id", index)): record for index, record in enumerate(data)}
        if customer_id is None and len(records) == 1:
            customer_id = next(iter(records))
        if customer_id not in records:
            raise ValueError(f"Pick a customer with --customer-id. Available ids: {', '.join(records)}")
        return cls.from_record(records[customer_id])

    @classmethod
    def from_record(cls, record: dict) -> "Customer":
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
        days_overdue = record.get("days_overdue")
        if days_overdue is not None and (isinstance(days_overdue, bool) or not isinstance(days_overdue, int)):
            raise ValueError("days_overdue must be a whole number of days")
        return cls(
            name.strip(), record["loan_left"], record["loan_borrowed"], spoken_name.strip(),
            id=str(record.get("id", "")), due_date=str(record.get("due_date", "")).strip(),
            days_overdue=days_overdue,
        )
