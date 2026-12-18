import json
import tempfile
import unittest
from pathlib import Path

from src.customer import Customer


class CustomerTests(unittest.TestCase):
    def test_spoken_name_is_loaded_separately_from_account_name(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "customer.json"
            path.write_text(json.dumps({
                "name": "Qasim", "spoken_name": "قاسم",
                "loan_left": 12000, "loan_borrowed": 15000,
            }), encoding="utf-8")
            customer = Customer.load(path)
            self.assertEqual(customer.name, "Qasim")
            self.assertEqual(customer.spoken_name, "قاسم")

    def test_existing_records_can_omit_spoken_name(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "customer.json"
            path.write_text(json.dumps({
                "name": "Qasim", "loan_left": 12000, "loan_borrowed": 15000,
            }), encoding="utf-8")
            self.assertEqual(Customer.load(path).spoken_name, "")
