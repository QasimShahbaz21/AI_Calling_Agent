"""Start the local Urdu voice assistant."""

import argparse
import asyncio
from pathlib import Path

from src.config import Settings
from src.console import configure_console_logging
from src.conversation.factory import create_conversation
from src.customer import Customer
from src.services.ollama_client import OllamaClient
from src.voice.voice_agent import VoiceAgent

DEFAULT_CUSTOMER_FILE = Path("data.json")


def load_customer(path: Path | None, customer_id: str | None = None) -> Customer | None:
    """Use the given file, or data.json when it exists."""
    if path is None and DEFAULT_CUSTOMER_FILE.is_file():
        path = DEFAULT_CUSTOMER_FILE
    customer = Customer.load(path, customer_id) if path else None
    if customer and customer.loan_left == 0:
        raise SystemExit(f"{customer.name} has nothing left to repay, so there is no reason to call.")
    return customer


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--customer-data", type=Path, help="JSON customer record for this local session")
    parser.add_argument("--customer-id", help="Which record to call when the customer file holds several")
    parser.add_argument("--spoken-name", default="", help="Urdu pronunciation of the customer's name")
    args = parser.parse_args()

    settings = Settings.from_env()
    configure_console_logging()
    customer = load_customer(args.customer_data, args.customer_id)
    model = OllamaClient(settings.ollama_url, settings.ollama_model)
    conversation = create_conversation(model, settings, customer, args.spoken_name)
    await VoiceAgent(settings, conversation).run()


if __name__ == "__main__":
    asyncio.run(main())
