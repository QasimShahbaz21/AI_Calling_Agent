"""Start the local Urdu voice assistant."""

import asyncio
import argparse
from pathlib import Path

from src.config import Settings
from src.services.ollama_service import OllamaService
from src.agents.conversation_graph import ConversationGraph
from src.voice.voice_agent import VoiceAgent
from src.customer import Customer, urdu_amount
from src.console import configure_console_logging


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--customer-data", type=Path, help="JSON customer record for this local session")
    parser.add_argument("--spoken-name", help="Urdu pronunciation of the customer's name")
    args = parser.parse_args()
    settings = Settings.from_env()
    configure_console_logging()
    customer_path = args.customer_data
    if customer_path is None and Path("data.json").is_file():
        customer_path = Path("data.json")
    customer = Customer.load(customer_path) if customer_path else None
    customer_name = settings.customer_name
    if customer:
        customer_name = customer.spoken_name or customer.name
    ollama = OllamaService(settings.ollama_url, settings.ollama_model)
    conversation = ConversationGraph(
        ollama, lender_name=settings.lender_name,
        agent_name=settings.agent_name,
        customer_name=args.spoken_name or customer_name,
        repayment_date="" if customer else settings.repayment_date,
        repayment_amount=urdu_amount(customer.loan_left) if customer else settings.repayment_amount,
        original_loan_amount=urdu_amount(customer.loan_borrowed) if customer else "",
        customer_record=customer.loan_context() if customer else None,
    )
    agent = VoiceAgent(settings, conversation)
    await agent.run()


if __name__ == "__main__":
    asyncio.run(main())
