"""Build a ready-to-use Conversation from the settings and the customer record."""

from src.config import Settings
from src.conversation.conversation import Conversation
from src.conversation.interpreter import Interpreter, JsonModel
from src.conversation.models import CallInfo
from src.customer import Customer
from src.understanding.amounts import find_amounts


def create_conversation(
    model: JsonModel, settings: Settings, customer: Customer | None = None, spoken_name: str = "",
) -> Conversation:
    call = create_call_info(settings, customer, spoken_name)
    return Conversation(call, Interpreter(model, call))


def create_call_info(settings: Settings, customer: Customer | None = None, spoken_name: str = "") -> CallInfo:
    if customer is None:
        return CallInfo(
            customer_name=spoken_name or settings.customer_name,
            lender_name=settings.lender_name, agent_name=settings.agent_name,
            loan_left=_read_amount(settings.repayment_amount), due_date=settings.repayment_date,
            company_facts=_read_company(settings),
        )
    return CallInfo(
        customer_name=spoken_name or customer.spoken_name or customer.name,
        lender_name=settings.lender_name, agent_name=settings.agent_name,
        loan_left=customer.loan_left, loan_borrowed=customer.loan_borrowed,
        other_names=(customer.name, customer.spoken_name), company_facts=_read_company(settings),
    )


def _read_company(settings: Settings) -> str:
    """The lender's public facts, or nothing when the file is missing."""
    path = settings.company_file
    return path.read_text(encoding="utf-8-sig").strip() if path.is_file() else ""


def _read_amount(text: str) -> int | None:
    if not text:
        return None
    amounts = find_amounts(text)
    if len(amounts) != 1:
        raise ValueError("REPAYMENT_AMOUNT must be one amount, such as 5000 or پانچ ہزار")
    return amounts[0]
