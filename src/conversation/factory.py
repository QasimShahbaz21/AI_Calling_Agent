"""Build a ready-to-use conversation from the settings and the customer record."""

from src.config import Settings
from src.conversation.conversation import Conversation
from src.conversation.interpreter import Interpreter, JsonModel
from src.conversation.llm_conversation import LlmConversation
from src.conversation.llm_prompt import build_system_prompt, load_template
from src.conversation.models import CallInfo
from src.customer import Customer
from src.understanding.amounts import find_amounts


def create_conversation(
    model: JsonModel, settings: Settings, customer: Customer | None = None, spoken_name: str = "",
) -> Conversation | LlmConversation:
    """CONVERSATION_MODE=llm lets the LLM run the call; rules keeps the code in charge."""
    call = create_call_info(settings, customer, spoken_name)
    if settings.conversation_mode == "llm":
        prompt = build_system_prompt(call, load_template(settings.prompt_file))
        return LlmConversation(call, model, prompt, settings.call_log_file)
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
        loan_left=customer.loan_left, loan_borrowed=customer.loan_borrowed, due_date=customer.due_date,
        other_names=(customer.name, customer.spoken_name), company_facts=_read_company(settings),
        customer_id=customer.id, days_overdue=customer.days_overdue,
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
