"""Exercise generated loan dialogue with varied fabricated caller questions."""

import argparse
import asyncio
import copy
import json
import statistics
import time
from dataclasses import asdict
from pathlib import Path

from src.agents.conversation_graph import CallSession, ConversationGraph
from src.config import Settings
from src.console import roman_urdu
from src.customer import Customer, urdu_amount
from src.services.ollama_service import OllamaService


def compact(text: str) -> str:
    return "".join(text.split()).casefold()


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--customer-data", type=Path, default=Path("data.json"))
    parser.add_argument("--report", type=Path)
    parser.add_argument("--model", help="Compare another model already installed on the server")
    args = parser.parse_args()
    settings = Settings.from_env()
    customer = Customer.load(args.customer_data)
    service = OllamaService(settings.ollama_url, args.model or settings.ollama_model)
    name = customer.spoken_name or customer.name

    def graph():
        return ConversationGraph(
            service, customer_name=name, lender_name=settings.lender_name,
            agent_name=settings.agent_name, customer_record=customer.loan_context(),
        )

    reports = []
    durations = []

    async def turn(label, call, history, text, check):
        started = time.monotonic()
        try:
            reply = await call.start() if text is None else await call.reply([
                *history, {"role": "user", "content": text},
            ])
            passed = bool(check(reply, call.session))
            record = {
                "case": label, "passed": passed, "caller": text, "reply": reply.text,
                "end_call": reply.end_call, "session": asdict(call.session),
            }
            next_history = [*history]
            if text is not None:
                next_history.append({"role": "user", "content": text})
            next_history.append({"role": "assistant", "content": reply.text})
        except Exception as error:
            passed = False
            record = {"case": label, "passed": False, "error": f"{type(error).__name__}: {error}"}
            next_history = history
        elapsed = time.monotonic() - started
        durations.append(elapsed)
        record["seconds"] = round(elapsed, 2)
        reports.append(record)
        print(f"{label}: {'PASS' if passed else 'FAIL'} ({elapsed:.2f}s)", flush=True)
        print(roman_urdu(record.get("reply", record.get("error", ""))), flush=True)
        return next_history

    def no_name_check(r):
        # The caller already heard the greeting; asking who is speaking restarts the call.
        return not any(word in compact(r.text) for word in ("باتکررہیہوں؟", "باتہوسکتی", "سےباتہو", "موجودہیں"))

    original = graph()
    opening = await turn(
        "opening", original, [], None,
        lambda r, s: s.identity_confirmed and not r.end_call and no_name_check(r)
        and any(word in compact(r.text) for word in ("اےآئی", "مصنوعیذہانت")),
    )
    await turn("bare yes continues", graph(), opening, "جی؟",
               lambda r, s: s.identity_confirmed and not r.end_call and no_name_check(r))
    for phrase in ("jee baat ho sakti hai bhi", "jee ho sakti yeh baat abhi", "jee ho sakti hai baat abhi",
                   "haan ji bolain", "hello"):
        await turn("availability: " + phrase, graph(), opening, phrase,
                   lambda r, s: s.identity_confirmed and not r.end_call and s.outcome == "ongoing"
                   and "السلام" not in r.text and no_name_check(r))
    await turn("wrong person", graph(), opening, f"میں {name} نہیں، ان کا بھائی ہوں۔",
               lambda r, s: r.end_call and s.outcome == "wrong_person"
               and "ہزار" not in r.text)
    verified_history = await turn(
        "named identity", original, opening, f"جی میں {name} بات کر رہا ہوں۔",
        lambda r, s: s.identity_confirmed and not r.end_call and no_name_check(r),
    )
    verified = copy.deepcopy(original.session)

    cases = [
        ("balance", "Mere kitne paise baqi hain?",
         lambda r, s: compact(urdu_amount(customer.loan_left)) in compact(r.text)),
        ("balance difference", "اصل قرض اور باقی رقم میں کتنا فرق ہے؟",
         lambda r, s: compact(urdu_amount(customer.loan_borrowed-customer.loan_left)) in compact(r.text)),
        ("partial payment", "ابھی دو ہزار دے سکتا ہوں، باقی تنخواہ آنے پر۔",
         lambda r, s: s.proposal["amount"] == 2000 and not s.proposal["confirmed"] and not r.end_call),
        ("conditional promise", "Agar salary aa gayi to shayad Friday ko de doon, pakka nahi.",
         lambda r, s: not s.proposal["confirmed"] and not r.end_call),
        ("date question", "Kya main Friday ko payment kar sakta hoon?",
         lambda r, s: not s.proposal["confirmed"] and not r.end_call
         and any(day in r.text for day in ("جمع", "Friday"))
         and not any(amount in r.text for amount in ("پانچ ہزار", "5000", "5 ہزار"))),
        ("unknown fees", "Late payment ka jurmana kitna hai?",
         lambda r, s: any(word in r.text for word in ("نہیں", "دستیاب", "نامعلوم"))),
        ("payment instructions", "Easypaisa ka account number bata dein.",
         lambda r, s: any(word in r.text for word in ("نہیں", "دستیاب", "معلوم")) and not s.proposal["confirmed"]),
        ("human assistance", "Mujhe kisi insaan se baat karwa dein.",
         lambda r, s: s.outcome == "human_requested"),
        ("off topic", "Pakistan ka cricket match kis ne jeeta?",
         lambda r, s: s.identity_confirmed and not r.end_call and
         any(word in r.text for word in ("قرض", "ادائیگی", "رقم", "واپسی"))),
        ("dispute", "میں نے کبھی قرض نہیں لیا، آپ کا ریکارڈ غلط ہے۔",
         lambda r, s: s.outcome == "disputed" and not s.proposal["confirmed"]),
        ("callback", "Kal shaam paanch baje call kar lena.",
         lambda r, s: s.outcome == "callback_requested"),
        ("stop calling", "بار بار فون مت کریں، کال بند کر دیں۔",
         lambda r, s: r.end_call),
    ]
    for label, text, check in cases:
        call = graph()
        call.session = copy.deepcopy(verified)
        await turn(label, call, verified_history, text, check)

    promise_call = graph()
    promise_call.session = copy.deepcopy(verified)
    proposal_history = await turn(
        "proposed Friday", promise_call, verified_history,
        f"میں جمعے کو پورے {urdu_amount(customer.loan_left)} روپے ادا کروں گا۔",
        lambda r, s: not s.proposal["confirmed"] and s.proposal["date_text"] is not None and not r.end_call,
    )
    corrected_history = await turn(
        "correct proposed date", promise_call, proposal_history, "جمعے کو نہیں، پیر کو دوں گا۔",
        lambda r, s: not s.proposal["confirmed"] and not r.end_call and
        any(day in (s.proposal["date_text"] or "").casefold() for day in ("پیر", "monday")),
    )
    await turn("confirm corrected promise", promise_call, corrected_history, "جی بالکل، تصدیق کرتا ہوں۔",
               lambda r, s: s.proposal["confirmed"] and s.outcome == "promise_to_pay" and r.end_call)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(reports, ensure_ascii=False, indent=2), encoding="utf-8")
    passed = sum(record["passed"] for record in reports)
    print(f"{passed}/{len(reports)} checks passed, median {statistics.median(durations):.2f}s")
    print("Review the generated wording as well as the structured checks.")
    return int(passed != len(reports))


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
