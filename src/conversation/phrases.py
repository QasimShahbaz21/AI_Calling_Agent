"""Every fixed Urdu sentence the assistant speaks. Change the wording here."""

import re

from src.conversation.models import CallInfo, Promise
from src.understanding.amounts import urdu_amount
from src.understanding.days import on_day

GOODBYE = "آپ کے وقت کا شکریہ، خدا حافظ۔"
ANYTHING_ELSE = "کیا آپ کچھ اور پوچھنا چاہتے ہیں؟"
SAY_AGAIN = "معذرت، کیا آپ دوبارہ کہہ سکتے ہیں؟"
ASKS_PAID = r"ادا کر|ادا ہو|دے چک|دی[ےئ] تھ|جمع|فرق|ada k|ada h|de chuk|diye|jama|paid|farq"
ASKS_BORROWED = r"لیا|لی تھی|لیے|لئے|liya|lia\b|li thi|borrow"
SILENT_CALLER_GOODBYE = "لگتا ہے آواز نہیں پہنچ رہی۔ ہم بعد میں رابطہ کریں گے۔ خدا حافظ۔"


class Phrases:
    def __init__(self, call: CallInfo) -> None:
        self.call = call

    # Opening and name check

    def greeting(self) -> str:
        return (f"السلام علیکم، میں {self.call.lender_name} کی اے آئی اسسٹنٹ "
                f"{self.call.agent_name} بات کر رہی ہوں۔ {self.ask_name()}")

    def ask_name(self) -> str:
        return f"کیا میری بات {self.call.customer_name} سے ہو رہی ہے؟"

    def ask_name_again(self) -> str:
        return (f"میں {self.call.lender_name} کی اے آئی اسسٹنٹ {self.call.agent_name} ہوں۔ "
                f"کیا آپ {self.call.customer_name} ہیں؟")

    def name_not_confirmed(self) -> str:
        return f"معذرت، میں صرف {self.call.customer_name} سے بات کر سکتی ہوں۔ شکریہ، خدا حافظ۔"

    def wrong_person(self) -> str:
        return "معذرت، آپ کا وقت لیا۔ شکریہ، خدا حافظ۔"

    def check_in(self, *, identity_confirmed: bool) -> str:
        if not identity_confirmed:
            # A yes to "can you hear me?" would be mistaken for a yes to the name.
            return f"ہیلو، {self.ask_name()}"
        return "ہیلو، کیا آپ کو میری آواز آ رہی ہے؟"

    # The loan

    def loan_summary(self) -> str:
        question = self.ask_day(Promise())
        if self.call.loan_left is None:
            return f"شکریہ۔ {question}"
        left = urdu_amount(self.call.loan_left)
        if self.call.loan_borrowed is None:
            return f"شکریہ۔ آپ کے قرض میں سے {left} روپے باقی ہیں۔ {question}"
        return (f"شکریہ۔ آپ نے {self.call.lender_name} سے {urdu_amount(self.call.loan_borrowed)} روپے قرض لیا تھا، "
                f"جس میں سے {left} روپے باقی ہیں۔ {question}")

    def loan_facts(self, question: str) -> str:
        """Answer only what was asked: what is left, what was borrowed, or what was paid."""
        left = urdu_amount(self.call.loan_left)
        if self.call.loan_borrowed is None:
            return f"آپ کے قرض میں سے {left} روپے باقی ہیں۔"
        borrowed = urdu_amount(self.call.loan_borrowed)
        if re.search(ASKS_PAID, question, re.I):
            paid = urdu_amount(self.call.loan_borrowed - self.call.loan_left)
            return f"آپ نے {borrowed} روپے قرض لیا تھا، جس میں سے {paid} روپے ادا ہو چکے ہیں اور {left} روپے باقی ہیں۔"
        if re.search(ASKS_BORROWED, question, re.I):
            return f"آپ نے {borrowed} روپے قرض لیا تھا، جس میں سے {left} روپے باقی ہیں۔"
        return f"آپ کے قرض میں سے {left} روپے باقی ہیں۔"

    def left_after(self, amount: int) -> str:
        left = urdu_amount(self.call.loan_left - amount)
        return f"{urdu_amount(amount)} روپے دینے کے بعد {left} روپے باقی رہیں گے۔"

    # Asking for the payment

    def ask_day(self, promise: Promise) -> str:
        amount = f"{urdu_amount(promise.amount)} روپے" if promise.amount else "یہ رقم"
        due = f"{self.call.due_date} تک " if self.call.due_date else ""
        return f"آپ {amount} {due}کس دن ادا کر سکیں گے؟"

    def ask_exact_day(self, vague_day: str) -> str:
        return f"ٹھیک ہے، {vague_day}۔ کیا آپ کوئی ایک دن یا تاریخ بتا سکتے ہیں؟"

    def ask_earlier(self, far_day: str) -> str:
        return f"ٹھیک ہے، {far_day}۔ کیا اس سے پہلے کچھ رقم ادا کرنا ممکن ہے؟"

    def ask_amount(self, day: str) -> str:
        return f"آپ {on_day(day)} کتنی رقم ادا کر سکیں گے؟"

    def ask_amount_and_day(self) -> str:
        return "آپ کتنی رقم اور کس دن ادا کر سکیں گے؟"

    def ask_other_day(self) -> str:
        return "کوئی بات نہیں۔ پھر آپ کس دن ادائیگی کر سکیں گے؟"

    def read_back(self, promise: Promise) -> str:
        full = "پورے " if promise.amount == self.call.loan_left else ""
        return (f"آپ {full}{urdu_amount(promise.amount)} روپے {on_day(promise.day)} ادا کریں گے، "
                "کیا یہ درست ہے؟")

    def ask_yes_or_no(self, promise: Promise) -> str:
        return (f"معذرت، میں سمجھ نہیں پائی۔ آپ {urdu_amount(promise.amount)} روپے {on_day(promise.day)} "
                "ادا کریں گے، کیا یہ درست ہے؟ جی یا نہیں میں بتا دیجیے۔")

    def one_payment_at_a_time(self) -> str:
        return "میں ایک وقت میں ایک ہی ادائیگی درج کر سکتی ہوں۔ پہلی ادائیگی کی رقم اور دن بتا دیجیے۔"

    def too_much(self) -> str:
        return f"آپ کے ذمے صرف {urdu_amount(self.call.loan_left)} روپے باقی ہیں۔"

    def promise_thanks(self, promise: Promise) -> str:
        text = f"شکریہ، آپ {on_day(promise.day)} {urdu_amount(promise.amount)} روپے ادا کریں گے۔"
        if self.call.loan_left and promise.amount < self.call.loan_left:
            text += f" اس کے بعد {urdu_amount(self.call.loan_left - promise.amount)} روپے باقی رہیں گے۔"
        return text

    def instalments(self) -> str:
        return (f"قسطوں کی منظوری {self.call.lender_name} ہی دے سکتے ہیں، لیکن آپ پہلی ادائیگی بتا سکتے ہیں۔ "
                + self.ask_amount_and_day())

    # A caller who is not sure, cannot pay or refuses

    def ask_certain_day(self) -> str:
        return "کوئی بات نہیں، میں اسے پکا وعدہ نہیں سمجھ رہی۔ کیا کوئی ایسا دن ہے جب آپ یقین سے ادائیگی کر سکیں؟"

    def leave_undecided(self) -> str:
        return f"ٹھیک ہے، جب دن طے ہو جائے تو {self.call.lender_name} کو بتا دیجیے گا۔ {GOODBYE}"

    def sorry_cannot_pay(self) -> str:
        return "مجھے افسوس ہے، میں آپ کی مشکل سمجھتی ہوں۔ کیا تھوڑی سی رقم یا کچھ دن بعد کی ادائیگی ممکن ہے؟"

    def accept_cannot_pay(self) -> str:
        return (f"میں سمجھ گئی، ابھی ادائیگی ممکن نہیں۔ حالات بہتر ہوں تو {self.call.lender_name} "
                f"سے رابطہ کر لیجیے گا۔ {GOODBYE}")

    def ask_why_refused(self) -> str:
        return "میں سمجھ گئی۔ کیا ادائیگی میں کوئی مشکل ہے جو آپ بتانا چاہیں؟"

    def accept_refusal(self) -> str:
        return f"ٹھیک ہے، میں آپ کی بات سمجھ گئی۔ {GOODBYE}"

    # Things only the lender can settle

    def already_paid(self) -> str:
        record = ""
        if self.call.loan_left:
            record = f"میرے ریکارڈ میں ابھی {urdu_amount(self.call.loan_left)} روپے باقی ہیں، اس لیے "
        return (f"بتانے کا شکریہ۔ {record}براہ کرم ادائیگی کی رسید کے ساتھ {self.call.lender_name} "
                f"سے تصدیق کر لیں۔ {ANYTHING_ELSE}")

    def dispute(self) -> str:
        return (f"میں سمجھ گئی، آپ اس ریکارڈ سے اختلاف کر رہے ہیں۔ اس کی تصدیق {self.call.lender_name} "
                f"سے کرانا ضروری ہے۔ {ANYTHING_ELSE}")

    def agreed_with_lender(self) -> str:
        return (f"ٹھیک ہے، اگر آپ کی {self.call.lender_name} سے بات ہو چکی ہے تو جو طے ہوا ہے اس کی تصدیق "
                f"انہی سے کر لیجیے گا۔ {ANYTHING_ELSE}")

    def wants_human(self) -> str:
        return (f"جی ضرور، لیکن میں یہاں سے کال منتقل نہیں کر سکتی۔ براہ کرم {self.call.lender_name} "
                f"کے تصدیق شدہ نمبر پر رابطہ کریں۔ {ANYTHING_ELSE}")

    def check_with_lender(self) -> str:
        return f"ٹھیک ہے، براہ کرم {self.call.lender_name} سے تصدیق کر لیں۔ {GOODBYE}"

    def unknown_answer(self) -> str:
        return f"یہ معلومات میرے پاس نہیں ہیں۔ براہ کرم {self.call.lender_name} سے معلوم کر لیں۔"

    # Managing the call

    def call_later(self) -> str:
        return ("ٹھیک ہے، ہم ابھی بات ختم کرتے ہیں۔ میں دوبارہ کال کا وقت طے نہیں کر سکتی، "
                f"آپ فارغ ہو کر {self.call.lender_name} سے رابطہ کر لیجیے گا۔ {GOODBYE}")

    def stop_calling(self) -> str:
        return "میں سمجھ گئی، آپ مزید بات نہیں کرنا چاہتے۔ شکریہ، خدا حافظ۔"

    def waiting(self) -> str:
        return "جی، میں انتظار کر رہی ہوں۔"

    def go_ahead(self) -> str:
        return "جی، پوچھیے۔"

    def sorry_for_trouble(self) -> str:
        return "میں معذرت چاہتی ہوں، آپ کو تکلیف ہوئی۔"

    def off_topic(self) -> str:
        return "معذرت، میں اس کال میں صرف قرض کی ادائیگی کے بارے میں بات کر سکتی ہوں۔"

    def not_clear(self) -> str:
        return "معذرت، آپ کی بات واضح نہیں ہوئی۔"

    def cannot_hear(self) -> str:
        return f"آواز واضح نہیں آ رہی۔ {GOODBYE}"
