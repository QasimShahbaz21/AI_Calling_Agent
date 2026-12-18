"""Roman Urdu display for speech diagnostics, independent of model inputs."""

import re
import unicodedata

from loguru import logger


WORDS = {
    "السلام": "Assalam", "علیکم": "alaikum", "میں": "main",
    "فائزہ": "Faiza", "حکیم": "Hakeem", "قاسم": "Qasim", "حمزہ": "Hamza",
    "صاحب": "sahib", "کی": "ki", "کا": "ka", "کے": "ke",
    "اے": "ae", "آئی": "aai", "اسسٹنٹ": "assistant", "بات": "baat",
    "کر": "kar", "رہی": "rahi", "رہے": "rahe", "ہوں": "hoon",
    "ہے": "hai", "ہیں": "hain", "ہو": "ho", "ہوئی": "hui",
    "کیا": "kya", "میری": "meri", "آپ": "aap", "سے": "se",
    "شکریہ": "shukriya", "نے": "ne", "جو": "jo", "قرض": "qarz",
    "لیا": "liya", "تھا": "tha", "اس": "is", "ادائیگی": "adaigi",
    "سلسلے": "silsilay", "کال": "call", "مقررہ": "muqarrara",
    "تاریخ": "tareekh", "تک": "tak", "سکتے": "sakte", "سکتی": "sakti",
    "پہلے": "pehle", "تصدیق": "tasdeeq", "لوں": "loon",
    "جی": "jee", "کوئی": "koi", "نہیں": "nahi", "جب": "jab",
    "کو": "ko", "سہولت": "sahulat", "رابطہ": "rabta", "لیجیے": "lijiye",
    "لیجیئے": "lijiye", "خدا": "Khuda", "حافظ": "hafiz",
    "معذرت": "Mazrat", "غلط": "ghalat", "شخص": "shakhs",
    "وقت": "waqt", "ذاتی": "zaati", "پیغام": "paigham", "براہ": "barah",
    "کرم": "karam", "انہیں": "unhein", "کہنے": "kehne", "کہہ": "keh",
    "دیجیے": "dijiye", "بتانے": "batane", "لیے": "liye",
    "آفیشل": "official", "ہیلپ": "help", "لائن": "line",
    "سمجھ": "samajh", "گئی": "gayi", "کس": "kis", "اعتراض": "aitraaz",
    "یا": "ya", "رقم": "raqam", "جانچ": "jaanch", "کریں": "karein",
    "کسی": "kisi", "اور": "aur", "پر": "par", "کرنے": "karne",
    "میرے": "mere", "پاس": "paas", "مکمل": "mukammal",
    "تفصیل": "tafseel", "درست": "durust", "معلومات": "maloomat",
    "درخواست": "darkhwast", "یہاں": "yahan", "واپسی": "wapsi",
    "طے": "tay", "دستیاب": "dastiyab", "اپنی": "apni",
    "طریقے": "tareeqe", "نئی": "nayi", "منظوری": "manzoori",
    "وعدہ": "wada", "ابھی": "abhi", "بتائی": "batai",
    "ممکنہ": "mumkina", "انتظام": "intezam", "واضح": "wazeh",
    "دوبارہ": "dobara", "ہمارے": "hamare", "ریکارڈ": "record",
    "مطابق": "mutabiq", "روپے": "rupay", "باقی": "baqi", "یہ": "yeh",
    "کب": "kab", "ادا": "ada", "پندرہ": "pandrah", "بارہ": "barah",
    "ہزار": "hazaar", "صفر": "sifar", "ایک": "aik", "دو": "do",
    "تین": "teen", "چار": "chaar", "پانچ": "paanch", "چھ": "chhe",
    "سات": "saat", "آٹھ": "aath", "نو": "nau", "دس": "das",
    "سو": "sau", "لاکھ": "lakh", "کروڑ": "crore", "ہیلو": "hello",
    "آواز": "aawaz", "آ": "aa", "سکا": "saka", "جواب": "jawab",
    "اکاؤنٹ": "account", "لینے": "lene", "دینے": "dene", "ادارے": "idare",
    "قسط": "qist", "گفتگو": "guftagu", "موسیقی": "moseeqi",
    "دن": "din", "بتا": "bata", "دیں": "dein", "اپنا": "apna",
    "نام": "naam", "صاف": "saaf", "مزید": "mazeed", "چاہیے": "chahiye",
}
LETTERS = str.maketrans({
    "ا": "a", "آ": "aa", "ب": "b", "پ": "p", "ت": "t", "ٹ": "t",
    "ث": "s", "ج": "j", "چ": "ch", "ح": "h", "خ": "kh", "د": "d",
    "ڈ": "d", "ذ": "z", "ر": "r", "ڑ": "r", "ز": "z", "ژ": "zh",
    "س": "s", "ش": "sh", "ص": "s", "ض": "z", "ط": "t", "ظ": "z",
    "ع": "a", "غ": "gh", "ف": "f", "ق": "q", "ک": "k", "ك": "k",
    "گ": "g", "ل": "l", "م": "m", "ن": "n", "ں": "n", "و": "o",
    "ؤ": "o", "ہ": "h", "ه": "h", "ھ": "h", "ء": "", "ئ": "i",
    "ی": "i", "ي": "i", "ے": "e", "ۃ": "h", "ة": "h",
})
URDU_WORD = re.compile(r"[\u0621-\u063a\u0641-\u065f\u0670-\u06d3]+")


def roman_urdu(text: str) -> str:
    """Render familiar call vocabulary and approximate other Urdu words."""
    def convert(match: re.Match) -> str:
        word = "".join(
            char for char in unicodedata.normalize("NFKC", match.group())
            if unicodedata.category(char) not in {"Mn", "Cf"}
        )
        return WORDS.get(word, word.translate(LETTERS))

    text = text.replace("اے آئی", "AI")
    return URDU_WORD.sub(convert, text).translate(str.maketrans({"۔": ".", "،": ",", "؟": "?"}))


def configure_console_logging() -> None:
    def display_record(record: dict) -> None:
        record["message"] = roman_urdu(record["message"])

    logger.configure(patcher=display_record)
