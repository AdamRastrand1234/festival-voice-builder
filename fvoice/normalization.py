"""Expand written numbers and spoken symbols after transcription language detection."""

from functools import lru_cache
from itertools import chain, pairwise
import re
import unicodedata

from .symbols import MATH, SINGULAR, SYMBOLS


# A single separator followed by three digits can denote either grouping or a
# decimal. Use the language for that case, and accept either decimal mark otherwise.
_GROUP_MARK = {"en": ",", "mt": ",", **dict.fromkeys("da de el es hr it nl pt ro sl".split(), ".")}
_NUMBER = r"""
    (?: [1-9]\d{0,2}(?:[ \u00a0\u202f]\d{3}(?!\d))+(?:[.,]\d+)?
      | [1-9]\d{0,2}(?:,\d{3}(?!\d))+(?:\.\d+)?
      | [1-9]\d{0,2}(?:\.\d{3}(?!\d))+(?:,\d+)?
      | \d+(?:[.,]\d+)?
      | (?<![\w.,])[.,]\d+ )
"""
_TOKEN = re.compile(rf"""
    (?P<money>[$€£]\s*)?(?P<number>{_NUMBER})
    | (?P<equals>\blikamed\b)
    | (?P<quoted>(?<=["'“”‘’«„])[.,?!:;/-](?=["'“”‘’»]))
    | <= | >= | != | == | [=+−×÷<>≠≤≥±%‰&@\#°€$£/*-]
    | (?:(?<=\d)|(?<=\d\s))x(?=\s?\d)
""", re.VERBOSE | re.IGNORECASE)
_ALIASES = {"<=": "≤", ">=": "≥", "!=": "≠", "==": "=", "-": "−", "/": "÷",
            "*": "×", "x": "×", "X": "×"}


def _maltese(value):
    # The converter orders tens before units in Maltese and lacks the teens
    # and dual forms. Use the Maltese cardinal construction instead.
    if value < 11:
        return num_word(value, "mt")
    if value < 20:
        return "ħdax tnax tlettax erbatax ħmistax sittax sbatax tmintax dsatax".split()[value - 11]
    if value < 100:
        tens, ones = divmod(value, 10)
        return (num_word(ones, "mt") + " u " if ones else "") + num_word(tens * 10, "mt")
    if value < 1000:
        count, rest = divmod(value, 100)
        head = ("", "mija", "mitejn", "tliet mija", "erba’ mija", "ħames mija",
                "sitt mija", "seba’ mija", "tmien mija", "disa’ mija")[count]
    elif value < 1_000_000:
        count, rest = divmod(value, 1000)
        if count <= 10:
            head = ("", "elf", "elfejn", "tlett elef", "erbat elef", "ħamest elef",
                    "sitt elef", "sebat elef", "tmint elef", "disat elef", "għaxart elef")[count]
        else:
            head = _maltese(count).replace("mija", "mitt")
            head += "-il elf" if 11 <= count % 100 <= 19 else " elf"
    else:
        scale, unit = (1_000_000_000, "biljun") if value >= 1_000_000_000 else (1_000_000, "miljun")
        count, rest = divmod(value, scale)
        if count == 1:
            head = unit
        elif count <= 10:
            prefix = ("", "", "żewġ", "tliet", "erba’", "ħames", "sitt", "seba’", "tmien", "disa’", "għaxar")
            head = prefix[count] + " " + unit + "i"
        else:
            head = _maltese(count) + ("-il " if 11 <= count % 100 <= 19 else " ") + unit
    return head + (" u " + _maltese(rest) if rest else "")


@lru_cache(maxsize=4096)
def num_word(value, language):
    # Keep importing fvoice.transcribe inexpensive for the launcher and installer.
    from num2words2 import num2words

    return num2words(value, lang=language)


def _digits(digits, language):
    return " ".join(num_word(int(digit), language) for digit in digits)


def _number(raw, language):
    raw = "".join(raw.split())
    if not raw.isascii():
        raw = "".join(str(unicodedata.decimal(c)) if c.isdecimal() else c for c in raw)
    if "," in raw and "." in raw:
        raw = raw.replace("," if raw.rfind(".") > raw.rfind(",") else ".", "")
    for mark in ",.":
        if raw.count(mark) > 1 or (mark == _GROUP_MARK.get(language) and
                                   re.fullmatch(r"[1-9]\d{0,2}" + re.escape(mark) + r"\d{3}", raw)):
            raw = raw.replace(mark, "")
    whole, _, fraction = raw.replace(",", ".").partition(".")
    whole = whole or "0"
    # Keep leading zeros and avoid interpreting long identifiers as huge quantities.
    if len(whole) > 15 or (len(whole) > 1 and whole.startswith("0")):
        spoken = _digits(whole, language)
    else:
        try:
            spoken = _maltese(int(whole)) if language == "mt" else num_word(int(whole), language)
        except OverflowError:
            # The maximum supported cardinal varies by language.
            spoken = _digits(whole, language)
    if fraction:
        spoken += " " + MATH[language]["decimal"] + " " + _digits(fraction, language)
    return spoken, whole if not fraction else None


def _symbol(symbol, language, quantity):
    if symbol in MATH[language]:
        default = MATH[language][symbol]
    else:
        default = SYMBOLS[language][symbol]
    if quantity is None:
        return default

    if symbol == "%":
        last = int(quantity[-2:])
        if language in {"ru", "uk"} and not 11 <= last <= 14:
            if last % 10 == 1:
                return "процент" if language == "ru" else "відсоток"
            if 2 <= last % 10 <= 4:
                return "процента" if language == "ru" else "відсотки"
        if language in {"cs", "sk"} and quantity in {"2", "3", "4"}:
            return "procenta" if language == "cs" else "percentá"
        if language == "sl":
            return {1: "odstotek", 2: "odstotka", 3: "odstotki", 4: "odstotki"}.get(last, default)
        if language == "lt":
            if last % 10 == 0 or 11 <= last <= 19:
                return "procentų"
            if last % 10 == 1:
                return "procentas"
        if language == "lv" and last % 10 == 1 and last != 11:
            return "procents"
    if quantity == "1":
        return SINGULAR.get(language, {}).get(symbol, default)
    return default


def _expansions(text, language):
    quantity = None
    previous_end = 0
    for match in _TOKEN.finditer(text):
        start, end = match.span()
        before, after = text[start - 1:start], text[end:end + 1]
        if text[previous_end:start].strip():
            quantity = None
        previous_end = end
        raw = match[0]
        if match["number"]:
            spoken, quantity = _number(match["number"], language)
            unit = raw[0] if match["money"] else text[end:].lstrip()[:1]
            if quantity == "1" and unit in {"%", "‰", "°", "€", "$", "£"}:
                spoken = {"sv": "ett" if unit == "£" else "en", "de": "ein", "it": "un",
                          "es": "un", "sl": "en", "ro": "un"}.get(language, spoken)
            if unit == "%" and quantity in {"1", "2"} and language in {"cs", "sk"}:
                spoken = "jedno" if quantity == "1" else ("dvě" if language == "cs" else "dve")
            if match["money"]:
                spoken += " " + _symbol(raw[0], language, quantity)
        elif match["equals"]:
            if language != "sv":
                continue
            spoken = "Lika med" if raw[0].isupper() else "lika med"
        elif match["quoted"]:
            spoken = SYMBOLS[language][raw]
        else:
            # Do not turn hyphenated words, dialogue dashes or paths into maths.
            if raw in "-/*":
                left = text[:start].rstrip()[-1:]
                right = text[end:].lstrip()[:1]
                binary = left.isdecimal() and right.isdecimal()
                negative = raw == "-" and not before.isalnum() and (
                    after.isdecimal() or (after in {".", ","} and text[end + 1:end + 2].isdecimal()))
                if not binary and not negative:
                    continue
            spoken = _symbol(_ALIASES.get(raw, raw), language, quantity)
            quantity = None

        yield start, end, spoken


def _replacements(text, language):
    # Separate adjacent expansions in 2+3=5 without adding spaces before punctuation.
    previous_end = -1
    spans = chain(_expansions(text, language), [(len(text), len(text), "")])
    for (start, end, spoken), (following, _, _) in pairwise(spans):
        if start == previous_end or text[start - 1:start].isalnum():
            spoken = " " + spoken
        if end < following and text[end].isalnum():
            spoken += " "
        yield start, end, spoken
        previous_end = end


def normalize_transcript(text, language):
    """Expand a clip label, leaving already spoken words and ordinary punctuation intact."""
    pieces = []
    cursor = 0
    for start, end, spoken in _replacements(text, language):
        pieces.extend((text[cursor:start], spoken))
        cursor = end
    return "".join(pieces) + text[cursor:]


def normalize_words(words, language):
    """Keep expansions on their original spans, joining only split numbers like 1 000."""
    text = " ".join(word["text"] for word in words)
    changes = iter(_replacements(text, language))
    change = next(changes, None)
    if not change:
        return words
    source = iter(words)
    result = []
    cursor = 0
    for word in source:
        end = cursor + len(word["text"])
        pieces = []
        while change and change[0] < end:
            first, last, spoken = change
            pieces.extend((text[cursor:first], spoken))
            cursor = last
            while end < last:
                following = next(source)
                end += 1 + len(following["text"])
                word = {**word, "end": max(word["end"], following["end"]),
                        "tokens": word["tokens"] + following["tokens"]}
            change = next(changes, None)
        result.append({**word, "text": "".join(pieces) + text[cursor:end]})
        cursor = end + 1
    return result


def normalize_clip(row, language):
    """Use one label for transcript review, export and voice training."""
    if not row.get("words"):
        return {**row, "language": language, "text": normalize_transcript(row["text"], language)}
    words = normalize_words(row["words"], language)
    return {**row, "language": language, "words": words, "text": " ".join(w["text"] for w in words)}
