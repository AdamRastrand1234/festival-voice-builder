"""Expand written numbers and spoken symbols after transcription language detection."""

from functools import lru_cache
from itertools import chain, pairwise
import re
import unicodedata

from .symbols import MATH, SINGULAR, SYMBOLS


NORMALIZATION_VERSION = 2
_SYMBOL_VARIANTS = str.maketrans("％＋－＝／＊＜＞！．，：；＃＠＆＄∕⁄", "%+-=/*<>!.,:;#@&$//")
# A single separator followed by three digits can denote either grouping or a
# decimal. Use the language for that case, and accept either decimal mark otherwise.
_GROUP_MARK = {"en": ",", "mt": ",", **dict.fromkeys("da de el es hr it nl pt ro sl".split(), ".")}
_NUMBER = r"""
    (?: [1-9]\d{0,2}(?:[ \u00a0\u2009\u202f'’٬]\d{3}(?!\d))+(?:[.,٫]\d+)?
      | [1-9]\d{0,2}(?:,\d{3}(?!\d))+(?:\.\d+)?
      | [1-9]\d{0,2}(?:\.\d{3}(?!\d))+(?:,\d+)?
      | \d+(?:[.,٫]\d+)?
      | (?<![\w.,٫])[.,٫]\d+ )
"""
_TOKEN = re.compile(rf"""
    (?P<money>[$€£]\s*)?(?P<number>{_NUMBER})
    | (?P<equals>\blikamed\b)
    | (?P<quoted>(?<=["'“”‘’«„])[.,?!:;/-](?=["'“”‘’»]))
    | <= | >= | != | == | [=+−×÷<>≠≤≥±%‰&@\#°€$£/*-]
    | (?:(?<=\d)|(?<=\d\s))x(?=\s?\d)
""", re.VERBOSE | re.IGNORECASE)
_ALIASES = {"<=": "≤", ">=": "≥", "!=": "≠", "==": "=", "-": "−",
            "*": "×", "x": "×", "X": "×"}
_GROUP_SEPARATORS = str.maketrans("", "", " \u00a0\u2009\u202f'’٬")
_YEAR_CUES = {
    "bg": {"година", "годината"}, "hr": {"godine", "godina"}, "cs": {"rok", "roce", "roku"},
    "da": {"år", "året"}, "nl": {"jaar"}, "en": {"year"}, "et": {"aasta", "aastal"},
    "fi": {"vuosi", "vuonna", "vuoden"}, "fr": {"an", "année"}, "de": {"jahr", "jahre"},
    "el": {"έτος", "έτους"}, "hu": {"év", "évben"}, "it": {"anno"},
    "lv": {"gads", "gadā"}, "lt": {"metai", "metais"}, "mt": {"sena"}, "pl": {"rok", "roku"},
    "pt": {"ano"}, "ro": {"an", "anul"}, "sk": {"rok", "roku"}, "sl": {"leto", "leta", "letu"},
    "es": {"año"}, "sv": {"år", "året", "årtalet"}, "ru": {"год", "года"}, "uk": {"рік", "року", "році"},
}
_ORAL_INTEGER = re.compile(r"(\d{2,15})([.,?!:;]?)$")
_NUMBER_WORDS = re.compile(r"[^\W\d_]+(?:[ '’-][^\W\d_]+)*$")
_ARITHMETIC = r"(?:<=|>=|!=|==|[=<>≠≤≥+−×÷*])"
_OPERAND = r"\s*[+-−]?\s*\d+(?:[.,٫]\d+)?\s*"
_SIGNED_OPERAND = re.compile(r"\s*[+-−]\s*\d")
_EQUATION_RIGHT = re.compile(_OPERAND + _ARITHMETIC)
_EQUATION_LEFT = re.compile(_ARITHMETIC + _OPERAND + "$")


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
def num_word(value, language, form="cardinal"):
    # Keep importing fvoice.transcribe inexpensive for the launcher and installer.
    from num2words2 import num2words

    if language == "sk" and 1000 <= value < 10_000:
        thousands, rest = divmod(value, 1000)
        prefix = ("", "", "dve", "tri", "štyri", "päť", "šesť", "sedem", "osem", "deväť")[thousands]
        return prefix + "tisíc" + (num2words(rest, lang="sk").replace(" ", "") if rest else "")
    return num2words(value, lang=language, to=form)


def _digits(digits, language):
    return " ".join(num_word(int(digit), language) for digit in digits)


def _year_word(value, language):
    if language == "sv" and 1100 <= value < 2100:
        century, rest = divmod(value, 100)
        return num_word(century, language) + "hundra" + (num_word(rest, language) if rest else "")
    if language == "mt":
        return _maltese(value)
    return num_word(value, language, "year")


def _number(raw, language, year=False):
    raw = raw.translate(_GROUP_SEPARATORS)
    if not raw.isascii():
        raw = "".join(str(unicodedata.decimal(c)) if c.isdecimal() else c for c in raw)
    if "٫" in raw:
        whole, _, fraction = raw.partition("٫")
    else:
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
            value = int(whole)
            if year and not fraction and len(whole) == 4:
                spoken = _year_word(value, language)
            else:
                spoken = _maltese(value) if language == "mt" else num_word(value, language)
        except OverflowError:
            # The maximum supported cardinal varies by language.
            spoken = _digits(whole, language)
    if fraction:
        spoken += " " + MATH[language]["decimal"] + " " + _digits(fraction, language)
    return spoken, whole if not fraction else None


def oral_integer(label):
    """Return a short ungrouped integer and its trailing punctuation."""
    return _ORAL_INTEGER.fullmatch(label.translate(_SYMBOL_VARIANTS))


def matching_integer_reading(label, candidate, language):
    """Keep a wording recovered from the audio only if it represents the same integer."""
    match = oral_integer(label)
    candidate = unicodedata.normalize("NFC", " ".join(candidate.split()))
    if not match or not _NUMBER_WORDS.fullmatch(candidate):
        return None
    digits, punctuation = match.groups()
    value = int(digits)
    alternatives = [_digits(digits, language)]
    if not digits.startswith("0"):
        alternatives.append(_number(digits, language)[0])
        if len(digits) == 4:
            alternatives.append(_year_word(value, language))
            century, rest = divmod(value, 100)
            if language in {"sv", "en"} and 10 <= rest < 100:
                alternatives.append(f"{num_word(century, language)} {num_word(rest, language)}")
            elif language == "en" and 0 < rest < 10:
                alternatives.append(f"{num_word(century, language)} oh {num_word(rest, language)}")
        if language == "en":
            alternatives.extend(text.replace(" and ", " ") for text in tuple(alternatives))
    key = _spoken_key(candidate)
    if key and any(key == _spoken_key(form) for form in alternatives):
        return candidate.lower() + (label[-1] if punctuation else "")
    return None


def _spoken_key(text):
    return "".join(character for character in unicodedata.normalize("NFC", text.casefold()) if character.isalnum())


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
    text = text.translate(_SYMBOL_VARIANTS)
    text = re.sub(r"[^\D0-9]", lambda match: str(unicodedata.decimal(match[0])), text)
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
            context = re.search(r"[^\W\d_]+\s+$", text[max(0, start - 48):start])
            year = context is not None and context[0].strip().casefold() in _YEAR_CUES[language]
            spoken, quantity = _number(match["number"], language, year and not match["money"])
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
            symbol = _ALIASES.get(raw, raw)
            if raw in "-/*":
                left = text[:start].rstrip()[-1:]
                right = text[end:].lstrip()[:1]
                binary = left.isdecimal() and (right.isdecimal() or (
                    raw == "/" and _SIGNED_OPERAND.match(text, end)))
                negative = raw == "-" and not before.isalnum() and (
                    after.isdecimal() or (after in {".", ",", "٫"} and text[end + 1:end + 2].isdecimal()))
                if raw == "/" and binary:
                    if _EQUATION_RIGHT.match(text, end) or _EQUATION_LEFT.search(text[:start]):
                        symbol = "÷"
                elif raw == "/" and (not before or before.isspace() or before in "([{") and (
                        not after or after.isspace() or after in ")]}.,?!:;"):
                    pass
                elif not binary and not negative:
                    continue
            spoken = _symbol(symbol, language, quantity)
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
