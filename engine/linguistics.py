"""Convert Unicode words to Festival lexicon entries using eSpeak NG IPA only."""

import ctypes
import json
import re
import sys
import unicodedata

WORD = re.compile(r"[^\W_]+(?:['’][^\W_]+)*", re.UNICODE)
MARKS = str.maketrans({"–": " ", "—": " ", "…": ".", "«": '"', "»": '"', "“": '"',
                       "”": '"', "’": "'", "‘": "'", "-": " ", "/": " ", "\\": " "})
VOWELS = "aeiouyɑɐɒæɛɜɞɘəɤɚɝʊʉɨɪɔøɵœɶʌɯɩʏɷɿʅ"
CATEGORIES = {
    "s": "pbtdʈɖcɟkɡgqɢʔ",
    "f": "fvθðszʃʒʂʐɕʑçʝxɣχʁħʕhɦɧɸβɬɮ",
    "n": "mnɱɳɲŋɴ",
    "l": "lɫɭʎʟ",
    "r": "ɹrɾɻɽɺʀʋjwɥɰʍ",
}
PLACES = {"l": "pbmɸβwʍ", "b": "fvɱʋ", "d": "θð", "a": "tdnszrlɹɾɫɬɮʃʒʈɖʂʐɻɭɳɽ",
          "p": "ɕʑcjɟçʝʎɲɥ", "v": "kɡgxɣŋʟɰqɢχʁʀɴ", "g": "hɦʔħʕ"}
VOICELESS = "ptʈckqʔfvθsʃʂɕçxχħhɧɸɬʍ".replace("v", "")


class Pronouncer:
    def __init__(self, language):
        api = ctypes.CDLL("libespeak-ng.so.1")
        api.espeak_Initialize.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
        api.espeak_SetVoiceByName.argtypes = [ctypes.c_char_p]
        api.espeak_TextToPhonemes.argtypes = [ctypes.POINTER(ctypes.c_char_p), ctypes.c_int, ctypes.c_int]
        api.espeak_TextToPhonemes.restype = ctypes.c_char_p
        if api.espeak_Initialize(2, 0, None, 0) <= 0:
            raise RuntimeError("eSpeak NG could not initialize its pronunciation resources.")
        if api.espeak_SetVoiceByName(language.encode("ascii")) != 0:
            raise ValueError(f"This eSpeak NG version has no pronunciation resources for {language}.")
        self.api = api
        self.cache = {}

    def ipa(self, word):
        word = word.casefold()
        if word in self.cache:
            return self.cache[word]
        text = ctypes.c_char_p(word.encode("utf-8"))
        pieces = []
        while text.value:
            phonemes = self.api.espeak_TextToPhonemes(ctypes.byref(text), 1, 2 | (ord("_") << 8))
            if phonemes:
                pieces.append(phonemes.decode("utf-8"))
        result = " ".join(pieces)
        self.cache[word] = result
        return result


def key(word):
    return "w" + word.casefold().encode("utf-8").hex()


def phone_id(ipa):
    return "p" + "".join(f"{ord(char):06x}" for char in ipa)


def base_sound(ipa):
    return next((char for char in ipa if char.isalpha()), "")


def is_vowel(ipa):
    return base_sound(ipa) in set(VOWELS)


def pronunciation(ipa):
    syllables = []
    syllable = []
    stress = 0
    found_vowel = False
    ipa = re.sub(r"\([a-z0-9-]+\)", "", ipa)
    for phone in re.split(r"[_\s]+", ipa.strip()):
        marker = 1 if "ˈ" in phone else (2 if "ˌ" in phone else 0)
        phone = unicodedata.normalize("NFC", phone.replace("ˈ", "").replace("ˌ", ""))
        if not base_sound(phone):
            continue
        vowel = is_vowel(phone)
        if found_vowel and (vowel or marker):
            syllables.append((syllable, stress))
            syllable = []
            stress = 0
            found_vowel = False
        syllable.append(phone)
        stress = max(stress, marker)
        found_vowel |= vowel
    if syllable:
        syllables.append((syllable, stress))
    return syllables


def phonetic_features(ipa):
    first = base_sound(ipa)
    if first in VOWELS:
        height = "1" if first in "iyɨʉɯuɪʏʊ" else "3" if first in "aæɑɐɒɶ" else "2"
        front = "1" if first in "iyɪʏeøɛœæɶ" else "3" if first in "ɯuʊɤoɔʌɑɒ" else "2"
        rounded = "+" if first in "yʉuʏʊøɵœɶoɔɒ" else "-"
        length = "d" if sum(symbol in VOWELS for symbol in ipa) > 1 else (
            "l" if "ː" in ipa else "a" if first == "ə" else "s")
        return f"- + {length} {height} {front} {rounded} 0 0 0 - -"
    kind = "a" if "͡" in ipa or first in "ʦʣʧʤ" else next(
        (kind for kind, members in CATEGORIES.items() if first in members), "r")
    place = next((place for place, members in PLACES.items() if first in members), "0")
    voice = "-" if first in VOICELESS else "+"
    aspiration = "+" if "ʰ" in ipa else "-"
    return f"- - 0 0 0 0 {kind} {place} {voice} {aspiration} -"


def phone_match(ipa, available):
    if ipa in available:
        return available[ipa]
    base = base_sound(ipa)
    if not available:
        raise ValueError("The voice has no pronunciation inventory.")
    vowel = is_vowel(ipa)
    candidates = [candidate for candidate in available if is_vowel(candidate) == vowel] or list(available)
    target = phonetic_features(ipa).split()
    nearest = min(candidates, key=lambda item: (base_sound(item) != base,
                  sum(a != b for a, b in zip(target, phonetic_features(item).split())), item))
    return available[nearest]


def scheme_string(text):
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


def encode(text, pronouncer, available=None, *, dictionary=None):
    lexicon = {}
    phones = set()

    def substitute(match):
        symbol = key(match[0])
        if symbol not in lexicon:
            syllables = pronunciation(pronouncer.ipa(match[0]))
            entry = []
            for phonemes, stress in syllables:
                phones.update(phonemes)
                names = [phone_id(phone) if available is None else phone_match(phone, available)
                         for phone in phonemes]
                entry.append(f"(({' '.join(names)}) {int(stress > 0)})")
            if not entry:
                return " "
            lexicon[symbol] = f"(lex.add.entry '({scheme_string(symbol)} nil ({' '.join(entry)})))"
            if dictionary is not None:
                dictionary[symbol] = " ".join(
                    phone_id(phone) for phonemes, _ in syllables for phone in phonemes
                )
        return symbol

    cleaned = unicodedata.normalize("NFC", text).translate(MARKS)
    encoded = WORD.sub(substitute, cleaned)
    encoded = re.sub(r"[^\x20-\x7e\s]", " ", encoded)
    encoded = re.sub(r"[^a-zA-Z0-9.!?,:;'\"()\s]", " ", encoded)
    encoded = re.sub(r"(?<=[.!?,:;])(?=[a-zA-Z0-9])", " ", encoded)
    return " ".join(encoded.split()), lexicon, phones


def phoneset(prefix, inventory):
    definitions = "\n".join(f"  ({phone} {phonetic_features(ipa)})" for ipa, phone in sorted(inventory.items()))
    return f"""(defPhoneSet fvb_phones
 ((clst + - 0) (vc + - 0) (vlng s l d a 0) (vheight 1 2 3 0 -) (vfront 1 2 3 0 -)
  (vrnd + - 0) (ctype s f a n l r 0) (cplace l a p b d v g 0) (cvox + - 0) (asp + - 0) (nuk + - 0))
 ((pau - - 0 0 0 0 0 0 - - -)
{definitions}))
(PhoneSet.silences '(pau))
(define ({prefix}::select_phoneset)
 (Parameter.set 'PhoneSet 'fvb_phones)
 (PhoneSet.select 'fvb_phones))
(define ({prefix}::reset_phoneset) t)
(provide '{prefix}_phoneset)
"""


def lexicon(prefix):
    return f"""(lex.create 'fvb_lexicon)
(define ({prefix}::select_lexicon)
 (lex.select 'fvb_lexicon)
 (lex.set.phoneset 'fvb_phones)
 (lex.set.lts.method 'none)
 (set! postlex_rules_hooks nil)
 (load \"festvox/recorded-lexicon.scm\"))
(define ({prefix}::reset_lexicon) t)
(provide '{prefix}_lexicon)
"""


if __name__ == "__main__":
    lookup = Pronouncer(sys.argv[1])
    for text in sys.argv[2:]:
        print(json.dumps({"word": text, "ipa": lookup.ipa(text), "encoding": encode(text, lookup)[0]},
                         ensure_ascii=False))
