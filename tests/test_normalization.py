import io
import tempfile
import unittest
import wave
import zipfile
from pathlib import Path
from unittest.mock import Mock, patch

from fvoice.normalization import matching_integer_reading, normalize_transcript, normalize_words
from fvoice.projects import Projects, entries, transcript_file
from fvoice.symbols import SYMBOLS
from fvoice.transcribe import (LANGUAGES, RATE, check_spoken_integers, check_spoken_marks, prepare_clips, read_json,
                               read_words, window_path, write_json)


class NormalizationTests(unittest.TestCase):
    def test_equations_and_percentages_in_every_transcription_language(self):
        expected = {
            "bg": "два плюс три равно на пет. двадесет и пет процента!",
            "hr": "dva plus tri jednako pet. dvadeset pet posto!",
            "cs": "dva plus tři rovná se pět. dvacet pět procent!",
            "da": "to plus tre er lig med fem. femogtyve procent!",
            "nl": "twee plus drie is gelijk aan vijf. vijfentwintig procent!",
            "en": "two plus three equals five. twenty-five percent!",
            "et": "kaks pluss kolm võrdub viis. kakskümmend viis protsenti!",
            "fi": "kaksi plus kolme on yhtä suuri kuin viisi. kaksikymmentäviisi prosenttia!",
            "fr": "deux plus trois égale cinq. vingt-cinq pour cent!",
            "de": "zwei plus drei gleich fünf. fünfundzwanzig Prozent!",
            "el": "δύο συν τρία ίσον πέντε. είκοσι πέντε τοις εκατό!",
            "hu": "kettő plusz három egyenlő öt. huszonöt százalék!",
            "it": "due più tre uguale a cinque. venticinque per cento!",
            "lv": "divi plus trīs vienāds ar pieci. divdesmit pieci procenti!",
            "lt": "du plius trys lygu penki. dvidešimt penki procentai!",
            "mt": "tnejn plus tlieta huwa daqs ħamsa. ħamsa u għoxrin fil-mija!",
            "pl": "dwa plus trzy równa się pięć. dwadzieścia pięć procent!",
            "pt": "dois mais três é igual a cinco. vinte e cinco por cento!",
            "ro": "doi plus trei egal cu cinci. douăzeci și cinci la sută!",
            "sk": "dva plus tri rovná sa päť. dvadsať päť percent!",
            "sl": "dve plus tri je enako pet. petindvajset odstotkov!",
            "es": "dos más tres igual a cinco. veinticinco por ciento!",
            "sv": "två plus tre lika med fem. tjugofem procent!",
            "ru": "два плюс три равно пять. двадцать пять процентов!",
            "uk": "два плюс три дорівнює п'ять. двадцять п'ять відсотків!",
        }
        self.assertEqual(set(expected), set(LANGUAGES))
        for language, answer in expected.items():
            with self.subTest(language=language):
                self.assertEqual(normalize_transcript("2+3=5. 25%!", language), answer)
                self.assertEqual(normalize_transcript("2 + 3 = 5. 25 %!", language), answer)
                self.assertEqual(normalize_transcript(answer, language), answer)
                signs = normalize_transcript("−2,5‰ ± 4×3÷2 ≠ 2 ≤ 4 ≥ 0. ”?”", language)
                self.assertNotRegex(signs, r"[\d−‰±×÷≠≤≥?]")
                self.assertNotRegex(normalize_transcript("999999999999999", language), r"\d")

    def test_dictated_words_are_distinct_from_sentence_punctuation(self):
        for language, text in [
            ("sv", "Hej komma Adam utropstecken. Hej, Adam! Hur mår du? Ja... e-post och/eller."),
            ("en", "Hey comma Adam. Hey, Adam! Don't mind the hyphen in twenty-five."),
            ("fr", "Bonjour, Adam ! Ça va ? Oui : très bien."),
            ("es", "¡Hola, Adam! ¿Qué tal?"),
            ("de", "Punkt, Komma, Fragezeichen. Wie geht’s?"),
        ]:
            with self.subTest(language=language):
                self.assertEqual(normalize_transcript(text, language), text)
        self.assertEqual(normalize_transcript("Två likamed två. Säg ”?” och ”,”.", "sv"),
                         "Två lika med två. Säg ”frågetecken” och ”komma”.")
        self.assertEqual(normalize_transcript("likamed", "en"), "likamed")

    def test_grouping_decimals_signs_and_codes(self):
        examples = [
            ("sv", "−12,50 % + 0.05‰", "minus tolv komma fem noll procent plus noll komma noll fem promille"),
            ("sv", "1\u202f000 000,5", "en miljon komma fem"),
            ("de", "1.000,25 €", "eintausend Komma zwei fünf Euro"),
            ("en", "$1,000.20", "one thousand point two zero dollars"),
            ("en", "-.5%", "minus zero point five percent"),
            ("sv", "£1 och 1°", "ett pund och en grad"),
            ("de", "١٫٢٣٤", "eins Komma zwei drei vier"),
            ("cs", "1% a 2%", "jedno procento a dvě procenta"),
            ("en", "0.125 and 007.", "zero point one two five and zero zero seven."),
            ("sv", "2x3=6, 8/2=4, -5-2=-7.", "två gånger tre lika med sex, åtta delat med två lika med fyra, minus fem minus två lika med minus sju."),
            ("sv", "1% & ５%", "en procent och fem procent"),
            ("ru", "1%, 2%, 11%, 21%", "один процент, два процента, одиннадцать процентов, двадцать один процент"),
            ("mt", "12, 42, 2000, 200000", "tnax, tnejn u erbgħin, elfejn, mitejn elf"),
        ]
        for language, written, spoken in examples:
            with self.subTest(language=language, written=written):
                self.assertEqual(normalize_transcript(written, language), spoken)
        self.assertEqual(normalize_transcript("1" * 5000, "sv").split(), ["ett"] * 5000)

    def test_grouped_numbers_keep_the_original_time_span_and_tokens(self):
        words = timed_words("Summa 1 000,50 %.")
        result = normalize_words(words, "sv")
        self.assertEqual([x["text"] for x in result], ["Summa", "ettusen komma fem noll", "procent."])
        self.assertEqual((result[1]["start"], result[1]["end"]), (words[1]["start"], words[2]["end"]))
        self.assertEqual(result[1]["tokens"], words[1]["tokens"] + words[2]["tokens"])
        self.assertEqual(words[1]["text"], "1")

    def test_year_readings_and_numeric_values(self):
        examples = [
            ("sv", "20 hundra två. Två tusen två.", "tjugo hundra två. Två tusen två."),
            ("sv", "år 2002 och år 2022. Antal 2022.",
             "år tjugohundratvå och år tjugohundratjugotvå. Antal tvåtusentjugotvå."),
            ("en", "the year 2002, the year 2022", "the year two thousand and two, the year twenty twenty-two"),
            ("de", "2002 und 2022", "zweitausendzwei und zweitausendzweiundzwanzig"),
            ("es", "2002 y 2022", "dos mil dos y dos mil veintidós"),
            ("sk", "v roku 2002 a v roku 2022", "v roku dvetisícdva a v roku dvetisícdvadsaťdva"),
        ]
        for language, written, spoken in examples:
            with self.subTest(language=language):
                self.assertEqual(normalize_transcript(written, language), spoken)
        for language in LANGUAGES:
            with self.subTest(language=language):
                first = normalize_transcript("2002", language)
                second = normalize_transcript("2022", language)
                self.assertNotEqual(first, second)
                self.assertEqual(normalize_transcript("２００２ ٢’٠٢٢", language), f"{first} {second}")
                self.assertIsNone(matching_integer_reading("2022", first, language))

    def test_literal_slashes_and_symbols_in_every_language(self):
        for language in LANGUAGES:
            with self.subTest(language=language):
                slash = SYMBOLS[language]["/"]
                self.assertEqual(normalize_transcript("A ／ B", language), f"A {slash} B")
                self.assertIn(f" {slash} ", normalize_transcript("2/3", language))
                self.assertEqual(normalize_transcript("２／３＝４． ２５％", language),
                                 normalize_transcript("2÷3=4． 25%", language))
        self.assertEqual(normalize_transcript("Läs ١٬٠٠٠ och ١٢٫٥％.", "sv"),
                         "Läs ettusen och tolv komma fem procent.")
        self.assertEqual(normalize_transcript("https://example.org/a/b, och/eller.", "sv"),
                         "https://example.org/a/b, och/eller.")
        self.assertEqual(normalize_transcript("12/-3=-4", "sv"),
                         "tolv delat med minus tre lika med minus fyra")


def timed_words(text):
    words = []
    for index, value in enumerate(text.split()):
        token = {"text": value, "start": index / 10, "end": (index + 1) / 10}
        words.append({**token, "tokens": [token]})
    return words


def sample_audio():
    stream = io.BytesIO()
    with wave.open(stream, "wb") as file:
        file.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        file.writeframes(b"\x00\x01" * RATE)
    return stream.getvalue()


class TranscriptIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def test_only_restore_marks_confirmed_in_the_audio_and_language(self):
        import numpy as np

        model = Mock()
        audio = np.ones(2 * RATE, dtype="float32")
        for language in LANGUAGES:
            for mark in ",.?!:;":
                with self.subTest(language=language, mark=mark):
                    name = SYMBOLS[language][mark]
                    words = [{"text": "Adam" + mark, "start": 20.1, "end": 20.5, "tokens": [{"text": mark}]},
                             {"text": "A", "start": 21.1, "end": 21.5, "tokens": [{"text": " A"}]}]
                    model.decode.return_value = [(name, [{"token": name, "start": 0.5, "end": 1.0}])]
                    check_spoken_marks(words, audio, 20, model)
                    write_json(window_path(self.root, 1), {"index": 1, "words": words})
                    result = list(read_words(self.root, language))
                    self.assertEqual(result[0]["text"], "Adam " + name)
                    self.assertEqual(result[0]["end"], 21.0)
                    self.assertEqual(result[0]["tokens"][0]["text"], mark)
                    self.assertEqual(next(read_words(self.root))["text"], "Adam" + mark)
        self.assertEqual(next(read_words(self.root, "sv"))["text"], "Adam;")

    def test_recover_same_number_with_the_words_used_by_the_speaker(self):
        import numpy as np

        model = Mock()
        model.decode.return_value = [("tjugo hundra två", []), ("tjugo hundra två", []),
                                     ("tjugo tjugotvå", [])]
        words = timed_words("År 2002, år 2022 och 2022.")
        check_spoken_integers(words, np.ones(RATE, dtype="float32"), 0, model)
        model.decode.assert_called_once()
        self.assertEqual(model.decode.call_args.kwargs, {"literal": True, "spell_numbers": True})
        write_json(window_path(self.root, 0), {"index": 0, "words": words})
        self.assertEqual([word["text"] for word in read_words(self.root)], "År 2002, år 2022 och 2022.".split())
        expanded = normalize_words(list(read_words(self.root, "sv")), "sv")
        self.assertEqual(" ".join(word["text"] for word in expanded),
                         "År tjugo hundra två, år tjugohundratjugotvå och tjugo tjugotvå.")
        self.assertEqual(expanded[1]["tokens"], words[1]["tokens"])
        self.assertEqual(expanded[5]["end"], words[5]["end"])

    def test_grouped_number_is_not_rechecked_one_part_at_a_time(self):
        import numpy as np

        model = Mock()
        check_spoken_integers(timed_words("2 022."), np.ones(RATE, dtype="float32"), 0, model)
        model.decode.assert_not_called()

    def test_silence_and_nearby_words_do_not_insert_spoken_punctuation(self):
        import numpy as np

        words = [{"text": "Hej,", "start": 0, "end": 0.5, "tokens": [{"text": ","}]},
                 {"text": "Adam", "start": 1, "end": 1.5, "tokens": [{"text": " Adam"}]}]
        model = Mock()
        audio = np.ones(2 * RATE, dtype="float32")
        audio[RATE // 2:RATE] = 0
        check_spoken_marks(words, audio, 0, model)
        model.decode.assert_not_called()
        audio[:] = 1
        model.decode.return_value = [("Hej komma", [{"token": "Hej", "start": 0.5, "end": 0.9},
                                                     {"token": " komma", "start": 1, "end": 1.5}])]
        check_spoken_marks(words, audio, 0, model)
        model.decode.assert_called_once()
        self.assertNotIn("spoken_mark", words[0])

        model.decode.return_value = [("comma Adam", [{"token": " comma", "start": 0.5, "end": 0.92},
                                                     {"token": " Ad", "start": 0.92, "end": 1.0}])]
        check_spoken_marks(words, audio, 0, model)
        self.assertEqual(words[0]["spoken_mark"], "comma")
        self.assertEqual(words[0]["spoken_end"], 0.92)

    def test_detect_language_before_normalizing_and_preserve_raw_asr(self):
        recording = self.root / "source.wav"
        recording.write_bytes(sample_audio())
        words = timed_words("Hej, Adam! 2+3=5. 25%.")
        write_json(self.root / "asr.json", {"frames": RATE})
        write_json(window_path(self.root, 0), {"index": 0, "words": words})
        clips = self.root / "clips"
        with patch("fvoice.transcribe.identify_language", return_value="sv") as identify:
            prepare_clips(recording, self.root, clips, "src", vad=False, report=Mock())
        identify.assert_called_once_with([words])
        self.assertEqual(read_json(window_path(self.root, 0))["words"], words)
        manifest = clips / "clips.jsonl"
        row, = entries(manifest)
        self.assertEqual(row["language"], "sv")
        self.assertEqual(row["text"], "Hej, Adam! två plus tre lika med fem. tjugofem procent.")
        self.assertEqual((row["start_sample"], row["end_sample"]), (0, RATE))
        project = {"sources": [{"id": "src", "name": recording.name}]}
        output = self.root / "timed.txt"
        transcript_file(project, manifest, clips / "phones.jsonl", output, ["word", "token"], Mock())
        exported = output.read_text(encoding="utf-8")
        self.assertIn("Word [0.300–0.400 s] tjugofem procent.", exported)
        self.assertIn("Token [0.300–0.400 s] 25%.", exported)

    def test_dataset_corrections_and_plain_export_use_prepared_language(self):
        archive = io.BytesIO()
        with zipfile.ZipFile(archive, "w") as data:
            data.writestr("metadata.csv", "sample|Blir det 50%?")
            data.writestr("wavs/sample.wav", sample_audio())
        store = Projects(self.root / "voices")
        project_id = store.create("Test")["id"]
        source = store.add_source(project_id, "voice.zip", len(archive.getvalue()))
        store.upload(project_id, source["id"], 0, archive.getvalue())
        with patch("fvoice.projects.identify_language", return_value="sv"):
            project = store.prepare(store.get(project_id), Mock(), Mock())
        row, = entries(Path(project["prepared"]["directory"]) / "clips.jsonl")
        self.assertEqual(row["text"], "Blir det femtio procent?")
        edit = {"clip": row["id"], "text": "Blir det 50 %?"}
        unchanged = store.revise_clips(project_id, [edit])
        self.assertEqual(unchanged["revision"], project["revision"])
        edit["text"] = "Hej komma Adam! 4=4."
        revised = store.revise_clips(project_id, [edit])
        output = self.root / "plain.txt"
        manifest = Path(revised["prepared"]["directory"]) / "clips.jsonl"
        transcript_file(revised, manifest, self.root / "phones.jsonl", output, [], Mock())
        self.assertEqual(output.read_text(encoding="utf-8"), "Hej komma Adam! fyra lika med fyra.\n")
