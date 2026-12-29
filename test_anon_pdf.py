import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pypdf import PdfReader, PdfWriter
from pypdf.annotations import Text
from pypdf.generic import (
    ArrayObject, DecodedStreamObject, DictionaryObject, NameObject, NumberObject, RectangleObject,
)
from reportlab.pdfgen.canvas import Canvas

import anon_pdf
import gen_fixtures


class MatchingTests(unittest.TestCase):
    def replace(self, text, words=(), regexes=(), flags="iu"):
        return anon_pdf._replace_all_with_mapping(
            text, words, regexes, anon_pdf._regex_flags_from_string(flags),
            "fixed", "x", "NFD", True,
        )

    def test_normalized_matches_preserve_original_lengths(self):
        result = self.replace("Café / Cafe\u0301!", ["Cafe\u0301"])
        self.assertEqual(result, ("xxxx / xxxxx!", [2], []))

    def test_literals_consume_matches_before_regexes(self):
        result = self.replace("AB-12 AB-34 AB-12", ["AB-12"], [r"AB-\d+", "AB"])
        self.assertEqual(result, ("xxxxx xxxxx xxxxx", [2], [1, 0]))

    def test_literal_metacharacters(self):
        self.assertEqual(self.replace("a.b a+b acb", ["a.b", "a+b"]), ("xxx xxx acb", [1, 1], []))

    def test_case_sensitive_regex_flag(self):
        self.assertEqual(self.replace("ID id", regexes=["ID"]), ("xx xx", [], [2]))
        self.assertEqual(self.replace("ID id", regexes=["ID"], flags="u"), ("xx id", [], [1]))

    def test_flexible_whitespace(self):
        result = self.replace("A\t B / C\nD", ["A B"], ["C D"])
        self.assertEqual(result, ("xxxx / xxx", [1], [1]))

    def test_regex_whitespace_preserves_classes_and_escapes(self):
        self.assertEqual(anon_pdf._normalize_regex_whitespace(r"A  [ B]\ C"), r"A\s+[ B]\ C")

    def test_two_byte_codes_require_complete_lookup(self):
        mapping = {-1: 2, "\u0102": "A", "\u0103": "B"}
        decoded = anon_pdf._decode_text_bytes(b"\x01\x02\x01\x03", "utf-16-be", mapping)
        self.assertEqual(decoded, "AB")

    def test_unmapped_font_uses_encoding(self):
        self.assertEqual(anon_pdf._decode_text_bytes(b"\x80", {128: "€"}, {}), "€")
        self.assertEqual(anon_pdf._decode_text_bytes(b"\x00A", "utf-16-be", {}), "A")


class PdfCliTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.source = Path(directory.name) / "input.pdf"
        self.output = self.source.with_name("output.pdf")
        self.cli = [sys.executable, Path(anon_pdf.__file__), self.source]

    @staticmethod
    def extract(path):
        return subprocess.check_output(["pdftotext", path, "-"], encoding="utf-8")

    def check_redaction(self, generate, replacements, words=None, regexes=None):
        generate(self.source)
        original = self.source.read_bytes()
        expected = self.extract(self.source)
        for target, replacement in replacements.items():
            self.assertIn(target, expected)
            expected = expected.replace(target, replacement)

        words = words or {}
        regexes = regexes or {}
        cmd = [*self.cli, *words, "--output", self.output]
        if regexes:
            cmd.extend(["--regex", *regexes])
        report = subprocess.run([*cmd, "--dry-run"], capture_output=True, check=True, encoding="utf-8").stdout
        total = sum(words.values()) + sum(regexes.values())
        self.assertIn(f"Dry-run: {total} ", report)
        for kind, counts in [("word", words), ("regex", regexes)]:
            for pattern, count in counts.items():
                self.assertIn(f'  {kind} "{pattern}": {count}', report.splitlines())
        self.assertFalse(self.output.exists())
        self.assertEqual(self.source.read_bytes(), original)

        result = subprocess.run(cmd, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.source.read_bytes(), original)
        # Glyph widths can affect Poppler's inferred whitespace. Compare every
        # page separately so missing or reordered pages still fail the test.
        def pages(text):
            return [page.split() for page in text.split("\f")]

        self.assertEqual(pages(self.extract(self.output)), pages(expected))

    def test_sample_unicode_on_both_pages(self):
        self.check_redaction(
            gen_fixtures.generate_pdf, {"Zürich": "xxxxxx", "naïve": "xxxxx"},
            words={"Zürich": 4}, regexes={"naïve": 2},
        )

    def test_address_split_across_text_operators(self):
        # The address_split and sample fixtures use the same generator.
        self.check_redaction(
            gen_fixtures.generate_pdf, {"John Doe": "xxxx xxx"},
            regexes={r"John\s*Doe": 2},
        )

    def test_contract_repeated_terms_and_employee_number(self):
        self.check_redaction(
            gen_fixtures.generate_job_contract_pdf,
            {"Elena Müller": "x" * 12, "Zürich": "xxxxxx", "EMP-2026-0042": "x" * 13},
            words={"Elena Müller": 1, "Zürich": 4}, regexes={r"EMP-\d{4}-\d{4}": 1},
        )

    def check_swiss_iban(self, generate):
        reference = Path(__file__).parent / "pdf-pii-redactor" / "references" / "patterns.md"
        pattern = next(
            line.removeprefix("Swiss IBAN: ")
            for line in reference.read_text(encoding="utf-8").splitlines()
            if line.startswith("Swiss IBAN: ")
        )
        iban = "CH93 0076 2011 6238 5295 7"
        self.check_redaction(generate, {iban: "x" * len(iban)}, regexes={pattern: 1})

    def test_skill_iban_preserves_following_bank_label(self):
        self.check_swiss_iban(gen_fixtures.generate_job_contract_pdf)

    def test_skill_iban_includes_last_digit_at_end_of_page(self):
        def generate(path):
            canvas = Canvas(str(path))
            canvas.drawString(50, 500, "IBAN: CH93 0076 2011 6238 5295 7")
            canvas.save()

        self.check_swiss_iban(generate)

    def test_invoice_multiple_patterns(self):
        self.check_redaction(
            gen_fixtures.generate_invoice_pdf,
            {"ES91 2100 0418 4502 0005 1332": "x" * 29, "RF18 5390 0754 7034": "x" * 19},
            regexes={r"ES\d{2}( \d{4}){5}": 1, r"RF\d{2}( \d{4}){3}": 1},
        )

    def test_referral_patient_and_insurance_number(self):
        self.check_redaction(
            gen_fixtures.generate_medical_referral_pdf,
            {"Amélie Dubois": "x" * 13, "8075601234567890": "x" * 16},
            words={"Amélie Dubois": 1}, regexes={r"\d{16}": 1},
        )

    @staticmethod
    def compressed_forms(path):
        canvas = Canvas(str(path), pageCompression=1)
        canvas.beginForm("Header")
        canvas.drawString(72, 720, "Member 12345")
        canvas.endForm()
        canvas.beginForm("Container")
        canvas.doForm("Header")
        canvas.endForm()
        for _ in range(2):
            canvas.doForm("Container")
            canvas.showPage()
        canvas.save()

    @staticmethod
    def header(reader):
        outer = reader.pages[0]["/Resources"]["/XObject"]["/FormXob.Container"]
        return outer["/Resources"]["/XObject"]["/FormXob.Header"]

    @staticmethod
    def shared_inherited_form(path, nested=False, second="XYZ"):
        writer = PdfWriter()

        def stream(data, form=False):
            obj = DecodedStreamObject()
            obj.set_data(data)
            if form:
                obj[NameObject("/Type")] = NameObject("/XObject")
                obj[NameObject("/Subtype")] = NameObject("/Form")
                obj[NameObject("/BBox")] = RectangleObject((0, 0, 200, 100))
            return writer._add_object(obj)

        shared = stream(b"BT /F1 14 Tf 10 50 Td (ABC) Tj ET", form=True)
        for glyphs in ("ABC", second):
            page = writer.add_blank_page(width=200, height=100)
            font = DictionaryObject({
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
                NameObject("/Encoding"): DictionaryObject({
                    NameObject("/BaseEncoding"): NameObject("/WinAnsiEncoding"),
                    NameObject("/Differences"): ArrayObject(
                        [NumberObject(65)] + [NameObject("/" + c) for c in glyphs]
                    ),
                }),
            })
            resources = DictionaryObject({
                NameObject("/Font"): DictionaryObject({NameObject("/F1"): writer._add_object(font)}),
                NameObject("/XObject"): DictionaryObject({NameObject("/Shared"): shared}),
            })
            if nested:
                wrapper = stream(b"/Shared Do", form=True)
                wrapper.get_object()[NameObject("/Resources")] = resources
                resources = DictionaryObject({
                    NameObject("/XObject"): DictionaryObject({NameObject("/Shared"): wrapper})
                })
            page[NameObject("/Resources")] = resources
            page[NameObject("/Contents")] = stream(b"/Shared Do")
        writer.write(str(path))

    def test_shared_form_conflicting_inherited_fonts(self):
        for nested in (False, True):
            self.shared_inherited_form(self.source, nested=nested)
            original = self.source.read_bytes()
            self.assertEqual(self.extract(self.source).split(), ["ABC", "XYZ"])
            for target, options in [("XYZ", ["--dry-run"]), ("ABC", ["--output", self.output]),
                                    ("XYZ", [])]:
                with self.subTest(nested=nested, target=target, options=options):
                    result = subprocess.run([*self.cli, target, *options], capture_output=True, text=True)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn("conflicting inherited resources", result.stderr)
                    self.assertFalse(self.output.exists())
                    self.assertEqual(self.source.read_bytes(), original)

    def test_shared_form_equivalent_inherited_fonts(self):
        self.check_redaction(
            lambda path: self.shared_inherited_form(path, second="ABC"),
            {"ABC": "xxx"}, words={"ABC": 1},
        )

    def test_shared_compressed_form(self):
        self.check_redaction(self.compressed_forms, {"12345": "xxxxx"}, words={"12345": 1})
        self.assertEqual(self.extract(self.output).count("xxxxx"), 2)

    def test_dry_run_preserves_reader_objects(self):
        self.compressed_forms(self.source)
        reader = PdfReader(self.source)
        header = self.header(reader)
        filters = header["/Filter"]
        self.assertGreater(len(filters), 1)
        contents = reader.pages[0]["/Contents"]
        with patch.object(anon_pdf, "PdfReader", return_value=reader):
            counts = anon_pdf.anonymize_pdf(
                str(self.source), str(self.output), ["12345"], [], 0, True, "fixed", "x",
                match_across_operators=True,
            )
        self.assertEqual(counts, ([1], []))
        self.assertIs(contents, reader.pages[0]["/Contents"])
        self.assertEqual(header["/Filter"], filters)
        self.assertIn(b"12345", header.get_data())
        self.assertFalse(self.output.exists())

    def test_unchanged_compressed_form_keeps_filters(self):
        self.check_redaction(self.compressed_forms, {}, words={"missing": 0})
        before = self.header(PdfReader(self.source))
        after = self.header(PdfReader(self.output))
        self.assertEqual(before["/Filter"], after["/Filter"])
        self.assertEqual(before.get_data(), after.get_data())

    def test_form_header_literal(self):
        self.check_redaction(
            gen_fixtures.generate_two_byte_pdf, {"AB12-CD34": "x" * 9},
            words={"AB12-CD34": 1},
        )

    def test_form_header_regex(self):
        self.check_redaction(
            gen_fixtures.generate_two_byte_pdf, {"Envelope ID: AB12-CD34": "x" * 22},
            regexes={"Envelope ID: [0-9A-Fa-f-]+": 1},
        )

    def test_no_matches_preserve_text(self):
        self.check_redaction(
            gen_fixtures.generate_two_byte_pdf, {}, words={"missing": 0}, regexes={r"\d{8}": 0},
        )

    def test_incremental_history_discarded(self):
        gen_fixtures.generate_incremental_pdf(self.source)
        original = self.source.read_bytes()
        self.assertIn(b"OldSecret", original)
        self.assertIn("/Prev", PdfReader(self.source).trailer)
        self.assertEqual(self.extract(self.source).strip(), "Member: NewSecret")
        for mode in (["--dry-run"], ["--output", self.output], []):
            with self.subTest(mode=mode):
                result = subprocess.run([*self.cli, "NewSecret", *mode], capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("possible incremental revisions", result.stderr)
                self.assertNotIn("Secret", result.stderr)
                if mode:
                    self.assertEqual(self.source.read_bytes(), original)
                if "--dry-run" in mode:
                    self.assertFalse(self.output.exists())
                    continue
                path = self.output if mode else self.source
                self.assertEqual(self.extract(path).strip(), "Member: xxxxxxxxx")
                reader = PdfReader(path)
                self.assertNotIn("/Prev", reader.trailer)
                self.assertFalse(anon_pdf._has_revision_history(reader))
                for data in (path.read_bytes(), reader.pages[0].get_contents().get_data()):
                    self.assertNotIn(b"OldSecret", data)
                    self.assertNotIn(b"NewSecret", data)

    @unittest.skipUnless(shutil.which("qpdf"), "linearization requires qpdf")
    def test_linearization_is_not_a_previous_revision(self):
        gen_fixtures.generate_two_byte_pdf(self.source)
        subprocess.run(["qpdf", "--linearize", self.source, self.output], check=True)
        self.assertFalse(anon_pdf._has_revision_history(PdfReader(self.output)))

    def test_inline_warnings_do_not_disclose_text(self):
        canvas = Canvas(str(self.source))
        canvas.beginForm("Hidden")
        canvas.addLiteral("/Span << /ActualText (PrivateDescription) >> BDC")
        canvas.addLiteral("BT /F1 12 Tf 3 Tr (PrivateOCR) Tj ET EMC")
        canvas.endForm()
        canvas.doForm("Hidden")
        canvas.save()
        result = subprocess.run([*self.cli, "--dry-run"], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Invisible text mode", result.stderr)
        self.assertIn("Inline accessibility text", result.stderr)
        self.assertNotIn("Private", result.stderr)

    def test_unprocessed_categories_warn_during_dry_run(self):
        writer = PdfWriter()
        writer.add_blank_page(width=400, height=400)
        writer.add_outline_item("PrivateBookmark", 0)
        writer.add_js("/* PrivateAction */")
        writer.root_object[NameObject("/OCProperties")] = DictionaryObject()
        writer.write(str(self.source))
        result = subprocess.run([*self.cli, "--dry-run"], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        for category in ("Optional content", "Bookmarks", "JavaScript"):
            self.assertIn(category, result.stderr)
        self.assertNotIn("Private", result.stderr)
        self.assertNotIn("possible incremental revisions", result.stderr)

    def test_hidden_content_warnings_exclude_values(self):
        writer = PdfWriter()
        writer.add_blank_page(width=400, height=400)
        writer.add_metadata({"/Author": "PrivateAuthor"})
        writer.add_attachment("PrivateAttachment.pdf", b"test")
        writer.add_annotation(0, Text(rect=(10, 10, 20, 20), text="PrivateComment"))
        xmp = DecodedStreamObject()
        xmp[NameObject("/Type")] = NameObject("/Metadata")
        xmp[NameObject("/Subtype")] = NameObject("/XML")
        xmp.set_data(b'<x:xmpmeta xmlns:x="adobe:ns:meta/"/>')
        writer.root_object[NameObject("/Metadata")] = writer._add_object(xmp)
        writer.write(str(self.source))
        result = subprocess.run([*self.cli, "--output", self.output], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        for category in ("Document Info", "XMP", "Embedded files", "Annotations"):
            self.assertIn(category, result.stderr)
        self.assertNotIn("Private", result.stderr)

    def test_image_stream_warning(self):
        image = self.source.with_suffix(".png")
        gen_fixtures.write_dummy_png(image)
        canvas = Canvas(str(self.source))
        canvas.drawImage(str(image), 50, 100)
        canvas.save()
        result = subprocess.run([*self.cli, "--output", self.output], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Image", result.stderr)

    def test_invalid_regex_leaves_input_intact(self):
        gen_fixtures.generate_two_byte_pdf(self.source)
        original = self.source.read_bytes()
        result = subprocess.run([*self.cli, "--regex", "["], capture_output=True, text=True)
        self.assertEqual(result.returncode, 2)
        self.assertIn("Invalid regex", result.stderr)
        self.assertEqual(self.source.read_bytes(), original)

    def test_default_output_rewrites_input(self):
        gen_fixtures.generate_two_byte_pdf(self.source)
        result = subprocess.run([*self.cli, "AB12-CD34"], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.extract(self.source).strip(), "Envelope ID: xxxxxxxxx")
