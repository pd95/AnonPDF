import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from gen_fixtures import generate_two_byte_pdf


class TwoByteFontTest(unittest.TestCase):
    def test_form_header(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "header.pdf"
            output = Path(directory) / "output.pdf"
            generate_two_byte_pdf(source)
            cli = [sys.executable, Path(__file__).with_name("anon_pdf.py"), source]

            def extract(path):
                return subprocess.check_output(["pdftotext", path, "-"], text=True).strip()

            self.assertEqual(extract(source), "Envelope ID: AB12-CD34")
            for args, expected in [
                (["AB12-CD34"], "Envelope ID: xxxxxxxxx"),
                (["--regex", "Envelope ID: [0-9A-Fa-f-]+"], "x" * 22),
            ]:
                with self.subTest(args=args):
                    report = subprocess.check_output([*cli, *args, "--dry-run"], text=True)
                    self.assertIn("Dry-run: 1 ", report)
                    subprocess.run([*cli, *args, "--output", output], check=True)
                    self.assertEqual(extract(output), expected)
                    output.unlink()
