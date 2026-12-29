#!/usr/bin/env python
import base64
from io import BytesIO
from pathlib import Path

from pypdf import PdfReader, PdfWriter
from pypdf.generic import DecodedStreamObject, NameObject
from reportlab import rl_config
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.lib import colors
from reportlab.lib.pagesizes import LETTER
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

ROOT = Path(__file__).resolve().parent
FIXTURES = ROOT / "fixtures"

UNICODE_SENTENCE = "Zürich, Straße, Öl, € – naïve façade"
TEXT_FONT = "DejaVuSans"
TEXT_SIZE = 10
LINE_H = 13
FONT_PATH = "/usr/share/fonts/dejavu/DejaVuSans.ttf"
_FONTS_REGISTERED = False


def _setup_reportlab() -> None:
    global _FONTS_REGISTERED
    rl_config.defaultCompression = 0
    if not _FONTS_REGISTERED:
        pdfmetrics.registerFont(TTFont(TEXT_FONT, FONT_PATH))
        _FONTS_REGISTERED = True


def write_dummy_png(path: Path) -> None:
    # 10x10 blue PNG
    png_b64 = (
        "iVBORw0KGgoAAAANSUhEUgAAAAoAAAAKCAIAAAACUFjqAAAAFElEQVR4nGNkSDvDgBsw"
        "4ZEbwdIAfL0BRupNMTYAAAAASUVORK5CYII="
    )
    path.write_bytes(base64.b64decode(png_b64))


def _draw_words(c, x: float, y: float, words: list[str], font_name: str, font_size: int) -> None:
    cursor = x
    space_w = pdfmetrics.stringWidth(" ", font_name, font_size)
    for idx, word in enumerate(words):
        c.drawString(cursor, y, word)
        word_w = pdfmetrics.stringWidth(word, font_name, font_size)
        cursor += word_w
        if idx != len(words) - 1:
            cursor += space_w


def _draw_address_block(c, x: float, y: float, font_name: str = "DejaVuSans", font_size: int = 12) -> float:
    c.setFont(font_name, font_size)
    line_h = 14
    _draw_words(c, x, y, ["Herr"], font_name, font_size)
    y -= line_h
    _draw_words(c, x, y, ["John", "Doe"], font_name, font_size)
    y -= line_h
    _draw_words(c, x, y, ["Hauptrasse", "67"], font_name, font_size)
    y -= line_h
    _draw_words(c, x, y, ["8001", "Zürich"], font_name, font_size)
    y -= 24
    return y


def _wrap_text(text: str, font_name: str, font_size: int, max_width: float) -> list[str]:
    lines = []
    current = ""
    for word in text.split():
        candidate = f"{current} {word}".strip()
        if current and pdfmetrics.stringWidth(candidate, font_name, font_size) > max_width:
            lines.append(current)
            current = word
        else:
            current = candidate
    if current:
        lines.append(current)
    return lines


def _draw_wrapped_line(c, x: float, y: float, label: str, value: str, max_width: float) -> float:
    c.setFont("Helvetica-Bold", TEXT_SIZE)
    label_text = f"{label}:"
    c.drawString(x, y, label_text)
    label_w = pdfmetrics.stringWidth(label_text + " ", "Helvetica-Bold", TEXT_SIZE)

    c.setFont(TEXT_FONT, TEXT_SIZE)
    value_x = x + label_w
    first_width = max_width - label_w
    value_lines = _wrap_text(value, TEXT_FONT, TEXT_SIZE, first_width)
    if not value_lines:
        return y - LINE_H

    c.drawString(value_x, y, value_lines[0])
    for extra in value_lines[1:]:
        y -= LINE_H
        c.drawString(x + 16, y, extra)
    return y - LINE_H


def _draw_section(c, x: float, y: float, title: str, rows: list[tuple[str, str]], max_width: float) -> float:
    c.setFont("Helvetica-Bold", 12)
    c.drawString(x, y, title)
    y -= 17
    for label, value in rows:
        y = _draw_wrapped_line(c, x, y, label, value, max_width)
    return y - 10


def _generate_document_pdf(path: Path, title: str, sections: list[tuple[str, list[tuple[str, str]]]]) -> None:
    _setup_reportlab()
    c = canvas.Canvas(str(path), pagesize=LETTER, pageCompression=0)
    c.setTitle(title)
    c.setAuthor("AnonPDF Fixture Generator")
    c.setSubject("Synthetic redaction fixture with fake PII")

    width, height = LETTER
    x = 72
    max_width = width - 144
    y = height - 72

    c.setFont("Helvetica-Bold", 16)
    c.drawString(x, y, title)
    y -= 16
    c.setFont("Helvetica", 8)
    c.drawString(x, y, "Synthetic fixture data only. No real personal information.")
    y -= 26

    for section_title, rows in sections:
        if y < 110:
            c.showPage()
            y = height - 72
        y = _draw_section(c, x, y, section_title, rows, max_width)

    c.save()


def generate_job_contract_pdf(path: Path) -> None:
    sections = [
        (
            "Employment Contract",
            [
                ("Employee", "Elena Müller"),
                ("Home address", "Rosenweg 14, 8004 Zürich, Switzerland"),
                ("Date of birth", "14.03.1991"),
                ("Place of birth", "Graz, Austria"),
                ("Nationality", "Austrian"),
                ("Passport number", "P1234567"),
                ("Swiss residence permit", "B-882-194-77"),
                ("Tax identification", "CHE-123.456.789"),
                ("Employee number", "EMP-2026-0042"),
            ],
        ),
        (
            "Contact and Payroll",
            [
                ("Email", "elena.mueller@example.eu"),
                ("Phone", "+41 79 456 23 18"),
                ("Emergency contact", "Lukas Steiner, +43 660 1234567"),
                ("IBAN", "CH93 0076 2011 6238 5295 7"),
                ("Bank", "AlpenBank Zürich, Paradeplatz 3, 8001 Zürich"),
                ("Monthly salary", "CHF 7'850.00 gross"),
                ("Social insurance", "756.9217.0769.85"),
            ],
        ),
        (
            "Employer and Terms",
            [
                ("Employer", "Nordlicht Analytics AG"),
                ("Office", "Bahnhofstrasse 88, 8001 Zürich, Switzerland"),
                ("Hiring manager", "Sofia Keller, sofia.keller@nordlicht.example"),
                ("Start date", "01.09.2026"),
                ("Role", "Senior Data Analyst"),
                ("Confidential note", "Background check reference BG-CH-2026-7781 is approved."),
            ],
        ),
    ]
    _generate_document_pdf(path, "Fake Job Contract", sections)


def generate_invoice_pdf(path: Path) -> None:
    sections = [
        (
            "Invoice",
            [
                ("Invoice number", "INV-2026-0715"),
                ("Invoice date", "15.07.2026"),
                ("Customer", "Mateo García"),
                ("Billing address", "Calle de Atocha 122, 28012 Madrid, Spain"),
                ("Email", "mateo.garcia@example.eu"),
                ("Phone", "+34 612 345 987"),
                ("Customer VAT", "ESB12345678"),
            ],
        ),
        (
            "Payment Details",
            [
                ("Supplier", "Helvetic Design Studio GmbH"),
                ("Supplier VAT", "CHE-987.654.321 MWST"),
                ("IBAN", "ES91 2100 0418 4502 0005 1332"),
                ("BIC", "CAIXESBBXXX"),
                ("Payment reference", "RF18 5390 0754 7034"),
                ("Card token", "tok_test_4f9c2a88"),
                ("Amount due", "EUR 2,480.00"),
            ],
        ),
    ]
    _generate_document_pdf(path, "Fake Consulting Invoice", sections)


def generate_medical_referral_pdf(path: Path) -> None:
    sections = [
        (
            "Medical Referral",
            [
                ("Patient", "Amélie Dubois"),
                ("Address", "Rue de Lyon 41, 1203 Genève, Switzerland"),
                ("Date of birth", "22.11.1984"),
                ("Insurance number", "8075601234567890"),
                ("Phone", "+41 22 789 45 45"),
                ("Email", "amelie.dubois@example.eu"),
            ],
        ),
        (
            "Referral Details",
            [
                ("Referring doctor", "Dr. Martin Weber"),
                ("Clinic", "Clinique du Lac, Quai Wilson 5, 1201 Genève"),
                ("Appointment", "03.08.2026 at 09:30"),
                ("Case number", "MED-GE-2026-4432"),
                ("Reason", "Persistent migraine symptoms with sensitivity to light."),
                ("Medication", "Sumatriptan 50 mg as needed; review after consultation."),
            ],
        ),
    ]
    _generate_document_pdf(path, "Fake Medical Referral", sections)


def generate_pdf(path: Path) -> None:
    _setup_reportlab()

    c = canvas.Canvas(str(path), pagesize=LETTER, pageCompression=0)
    c.setTitle("Office Tool Test: PDF")
    c.setAuthor("OfficeToolTests")
    c.setSubject(UNICODE_SENTENCE)

    width, height = LETTER
    y = height - 72
    c.setFont("Helvetica-Bold", 16)
    c.drawString(72, y, "Office Tool Test: PDF")
    y -= 24

    c.setFont("DejaVuSans", 12)
    c.drawString(72, y, UNICODE_SENTENCE)
    y -= 36

    y = _draw_address_block(c, 72, y)

    rows, cols = 10, 4
    cell_w, cell_h = 100, 18
    x0, y0 = 72, y - (rows * cell_h)
    c.setStrokeColor(colors.black)
    for r in range(rows + 1):
        c.line(x0, y0 + r * cell_h, x0 + cols * cell_w, y0 + r * cell_h)
    for c_idx in range(cols + 1):
        c.line(x0 + c_idx * cell_w, y0, x0 + c_idx * cell_w, y0 + rows * cell_h)

    c.setFont("Helvetica", 10)
    for r in range(rows):
        for col in range(cols):
            value = f"R{r+1}C{col+1}"
            if r == 6 and col == 2:
                value = "CELL_7_3_OK"
            c.drawString(x0 + 4 + col * cell_w, y0 + (rows - 1 - r) * cell_h + 4, value)

    c.showPage()
    c.setFont("Helvetica", 12)
    c.drawString(72, height - 72, "Second page")
    c.setFont("DejaVuSans", 12)
    c.drawString(72, height - 96, UNICODE_SENTENCE)
    _draw_address_block(c, 72, height - 130)
    c.save()
    with path.open("ab") as f:
        f.write(("\n% UNICODE: " + UNICODE_SENTENCE + "\n").encode("utf-8"))


def generate_two_byte_pdf(path: Path) -> None:
    buffer = BytesIO()
    pdfmetrics.registerFont(UnicodeCIDFont("STSong-Light"))
    c = canvas.Canvas(buffer, pagesize=LETTER, pageCompression=0)
    c.beginForm("Header")
    c.setFont("STSong-Light", 12)
    # GB1 maps printable ASCII to consecutive CIDs starting at 1.
    codes = "".join(f"{ord(ch) - 31:04x}" for ch in "Envelope ID: AB12-CD34")
    c.addLiteral(f"BT 72 720 Td <{codes}> Tj ET")
    c.endForm()
    c.doForm("Header")
    c.save()

    # Supply an explicit ToUnicode map and avoid external CMap dependencies.
    buffer.seek(0)
    writer = PdfWriter(clone_from=buffer)
    header = writer.pages[0]["/Resources"]["/XObject"]["/FormXob.Header"]
    fonts = header["/Resources"]["/Font"]
    font = next(fonts[key] for key in fonts if fonts[key]["/Subtype"] == "/Type0")
    font[NameObject("/Encoding")] = NameObject("/Identity-H")
    cmap = DecodedStreamObject()
    cmap.set_data(b"""/CIDInit /ProcSet findresource begin
12 dict begin
begincmap
/CMapName /TwoByteASCII def
/CMapType 2 def
1 begincodespacerange
<0000> <ffff>
endcodespacerange
1 beginbfrange
<0001> <005f> <0020>
endbfrange
endcmap
CMapName currentdict /CMap defineresource pop
end end
""")
    font[NameObject("/ToUnicode")] = writer._add_object(cmap)
    writer.write(str(path))


def generate_incremental_pdf(path: Path) -> None:
    """Append a replacement page stream, leaving the first revision recoverable."""
    buffer = BytesIO()
    c = canvas.Canvas(buffer, pagesize=LETTER, pageCompression=0)
    c.drawString(72, 720, "Member: OldSecret")
    c.save()
    original = buffer.getvalue()
    reader = PdfReader(buffer)
    stream = reader.pages[0]["/Contents"]
    number = stream.indirect_reference.idnum
    updated = stream.get_data().replace(b"OldSecret", b"NewSecret")
    previous = int(original.rsplit(b"startxref", 1)[1].split()[0])
    root = reader.trailer["/Root"].indirect_reference.idnum
    size = reader.trailer["/Size"]

    # Reuse the same object number and link the two classic xref tables.
    with path.open("wb") as output:
        output.write(original)
        output.write(f"{number} 0 obj\n<< /Length {len(updated)} >>\nstream\n".encode())
        output.write(updated)
        output.write(b"\nendstream\nendobj\n")
        offset = output.tell()
        output.write(f"xref\n{number} 1\n{len(original):010d} 00000 n \n".encode())
        output.write(f"trailer\n<< /Size {size} /Root {root} 0 R /Prev {previous} >>\n".encode())
        output.write(f"startxref\n{offset}\n%%EOF\n".encode())


def main() -> None:
    FIXTURES.mkdir(parents=True, exist_ok=True)
    generate_pdf(FIXTURES / "sample.pdf")
    generate_pdf(FIXTURES / "address_split.pdf")
    generate_job_contract_pdf(FIXTURES / "job_contract.pdf")
    generate_invoice_pdf(FIXTURES / "invoice.pdf")
    generate_medical_referral_pdf(FIXTURES / "medical_referral.pdf")
    generate_two_byte_pdf(FIXTURES / "two_byte.pdf")
    generate_incremental_pdf(FIXTURES / "incremental.pdf")
    print("Fixtures generated in", FIXTURES)


if __name__ == "__main__":
    main()
