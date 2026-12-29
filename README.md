# AnonPDF

AnonPDF is a small CLI utility that replaces sensitive text inside PDF content streams without rasterizing pages. It rewrites text operators and keeps vector graphics intact.

## Installation

```bash
python -m pip install -r requirements.txt
```

Minimal runtime dependency is `pypdf>=5.1,<7`.
For the redaction workflow described below, you also need `pdftotext` (Poppler utilities) and `qpdf` available on your PATH.

## Codex Skill

This repository includes a portable Codex skill in `pdf-pii-redactor/`.
The skill contains the workflow instructions for extracting PDF text, identifying PII, running `anon_pdf.py`, verifying the anonymized output, and writing Markdown/JSON reports.

### Update an existing skill

Copy the following instructions into the agent workspace that uses the skill.

> Update the existing `pdf-pii-redactor` skill from [pd95/AnonPDF](https://github.com/pd95/AnonPDF).
>
> 1. Look for existing installations in the workspace’s `.agents/skills/` and in `${CODEX_HOME:-$HOME/.codex}/skills/`. If none exists, report that and stop without installing anything.
> 2. Fetch the latest `main` into a clean checkout and record its commit ID. Compare each installed copy with upstream before changing files. Preserve local customizations and report any conflicts you cannot resolve safely.
> 3. Update `SKILL.md`, `agents/` and `references/` from `pdf-pii-redactor/`. Copy the repository’s top-level `anon_pdf.py` and `requirements.txt` into the installed skill’s `scripts/` directory. If the workflow uses a separate workspace copy of `anon_pdf.py`, review and update it too.
> 4. Check the packaged Python requirements and confirm `pdftotext` is available. Check for `qpdf` for structural verification.
> 5. Use synthetic PDFs only. Follow [Test Fixtures](#test-fixtures) to run `python -m unittest -v` in the checkout. Generate the fixtures with `python gen_fixtures.py`, then run the installed script against `fixtures/incremental.pdf` with the literal `NewSecret` and an explicit temporary `--output` path. Verify with `pdftotext` that the result reads `Member: xxxxxxxxx`. Remove the temporary output.
> 6. Report the source commit, updated paths, preserved customizations, and any failed or skipped checks.

### Fresh installation

Run these commands from the repository root for a new installation. The copy step stops if the destination already exists.

```bash
skill_dir="${CODEX_HOME:-$HOME/.codex}/skills/pdf-pii-redactor"
(
  set -e
  mkdir -p "$(dirname "$skill_dir")"
  mkdir "$skill_dir"
  mkdir "$skill_dir/scripts"
  cp -R pdf-pii-redactor/SKILL.md pdf-pii-redactor/agents pdf-pii-redactor/references "$skill_dir/"
  cp anon_pdf.py requirements.txt "$skill_dir/scripts/"
)
```

Install the packaged Python dependency if the target environment does not already have it:

```bash
python -m pip install -r "$skill_dir/scripts/requirements.txt"
```

The skill still depends on external PDF text extraction tools. Ensure `pdftotext` from Poppler is available on `PATH`; `qpdf` is useful for PDF repair/linearization workflows.

Common Poppler install commands:

```bash
apk add poppler-utils
apt-get install poppler-utils
brew install poppler
```

## Usage

```bash
python anon_pdf.py <INPUT> [--output=<FILE>] [<verbatim words...>] [--regex <regex patterns...>]
```

If `--output` is omitted, the input file is overwritten (safely, via temp file + replace).
Replacement behavior and matching defaults are hardcoded in `anon_pdf.py`.

### Examples

Verbatim replacements only:

```bash
python anon_pdf.py fixtures/sample.pdf "Zürich" "Öl"
```

Verbatim + regex (regex applied after verbatim):

```bash
python anon_pdf.py fixtures/sample.pdf "Zürich" "Öl" --regex "\+41 \d{2} \d{3} \d{2} \d{2}" "80\d\d Zürich"
```

Dry-run with per-pattern counts:

```bash
python anon_pdf.py fixtures/sample.pdf "Zürich" "Öl" --regex "\+41 \d{2} \d{3} \d{2} \d{2}" "80\d\d Zürich" --dry-run
```

Custom regex flags:

```bash
python anon_pdf.py fixtures/sample.pdf --regex "\+41 \d{2} \d{3} \d{2} \d{2}" "80\d\d Zürich" --regex-flags "iu"
```

## Options

- `--output=<FILE>` / `--output <FILE>`: Output PDF path. Defaults to overwriting input.
- `--regex <patterns...>`: Regex patterns (case-insensitive + Unicode-aware by default). Use a single `--regex` followed by one or more patterns (e.g., `--regex "pat1" "pat2"`). Repeating `--regex` is not supported and only the last occurrence is used.
- `--regex-flags <flags>`: Regex flags as letters: `i`, `m`, `s`, `u`. Default: `iu`.
- `--dry-run`: Do not write output. Reports total and per-pattern counts.

### Defaults (hardcoded)

- Unicode normalization: `NFD` (helps match decomposed accents like `u` + U+0308).
- Replacement mode: fixed; replacement character: `x`.
- Replacement fallbacks if `x` is not encodable: `x # * - .`.
- Match across adjacent text operands: enabled; joiner: `space`.
- Whitespace normalization: enabled.

## How it works

- Parses each page’s content stream.
- Tracks the current font (via `Tf` operators) and uses the font’s `/ToUnicode` or encoding map to decode glyph bytes into Unicode.
- Performs replacements on the decoded Unicode text.
- Re-encodes the updated text back into the original font encoding and writes it into the PDF content stream.
- Also processes Form XObjects, which commonly contain text.

## Limitations (PDF realities)

- By default, matches across adjacent text operands.
- If a font lacks a valid `/ToUnicode` map or uses a custom encoding without a reversible mapping, replacements may be incomplete.
- Text that is outlined to vector paths or embedded as images cannot be replaced by this tool.
- Annotation appearance streams are not yet processed.

### Incremental revisions

An incremental save can leave older versions of text in the PDF even when `pdftotext` shows only the latest version. AnonPDF writes a fresh PDF from the current pages, including when replacing the input in place. Keep this full rewrite behavior. Appending an update would retain the original bytes.

The CLI reports possible revision history separately from hidden-content warnings. It looks for successive PDF endings with plausible cross-reference offsets. This is a heuristic. A linearized PDF can have multiple endings without any edits. Objects still referenced by the current pages may survive rewriting, so inspect the output independently.

## Test Fixtures

Run `python -m unittest` to check text matching and PDF rewriting. The suite generates temporary PDFs and compares the extracted text on every page. It requires ReportLab, Poppler (`pdftotext`), and DejaVu Sans at `/usr/share/fonts/dejavu/DejaVuSans.ttf`.

In `address_split.pdf`, the words in `John Doe` are positioned separately without an encoded space. The literal phrase currently misses this name. The regression test uses `John\s*Doe` to match across the two operations.

Generate PDF fixtures for local testing:

```bash
python gen_fixtures.py
```

This writes PDFs into `fixtures/`.

Generated fixture files include:

- `sample.pdf`: General Unicode and table fixture.
- `incremental.pdf` contains an older recoverable identifier and a replacement in a second revision.
- `two_byte.pdf` contains a synthetic envelope ID in a Form XObject with an Identity-H font.
- `address_split.pdf`: Address text split across adjacent PDF text operations.
- `job_contract.pdf`: Fake European employment contract with names, address, contact details, ID numbers, tax data, payroll data, and employer details.
- `invoice.pdf`: Fake invoice with customer details, VAT numbers, bank/payment details, and payment reference.
- `medical_referral.pdf`: Fake medical referral with patient, insurance, appointment, and clinic details.

Practical contract redaction dry-run:

```bash
python anon_pdf.py fixtures/job_contract.pdf --dry-run \
  "Elena" "Müller" "Rosenweg" \
  --regex "\+41\s+\d{2}\s+\d{3}\s+\d{2}\s+\d{2}" \
          "CH\d{2}\s+\d{4}\s+\d{4}\s+\d{4}\s+\d{4}\s+\d" \
          "\d{2}\.\d{2}\.\d{4}" \
          "CHE-\d{3}\.\d{3}\.\d{3}" \
          "P\d{7}"
```

Write a redacted copy:

```bash
python anon_pdf.py fixtures/job_contract.pdf \
  --output fixtures/job_contract_redacted.pdf \
  "Elena" "Müller" "Rosenweg" \
  --regex "\+41\s+\d{2}\s+\d{3}\s+\d{2}\s+\d{2}" \
          "CH\d{2}\s+\d{4}\s+\d{4}\s+\d{4}\s+\d{4}\s+\d" \
          "\d{2}\.\d{2}\.\d{4}" \
          "CHE-\d{3}\.\d{3}\.\d{3}" \
          "P\d{7}"
```

## How to redact PDFs

These lessons are meant to reduce surprises when working with PDF text streams.

### Tools used

These steps generally rely on three capabilities:

1. Text extraction from PDFs (using `pdftotext` from `poppler`).
2. PDF linearization/repairing (to make subsequent rewriting predictable) (using `qpdf`)
3. Targeted redaction/rewrite capability (using `anon_pdf.py` from this project)

### Recommended workflow

1. Extract text to discover what actually exists in the PDF text layer (keep layout to "see" how text correlates):

   ```bash
   pdftotext -layout input.pdf -
   ```

2. Identify verbatim terms and regex patterns to redact (names, addresses, IDs).

3. Linearize the PDF before rewriting to avoid structural surprises during modification:

   ```bash
   qpdf --linearize input.pdf _linearized.pdf
   ```

4. Run a dry-run match report until your terms and patterns hit:

   ```bash
   python anon_pdf.py _linearized.pdf --dry-run "John" "Doe" --regex "80\\d\\d Zürich" "Account\\s+\\d+"
   ```

5. Produce the redacted output PDF:

   ```bash
   python anon_pdf.py _linearized.pdf --output=redacted.pdf "John" "Doe" --regex "80\\d\\d Zürich" "Account\\s+\\d+"
   ```

6. Verify by extracting text again and scanning for any sensitive terms: (we can omit `-layout` as we only care about the plain text)

   ```bash
   pdftotext redacted.pdf -
   ```

   If you still see sensitive text after verification, it may be in annotations or images.

7. Remove temporary files (linearized copy and any extracted text output you saved) after verification.

### Practical lessons

- If a term does not match in a dry-run, adjust it before writing output.
- Literal names often need flexible whitespace: try `John\\s+Doe` when `John Doe` fails.
- Always check the output PDF for missed terms; PDFs frequently split text in unexpected ways.
- Prefer writing the redacted PDF next to the original with a `*-redacted.pdf`.

### Metadata and hidden content

During dry runs and writes, AnonPDF reports categories and counts for potential issues in the input. It omits metadata values, annotation text and attachment names from these warnings. Checks include:

- Document metadata (`/Info` or XMP `/Metadata`).
- AcroForm fields (form values and appearance streams).
- Annotations (e.g., `/Contents`, `/T`, `/Subj`).
- Embedded files.
- Tagged PDF structure trees and accessibility text such as `/ActualText`.
- Optional layers, bookmarks, document actions and digital signatures.
- Image streams, inline images and invisible text modes. Check scans visually even when an OCR layer was redacted.
- Other stream types not processed by the tool.

Inspect the output separately. Rewriting may drop some document metadata while retaining page-level data. Warnings are best-effort and do not certify that hidden content has been removed. Treat dry-run target lists and diagnostic logs as sensitive.

## License

MIT License.
