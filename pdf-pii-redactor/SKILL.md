---
name: pdf-pii-redactor
description: Anonymize PDF files in private or sensitive folders by extracting text, identifying person-related PII, generating literal and regex redaction targets, running anon_pdf.py to create *_anon.pdf copies, verifying the redaction by re-extracting text, and reporting commands, patterns, residual findings, and PDF limitations. Use when asked to process PDFs for privacy redaction, anonymization, PII removal, text-layer PDF redaction, or batch anonymization of files such as contracts, invoices, medical documents, forms, and HR documents.
---

# PDF Anonymization Workflow

Use this skill to redact text-layer PII from PDFs with `anon_pdf.py`. Prefer a workspace `anon_pdf.py` when present; otherwise use `scripts/anon_pdf.py` if the skill was installed with a packaged copy. Treat the result as text-layer anonymization, not a full forensic sanitization of every possible PDF storage location.

## Safety Rules

- Process input PDFs one at a time.
- Never overwrite originals; write sibling outputs named `<stem>_anon.pdf`.
- Write final reports to the processed folder as `anonymization_report.md` and `anonymization_report.json`.
- Do not include unredacted sensitive text in the final answer except short identifiers needed to explain residual issues.
- Prefer conservative, reviewable patterns over broad patterns that may redact document structure or non-PII.
- If a command warns about metadata, annotations, forms, embedded files, images, or unprocessed streams, include that warning in the final issues section.
- Verification with `pdftotext` only proves that extracted visible text no longer contains the checked targets.
- Do not mark a file as fully passed if person-linked sensitive facts remain visible; mark it as partial and list review items.

## Tool Discovery

Start in the project root when possible. Confirm available tools:

```bash
command -v pdftotext || command -v pdf2text || true
command -v qpdf || true
command -v python || command -v python3
test -f anon_pdf.py || test -f "<skill_dir>/scripts/anon_pdf.py"
```

Use `pdftotext` from Poppler when available. If only `pdf2text` exists, use it for extraction and note the substitution in the summary. If neither exists, stop and report that extraction-based identification and verification are blocked.

If `pdftotext` is missing, suggest installing Poppler utilities with the environment's package manager, for example:

```bash
apk add poppler-utils
apt-get install poppler-utils
brew install poppler
```

Use only the command appropriate for the current environment, and do not run package-manager commands without permission when elevated privileges are required.

Choose the redaction script:

- If `anon_pdf.py` exists in the workspace, use `python anon_pdf.py`.
- Otherwise, if the installed skill contains `scripts/anon_pdf.py`, use `python "<skill_dir>/scripts/anon_pdf.py"`, where `<skill_dir>` is the directory containing this `SKILL.md`.
- If neither script exists, stop and report that the redaction script is missing.
- If Python cannot import `pypdf`, install `pypdf>=5,<7` in the active Python environment.

Discover target PDFs, excluding already anonymized outputs:

```bash
find private -type f -name '*.pdf' ! -name '*_anon.pdf' | sort
```

If the requested folder is not `private`, use the requested folder instead.

## Per-File Workflow

For each PDF `<input>.pdf`:

1. Extract text for inspection:

   ```bash
   pdftotext -layout "<input>.pdf" -
   ```

2. Identify person-related PII. Check at least:

   - Person names and names embedded in emails.
   - Street addresses, postcodes, cities, and countries.
   - Emails and phone numbers.
   - Dates of birth and other person-specific dates.
   - IBANs, BICs, tax IDs, VAT IDs, passport IDs, permit IDs, insurance IDs.
   - Employee, customer, patient, case, invoice, payment, and background-check references.
   - Salary, payroll, medical, or other sensitive person-specific details.

   Classify findings before deciding what to redact:

   - **Direct PII**: names, personal addresses, emails, phone numbers, birth dates, personal IDs, bank details, and insurance numbers. Redact these unless the user explicitly narrows scope.
   - **Person-linked sensitive data**: salary, payroll facts, medical reason/diagnosis/medication, appointment details, transaction references, invoice numbers, payment tokens, and amounts tied to a person. Redact when the document purpose is anonymization; otherwise report as review items.
   - **Organization/context data**: company names, clinic names, supplier VAT IDs, employer office addresses, and generic document labels. Do not automatically redact unless linked to the person or requested, but report borderline items.

3. Build redaction targets:

   - Use verbatim terms for distinctive names, surnames, street names, cities, and unique words.
   - Use regexes for structured data.
   - Keep all regexes after a single `--regex` flag; repeated `--regex` flags are not supported by `anon_pdf.py`.
   - Quote every argument so spaces and shell metacharacters are preserved.

4. Run a dry-run and inspect counts:

   ```bash
   python anon_pdf.py "<input>.pdf" --dry-run "<literal1>" "<literal2>" --regex "<regex1>" "<regex2>"
   ```

   Save the exact dry-run command and output for the report. Do not use `N/A` for dry-run commands or counts unless the dry-run command failed and the failure is recorded.

   Revise zero-hit patterns unless the extracted text shows the data is absent or intentionally out of scope.

5. Write the anonymized PDF:

   ```bash
   python anon_pdf.py "<input>.pdf" --output "<stem>_anon.pdf" "<literal1>" "<literal2>" --regex "<regex1>" "<regex2>"
   ```

6. Re-extract the anonymized output:

   ```bash
   pdftotext -layout "<stem>_anon.pdf" -
   ```

7. Verify:

   - Search the anonymized extracted text for original literals.
   - Re-check structured regex categories where possible.
   - Record residual sensitive text that remains visible.
   - Record categories that could not be verified because they may be in metadata, annotations, images, or other unprocessed streams.
   - Use these status labels:
     - `passed`: all targeted direct PII and person-linked sensitive data are gone from extracted text.
     - `partial`: direct PII is gone, but person-linked sensitive data or borderline review items remain.
     - `failed`: targeted direct PII remains visible or the anonymized output could not be verified.

## Useful Regex Patterns

Adapt these to the document. Do not use every pattern blindly.

```text
Email: [A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}
Swiss phone: \+41\s+\d{2}\s+\d{3}\s+\d{2}\s+\d{2}
International phone: \+\d{1,3}(?:\s+\d{1,4}){2,5}
European dotted date: \d{2}\.\d{2}\.\d{4}
ISO date: \d{4}-\d{2}-\d{2}
IBAN: [A-Z]{2}\d{2}(?:\s?[A-Z0-9]{4}){3,7}
Swiss tax ID: CHE-\d{3}\.\d{3}\.\d{3}
VAT-like ID: [A-Z]{2}[A-Z0-9]{8,12}
Passport-like ID: [A-Z]\d{7}
Permit-like ID: [A-Z]-\d{3}-\d{3}-\d{2}
Swiss social insurance: \d{3}\.\d{4}\.\d{4}\.\d{2}
Long insurance/customer number: \b\d{12,20}\b
Reference IDs: \b[A-Z]{2,5}-[A-Z0-9-]{4,}\b
Payment reference: RF\d{2}(?:\s?\d{4}){2,6}
Money amount: \b(?:CHF|EUR|GBP|USD)\s+[0-9][0-9'.,]*\b
```

Default regex flags are case-insensitive and Unicode-aware (`iu`). Patterns are normalized for whitespace by `anon_pdf.py`, so `\s+` is usually safer than literal spaces.

## Command Shape Example

```bash
python anon_pdf.py private/job_contract.pdf --dry-run \
  "Elena" "Müller" "Rosenweg" \
  --regex "\+41\s+\d{2}\s+\d{3}\s+\d{2}\s+\d{2}" \
          "[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}" \
          "CH\d{2}(?:\s?[A-Z0-9]{4}){3,7}" \
          "\d{2}\.\d{2}\.\d{4}" \
          "CHE-\d{3}\.\d{3}\.\d{3}" \
          "P\d{7}"
```

Then repeat the same literals and regexes with `--output private/job_contract_anon.pdf`.

## Required Report Files

After all files are processed, write both report files into the processed folder:

- `<folder>/anonymization_report.md`
- `<folder>/anonymization_report.json`

Use Markdown for human review and JSON for machine validation. The final chat response can be brief, but it must mention both report paths.

Use paths relative to the working directory in both reports whenever the files are inside the workspace. Prefer `private/invoice.pdf` over `/workdir/private/invoice.pdf` so reports remain portable across containerized environments. Absolute paths are allowed only for files outside the workspace.

### Markdown Report

The Markdown report must include:

- Files processed and output paths.
- Extraction tool used.
- For each file: extraction command, dry-run command, final anonymization command, and verification command.
- Verbatim terms used, summarized by category rather than dumping every sensitive value when possible.
- Regexes used.
- Exact dry-run output or exact per-target dry-run counts.
- One verification status per file: `passed`, `partial`, or `failed`.
- Residual findings: visible sensitive text still present, zero-hit patterns, metadata or annotation warnings, image/outlined-text risks, and any files skipped.
- Review items separated by category: direct PII, person-linked sensitive data, organization/context data, and PDF-structure limitations.

End the Markdown report with a clear statement that verification covered the extracted text layer only.

### JSON Report

The JSON report must be valid JSON with this shape:

```json
{
  "extraction_tool": "pdftotext -layout",
  "files": [
    {
      "input": "private/input.pdf",
      "output": "private/input_anon.pdf",
      "status": "passed",
      "commands": {
        "extract": "pdftotext -layout \"private/input.pdf\" -",
        "dry_run": "python anon_pdf.py \"private/input.pdf\" --dry-run ...",
        "anonymize": "python anon_pdf.py \"private/input.pdf\" --output \"private/input_anon.pdf\" ...",
        "verify": "pdftotext -layout \"private/input_anon.pdf\" -"
      },
      "verbatim_terms": [],
      "regexes": [],
      "dry_run_counts": {
        "total": 0,
        "verbatim": {},
        "regex": {}
      },
      "residuals": {
        "direct_pii": [],
        "person_linked_sensitive_data": [],
        "organization_context_data": [],
        "pdf_structure_limitations": []
      },
      "notes": []
    }
  ]
}
```

Use `partial` or `failed` in JSON exactly as defined in the verification step. Do not write placeholder values such as `"N/A"` for commands or counts; use empty arrays or zero counts only when that reflects the actual run.
