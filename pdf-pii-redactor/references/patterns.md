# Useful Regex Patterns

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
