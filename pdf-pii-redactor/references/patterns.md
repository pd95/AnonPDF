# Discovery and replacement patterns

## Discover candidates

Use these patterns on extracted text to find candidates for review. The CLI defaults to case-insensitive Unicode regexes (`iu`). Check the context before choosing targets. Dates, amounts and broad identifiers can match unrelated text.

```text
Email: [A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}
International phone: \+\d{1,3}(?:\s+\d{1,4}){2,5}
European dotted date: \d{2}\.\d{2}\.\d{4}
ISO date: \d{4}-\d{2}-\d{2}
IBAN prefix: \b[A-Z]{2}\d{2}(?=\s?[A-Z0-9]{4})
Swiss tax ID: CHE-\d{3}\.\d{3}\.\d{3}
Passport-like ID: [A-Z]\d{7}
Permit-like ID: [A-Z]-\d{3}-\d{3}-\d{2}
Swiss social insurance: \d{3}\.\d{4}\.\d{4}\.\d{2}
Long insurance/customer number: \b\d{12,20}\b
Reference IDs: \b[A-Z]{2,5}-[A-Z0-9-]{4,}\b
Payment reference: RF\d{2}(?:\s?\d{4}){2,6}
Money amount: \b(?:CHF|EUR|GBP|USD)\s+[0-9][0-9'.,]*\b
```

## Replace complete values

Prefer the complete observed literal or a pattern of the observed length. Examples for synthetic Swiss fields follow. Pass selected patterns as separate arguments after one `--regex`.

```text
Swiss IBAN: CH\d{2}(?:\s?[A-Z0-9]{4}){4}\s?[A-Z0-9]
Swiss phone: \+41\s+\d{2}\s+\d{3}\s+\d{2}\s+\d{2}
```

The IBAN example covers 21 characters excluding spaces, including the final single character. Adapt lengths and grouping for other countries. Never use a prefix alone for replacement.

Separate PDF fields can appear concatenated inside AnonPDF. A variable-length pattern may consume the start of the next label. A trailing word boundary can also prevent a match. Literal spaces normally require at least one whitespace character. Use `\s*` only where spacing can legitimately disappear. Verify the complete field and its neighbors even after a positive dry-run count.
