# AGENTS

## Project summary
AnonPDF rewrites PDF content streams to replace sensitive text with same-length characters. It avoids rasterization and keeps vector content intact. Regex support and dry-run reporting are implemented.

## Files
- `anon_pdf.py`: main CLI and logic.
- `gen_fixtures.py`: generates sample PDF fixtures in `/workdir/fixtures/`.
- `README.md`: usage and limitations.

## Current CLI
```
python anon_pdf.py <INPUT> [--output <FILE>] [<verbatim words...>] [--regex <regex patterns...>]
```
Key flags:
- `--regex-flags` (default `iu`)
- `--dry-run` (prints total and per-pattern counts)
Note: `--regex` accepts one or more patterns after a single flag (e.g., `--regex "pat1" "pat2"`). Repeating `--regex` is not supported and only the last occurrence is used.

Hardcoded defaults:
- replacement mode: `fixed`; replacement character: `x`
- match across adjacent text operands: enabled; joiner: `space`
- Unicode normalization: `NFD`; whitespace normalization: enabled

Example:
```
python anon_pdf.py fixtures/sample.pdf "Zürich" --regex "\+41 \d{2} \d{3} \d{2} \d{2}" "80\d\d Zürich"
```

## How replacements work
- Parse page content streams.
- Track current font via `Tf` operator.
- Decode glyph bytes using `/ToUnicode` or encoding map (via `pypdf._cmap.get_encoding`).
- Apply verbatim replacements, then regex replacements.
- Re-encode to original font encoding and write back.
- Also processes Form XObjects.

## Known limitations / open points
- **Split text runs:** Cross-operator matching is best-effort. It may miss cases with complex spacing or custom positioning, especially across distinct text blocks.
- **Annotations / appearance streams:** Not processed. Many PDFs store visible text in `/AP` streams (e.g., form fields).
- **Fonts without `/ToUnicode`:** Decoding/re-encoding may be incomplete; could add best-effort byte-level matching.

## Suggested next steps
- Add annotation appearance stream processing.
- Improve cross-operator matching with position-aware spacing or re-chunking.
- Provide JSON output for `--dry-run`.

## Testing
Run the full suite from the repository root before each commit. For uncommitted code changes, run it after the final edits before handing off.

```bash
python -m unittest -v
```

The suite generates temporary PDFs and checks extracted text with Poppler. It needs the dependencies listed under Environment notes. Confirm that tests were discovered and passed. Report failures, skipped tests, or missing dependencies explicitly.

Optional manual verification:
```
python gen_fixtures.py
python anon_pdf.py fixtures/sample.pdf "Zürich" --dry-run
python anon_pdf.py fixtures/sample.pdf "Zürich" --output /workdir/anonpdf-check.pdf
pdftotext /workdir/anonpdf-check.pdf - | sed -n '1,40p'
python anon_pdf.py fixtures/address_split.pdf "Zürich" --regex "naïve" "über" --dry-run
python anon_pdf.py fixtures/address_split.pdf "Zürich" --output /workdir/anonpdf-address-split.pdf
pdftotext /workdir/anonpdf-address-split.pdf - | sed -n '1,20p'
```
Expected: `Zürich` should appear as `xxxxxx` in the extracted text on both pages. Remove the temp file afterward.

## Git commits
- Before committing, inspect `git status --short --branch` and review the staged or unstaged diff so only intended changes are included.
- Run the full test suite above and `git diff --check`. For Python changes, also run `python -m py_compile anon_pdf.py`.
- Keep generated files, temporary PDFs, and `__pycache__/` out of commits.
- Write commit messages in the existing project style: a concise imperative subject, followed by a short body when useful.
- Use the body to explain the problem and why the fix works, especially for PDF encoding, matching, or redaction behavior changes.

## Environment notes
- Requires `pypdf>=5.1,<7`; the code uses `pypdf._cmap.get_encoding`, which is available starting with pypdf 5.1.
- Fixture generation requires `reportlab` and `/usr/share/fonts/dejavu/DejaVuSans.ttf`.
- End-to-end verification uses `pdftotext` from Poppler.
- Repair/linearization guidance uses `qpdf`.
- Generated fixtures are in `/workdir/fixtures/`.
