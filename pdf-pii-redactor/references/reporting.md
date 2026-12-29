# Private verification reports

Use the same per-file findings in Markdown and valid JSON. Use opaque IDs in place of sensitive filenames and targets. Include safe relative output paths where possible. Record the redactor version or script digest, extraction tool, per-target dry-run counts, verification coverage, status, warnings and follow-up actions. Report unavailable counts as null with a reason. Distinguish skipped work from successful zero matches.

Never copy raw commands, literal values, identifying patterns, snippets, diagnostics or metadata into the standard reports or chat. Summarize issues by category and page. Only create an additional confidential audit log with exact commands or values if explicitly requested. Keep it separate from shareable copies.

Example for a synthetic file:

```json
{
  "extraction_tool": "pdftotext -layout",
  "redactor": "AnonPDF 2620636",
  "files": [{
    "id": "file_01",
    "output": "file_01_anon.pdf",
    "status": "passed",
    "targets": [
      {"id": "target_01", "category": "name", "type": "literal", "matches": 2, "residuals": 0}
    ],
    "verification": {
      "text_layer": "passed",
      "page_count": "passed",
      "structure": "passed",
      "metadata": "unchecked",
      "annotations": "unchecked",
      "images": "unchecked",
      "attachments": "unchecked"
    },
    "issues": []
  }]
}
```

Validate JSON parsing, totals and one result per selected input. End the Markdown report with the limits of verification.
