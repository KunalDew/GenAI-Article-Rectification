from patch_engine import (
    apply_patches,
    extract_json_payload,
    find_unmatched_numbers,
    format_indexed_article,
    parse_patches,
)

ai_text = "Revenue hit $63 million in 2022.\nIt grew overnight.\n"
source_text = "The company reported $165 million in revenue in 2022."

# 1. Check numeric pre-filter
unmatched = find_unmatched_numbers(ai_text, source_text)
assert "63" in unmatched and "2022" not in unmatched, f"Unexpected: {unmatched}"

# 2. Check markdown-fenced JSON parsing + patch application
fake_llm_output = """```json
{
  "edits": [
    {
      "para_id": 0,
      "find": "$63 million",
      "replace": "$165 million",
      "error_type": "numeric_date",
      "source_evidence": "$165 million in revenue"
    },
    {
      "para_id": 1,
      "find": "It grew overnight.",
      "replace": "",
      "error_type": "hallucinated_claim",
      "source_evidence": "NOT_IN_SOURCE"
    }
  ]
}
```"""

payload = extract_json_payload(fake_llm_output)
patches = parse_patches(payload)
result, warnings = apply_patches(ai_text, patches)

assert not warnings, f"Unexpected warnings: {warnings}"
assert result == "Revenue hit $165 million in 2022.\n", f"Got: {result!r}"
print("PASS: patch_engine.py passed all local checks.")