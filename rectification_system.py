import json
import os
import sqlite3
import time
from dataclasses import replace
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from dotenv import load_dotenv
import litellm
from litellm.exceptions import ModelNotMappedError

from patch_engine import (
    Patch,
    apply_patches,
    extract_json_payload,
    find_unmatched_numbers,
    parse_patches,
    split_preserving_newlines,
    strip_annotations,
)
from usage_tracker import estimate_cost_usd, record_usage

load_dotenv(Path(__file__).resolve().with_name(".env"))

LLM_API_KEY = os.getenv("LLM_API_KEY")
LLM_API_BASE = os.getenv("LLM_API_BASE")
LLM_MODEL_NAME = os.getenv("LLM_MODEL_NAME") or "openai/gpt-oss-120b"
REASONING_EFFORT = os.getenv("LLM_REASONING_EFFORT", "medium")  # set empty to disable

SYSTEM_PROMPT = """You are a conservative, surgical fact-checking editor for news summaries.
Compare the AI-GENERATED ARTICLE against the SOURCE ARTICLE. Output edits ONLY for clear factual contradictions or fabricated claims.

WHAT TO FIX (Emit an edit):
- Wrong numbers, prices, dates, counts, units, percentages, or specs.
- Currency changes are factual when symbols denote different currencies: if an India price uses "$" but the source gives "Rs." or "₹", correct it to the source currency. Do not treat "$" versus INR as a style choice; do not change "Rs." to "₹" solely for typography.
- Wrong names, locations, titles, organizations, or attributions.
- Reversed logic, wrong cause/effect, or timeline errors.
- A factual claim the source clearly contradicts. Delete an unsupported claim only when the source makes it unmistakably false; omission from the source alone is not proof.
- A sentence that is substantially fabricated or contradicted: replace that sentence with a concise, source-grounded version when smaller edits would preserve false claims or create awkward grammar. Keep accurate neighboring sentences unchanged.
- Reuse exact wording from the source for replacement text; do not invent facts or connective details.
- Wrong acronym expansions, wrong role/title descriptions, and wrong negations ("denied" vs "filed").
- After correcting a sentence, re-check every other clause in that same sentence against the source; do not leave a second contradiction beside the corrected fact.
- Review every sentence in the supplied section, not only the first detected error. When the source explicitly marks an earlier report as incorrect or superseded, follow its latest correction and fix every repeated version of that claim.
- Treat the article headline and subheadings as factual claims too; correct them when they repeat a claim that the source explicitly retracts or updates.

WHAT NEVER TO TOUCH (Forbidden edits):
- Valid paraphrases or concise summaries (e.g., "launched" vs "unveiled", "rushed to a hospital and declared dead on arrival" vs "taken to a hospital where doctors declared him dead").
- Omitted details: The AI article is a short summary. NEVER insert extra facts from the source (like US prices or event names) unless directly correcting a wrong statement.
- Accurate details that the source does not repeat, or wording that is merely less specific than the source.
- Formatting and currency/unit styles ("₹" vs "Rs.", "3,000-nits" vs "3,000nits", hyphens, quotes).
- Journalistic adjectives/intensifiers ("whopping", "major", "fresh", "immediately").

SPAN HYGIENE:
- Use the smallest possible "find" span and preserve all adjacent accurate wording.
- Prefer one contiguous faulty clause per edit. A full-sentence replacement is allowed when multiple related facts in that sentence are wrong or interdependent; do not rewrite accurate neighboring sentences or whole paragraphs.
- Ignore any trailing "Error Annotations" text if present; it is not article content and must never be edited.
- When correcting a number or name, replace only that value unless adjacent words must change for grammar.
- Example: if "12%" is wrong and the source says "21%", change only "12%" to "21%"; do not add surrounding wording from the source.
- Preserve sentence boundaries and punctuation. Never leave a trailing comma at the end of a sentence or a lowercase fragment after a period.
- Ensure edits join grammatically without repeated function words or incorrect articles (for example, "an aluminum", not "a aluminum").
- If a correction changes the first sound of a noun, include the preceding article in the find/replace span when needed (for example, "a titanium" to "an aluminum").
- If deleting part of a sentence breaks grammar, include the broken dependent phrase in "find" so the remaining sentence reads cleanly.
- "find" must match characters in [P#] verbatim.

Return ONLY valid JSON:
{
  "edits": [
    {
      "para_id": 0,
      "find": "exact substring from [P0]",
      "replace": "minimal correction or empty string",
      "context": "optional longer snippet if 'find' repeats in [P0]",
      "error_type": "numeric_date | entity_name | attribution | logic_reversal | hallucinated_claim | factual_detail",
      "contradiction_reason": "one short sentence explaining the concrete factual error",
      "source_evidence": "verbatim quote from source or NOT_IN_SOURCE"
    }
  ]
}"""

CRITIC_PROMPT = """You are a strict preservation reviewer. Review each proposed edit below against the SOURCE ARTICLE.
KEEP an edit ONLY when the source directly contradicts the factual claim in "find" and directly supports the correction in "replace".
REJECT an edit if:
1. "find" is already a factually accurate paraphrase of the source.
2. The edit only changes punctuation, equivalent currency styles (₹ vs Rs.), hyphens, or adjectives ("whopping", "major"). A symbol that changes the currency, such as "$" to INR, is factual when the source supports it.
3. The edit injects extra source facts (dates, event names, extra prices) that were not wrong in the original. (Restoring the source's version of a sentence that was itself wrong or fabricated is NOT injection: keep it.)
4. Replacing "find" with "replace" breaks grammar, leaves a dangling fragment, or breaks end-of-sentence punctuation.
5. The source merely omits the claim, or the correction changes accurate neighboring sentences beyond what is needed. A sentence-level replacement is acceptable when the sentence itself is substantially false.
6. The supplied source_evidence does not establish both the contradiction and the correction, or the replacement wording is not present in the source.

Return ONLY valid JSON with the indices (0-based) of edits to KEEP:
{"keep_indices": [0, 2]}"""


def validate_configuration() -> None:
    if not LLM_API_KEY:
        raise ValueError("Set LLM_API_KEY in the .env file")


def _usage_token_count(usage, *field_names: str) -> Optional[int]:
    if usage is None:
        return None
    for field_name in field_names:
        value = (
            usage.get(field_name)
            if isinstance(usage, dict)
            else getattr(usage, field_name, None)
        )
        if value is not None:
            if isinstance(value, bool):
                raise ValueError(f"Invalid token count in {field_name}")
            token_count = int(value)
            if token_count < 0:
                raise ValueError(f"Invalid token count in {field_name}")
            return token_count
    return None


def _record_response_usage(response) -> None:
    usage = getattr(response, "usage", None)
    try:
        prompt_tokens = _usage_token_count(usage, "prompt_tokens", "input_tokens")
        completion_tokens = _usage_token_count(
            usage, "completion_tokens", "output_tokens"
        )
    except (TypeError, ValueError, OverflowError) as error:
        print(f"[WARN] Could not read API token usage: {error}")
        prompt_tokens = None
        completion_tokens = None
    try:
        cost = estimate_cost_usd(
            LLM_MODEL_NAME,
            prompt_tokens,
            completion_tokens,
        )
    except (KeyError, TypeError, ValueError, ModelNotMappedError) as error:
        cost = None
        print(f"[WARN] Could not estimate API cost: {error}")

    try:
        record_usage(
            LLM_MODEL_NAME,
            prompt_tokens,
            completion_tokens,
            cost,
        )
    except (OSError, sqlite3.Error) as error:
        print(f"[WARN] Could not save local API usage: {error}")


def _completion_content(kwargs: dict) -> str:
    response = litellm.completion(**kwargs)
    _record_response_usage(response)
    content = response.choices[0].message.content
    if not isinstance(content, str) or not content.strip():
        raise ValueError("LLM returned an empty response")
    return content


def _status_code(error: Exception) -> Optional[int]:
    status = getattr(error, "status_code", None)
    if status is None:
        status = getattr(getattr(error, "response", None), "status_code", None)
    try:
        return int(status) if status is not None else None
    except (TypeError, ValueError):
        return None


def _call_llm(messages: List[Dict[str, str]], max_retries: int = 4) -> str:
    """Call LiteLLM with exponential backoff for rate limits and transient errors."""
    validate_configuration()
    if max_retries < 1:
        raise ValueError("max_retries must be at least 1")

    last_error: Optional[Exception] = None
    for attempt in range(max_retries):
        kwargs = {
            "model": LLM_MODEL_NAME,
            "messages": messages,
            "api_key": LLM_API_KEY,
            "response_format": {"type": "json_object"},
        }
        kwargs["temperature"] = 0.0
        if REASONING_EFFORT:
            kwargs["reasoning_effort"] = REASONING_EFFORT
        if LLM_API_BASE:
            kwargs["api_base"] = LLM_API_BASE

        try:
            return _completion_content(kwargs)
        except Exception as e:
            last_error = e
            msg = str(e).lower()
            if (
                "json_validate_failed" in msg or "failed to validate json" in msg
            ) and "response_format" in kwargs:
                compatible_kwargs = dict(kwargs)
                compatible_kwargs.pop("response_format", None)
                try:
                    return _completion_content(compatible_kwargs)
                except Exception as inner_e:
                    last_error = inner_e
            else:
                unsupported = [
                    key
                    for key in ("response_format", "reasoning_effort")
                    if key in msg
                ]
                if unsupported:
                    compatible_kwargs = dict(kwargs)
                    for key in unsupported:
                        compatible_kwargs.pop(key, None)
                    try:
                        return _completion_content(compatible_kwargs)
                    except Exception as inner_e:
                        last_error = inner_e

            status = _status_code(last_error)
            if status is not None and 400 <= status < 500 and status not in (
                408,
                409,
                425,
                429,
            ):
                break
            if attempt + 1 < max_retries:
                time.sleep(min(2 ** attempt * 1.5, 20.0))

    raise RuntimeError(
        f"LLM call failed after {max_retries} attempt(s): {last_error}"
    ) from last_error


def _extract_validated_patches(
    ai_text: str,
    source_text: str,
    include_numeric_hints: bool = True,
    line_ids: Optional[List[int]] = None,
) -> List[Patch]:
    """Extract and validate patches with bounded repair attempts."""
    lines = split_preserving_newlines(ai_text)
    if line_ids is None:
        line_ids = list(range(len(lines)))
    elif len(line_ids) != len(lines):
        raise ValueError("line_ids must match the number of input lines")
    local_line_ids = {line_id: local_id for local_id, line_id in enumerate(line_ids)}
    indexed_ai = "\n".join(
        f"[P{line_id}] {line.rstrip()}"
        for line_id, line in zip(line_ids, lines)
        if line.strip()
    )
    hints_block = ""
    if include_numeric_hints:
        unmatched = find_unmatched_numbers(ai_text, source_text)
        if unmatched:
            hints_block = (
                "\nHIGH-ATTENTION NUMERIC CHECK (numbers present in AI article but "
                f"not verbatim in source—verify carefully): {', '.join(unmatched)}\n"
            )

    user_prompt = (
        f"SOURCE ARTICLE:\n\"\"\"\n{source_text}\n\"\"\"\n\n"
        f"AI-GENERATED ARTICLE SECTION (indexed with original line numbers):\n"
        f"\"\"\"\n{indexed_ai}\n\"\"\"\n"
        f"{hints_block}\n"
        "Output the minimal JSON edit list now."
    )

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
    raw = _call_llm(messages)

    final_attempt = 2
    for response_attempt in range(final_attempt + 1):
        try:
            payload = extract_json_payload(raw)
            patches = parse_patches(
                payload,
                source_text,
                discard_nonminimal=response_attempt == final_attempt,
                discard_invalid_evidence=response_attempt == final_attempt,
                discard_unsupported_replacements=response_attempt == final_attempt,
                discard_invalid_not_in_source=response_attempt == final_attempt,
            )
            global_patches = []
            local_patches = []
            for patch in patches:
                if patch.para_id in local_line_ids:
                    global_line_id = patch.para_id
                elif 0 <= patch.para_id < len(lines):
                    global_line_id = line_ids[patch.para_id]
                else:
                    raise ValueError(
                        f"Edit refers to paragraph P{patch.para_id} outside this section"
                    )
                global_patches.append(replace(patch, para_id=global_line_id))
                local_patches.append(
                    replace(patch, para_id=local_line_ids[global_line_id])
                )
            # Dry-run apply to verify span uniqueness and clean sentence boundaries
            _, warnings = apply_patches(ai_text, local_patches)
            if warnings and response_attempt < final_attempt:
                raise ValueError(
                    "Could not safely apply LLM edits: " + "; ".join(warnings)
                )
            if warnings:
                safe_patches = []
                safe_local_patches = []
                for patch, local_patch in zip(global_patches, local_patches):
                    _, patch_warnings = apply_patches(
                        ai_text,
                        safe_local_patches + [local_patch],
                    )
                    if patch_warnings:
                        print(
                            f"[PATCH WARN] Discarded unsafe edit at "
                            f"P{patch.para_id}: {patch.find!r}."
                        )
                    else:
                        safe_patches.append(patch)
                        safe_local_patches.append(local_patch)
                global_patches = safe_patches
            return global_patches
        except (json.JSONDecodeError, ValueError) as error:
            if response_attempt == final_attempt:
                raise ValueError(
                    f"LLM response remained invalid after "
                    f"{final_attempt + 1} attempts: {error}"
                ) from error

            if "source evidence is not verbatim" in str(error):
                repair_instruction = (
                    "For every source_evidence value, copy one contiguous excerpt "
                    "exactly from the source, preserving its wording. If the source "
                    "does not directly support an edit, remove that edit."
                )
            elif isinstance(error, json.JSONDecodeError):
                repair_instruction = (
                    "Return syntactically valid JSON only. Escape any quotes inside "
                    "JSON strings and include commas between every field and object."
                )
            elif "unsupported error_type" in str(error):
                repair_instruction = (
                    "Use error_type values exactly from this set: numeric_date, "
                    "entity_name, attribution, logic_reversal, hallucinated_claim, "
                    "factual_detail."
                )
            elif "NOT_IN_SOURCE" in str(error):
                repair_instruction = (
                    "Use source_evidence NOT_IN_SOURCE only for a hallucinated_claim "
                    "whose replacement is the empty string. Otherwise quote exact "
                    "source wording."
                )
            elif "outside this section" in str(error):
                repair_instruction = (
                    "Use only the original [P#] line IDs shown in this section; "
                    "do not invent or renumber paragraph IDs."
                )
            else:
                repair_instruction = (
                    "Correct the edit list so every find span matches the indexed AI "
                    "text verbatim, each edit changes only one contiguous phrase "
                    "(split separate corrections into separate edits), and every edit "
                    "uses replacement wording found in the source, preserves clean "
                    "sentence boundaries, and joins grammatically without repeated "
                    "words or incorrect articles such as 'a aluminum'."
                )
            repair_messages = messages + [
                {"role": "assistant", "content": raw},
                {
                    "role": "user",
                    "content": (
                        f"Your previous response failed validation: {error}\n"
                        f"{repair_instruction} Return only the corrected JSON object."
                    ),
                },
            ]
            raw = _call_llm(repair_messages, max_retries=2)

    return []


def _split_article_sections(
    article_text: str,
    max_section_chars: int = 3000,
) -> List[Tuple[str, List[int]]]:
    """Group adjacent headings into bounded chunks while preserving original line IDs."""
    sections = []
    current_lines = []
    current_length = 0
    heading_split_chars = max_section_chars // 2

    def save_current() -> None:
        nonlocal current_lines, current_length
        if any(line.strip() for _, line in current_lines):
            sections.append(
                (
                    "".join(line for _, line in current_lines),
                    [line_id for line_id, _ in current_lines],
                )
            )
        current_lines = []
        current_length = 0

    for line_id, line in enumerate(split_preserving_newlines(article_text)):
        is_heading = line.lstrip().startswith("#")
        if (
            is_heading
            and current_lines
            and current_length >= heading_split_chars
        ):
            save_current()
        if current_lines and current_length >= max_section_chars and line.strip():
            save_current()
        current_lines.append((line_id, line))
        current_length += len(line)

    save_current()
    return sections


def _filter_patches_with_critic(
    ai_text: str,
    source_text: str,
    patches: List[Patch],
) -> List[Patch]:
    """Use a skeptical second pass to drop paraphrase, formatting, or bloat false positives."""
    if not patches:
        return []

    lines = split_preserving_newlines(ai_text)
    serialized = []
    for idx, p in enumerate(patches):
        para_text = (
            lines[p.para_id].rstrip("\r\n")
            if 0 <= p.para_id < len(lines)
            else ""
        )
        serialized.append(
            {
                "index": idx,
                "paragraph": para_text,
                "find": p.find,
                "replace": p.replace,
                "error_type": p.error_type,
                "contradiction_reason": p.contradiction_reason,
                "source_evidence": p.source_evidence,
            }
        )

    user_prompt = (
        f"SOURCE ARTICLE:\n\"\"\"\n{source_text}\n\"\"\"\n\n"
        f"PROPOSED EDITS:\n{json.dumps(serialized, ensure_ascii=False, indent=2)}\n\n"
        "Return {\"keep_indices\": [...]} with ONLY genuine factual corrections."
    )

    raw = _call_llm(
        [
            {"role": "system", "content": CRITIC_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        max_retries=2,
    )
    data = extract_json_payload(raw)
    if not isinstance(data, dict):
        raise ValueError("Critic response must be a JSON object")
    raw_indices = data.get("keep_indices")
    if not isinstance(raw_indices, list):
        raise ValueError("Critic response missing keep_indices list")
    if any(
        not isinstance(index, int)
        or isinstance(index, bool)
        or index < 0
        or index >= len(patches)
        for index in raw_indices
    ):
        raise ValueError("Critic response contains an invalid edit index")
    keep = set(raw_indices)
    return [p for idx, p in enumerate(patches) if idx in keep]


def run(
    ai_generated_content: str,
    source_content: Optional[str] = None,
    enable_critic: bool = True,
    enable_second_pass: Optional[bool] = None,
) -> str:
    """
    Main entry point called from rectifier.py.
    Guarantees clean article prose output with zero markdown/JSON artifacts.
    """
    if not isinstance(ai_generated_content, str):
        raise TypeError("AI-generated article content must be text")
    if not source_content or not source_content.strip():
        raise ValueError("Source article content is required for rectification")

    ai_generated_content = strip_annotations(ai_generated_content)
    use_critic = (
        enable_second_pass if enable_second_pass is not None else enable_critic
    )

    # Smaller sections keep factual checks focused without changing patch offsets.
    sections = _split_article_sections(ai_generated_content)
    patches = []
    section_failures = 0
    for section_text, line_ids in sections:
        try:
            patches.extend(
                _extract_validated_patches(
                    ai_text=section_text,
                    source_text=source_content,
                    include_numeric_hints=True,
                    line_ids=line_ids,
                )
            )
        except (RuntimeError, ValueError) as error:
            section_failures += 1
            print(f"[WARN] Could not process article section: {error}")
    if sections and section_failures == len(sections):
        print("[WARN] Retrying full-article extraction after section failures.")
        patches = _extract_validated_patches(
            ai_text=ai_generated_content,
            source_text=source_content,
            include_numeric_hints=True,
        )
    if not patches:
        return ai_generated_content

    # Pass 2 (Critic Gate): Drop stylistic, paraphrase, or source-bloat edits
    if use_critic:
        try:
            patches = _filter_patches_with_critic(
                ai_text=ai_generated_content,
                source_text=source_content,
                patches=patches,
            )
        except (RuntimeError, ValueError) as error:
            print(f"[WARN] Critic pass failed ({error}); keeping pass-1 edits.")
        if not patches:
            return ai_generated_content

    patched_text, warnings = apply_patches(ai_generated_content, patches)
    for warning in warnings:
        print(f"[PATCH WARN] {warning}")
    return patched_text