import difflib
import html
import json
import re
import unicodedata
from dataclasses import dataclass
from typing import List, Optional, Tuple


FLAVOR_WORDS = {
    "whopping",
    "major",
    "fresh",
    "immediately",
    "unique",
    "distinct",
    "massive",
    "huge",
    "stunning",
    "notably",
    "actually",
}

_SENTENCE_FRAG_RE = re.compile(r"[.!?]\s+[a-z]+(?:\s|[.,;:!?]|$)")
_DANGLING_RE = re.compile(r"[,;:]\s*[.!?]")
_LEADING_LOWER_WORD_RE = re.compile(r"^[a-z]+(?:\s|[.,;:!?]|$)")
_REPEATED_FUNCTION_WORD_RE = re.compile(
    r"\b(a|an|the|to|of|in|on|at|for|from|with|by)\s+\1\b",
    re.IGNORECASE,
)
_A_ALUMINUM_RE = re.compile(r"\ba\s+alumin(?:um|ium)\b", re.IGNORECASE)


@dataclass
class Patch:
    para_id: int
    find: str
    replace: str
    error_type: str
    source_evidence: str
    context: str = ""
    contradiction_reason: str = ""


_ANNOTATION_RE = re.compile(r"^[ \t]*\**[ \t]*Error Annotations[ \t]*:?[ \t]*\**", re.IGNORECASE | re.MULTILINE)


def strip_annotations(text: str) -> str:
    """Remove the trailing '**Error Annotations:** [...]' block that the dataset appends.

    The block is not article text: it must never be shown to the editor LLM as article
    content and must never appear in the saved output.
    """
    match = _ANNOTATION_RE.search(text)
    if not match:
        return text
    newline = "\r\n" if "\r\n" in text else "\n"
    return text[: match.start()].rstrip() + newline


def split_preserving_newlines(text: str) -> List[str]:
    """Split text into paragraph/line chunks while preserving exact separators."""
    return text.splitlines(keepends=True)


def format_indexed_article(text: str) -> str:
    """Annotate non-empty lines with [P0], [P1], ... for unambiguous patch targeting."""
    lines = split_preserving_newlines(text)
    indexed = []
    for idx, line in enumerate(lines):
        if line.strip():
            indexed.append(f"[P{idx}] {line.rstrip()}")
    return "\n".join(indexed)


def find_unmatched_numbers(ai_text: str, source_text: str) -> List[str]:
    """
    Lightweight deterministic pre-check: flag numeric tokens (years, figures,
    percentages, currencies) in the AI article that never appear verbatim in the source.
    """
    pattern = r"\b\d+(?:[.,]\d+)?%?\b"
    ai_nums = set(re.findall(pattern, ai_text))
    src_nums = set(re.findall(pattern, source_text))
    # Ignore very small standalone integers (0-9) often spelled out in source text
    flagged = [n for n in sorted(ai_nums - src_nums) if len(n) > 1 or "%" in n]
    return flagged[:30]


def extract_json_payload(raw_response: str) -> dict:
    """Safely parse JSON from LLM output, stripping markdown fences if present."""
    cleaned = raw_response.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    else:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            cleaned = cleaned[start : end + 1]
    return json.loads(cleaned)


def _normalize_surface(text: str) -> str:
    """Normalize only clear currency and hyphen typography variants."""
    text = unicodedata.normalize("NFKC", text).replace("₹", "Rs ")
    text = re.sub(r"\bRs\.\s*", "Rs ", text, flags=re.IGNORECASE)
    text = text.translate(
        str.maketrans(
            {
                "\u2010": "-",
                "\u2011": "-",
                "\u2012": "-",
                "\u2013": "-",
                "\u2014": "-",
                "\u2015": "-",
            }
        )
    )
    text = re.sub(r"(?<=[A-Za-z])-(?=[A-Za-z])|(?<=\d)-(?=[A-Za-z])", "", text)
    return " ".join(text.split())


def _normalize_evidence(text: str) -> str:
    """Normalize harmless Unicode, Markdown emphasis, and whitespace differences."""
    text = html.unescape(unicodedata.normalize("NFKC", text))
    text = text.replace("₹", "Rs ")
    text = re.sub(r"\bRs\.\s*", "Rs ", text, flags=re.IGNORECASE)
    text = text.translate(
        str.maketrans(
            {
                "\u2018": "'",
                "\u2019": "'",
                "\u201a": "'",
                "\u201c": '"',
                "\u201d": '"',
                "\u201e": '"',
                "\u2010": "-",
                "\u2011": "-",
                "\u2012": "-",
                "\u2013": "-",
                "\u2014": "-",
                "\u2015": "-",
                "\u2212": "-",
            }
        )
    )
    text = re.sub(r"(?<!\w)[*_`]+|[*_`]+(?!\w)", "", text)
    return " ".join(text.split()).casefold()


def _source_evidence_matches(evidence: str, source_text: str) -> bool:
    return _normalize_evidence(evidence) in _normalize_evidence(source_text)


def _replacement_matches_source(replacement: str, source_text: str) -> bool:
    return _normalize_evidence(replacement) in _normalize_evidence(source_text)


def _is_single_flavor_removal(find_str: str, replace_str: str) -> bool:
    """Return True if replace_str only removes a single journalistic flavor word."""
    f_words = find_str.lower().split()
    r_words = replace_str.lower().split()
    if len(f_words) - len(r_words) != 1:
        return False
    for idx, word in enumerate(f_words):
        cleaned_word = word.strip(".,;:!?\"'“”‘’")
        if cleaned_word in FLAVOR_WORDS and (f_words[:idx] + f_words[idx + 1 :]) == r_words:
            return True
    return False


def _is_trivial_patch(find_str: str, replace_str: str) -> bool:
    """Filter out clear formatting swaps and flavor-word edits."""
    # 1. Pure formatting/currency/hyphen swap (e.g. "3,000-nits" -> "3,000nits", "₹" -> "Rs.")
    if _normalize_surface(find_str) == _normalize_surface(replace_str):
        return True

    # 2. Pure flavor-adjective removal (e.g. "a whopping 48MP" -> "a 48MP")
    if _is_single_flavor_removal(find_str, replace_str):
        return True

    return False


def _has_multiple_change_spans(find_str: str, replace_str: str) -> bool:
    """Return True when an edit changes separate parts of its find span."""
    opcodes = difflib.SequenceMatcher(
        None,
        find_str.split(),
        replace_str.split(),
        autojunk=False,
    ).get_opcodes()
    return sum(tag != "equal" for tag, *_ in opcodes) > 1


def _breaks_sentence_boundary(before: str, after: str) -> bool:
    """Detect newly introduced lowercase fragments ('. for ...') or broken endings."""
    after_stripped = after.strip()
    if not after_stripped:
        return False

    before_stripped = before.strip()

    if (
        _REPEATED_FUNCTION_WORD_RE.search(after_stripped)
        and not _REPEATED_FUNCTION_WORD_RE.search(before_stripped)
    ):
        return True

    if _A_ALUMINUM_RE.search(after_stripped) and not _A_ALUMINUM_RE.search(
        before_stripped
    ):
        return True

    # Newly introduced all-lowercase word right after sentence punctuation
    # (allows camelCase proper nouns like "iPhone" or "iOS")
    if _SENTENCE_FRAG_RE.search(after_stripped) and not _SENTENCE_FRAG_RE.search(before_stripped):
        return True

    # Paragraph previously started with an uppercase letter, now starts with a lowercase word
    if (
        before_stripped[:1].isupper()
        and _LEADING_LOWER_WORD_RE.match(after_stripped) is not None
    ):
        return True

    # Newly introduced ",." / ";!" style leftovers
    if _DANGLING_RE.search(after_stripped) and not _DANGLING_RE.search(before_stripped):
        return True

    # Ended with terminal punctuation before, now ends with a dangling comma/semicolon/colon
    if before_stripped.endswith((".", "!", "?")) and after_stripped.endswith((",", ";", ":")):
        return True

    return False


def parse_patches(
    payload: dict,
    source_text: Optional[str] = None,
    discard_nonminimal: bool = False,
    discard_invalid_evidence: bool = False,
    discard_unsupported_replacements: bool = False,
    discard_invalid_not_in_source: bool = False,
) -> List[Patch]:
    """Validate raw JSON edits into typed Patch objects."""
    if not isinstance(payload, dict):
        raise ValueError("LLM response must be a JSON object")
    if "edits" not in payload:
        raise ValueError("LLM response is missing the 'edits' list")
    raw_edits = payload["edits"]
    if not isinstance(raw_edits, list):
        raise ValueError("'edits' must be a JSON list")

    patches: List[Patch] = []
    allowed_error_types = {
        "numeric_date",
        "entity_name",
        "attribution",
        "logic_reversal",
        "hallucinated_claim",
        "factual_detail",
    }
    for index, item in enumerate(raw_edits):
        if not isinstance(item, dict):
            raise ValueError(f"Edit {index} must be a JSON object")
        raw_para_id = item.get("para_id")
        if isinstance(raw_para_id, int) and not isinstance(raw_para_id, bool):
            para_id = raw_para_id
        elif isinstance(raw_para_id, str) and re.fullmatch(
            r"P?-?\d+", raw_para_id.strip(), re.IGNORECASE
        ):
            para_id = int(raw_para_id.strip().lstrip("Pp"))
        else:
            raise ValueError(f"Edit {index} has an invalid para_id")
        if not isinstance(item.get("find"), str) or not item["find"]:
            raise ValueError(f"Edit {index} has an empty or invalid find span")
        if not isinstance(item.get("replace"), str):
            raise ValueError(f"Edit {index} has an invalid replacement")
        error_type = item.get("error_type")
        if not isinstance(error_type, str) or error_type not in allowed_error_types:
            raise ValueError(f"Edit {index} has an unsupported error_type")
        evidence = item.get("source_evidence")
        if not isinstance(evidence, str) or not evidence.strip():
            raise ValueError(f"Edit {index} has no source evidence")
        if evidence == "NOT_IN_SOURCE":
            if error_type != "hallucinated_claim" or item["replace"] != "":
                if discard_invalid_not_in_source:
                    print(
                        f"[PATCH WARN] Discarded edit {index}: NOT_IN_SOURCE is "
                        "valid only for an empty hallucination deletion."
                    )
                    continue
                raise ValueError(
                    f"Edit {index} may use NOT_IN_SOURCE only to delete a hallucination"
                )
        elif source_text is not None and not _source_evidence_matches(
            evidence, source_text
        ):
            if discard_invalid_evidence:
                print(
                    f"[PATCH WARN] Discarded edit {index}: "
                    "source evidence is not verbatim."
                )
                continue
            raise ValueError(f"Edit {index} source evidence is not verbatim in the source")
        if item["replace"] and source_text is not None and not _replacement_matches_source(
            item["replace"], source_text
        ):
            if discard_unsupported_replacements:
                print(
                    f"[PATCH WARN] Discarded edit {index}: "
                    "replacement is not present in the source."
                )
                continue
            raise ValueError(f"Edit {index} replacement is not verbatim in the source")
        if item["find"] == item["replace"]:
            raise ValueError(f"Edit {index} is a no-op")
        context = item.get("context", "")
        if not isinstance(context, str):
            raise ValueError(f"Edit {index} has an invalid context")
        contradiction_reason = item.get("contradiction_reason", "")
        if not isinstance(contradiction_reason, str):
            raise ValueError(f"Edit {index} has an invalid contradiction_reason")

        # Silently drop purely stylistic/formatting/bloat edits without triggering a repair loop
        if _is_trivial_patch(item["find"], item["replace"]):
            continue
        if _has_multiple_change_spans(item["find"], item["replace"]):
            # Unchanged words inside "find" are re-emitted verbatim, so the resulting
            # diff stays minimal. Only reject spans that are clearly rewrites.
            if len(item["find"].split()) > 60:
                if discard_nonminimal:
                    print(f"[PATCH WARN] Discarded over-long edit {index}.")
                    continue
                raise ValueError(
                    f"Edit {index} spans too many words; use a smaller find span"
                )

        patches.append(
            Patch(
                para_id=para_id,
                find=item["find"],
                replace=item["replace"],
                error_type=error_type,
                source_evidence=evidence.strip(),
                context=context.strip(),
                contradiction_reason=contradiction_reason.strip(),
            )
        )
    return patches


def _delete_span(line: str, start: int, end: int) -> str:
    """Delete line[start:end] and repair only the spacing/punctuation around the gap."""
    left, right = line[:start], line[end:]
    if right[:1] in (" ", "") or right[:1] in ".,;:!?":
        left = left.rstrip(" ")
    if right[:1] == " " and (not left or left.endswith(" ")):
        right = right.lstrip(" ")
    if right[:1] in ".!?" and left.endswith((",", ";", ":")):
        left = left[:-1]
    if right[:1] in ".,;:!?" or not left:
        right = right.lstrip(" ") if not left else right
    elif left and right and not right.startswith(" ") and not left.endswith(" "):
        right = " " + right
    return left + right


def _locate(line: str, patch: Patch) -> Optional[int]:
    """Return the start offset of patch.find in line, or None if missing/ambiguous."""
    count = line.count(patch.find)
    if count == 1:
        return line.find(patch.find)
    if count > 1 and patch.context and patch.find in patch.context:
        ctx_count = line.count(patch.context)
        if ctx_count == 1:
            return line.find(patch.context) + patch.context.find(patch.find)
    return None


def apply_patches(original_text: str, patches: List[Patch]) -> Tuple[str, List[str]]:
    """Deterministically apply validated patches to original_text.

    Returns (patched_text, warnings). Line endings are preserved exactly.
    """
    lines = split_preserving_newlines(original_text)
    warnings: List[str] = []

    for p in patches:
        target = p.para_id if 0 <= p.para_id < len(lines) else None
        start = None
        if target is not None:
            start = _locate(lines[target].rstrip("\r\n"), p)
        if start is None:
            # The model may have miscounted para_id: accept a unique global match
            matches = [i for i, l in enumerate(lines) if p.find in l.rstrip("\r\n")]
            if len(matches) == 1 and lines[matches[0]].rstrip("\r\n").count(p.find) == 1:
                target = matches[0]
                start = lines[target].rstrip("\r\n").find(p.find)
            else:
                kind = "Ambiguous or missing" if matches or target is not None else "Out-of-range"
                warnings.append(f"{kind} span in P{p.para_id}: {p.find!r}")
                continue

        line = lines[target]
        stripped = line.rstrip("\r\n")
        trailing_nl = line[len(stripped):]
        end = start + len(p.find)
        if p.replace == "":
            updated = _delete_span(stripped, start, end)
        else:
            updated = stripped[:start] + p.replace + stripped[end:]

        if _breaks_sentence_boundary(stripped, updated):
            warnings.append(f"Rejected grammar-breaking patch in P{target}: {p.find!r}")
            continue
        # A fully deleted paragraph drops its newline too
        lines[target] = (updated + trailing_nl) if updated else ""

    return "".join(lines), warnings