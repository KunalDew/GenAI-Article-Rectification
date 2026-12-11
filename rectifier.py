import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock
from typing import Dict, List, Tuple

from patch_engine import strip_annotations
from rectification_system import run


def _read(path: Path) -> str:
    """Read text without translating CRLF, so line endings are preserved exactly."""
    with path.open("r", encoding="utf-8", newline="") as handle:
        return handle.read()


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        handle.write(text)


ROOT_DIR = Path(__file__).resolve().parent
MAPPING_PATH = ROOT_DIR / "article_mapping.json"


def load_article_mappings() -> List[dict]:
    with MAPPING_PATH.open("r", encoding="utf-8") as mapping_file:
        mappings = json.load(mapping_file)

    if not isinstance(mappings, list):
        raise ValueError(f"{MAPPING_PATH} must contain a JSON list")

    seen_ids = set()
    required_fields = {
        "article_id",
        "source_file",
        "ai_generated_file",
        "rectified_file",
    }
    for index, mapping in enumerate(mappings):
        if not isinstance(mapping, dict) or not required_fields.issubset(mapping):
            raise ValueError(f"Invalid article mapping at index {index}")
        article_id = mapping["article_id"]
        if not isinstance(article_id, str) or not article_id.strip():
            raise ValueError(f"Invalid article_id at mapping index {index}")
        if article_id in seen_ids:
            raise ValueError(f"Duplicate article_id in mapping: {article_id}")
        seen_ids.add(article_id)
        for field in ("source_file", "ai_generated_file", "rectified_file"):
            if not isinstance(mapping[field], str) or not mapping[field].strip():
                raise ValueError(f"Invalid {field} for {article_id}")

    return mappings


def get_article_mapping(article_id: str) -> dict:
    for mapping in load_article_mappings():
        if mapping["article_id"] == article_id:
            return mapping
    raise ValueError(f"Article {article_id!r} not found in {MAPPING_PATH.name}")


def _article_path(relative_path: str) -> Path:
    path = Path(relative_path)
    return path if path.is_absolute() else ROOT_DIR / path


def get_ai_generated_article(article_id: str) -> str:
    mapping = get_article_mapping(article_id)
    return _read(_article_path(mapping["ai_generated_file"]))


def get_source_article(article_id: str) -> str:
    mapping = get_article_mapping(article_id)
    return _read(_article_path(mapping["source_file"]))


def save_rectified_article(article_id: str, rectified_content: str) -> None:
    if not isinstance(rectified_content, str):
        raise TypeError("Rectified article content must be text")
    mapping = get_article_mapping(article_id)
    output_path = _article_path(mapping["rectified_file"])
    _write(output_path, strip_annotations(rectified_content))


def rectify_article(article_id: str) -> str:
    ai_generated_content = get_ai_generated_article(article_id)
    source_content = get_source_article(article_id)
    rectified_content = run(
        ai_generated_content,
        source_content=source_content,
    )
    if not isinstance(rectified_content, str) or not rectified_content.strip():
        raise ValueError(f"Rectifier returned empty or non-text output for {article_id}")

    save_rectified_article(article_id, rectified_content)
    return rectified_content


def _process_articles(mappings: List[Dict[str, str]]) -> int:
    total = len(mappings)

    def process_one(index: int, mapping: Dict[str, str]) -> Tuple[int, int]:
        article_id = mapping["article_id"]
        with output_lock:
            print(f"\nProcessing {article_id} ({index}/{total})...")
        try:
            rectify_article(article_id)
            with output_lock:
                print(f"Rectified {article_id}")
            return 0, 0
        except Exception as error:
            with output_lock:
                print(f"ERROR: {article_id} could not be rectified: {error}")
            try:
                original_text = strip_annotations(
                    _read(_article_path(mapping["ai_generated_file"]))
                )
                _write(_article_path(mapping["rectified_file"]), original_text)
                with output_lock:
                    print(f"Saved unchanged AI text as fallback for {article_id}")
                return 1, 0
            except Exception as fallback_error:
                with output_lock:
                    print(
                        f"ERROR: Could not save fallback for "
                        f"{article_id}: {fallback_error}"
                    )
                return 1, 1

    output_lock = Lock()
    rectification_failures = 0
    fatal_failures = 0
    with ThreadPoolExecutor(max_workers=min(3, max(1, total))) as executor:
        results = executor.map(
            process_one,
            range(1, total + 1),
            mappings,
        )
        for rectification_failure, fatal_failure in results:
            rectification_failures += rectification_failure
            fatal_failures += fatal_failure

    print(
        f"\nCompleted {total} article(s); {rectification_failures} rectification failure(s), "
        f"{fatal_failures} fatal write failure(s)."
    )
    return fatal_failures


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Rectify AI-generated articles against their source articles."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("rectify-all", help="Process all mapped articles")
    test_parser = subparsers.add_parser("test", help="Process the first articles")
    test_parser.add_argument(
        "--count",
        type=int,
        default=16,
        help="Number of articles to process (default: 16)",
    )
    args = parser.parse_args(argv)

    if args.command == "test" and args.count < 0:
        parser.error("--count must be non-negative")

    try:
        mappings = load_article_mappings()
        if args.command == "test":
            mappings = mappings[: args.count]
    except (OSError, ValueError, json.JSONDecodeError) as error:
        parser.exit(1, f"ERROR: {error}\n")

    failures = _process_articles(mappings)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())