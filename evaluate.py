import difflib
from pathlib import Path

from rectifier import rectify_article

ROOT_DIR = Path(__file__).resolve().parent
AI_DIR = ROOT_DIR / "ai_generated_articles"
REF_DIR = ROOT_DIR / "reference_articles"
OUT_DIR = ROOT_DIR / "rectified_articles"


def word_similarity(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, a.split(), b.split(), autojunk=False).ratio()


def changed_word_spans(original: str, edited: str) -> set:
    """Return word indices/chunks modified relative to the original text."""
    a, b = original.split(), edited.split()
    matcher = difflib.SequenceMatcher(None, a, b, autojunk=False)
    changed = set()
    for tag, i1, i2, _, _ in matcher.get_opcodes():
        if tag != "equal":
            changed.update(range(i1, max(i2, i1 + 1)))
    return changed


def evaluate(run_model: bool = False, show_diffs: bool = True):
    ref_files = sorted(REF_DIR.glob("*.txt"))
    if not ref_files:
        raise FileNotFoundError(f"No reference text files found in {REF_DIR}")

    sim_scores = []
    recalls = []
    precisions = []

    for ref_path in ref_files:
        article_id = ref_path.stem
        ai_path = AI_DIR / ref_path.name
        if not ai_path.exists():
            print(f"Skipping {article_id}: AI-generated article is missing")
            continue

        ai_text = ai_path.read_text(encoding="utf-8")
        ref_text = ref_path.read_text(encoding="utf-8")

        if run_model:
            pred_text = rectify_article(article_id)
        else:
            output_path = OUT_DIR / ref_path.name
            if not output_path.is_file():
                raise FileNotFoundError(f"Missing rectified output: {output_path}")
            pred_text = output_path.read_text(encoding="utf-8")

        sim_to_ref = word_similarity(pred_text, ref_text)
        human_edits = changed_word_spans(ai_text, ref_text)
        model_edits = changed_word_spans(ai_text, pred_text)

        tp = len(human_edits & model_edits)
        recall = tp / len(human_edits) if human_edits else 1.0
        precision = tp / len(model_edits) if model_edits else (1.0 if not human_edits else 0.0)

        sim_scores.append(sim_to_ref)
        recalls.append(recall)
        precisions.append(precision)

        print(
            f"{article_id:20s} | Match vs Human: {sim_to_ref:.4f} "
            f"| Edit Recall: {recall:.2f} | Edit Precision: {precision:.2f}"
        )

        if show_diffs and pred_text != ref_text:
            diff = difflib.unified_diff(
                ref_text.splitlines(),
                pred_text.splitlines(),
                fromfile="human_ref",
                tofile="model_out",
                lineterm="",
                n=1,
            )
            for line in list(diff)[:24]:
                print("   ", line)

    n = len(sim_scores)
    if n:
        print("\n" + "=" * 65)
        print(
            f"AVG ({n} files) | Match vs Human: {sum(sim_scores)/n:.4f} "
            f"| Edit Recall: {sum(recalls)/n:.2f} | Edit Precision: {sum(precisions)/n:.2f}"
        )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Evaluate saved article outputs against human references."
    )
    parser.add_argument(
        "--run-model",
        action="store_true",
        help="Call the LLM and overwrite rectified article outputs before scoring",
    )
    parser.add_argument(
        "--no-diffs",
        action="store_true",
        help="Do not print reference/output diff excerpts",
    )
    args = parser.parse_args()
    evaluate(run_model=args.run_model, show_diffs=not args.no_diffs)