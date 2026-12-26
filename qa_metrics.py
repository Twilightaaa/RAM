"""Score saved QA predictions locally, without model or GPU dependencies."""

import argparse
import json

from eval_utils import compute_exact, compute_f1, normalize_answer


METRICS = ("em", "f1", "subspan_em", "first_ref_f1")
SPECIAL_ANSWERS = {"yes", "no", "noanswer"}


def score_qa(prediction, references):
    """Keep the standard metrics and report two separately named diagnostics."""
    if not isinstance(prediction, str):
        raise ValueError("prediction must be a string")
    if isinstance(references, str):
        references = [references]
    if not isinstance(references, list) or not references:
        raise ValueError("expected a reference string or a non-empty list")
    if not all(isinstance(ref, str) for ref in references):
        raise ValueError("all references must be strings")
    em = max(compute_exact(ref, prediction) for ref in references)
    f1 = max(compute_f1(prediction, ref) for ref in references)

    # Match a normalized substring, but never count an empty substring as a hit.
    text = normalize_answer(prediction)
    aliases = [normalize_answer(ref) for ref in references]
    subspan = any(alias and alias in text for alias in aliases)

    # RAM's earlier token F1 used just the first reference and special answers.
    first = aliases[0]
    special = text in SPECIAL_ANSWERS or first in SPECIAL_ANSWERS
    if not first or (special and text != first):
        first_f1 = 0.0
    else:
        first_f1 = compute_f1(prediction, references[0])

    return {
        "em": em,
        "f1": f1,
        "subspan_em": int(subspan),
        "first_ref_f1": first_f1,
    }


def summarize(scores):
    """Average each metric over the same examples, including zero scores."""
    totals = dict.fromkeys(METRICS, 0.0)
    count = 0
    for row in scores:
        for key in METRICS:
            totals[key] += row[key]
        count += 1
    return {
        "total_samples": count,
        **{f"avg_{key}": total / count if count else 0.0 for key, total in totals.items()},
    }


def score_jsonl(handle):
    for number, line in enumerate(handle, 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            yield score_qa(row["prediction"], row["answers"])
        except (KeyError, ValueError, TypeError) as exc:
            raise ValueError(f"Invalid prediction on line {number}: {exc}") from exc


def score_ram_batches(handle):
    """Read the list of batches written by RAM's original QA.py."""
    batches = json.load(handle)
    if not isinstance(batches, list):
        raise ValueError("expected a JSON array of RAM batches")
    for index, batch in enumerate(batches):
        predictions, answers = batch["generation"], batch["answers"]
        if not isinstance(predictions, list) or not isinstance(answers, list):
            raise ValueError(f"expected two lists in batch {index}")
        if len(predictions) != len(answers):
            raise ValueError(f"mismatched prediction and reference counts in batch {index}")
        for prediction, references in zip(predictions, answers):
            yield score_qa(prediction, references)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", help="Saved inference results (JSONL)")
    parser.add_argument("--ram-batches", action="store_true", help="Read QA.py batch JSON")
    args = parser.parse_args()
    with open(args.path, encoding="utf-8") as handle:
        scores = score_ram_batches(handle) if args.ram_batches else score_jsonl(handle)
        summary = summarize(scores)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
