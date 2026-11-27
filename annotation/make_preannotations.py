"""
Build a Label Studio import file in which postings already carry Claude's labels as
pre-annotations ("predictions"), so a reviewer only checks and fixes them instead of
highlighting every span by hand.

Input   annotation/llm_labels.txt     the span list (same file render_labelled.py reads)
        annotation/import_yuji.json   the 300 tasks, in Label Studio order
Output  annotation/import_prelabeled_<first>_<last>.json

Each output task is the original task (same text, same fields) plus one prediction whose
regions are the labeled spans. Offsets are Python character positions: the Label Studio export of a
posting containing emoji showed that Label Studio counts each emoji as one character.

Usage (from the project root):
    python annotation/make_preannotations.py --first 26 --last 100
"""
import argparse
import json
from collections import Counter
from pathlib import Path

from render_labelled import LABELS, parse_labels, place_spans

HERE = Path(__file__).resolve().parent
MODEL_VERSION = "claude-llm-labels-v1"


def build_prediction(text, spans, posting_number):
    results = []
    for number, span in enumerate(spans, start=1):
        results.append({
            "id": f"p{posting_number}_{number}",
            "from_name": "label",
            "to_name": "text",
            "type": "labels",
            "value": {
                "start": span["start"],
                "end": span["end"],
                "text": text[span["start"]:span["end"]],
                "labels": [LABELS[span["label"]]],
            },
        })
    return {"model_version": MODEL_VERSION, "result": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--first", type=int, required=True, help="first posting number to include (1-based)")
    parser.add_argument("--last", type=int, required=True, help="last posting number to include")
    parser.add_argument("--labels", default=str(HERE / "llm_labels.txt"))
    parser.add_argument("--tasks", default=str(HERE / "import_yuji.json"))
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    tasks = json.load(open(args.tasks, encoding="utf-8"))
    entries = parse_labels(args.labels)
    out_path = args.out or str(HERE / f"import_prelabeled_{args.first}_{args.last}.json")

    problems = []
    output = []
    totals = Counter()
    skipped = []
    missing = []
    for index in range(args.first, args.last + 1):
        entry = entries.get(index)
        if entry is None:
            missing.append(index)
            continue
        if entry["skip"] is not None:
            skipped.append((index, entry["skip"]))
            continue
        task = tasks[index - 1]
        text = task["data"]["text"]
        spans = place_spans(text, entry, problems, index)
        prediction = build_prediction(text, spans, index)
        for span in spans:
            totals[LABELS[span["label"]]] += 1
        # Safety net: every region's text must match the posting at its offsets.
        for region in prediction["result"]:
            value = region["value"]
            if text[value["start"]:value["end"]] != value["text"]:
                problems.append(f"posting {index}: offset check failed for {value['text'][:40]!r}")
        new_task = dict(task)
        new_task["predictions"] = [prediction]
        output.append(new_task)

    Path(out_path).write_text(json.dumps(output, ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"wrote {len(output)} tasks to {out_path}")
    print("spans: " + "  ".join(f"{name}={totals[name]}" for name in LABELS.values()))
    for index, reason in skipped:
        print(f"left out posting {index} (skipped on purpose): {reason}")
    if missing:
        print(f"no labels yet for postings: {missing}")
    if problems:
        print(f"{len(problems)} problem(s):")
        for problem in problems:
            print("  -", problem)
        return 1
    print("no problems found")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
