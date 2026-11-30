"""
Convert the Label Studio JSON export into BIO-tagged token-classification data for DistilBERT.

Input   data/annotations/export_labelled.json    (Label Studio "JSON" export)
Output  data/ner/train.jsonl, val.jsonl, test.jsonl
        data/ner/labels.json                     label list and label<->id maps
        data/ner/markers.json                    the marker words the model must know
        data/ner/stats.txt                       the same report this script prints

One JSON object per posting:
    {"posting_id": ..., "company": ..., "split": "train",
     "tokens":   ["Currently", "enrolled", ...],
     "ner_tags": ["B-EXPERIENCE_LEVEL", "I-EXPERIENCE_LEVEL", ..., "O"]}

How it works
  * The posting text is cut into word tokens with a simple rule (a run of letters/digits/_,
    or one punctuation character), keeping each token's character offsets. Unless
    --no-sections is given, a marker word ([REQ], [PREF], [DUTY] or [ABOUT]) is put at the
    start of every line to say which kind of section that line is in (see ner_text.py).
    Marker words are always tagged O. The list is written to markers.json.
  * Every labeled span (character start/end from Label Studio) tags the tokens it covers:
    the first token gets B-<LABEL>, the rest I-<LABEL>, everything else O.
  * The train/val/test split comes from the "split" field already stored in each task
    (whole companies stay on one side). Nothing is re-split here.
  * Postings with no annotation (skipped in Label Studio) are left out.
  * Long postings are NOT cut here. The notebook lets the DistilBERT tokenizer window them
    (512 sub-word tokens with overlap), so no label is lost at a boundary.

Usage (from the project root):
    python annotation/convert_to_bio.py
    python annotation/convert_to_bio.py --input data/annotations/export_labelled.json --out data/ner
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# The word-cutting and section-marker code is shared with the prediction code (ai-workflow/).
sys.path.insert(0, str(ROOT / "ai-workflow" / "internalign_rag"))
import ner_text  # noqa: E402

LABELS = [
    "REQUIRED_SKILL",
    "PREFERRED_SKILL",
    "TECH_STACK",
    "EXPERIENCE_LEVEL",
    "EDUCATION",
    "RESPONSIBILITY",
    "COMPANY",
    "LOCATION",
]

def tokenize(text, markers):
    """Return a list of (token, start, end); markers have start = end = None."""
    words, offsets = ner_text.prepare(text, markers=markers)
    tokens = []
    for word, offset in zip(words, offsets):
        if offset is None:
            tokens.append((word, None, None))
        else:
            tokens.append((word, offset[0], offset[1]))
    return tokens


def pick_annotation(task):
    """The most recently updated annotation that was not cancelled (a skip)."""
    best = None
    for annotation in task.get("annotations", []):
        if annotation.get("was_cancelled"):
            continue
        if best is None or annotation.get("updated_at", "") >= best.get("updated_at", ""):
            best = annotation
    return best


def spans_of(annotation, text, report):
    """Return the labeled spans as (start, end, label), checked against the text."""
    spans = []
    for result in annotation.get("result", []):
        if result.get("type") != "labels":
            continue
        value = result["value"]
        label_list = value.get("labels", [])
        if len(label_list) != 1 or label_list[0] not in LABELS:
            report["bad_label"] += 1
            continue
        # Label Studio's offsets are Python-style character positions (emoji count as one).
        start = value["start"]
        end = value["end"]
        # The stored text sometimes ends with a literal "\\n" the span itself does not cover.
        stored = value.get("text", "").replace("\\n", "").strip()
        if text[start:end].strip() != stored:
            report["text_mismatch"] += 1
            continue
        spans.append((start, end, label_list[0]))
    spans.sort()
    return spans


def tag_tokens(tokens, spans, report):
    """Assign a BIO tag to every token."""
    tags = ["O"] * len(tokens)
    covered = [None] * len(tokens)  # which span index tagged this token
    for span_index, (start, end, label) in enumerate(spans):
        first = True
        for token_index, (_, token_start, token_end) in enumerate(tokens):
            if token_start is None:  # a section marker word
                continue
            if token_end <= start or token_start >= end:
                continue
            if token_start < start or token_end > end:
                report["token_straddles_span_edge"] += 1  # span begins/ends inside a word
            if covered[token_index] is not None:
                report["overlapping_spans"] += 1
                continue
            covered[token_index] = span_index
            tags[token_index] = ("B-" if first else "I-") + label
            first = False
        if first:
            report["span_matched_no_token"] += 1
    return tags


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", default=str(ROOT / "data" / "annotations" / "export_labelled.json"))
    parser.add_argument("--out", default=str(ROOT / "data" / "ner"))
    parser.add_argument("--no-sections", action="store_true",
                        help="do not add the [REQ]/[PREF]/[DUTY]/[ABOUT] marker words (the first model used this)")
    args = parser.parse_args()

    with open(args.input, "r", encoding="utf-8") as file:
        tasks = json.load(file)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = {"train": [], "val": [], "test": []}
    report = Counter()
    entity_counts = {"train": Counter(), "val": Counter(), "test": Counter()}
    token_counts = Counter()
    for task in tasks:
        annotation = pick_annotation(task)
        if annotation is None:
            report["tasks_without_annotation"] += 1
            continue
        data = task["data"]
        split = data.get("split")
        if split not in rows:
            report["unknown_split"] += 1
            continue
        text = data["text"]
        tokens = tokenize(text, markers=not args.no_sections)
        spans = spans_of(annotation, text, report)
        tags = tag_tokens(tokens, spans, report)
        words = []
        for token in tokens:
            words.append(token[0])
        rows[split].append({
            "posting_id": data.get("posting_id"),
            "company": data.get("company"),
            "split": split,
            "tokens": words,
            "ner_tags": tags,
        })
        token_counts[split] += len(words)
        for tag in tags:
            if tag.startswith("B-"):
                entity_counts[split][tag[2:]] += 1

    for split in ("train", "val", "test"):
        path = out_dir / f"{split}.jsonl"
        with open(path, "w", encoding="utf-8") as file:
            for row in rows[split]:
                file.write(json.dumps(row, ensure_ascii=False) + "\n")

    tag_list = ["O"]
    for label in LABELS:
        tag_list.append("B-" + label)
        tag_list.append("I-" + label)
    label2id = {}
    id2label = {}
    for index, tag in enumerate(tag_list):
        label2id[tag] = index
        id2label[str(index)] = tag
    marker_words = [] if args.no_sections else ner_text.MARKER_WORDS
    with open(out_dir / "markers.json", "w", encoding="utf-8") as file:
        json.dump({"markers": marker_words}, file, indent=1)
    with open(out_dir / "labels.json", "w", encoding="utf-8") as file:
        json.dump({"labels": tag_list, "label2id": label2id, "id2label": id2label}, file, indent=1)

    lines = []
    lines.append(f"input: {args.input}")
    lines.append(f"tasks in export: {len(tasks)}")
    for split in ("train", "val", "test"):
        lines.append(f"{split:<5} {len(rows[split]):>4} postings  {token_counts[split]:>7} word tokens")
    lines.append("")
    lines.append("entities (B- tags) per split")
    header = f"{'label':<18}{'train':>7}{'val':>7}{'test':>7}"
    lines.append(header)
    for label in LABELS:
        lines.append(
            f"{label:<18}{entity_counts['train'][label]:>7}{entity_counts['val'][label]:>7}{entity_counts['test'][label]:>7}"
        )
    lines.append("")
    lines.append("checks (all should be 0 except tasks_without_annotation = skipped postings)")
    for key in ("tasks_without_annotation", "unknown_split", "bad_label", "text_mismatch",
                "overlapping_spans", "span_matched_no_token", "token_straddles_span_edge"):
        lines.append(f"  {key}: {report[key]}")
    text_report = "\n".join(lines)
    print(text_report)
    with open(out_dir / "stats.txt", "w", encoding="utf-8") as file:
        file.write(text_report + "\n")


if __name__ == "__main__":
    main()
