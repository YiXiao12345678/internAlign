import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "ai-workflow" / "internalign_rag"))
import ner_text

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

# Return a list of (token, start, end); markers have start = end = None
def tokenize(text, markers):
    words, offsets = ner_text.prepare(text, markers=markers)
    tokens = []
    for word, offset in zip(words, offsets):
        if offset is None:
            tokens.append((word, None, None))
        else:
            tokens.append((word, offset[0], offset[1]))
    return tokens


# The most recently updated annotation that was not cancelled (a skip)
def pick_annotation(task):
    best = None
    for annotation in task.get("annotations", []):
        if annotation.get("was_cancelled"):
            continue
        if best is None or annotation.get("updated_at", "") >= best.get("updated_at", ""):
            best = annotation
    return best


# Return the labeled spans as (start, end, label), checked against the text
def spans_of(annotation, text, report):
    spans = []
    for result in annotation.get("result", []):
        if result.get("type") != "labels":
            continue
        value = result["value"]
        label_list = value.get("labels", [])
        if len(label_list) != 1 or label_list[0] not in LABELS:
            report["bad_label"] += 1
            continue
        start = value["start"]
        end = value["end"]
        stored = value.get("text", "").replace("\\n", "").strip()
        if text[start:end].strip() != stored:
            report["text_mismatch"] += 1
            continue
        spans.append((start, end, label_list[0]))
    spans.sort()
    return spans


# Assign a BIO tag to every token
def tag_tokens(tokens, spans, report):
    tags = ["O"] * len(tokens)
    covered = [None] * len(tokens)
    for span_index, (start, end, label) in enumerate(spans):
        first = True
        for token_index, (_, token_start, token_end) in enumerate(tokens):
            if token_start is None:
                continue
            if token_end <= start or token_start >= end:
                continue
            if token_start < start or token_end > end:
                report["token_straddles_span_edge"] += 1
            if covered[token_index] is not None:
                report["overlapping_spans"] += 1
                continue
            covered[token_index] = span_index
            tags[token_index] = ("B-" if first else "I-") + label
            first = False
        if first:
            report["span_matched_no_token"] += 1
    return tags


# Converts the Label Studio export into BIO training files
def main():
    parser = argparse.ArgumentParser(description="Convert the Label Studio JSON export into BIO-tagged token-classification data for DistilBERT.")
    parser.add_argument("--input", default=str(ROOT / "data" / "annotations" / "final_export_labelled.json"))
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
