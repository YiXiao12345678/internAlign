"""
Score a trained DistilBERT extractor on the BIO files and prepare the follow-up lists.

    python finetune/evaluate_ner.py --model models/distilbert-ner --data data/ner --split test
    python finetune/evaluate_ner.py --model models/distilbert-ner --data data/ner --split val --review
    python finetune/evaluate_ner.py --model models/distilbert-ner --data data/ner --split test --snap

It prints
  * strict scores (exact span and label) and relaxed scores (same label, >= 50% overlap),
    overall and per label, with 95% bootstrap intervals computed over POSTINGS
  * a confidence-threshold sweep (drop spans whose score is below t): precision / recall / F1
  * the label mix-ups between overlapping spans (gold label -> predicted label)
and, with --review, writes data/eval/label_review_candidates.csv: spans where the model is
confident but disagrees with the gold label. Most are model errors; some are label mistakes
worth fixing in Label Studio. Use the model that matches the data: a model trained with
section markers needs data/ner made without --no-sections, and the other way round.

Needs: torch, transformers.  No third-party scoring package.
"""
import argparse
import csv
import json
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "ai-workflow"))
from internalign_rag.ner import NerModel, snap_responsibility_lines  # noqa: E402

LABELS = [
    "REQUIRED_SKILL", "PREFERRED_SKILL", "TECH_STACK", "EXPERIENCE_LEVEL",
    "EDUCATION", "RESPONSIBILITY", "COMPANY", "LOCATION",
]
THRESHOLDS = [0.0, 0.3, 0.5, 0.6, 0.7, 0.8, 0.9]


def read_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def spans_from_tags(tags, scores=None):
    """[(label, first_word, last_word, score)] from a BIO tag list."""
    spans = []
    current = None
    for index, tag in enumerate(tags):
        if tag == "O":
            if current is not None:
                spans.append(current)
                current = None
            continue
        prefix, label = tag.split("-", 1)
        value = 1.0 if scores is None else scores[index]
        if prefix == "B" or current is None or current[0] != label:
            if current is not None:
                spans.append(current)
            current = [label, index, index, [value]]
        else:
            current[2] = index
            current[3].append(value)
    if current is not None:
        spans.append(current)
    result = []
    for label, first, last, values in spans:
        total = 0.0
        for value in values:
            total += value
        result.append((label, first, last, total / len(values)))
    return result


def overlap_ok(gold, pred):
    low = max(gold[1], pred[1])
    high = min(gold[2], pred[2])
    if high < low:
        return False
    size = high - low + 1
    gold_size = gold[2] - gold[1] + 1
    pred_size = pred[2] - pred[1] + 1
    return size / gold_size >= 0.5 or size / pred_size >= 0.5


def count_posting(gold_spans, pred_spans, threshold):
    """Per-label counts for one posting: strict and relaxed tp/fp/fn."""
    kept = []
    for span in pred_spans:
        if span[3] >= threshold:
            kept.append(span)
    counts = {}
    for label in LABELS:
        counts[label] = {"s_tp": 0, "s_fp": 0, "s_fn": 0, "r_tp": 0, "r_fp": 0, "r_fn": 0}
    gold_keys = set()
    for span in gold_spans:
        gold_keys.add((span[0], span[1], span[2]))
    pred_keys = set()
    for span in kept:
        pred_keys.add((span[0], span[1], span[2]))
    for span in gold_spans:
        if (span[0], span[1], span[2]) in pred_keys:
            counts[span[0]]["s_tp"] += 1
        else:
            counts[span[0]]["s_fn"] += 1
    for span in kept:
        if (span[0], span[1], span[2]) not in gold_keys:
            counts[span[0]]["s_fp"] += 1
    matched_gold = set()
    matched_pred = set()
    for gi, gold in enumerate(gold_spans):
        for pi, pred in enumerate(kept):
            if gold[0] == pred[0] and overlap_ok(gold, pred):
                matched_gold.add(gi)
                matched_pred.add(pi)
    for gi, gold in enumerate(gold_spans):
        if gi in matched_gold:
            counts[gold[0]]["r_tp"] += 1
        else:
            counts[gold[0]]["r_fn"] += 1
    for pi, pred in enumerate(kept):
        if pi not in matched_pred:
            counts[pred[0]]["r_fp"] += 1
    return counts


def add_counts(total, part, labels):
    for label in labels:
        for key in part[label]:
            total[label][key] += part[label][key]


def empty_total():
    total = {}
    for label in LABELS:
        total[label] = {"s_tp": 0, "s_fp": 0, "s_fn": 0, "r_tp": 0, "r_fp": 0, "r_fn": 0}
    return total


def prf(tp, fp, fn):
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def summarize(total, kind, labels):
    """micro F1 over the given labels."""
    tp = fp = fn = 0
    for label in labels:
        tp += total[label][kind + "_tp"]
        fp += total[label][kind + "_fp"]
        fn += total[label][kind + "_fn"]
    return prf(tp, fp, fn)


def bootstrap(per_posting, kind, labels, rounds=1000, seed=152):
    """95% interval of micro F1, resampling postings."""
    rng = random.Random(seed)
    values = []
    size = len(per_posting)
    for _ in range(rounds):
        total = empty_total()
        for _ in range(size):
            add_counts(total, per_posting[rng.randrange(size)], labels)
        values.append(summarize(total, kind, labels)[2])
    values.sort()
    return values[int(0.025 * rounds)], values[int(0.975 * rounds) - 1]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="folder with the trained model (unzipped)")
    parser.add_argument("--data", default=str(ROOT / "data" / "ner"))
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--snap", action="store_true",
                        help="apply the whole-line responsibility rule (models trained with section markers)")
    parser.add_argument("--review", action="store_true", help="write data/eval/label_review_candidates.csv")
    parser.add_argument("--review-score", type=float, default=0.85)
    args = parser.parse_args()

    rows = read_jsonl(Path(args.data) / (args.split + ".jsonl"))
    model = NerModel(args.model)
    print(f"model: {args.model} | uses section markers: {model.uses_markers} | "
          f"{args.split}: {len(rows)} postings")

    predictions = []
    for row in rows:
        tags, scores = model.word_tags(row["tokens"])
        if args.snap:
            tags, scores = snap_responsibility_lines(row["tokens"], tags, scores)
        predictions.append((tags, scores))

    # Counts per posting at every threshold.
    results = {}
    for threshold in THRESHOLDS:
        per_posting = []
        for row, (tags, scores) in zip(rows, predictions):
            gold = spans_from_tags(row["ner_tags"])
            predicted = spans_from_tags(tags, scores)
            per_posting.append(count_posting(gold, predicted, threshold))
        results[threshold] = per_posting

    base = results[0.0]
    total = empty_total()
    for part in base:
        add_counts(total, part, LABELS)

    print("\nOverall (95% interval from resampling postings)")
    for kind, name in (("s", "strict "), ("r", "relaxed")):
        precision, recall, f1 = summarize(total, kind, LABELS)
        low, high = bootstrap(base, kind, LABELS)
        print(f"  {name}  P {precision:.3f}  R {recall:.3f}  F1 {f1:.3f}  [{low:.3f}, {high:.3f}]")

    print("\nPer label")
    print(f"  {'label':<18}{'gold':>6}{'strict P':>10}{'R':>7}{'F1':>7}{'relaxed F1':>12}")
    macro = 0.0
    for label in LABELS:
        counts = total[label]
        gold = counts["s_tp"] + counts["s_fn"]
        precision, recall, f1 = prf(counts["s_tp"], counts["s_fp"], counts["s_fn"])
        relaxed = prf(counts["r_tp"], counts["r_fp"], counts["r_fn"])[2]
        macro += f1
        print(f"  {label:<18}{gold:>6}{precision:>10.3f}{recall:>7.3f}{f1:>7.3f}{relaxed:>12.3f}")
    print(f"  macro strict F1 {macro / len(LABELS):.3f}")

    print("\nConfidence threshold (keep a span only if its score >= t)")
    print(f"  {'t':>5}{'strict P':>10}{'R':>7}{'F1':>7}{'relaxed P':>11}{'R':>7}{'F1':>7}")
    for threshold in THRESHOLDS:
        part_total = empty_total()
        for part in results[threshold]:
            add_counts(part_total, part, LABELS)
        sp, sr, sf = summarize(part_total, "s", LABELS)
        rp, rr, rf = summarize(part_total, "r", LABELS)
        print(f"  {threshold:>5.1f}{sp:>10.3f}{sr:>7.3f}{sf:>7.3f}{rp:>11.3f}{rr:>7.3f}{rf:>7.3f}")

    confusion = Counter()
    for row, (tags, scores) in zip(rows, predictions):
        gold = spans_from_tags(row["ner_tags"])
        predicted = spans_from_tags(tags, scores)
        for g in gold:
            for p in predicted:
                if g[0] != p[0] and overlap_ok(g, p):
                    confusion[(g[0], p[0])] += 1
    print("\nLabel mix-ups between overlapping spans (gold -> predicted)")
    for (g_label, p_label), count in confusion.most_common(8):
        print(f"  {g_label:<17} -> {p_label:<17}{count:>5}")

    if args.review:
        candidates = []
        for row, (tags, scores) in zip(rows, predictions):
            gold = spans_from_tags(row["ner_tags"])
            predicted = spans_from_tags(tags, scores)
            gold_keys = set()
            for g in gold:
                gold_keys.add((g[0], g[1], g[2]))
            words = row["tokens"]
            for p in predicted:
                if p[3] < args.review_score or (p[0], p[1], p[2]) in gold_keys:
                    continue
                overlapping = None
                for g in gold:
                    if overlap_ok(g, p):
                        overlapping = g
                        break
                if overlapping is None:
                    kind = "model found a span with no gold label"
                    gold_label = ""
                elif overlapping[0] != p[0]:
                    kind = "label conflict"
                    gold_label = overlapping[0]
                else:
                    continue  # same label, only the edges differ
                text = " ".join(words[p[1]:p[2] + 1])
                before = " ".join(words[max(0, p[1] - 8):p[1]])
                after = " ".join(words[p[2] + 1:p[2] + 9])
                candidates.append([
                    row["posting_id"], row.get("company", ""), kind, gold_label, p[0],
                    round(p[3], 3), text, before + " [[ " + text + " ]] " + after,
                ])
        out_dir = ROOT / "data" / "eval"
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / "label_review_candidates.csv"
        with open(path, "w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["posting_id", "company", "kind", "gold_label", "model_label",
                             "score", "span_text", "context", "your_decision"])
            for item in candidates:
                writer.writerow(item + [""])
        print(f"\nwrote {len(candidates)} review candidates to {path}")


if __name__ == "__main__":
    main()
