"""
Sort every error of the fine-tuned extractor on a split into kinds, so we know what to fix.

    python finetune/error_analysis.py --model models/roberta-run4 --split test

Every gold span and every predicted span is put in exactly one group:
  exact       same label, same words
  boundary    same label, overlapping words, different edges (predicted too long / too short / shifted)
  confusion   overlapping words, different label (gold label -> predicted label)
  missed      a gold span with no predicted span touching it
  spurious    a predicted span with no gold span touching it

It prints counts per label, the preferred-versus-required results split by the section marker of
the line, and writes data/eval/error_samples.csv (a spread of errors with context) for reading by hand.
"""
import argparse
import csv
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "ai-workflow"))
sys.path.insert(0, str(ROOT / "finetune"))
import evaluate_ner as E  # noqa: E402
from internalign_rag.ner import NerModel, snap_responsibility_lines  # noqa: E402

LABELS = E.LABELS


def section_of(words, index):
    """Marker word of the line a word is on."""
    for position in range(index, -1, -1):
        if words[position] in ("[REQ]", "[PREF]", "[DUTY]", "[ABOUT]"):
            return words[position]
    return "[ABOUT]"


def words_text(words, first, last):
    return " ".join(words[first:last + 1])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True)
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--per-kind", type=int, default=12, help="samples per (label, kind) written to the CSV")
    args = parser.parse_args()

    rows = E.read_jsonl(ROOT / "data" / "ner" / (args.split + ".jsonl"))
    model = NerModel(args.model)
    kinds = {}
    for label in LABELS:
        kinds[label] = Counter()
    confusion = Counter()
    boundary_detail = {}
    for label in LABELS:
        boundary_detail[label] = Counter()
    pref_by_section = {}   # gold section marker -> Counter(outcome)
    samples = []

    for row in rows:
        words = row["tokens"]
        tags, scores = model.word_tags(words)
        tags, scores = snap_responsibility_lines(words, tags, scores)
        gold = E.spans_from_tags(row["ner_tags"])
        predicted = E.spans_from_tags(tags, scores)
        gold_keys = {}
        for g in gold:
            gold_keys[(g[0], g[1], g[2])] = g
        pred_keys = {}
        for p in predicted:
            pred_keys[(p[0], p[1], p[2])] = p

        for g in gold:
            key = (g[0], g[1], g[2])
            context = " ".join(words[max(0, g[1] - 10):g[1]]) + " [[ " + words_text(words, g[1], g[2]) + " ]] " + \
                " ".join(words[g[2] + 1:g[2] + 9])
            if key in pred_keys:
                outcome = "exact"
            else:
                same = None
                other = None
                for p in predicted:
                    if E.overlap_ok(g, p) or (max(g[1], p[1]) <= min(g[2], p[2])):
                        if p[0] == g[0] and same is None:
                            same = p
                        elif p[0] != g[0] and other is None:
                            other = p
                if same is not None:
                    outcome = "boundary"
                    gold_len = g[2] - g[1] + 1
                    pred_len = same[2] - same[1] + 1
                    if pred_len > gold_len * 1.5:
                        boundary_detail[g[0]]["predicted much longer"] += 1
                    elif pred_len < gold_len * 0.67:
                        boundary_detail[g[0]]["predicted much shorter"] += 1
                    else:
                        boundary_detail[g[0]]["edges shifted slightly"] += 1
                elif other is not None:
                    outcome = "confusion"
                    confusion[(g[0], other[0])] += 1
                else:
                    outcome = "missed"
            kinds[g[0]]["gold_" + outcome] += 1
            if g[0] in ("PREFERRED_SKILL", "REQUIRED_SKILL"):
                section = section_of(words, g[1])
                bucket = pref_by_section.setdefault((g[0], section), Counter())
                bucket[outcome] += 1
            if outcome != "exact":
                detail = ""
                if outcome == "confusion":
                    detail = other[0]
                samples.append([row["posting_id"], row.get("company", ""), "gold side", g[0], outcome, detail,
                                words_text(words, g[1], g[2]), context])

        for p in predicted:
            key = (p[0], p[1], p[2])
            if key in gold_keys:
                continue
            touching = False
            for g in gold:
                if max(g[1], p[1]) <= min(g[2], p[2]):
                    touching = True
                    break
            if not touching:
                kinds[p[0]]["pred_spurious"] += 1
                context = " ".join(words[max(0, p[1] - 10):p[1]]) + " [[ " + words_text(words, p[1], p[2]) + \
                    " ]] " + " ".join(words[p[2] + 1:p[2] + 9])
                samples.append([row["posting_id"], row.get("company", ""), "prediction side", p[0], "spurious", "",
                                words_text(words, p[1], p[2]), context])

    print(f"model: {args.model} | {args.split}: {len(rows)} postings\n")
    print("Gold spans by outcome (counts), plus predicted spans that touch no gold span")
    print(f"  {'label':<18}{'gold':>6}{'exact':>7}{'boundary':>10}{'confusion':>11}{'missed':>8}{'spurious':>10}")
    for label in LABELS:
        k = kinds[label]
        total = k["gold_exact"] + k["gold_boundary"] + k["gold_confusion"] + k["gold_missed"]
        print(f"  {label:<18}{total:>6}{k['gold_exact']:>7}{k['gold_boundary']:>10}{k['gold_confusion']:>11}"
              f"{k['gold_missed']:>8}{k['pred_spurious']:>10}")

    print("\nBoundary errors: how the predicted span differs from the gold span")
    for label in LABELS:
        if boundary_detail[label]:
            parts = []
            for name, count in boundary_detail[label].most_common():
                parts.append(f"{name} {count}")
            print(f"  {label:<18}" + ", ".join(parts))

    print("\nLabel confusions (gold -> predicted)")
    for (g_label, p_label), count in confusion.most_common(10):
        print(f"  {g_label:<17} -> {p_label:<17}{count:>5}")

    print("\nSkill spans by the section marker of the line they are in (gold label, section)")
    print(f"  {'gold label':<17}{'section':<9}{'n':>5}{'exact':>7}{'boundary':>10}{'confusion':>11}{'missed':>8}")
    for key in sorted(pref_by_section):
        bucket = pref_by_section[key]
        n = bucket["exact"] + bucket["boundary"] + bucket["confusion"] + bucket["missed"]
        print(f"  {key[0]:<17}{key[1]:<9}{n:>5}{bucket['exact']:>7}{bucket['boundary']:>10}"
              f"{bucket['confusion']:>11}{bucket['missed']:>8}")

    rng = random.Random(152)
    groups = {}
    for sample in samples:
        groups.setdefault((sample[3], sample[4], sample[5]), []).append(sample)
    chosen = []
    for key in sorted(groups):
        items = groups[key]
        rng.shuffle(items)
        for item in items[:args.per_kind]:
            chosen.append(item)
    out = ROOT / "data" / "eval" / "error_samples.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["posting_id", "company", "side", "label", "kind", "other_label", "span", "context"])
        for item in chosen:
            writer.writerow(item)
    print(f"\nwrote {len(chosen)} sample errors to {out}")


if __name__ == "__main__":
    main()
