"""
Turn the collected postings into Label Studio import files for one or two annotators.

Reads data/raw_postings.jsonl and writes, to annotation/:
  import_<name>.json     one file per annotator, ready to upload to Label Studio
  split_assignment.json  posting id -> train/val/test split and annotator(s), for later steps

How the postings are divided
  * N postings are picked (default 300), spread across companies so none dominates.
  * Whole companies go to one split (train 80% / val 10% / test 10%). A company's
    near-identical postings therefore never end up on both sides of the train/test line.
  * With two annotators, a small shared set (default 20) is given to BOTH so agreement can
    be measured, and the rest is divided evenly. With one annotator, that person gets
    every posting and there is no shared set.

The labeled text is the posting text exactly as collected. Do not edit it after
annotation starts: Label Studio stores character offsets into this text.

Usage (from the project root):
    python annotation/prepare_label_studio.py
    python annotation/prepare_label_studio.py --total 300 --overlap 20 --annotators yuji yi
    python annotation/prepare_label_studio.py --annotators yuji        # one annotator labels all
"""
import argparse
import json
import random
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = Path(__file__).resolve().parent


def read_jsonl(path):
    postings = []
    with open(path, "r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if line:
                postings.append(json.loads(line))
    return postings


def pick_postings(postings, total, rng):
    """Round-robin across companies so the chosen set stays diverse."""
    by_company = {}
    for posting in postings:
        by_company.setdefault(posting["company"], []).append(posting)
    companies = sorted(by_company)
    rng.shuffle(companies)
    for company in companies:
        rng.shuffle(by_company[company])

    chosen = []
    while len(chosen) < total:
        added = False
        for company in companies:
            if len(chosen) >= total:
                break
            if by_company[company]:
                chosen.append(by_company[company].pop())
                added = True
        if not added:
            break
    return chosen


def assign_splits(postings, rng, val_share=0.10, test_share=0.10):
    """Give every company to exactly one split; returns {posting_id: split}."""
    by_company = {}
    for posting in postings:
        by_company.setdefault(posting["company"], []).append(posting)
    companies = sorted(by_company)
    rng.shuffle(companies)

    total = len(postings)
    want_test = round(total * test_share)
    want_val = round(total * val_share)
    counts = {"test": 0, "val": 0, "train": 0}
    split_of = {}
    for company in companies:
        size = len(by_company[company])
        if counts["test"] < want_test:
            split = "test"
        elif counts["val"] < want_val:
            split = "val"
        else:
            split = "train"
        counts[split] += size
        for posting in by_company[company]:
            split_of[posting["id"]] = split
    return split_of


def make_task(posting, split, shared):
    meta = f"Company: {posting['company']}   |   Title: {posting['title']}   |   Location: {posting['location']}"
    return {
        "data": {
            "text": posting["text"],
            "meta": meta,
            "posting_id": posting["id"],
            "company": posting["company"],
            "title": posting["title"],
            "location": posting["location"],
            "url": posting["url"],
            "split": split,
            "shared": shared,
        }
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", default=str(ROOT / "data" / "raw_postings.jsonl"))
    parser.add_argument("--total", type=int, default=300, help="postings to annotate in total")
    parser.add_argument("--overlap", type=int, default=20, help="postings both annotators label")
    parser.add_argument("--annotators", nargs="+", default=["yuji", "yi"], metavar="NAME",
                        help="one name (labels everything) or two names (split the work)")
    parser.add_argument("--seed", type=int, default=152)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    postings = read_jsonl(args.input)
    chosen = pick_postings(postings, args.total, rng)
    split_of = assign_splits(chosen, rng)

    names = args.annotators
    if len(names) > 2:
        parser.error("use one or two annotator names")
    overlap = args.overlap if len(names) == 2 else 0

    # The shared set comes from the training split, so disagreements can be settled
    # and the result reused as training data. Never from val/test.
    train_ids = []
    for posting in chosen:
        if split_of[posting["id"]] == "train":
            train_ids.append(posting["id"])
    rng.shuffle(train_ids)
    shared_ids = set(train_ids[:overlap])

    tasks = {}
    for name in names:
        tasks[name] = []
    assignment = {}
    solo = []
    for posting in chosen:
        pid = posting["id"]
        split = split_of[pid]
        if pid in shared_ids:
            for name in names:
                tasks[name].append(make_task(posting, split, True))
            assignment[pid] = {"split": split, "annotators": list(names)}
        else:
            solo.append(posting)

    # Alternate within each split so annotators see a similar mix.
    turn = 0
    for split in ("train", "val", "test"):
        for posting in solo:
            if split_of[posting["id"]] != split:
                continue
            owner = names[turn % len(names)]
            turn += 1
            tasks[owner].append(make_task(posting, split, False))
            assignment[posting["id"]] = {"split": split, "annotators": [owner]}

    for name in names:
        rng.shuffle(tasks[name])  # scatter the shared postings through the queue
        path = OUT_DIR / f"import_{name}.json"
        path.write_text(json.dumps(tasks[name], ensure_ascii=False, indent=1), encoding="utf-8")

    (OUT_DIR / "split_assignment.json").write_text(
        json.dumps(assignment, ensure_ascii=False, indent=1), encoding="utf-8"
    )

    split_counts = Counter(split_of.values())
    companies_per_split = {"train": set(), "val": set(), "test": set()}
    for posting in chosen:
        companies_per_split[split_of[posting["id"]]].add(posting["company"])
    print(f"Postings available: {len(postings)} | chosen: {len(chosen)} | shared by both: {len(shared_ids)}")
    for split in ("train", "val", "test"):
        share = split_counts[split] / len(chosen)
        print(f"  {split:<5} {split_counts[split]:>3} postings ({share:.0%}) from {len(companies_per_split[split])} companies")
    for name in names:
        print(f"  {name}: {len(tasks[name])} postings to label -> annotation/import_{name}.json")
    seen = set()
    for split in ("train", "val", "test"):
        for company in companies_per_split[split]:
            assert company not in seen, f"{company} appears in two splits"
            seen.add(company)


if __name__ == "__main__":
    main()
