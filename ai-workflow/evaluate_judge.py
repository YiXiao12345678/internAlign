"""
Does the GPT-5 nano judge improve the structured output of the fine-tuned model?

    python ai-workflow/evaluate_judge.py --split val --runs 2      # tune the prompt here
    python ai-workflow/evaluate_judge.py --split test --runs 2     # report here, once

For every posting in the split it takes the requirement list the fine-tuned RoBERTa extracted, runs the judge
(the same code the app uses), and compares the list before and after against the labelled gold spans:

  precision      share of listed requirements that match a gold span (before / after the judge)
  recall         share of gold skills that are still in the list
  importance     of the listed requirements that match a gold skill, how many have the right required / preferred
  flags          items the judge doubts (the app does not remove them); "right" = no gold span matches the item
  relabels       items whose importance the judge changed; "fixed" = now matches gold, "broken" = no longer does
  consistency    how often two runs of the judge disagree about an item (needs --runs 2 or more)

Same 12-item cap as the app. Costs about two cents per run per 30 postings.
"""
import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

import compare_pipelines as cp  # noqa: E402
from internalign_rag import analysis, config, llm, structured, structured_analysis  # noqa: E402


def gold_match(item, gold_entry):
    """(matches any gold span, importance of the matching gold skill or None)."""
    any_match = False
    for text in gold_entry["any"]:
        if cp.same_thing(text, item["requirement"]):
            any_match = True
            break
    importance = None
    for text, gold_importance in gold_entry["skills"]:
        if cp.same_thing(text, item["requirement"]):
            importance = gold_importance
            break
    return any_match, importance


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", default="val", choices=["val", "test"])
    parser.add_argument("--runs", type=int, default=2)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    gold = cp.load_gold(args.split)
    posting_ids = []
    for posting_id in gold:  # postings from the annotation expansion are not in the app's posting store
        if structured.raw_text(posting_id).strip():
            posting_ids.append(posting_id)
    print(f"{len(posting_ids)} of {len(gold)} {args.split} postings are in the posting store")
    judge = llm.openai_model(config.JUDGE_MODEL, config.JUDGE_EFFORT)
    jobs = []
    for posting_id in posting_ids:
        record = structured.structured_for(posting_id)
        items = structured.requirements_from(record, analysis.MAX_REQUIREMENTS * 2)
        jobs.append((posting_id, items, structured.raw_text(posting_id)))

    def work(job):
        posting_id, items, text = job
        runs = []
        for _ in range(args.runs):
            runs.append(structured_analysis.judge_structured(items, text, judge))
        return posting_id, runs

    started = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        outcomes = list(pool.map(work, jobs))
    seconds = (time.time() - started) / (len(jobs) * args.runs)

    cap = analysis.MAX_REQUIREMENTS
    totals = {"before": {"listed": 0, "hit": 0, "gold": 0, "imp_right": 0, "imp_total": 0},
              "after": {"listed": 0, "hit": 0, "gold": 0, "imp_right": 0, "imp_total": 0}}
    flags_right = flags_wrong = relabel_fixed = relabel_broken = relabel_same = 0
    status_counts = {}
    disagreements = items_compared = 0
    items_by_id = {job[0]: job[1] for job in jobs}
    for posting_id, runs in outcomes:
        entry = gold[posting_id]
        before = items_by_id[posting_id][:cap]
        first_checked, _ = runs[0]
        after = first_checked[:cap]
        for label, listed in (("before", before), ("after", after)):
            counts = cp.extraction_counts(listed, entry)
            bucket = totals[label]
            bucket["listed"] += counts["listed"]
            bucket["hit"] += counts["listed_hit"]
            bucket["gold"] += counts["gold"]
            bucket["gold_hit"] = bucket.get("gold_hit", 0) + counts["gold_hit"]
            bucket["imp_right"] += counts["importance_right"]
            bucket["imp_total"] += counts["importance_total"]
        for checked, info in runs:
            status_counts[info["status"]] = status_counts.get(info["status"], 0) + 1
        checked, info = runs[0]
        for name in info["flagged"]:
            matched, _ = gold_match({"requirement": name}, entry)
            if matched:
                flags_wrong += 1
            else:
                flags_right += 1
        original_importance = {i["requirement"]: i["importance"] for i in items_by_id[posting_id]}
        for item in checked:
            old = original_importance[item["requirement"]]
            _, gold_importance = gold_match(item, entry)
            if item["importance"] != old and gold_importance:
                if item["importance"] == gold_importance:
                    relabel_fixed += 1
                else:
                    relabel_broken += 1
            elif item["importance"] != old:
                relabel_same += 1
        if len(runs) > 1:
            kept_sets = []
            for checked_run, _ in runs:
                kept_sets.append({(i["requirement"], i["importance"]) for i in checked_run})
            universe = set()
            for kept in kept_sets:
                universe |= kept
            for member in universe:
                items_compared += 1
                if not all(member in kept for kept in kept_sets):
                    disagreements += 1

    def pct(a, b):
        return f"{a / b:.1%} ({a}/{b})" if b else "n/a"

    lines = [f"Judge check: {config.JUDGE_MODEL} (reasoning effort {config.JUDGE_EFFORT}), split {args.split}, "
             f"{len(posting_ids)} postings, {args.runs} runs, {seconds:.1f}s per judge call", ""]
    lines.append("| | listed per posting | precision | recall of gold skills | required/preferred right |")
    lines.append("|---|---|---|---|---|")
    for label in ("before", "after"):
        b = totals[label]
        lines.append(f"| {label} the judge | {b['listed'] / len(posting_ids):.1f} | {pct(b['hit'], b['listed'])} | "
                     f"{pct(b['gold_hit'], b['gold'])} | {pct(b['imp_right'], b['imp_total'])} |")
    lines.append("")
    lines.append(f"Flagged by the judge (run 1, not removed): {flags_right + flags_wrong}, of which right {flags_right}, "
                 f"wrong (item matched a gold span) {flags_wrong}")
    lines.append(f"Relabelled required/preferred (run 1): fixed {relabel_fixed}, broken {relabel_broken}, "
                 f"not in gold {relabel_same}")
    lines.append(f"Judge outcomes over all runs: {status_counts}")
    if args.runs > 1:
        lines.append(f"Runs disagree about {pct(disagreements, items_compared)} of the items")
    text = "\n".join(lines)
    print(text)
    out = ROOT / "data" / "eval" / f"judge_check_{args.split}.md"
    out.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
