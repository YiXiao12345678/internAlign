"""
Score the app's structured pipeline (RoBERTa -> GPT-5 nano judge -> GPT-5 mini gap analysis) the same way
compare_pipelines.py scored the earlier pipelines: 32 held-out test postings x 2 resumes.

    python ai-workflow/evaluate_pipeline.py

Needs OPENAI_API_KEY and the structured records from `python ai-workflow/cli.py extract`.
Answers are cached in data/eval/e2e/full_*.jsonl, so a second run costs nothing. Writes
data/eval/e2e_full_pipeline.md and .json, with the earlier pipelines' rows for comparison.
"""
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

import compare_pipelines as cp  # noqa: E402
import evaluate as base  # noqa: E402
from internalign_rag import analysis, config, evaluation as ev, structured, structured_analysis  # noqa: E402

PRICES = cp.PRICES


def main():
    resumes = base.load_resumes(base.DEFAULT_RESUMES)
    gold = cp.load_gold("test")
    posting_ids = list(gold.keys())
    postings = base.read_jsonl(ROOT / "data" / "parsed_postings.jsonl")
    postings_by_id = {p["id"]: p for p in postings if p["id"] in gold}

    tag = f"{config.REASONING_MODEL}+{config.JUDGE_MODEL}_{config.REASONING_EFFORT}-{config.JUDGE_EFFORT}"
    path = cp.CACHE_DIR / f"full_{tag}.jsonl"
    cached = cp.read_cache(path)
    todo = []
    for resume_key in resumes:
        for posting_id in posting_ids:
            if resume_key + "|" + posting_id not in cached:
                todo.append((resume_key, posting_id))
    print(f"full pipeline {tag}: {len(cached)} cached, {len(todo)} to run")
    lock = threading.Lock()

    def work(item):
        resume_key, posting_id = item
        judge_chat = cp.Chat(config.JUDGE_MODEL, effort=config.JUDGE_EFFORT)
        rag_chat = cp.Chat(config.REASONING_MODEL, effort=config.REASONING_EFFORT)
        result = None
        error = None
        try:
            result = structured_analysis.analyze_structured(
                resumes[resume_key]["text"], posting_id, judge=judge_chat, rag=rag_chat)
        except Exception as problem:  # noqa: BLE001
            error = str(problem)[:200]
        row = {"resume": resume_key, "posting_id": posting_id, "pipeline": "full", "model": tag,
               "latency_s": judge_chat.seconds + rag_chat.seconds,
               "tokens_in": judge_chat.tokens_in + rag_chat.tokens_in,
               "tokens_out": judge_chat.tokens_out + rag_chat.tokens_out,
               "judge_tokens": [judge_chat.tokens_in, judge_chat.tokens_out],
               "rag_tokens": [rag_chat.tokens_in, rag_chat.tokens_out], "error": error, "result": result}
        with lock:
            cached[resume_key + "|" + posting_id] = row
            with open(path, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(row) + "\n")
            print(f"  {resume_key} {posting_id[-14:]} {row['latency_s']:.0f}s" + (" ERROR " + error if error else ""))

    with ThreadPoolExecutor(max_workers=6) as pool:
        for future in [pool.submit(work, item) for item in todo]:
            future.result()
    rows = []
    for resume_key in resumes:
        for posting_id in posting_ids:
            rows.append(cached[resume_key + "|" + posting_id])

    summary = cp.summarize_config(rows, resumes, postings_by_id, gold, {}, config.REASONING_MODEL, "gpt")
    judge_in = judge_out = rag_in = rag_out = 0
    for row in rows:
        judge_in += row["judge_tokens"][0]
        judge_out += row["judge_tokens"][1]
        rag_in += row["rag_tokens"][0]
        rag_out += row["rag_tokens"][1]
    nano = PRICES[config.JUDGE_MODEL]
    mini = PRICES[config.REASONING_MODEL]
    cost = judge_in / 1e6 * nano[0] + judge_out / 1e6 * nano[1] + rag_in / 1e6 * mini[0] + rag_out / 1e6 * mini[1]
    summary["cost_usd"] = cost
    summary["cost_per_analysis_usd"] = cost / len(rows)
    relabelled = flagged = 0
    for row in rows:
        if row["result"]:
            info = row["result"]["pipeline"]["judge"]
            relabelled += info.get("relabelled", 0)
            flagged += len(info.get("flagged", []))

    earlier = json.loads((ROOT / "data" / "eval" / "e2e_ner_vs_gpt.json").read_text())
    table = [("This pipeline: RoBERTa + nano judge + mini RAG", summary)]
    for key, label in (("ner+gpt-5-mini", "RoBERTa + GPT-5 mini (no judge)"),
                       ("gpt+gpt-5-mini", "GPT-5 mini reads the whole posting"),
                       ("gpt+gpt-4o-mini", "GPT-4o-mini reads the whole posting (the old app)")):
        if key in earlier:
            table.append((label, earlier[key]))

    def fmt(k, n):
        return cp.fmt_rate(k, n)

    lines = [f"Structured pipeline on {len(posting_ids)} test postings x 2 resumes = {len(rows)} analyses "
             f"(judge {config.JUDGE_MODEL} effort {config.JUDGE_EFFORT}, RAG {config.REASONING_MODEL} effort "
             f"{config.REASONING_EFFORT}). Errors: {summary['errors']}.", ""]
    lines.append("| Pipeline | Reqs / analysis | Recall of gold skills | Precision of listed | Required/preferred right |")
    lines.append("|---|---|---|---|---|")
    for label, data in table:
        e = data["extraction"]
        lines.append(f"| {label} | {data['requirements_per_analysis']:.1f} | {fmt(e['gold_hit'], e['gold'])} | "
                     f"{fmt(e['listed_hit'], e['listed'])} | {fmt(e['importance_right'], e['importance_total'])} |")
    lines.append("")
    lines.append("| Pipeline | Quotes real | Real skills marked Supported | Absent skills marked Supported | Time | Cost / analysis |")
    lines.append("|---|---|---|---|---|---|")
    for label, data in table:
        k = n = 0
        for side in data["faith"]:
            k += data["faith"][side]["quote_support_rate"]["k"]
            n += data["faith"][side]["quotes_before_guard"]
        lines.append(f"| {label} | {fmt(k, n)} | {fmt(data['oracle_present_supported'], data['oracle_present'])} | "
                     f"{fmt(data['oracle_absent_claimed_supported'], data['oracle_absent'])} | "
                     f"{data['latency_mean_s']:.1f}s | ${data['cost_per_analysis_usd']:.4f} |")
    lines.append("")
    lines.append(f"Judge over all analyses: {relabelled} importance corrections, {flagged} items flagged "
                 f"({relabelled / len(rows):.1f} and {flagged / len(rows):.1f} per analysis).")
    text = "\n".join(lines)
    print("\n" + text)
    out = ROOT / "data" / "eval"
    (out / "e2e_full_pipeline.md").write_text(text + "\n", encoding="utf-8")
    entry = dict(summary)
    entry.pop("rag_rows")
    entry.pop("req_rows")
    (out / "e2e_full_pipeline.json").write_text(json.dumps(entry, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
