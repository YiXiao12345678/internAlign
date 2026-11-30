"""
End-to-end comparison on the RAG gap analysis: who should read the POSTING?

    python ai-workflow/compare_pipelines.py --ner-model <unzipped run 4 folder> --models gpt-4o-mini gpt-5-mini

Two pipelines, run on the same postings (the 32 NER test postings) and the same two resumes:

  GPT   (the current product)  retrieve posting chunks -> one GPT call lists the requirements AND
                                judges each one against the resume
  NER   (fine-tuned RoBERTa)    NER reads the whole posting and lists the requirements (REQUIRED_SKILL
                                and PREFERRED_SKILL spans) -> a GPT call only judges the given list
                                against the resume

Both go through the same guard (a quote must really be in the resume) and the same score formula.
Each pipeline runs with each GPT model given, so "which reader" and "which judge" are separate
questions. Answers are cached in data/eval/e2e/, so an interrupted run resumes and a re-run is free.

Measured (details in the printed table and data/eval/e2e_ner_vs_gpt.md)
  * Requirement list vs. the human-labelled NER gold spans of the same postings: recall of the gold
    skills, precision of the listed requirements, and whether required / preferred is right
  * Faithfulness of the evidence (quotes that exist in the resume) and the keyword-oracle check
    (does it say "Supported" for a skill the resume never mentions?)
  * Agreement of the two pipelines' statuses on the requirements they both list (Cohen's kappa)
  * Does the score tell a fitting resume from a non-fitting one (SE resume vs AI/ML resume)?
  * Latency, tokens and cost per analysis

The status judgements themselves are not checked against a person here: the human labels
(data/eval/labeling_sheet.csv) cover other postings. See the limits in the printed report.
"""
from __future__ import annotations

import argparse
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

import evaluate as base  # noqa: E402  (resume loading, oracle helpers)
from internalign_rag import analysis, evaluation as ev, knowledge_base  # noqa: E402

PRICES = {"gpt-4o-mini": (0.15, 0.60), "gpt-5-mini": (0.25, 2.00), "gpt-4.1-nano": (0.10, 0.40), "gpt-5-nano": (0.05, 0.40)}  # USD per 1M tokens (input, output)
NER_MIN_SCORE = 0.5
ACTIVE = ["gpt", "ner"]  # pipelines to run; set from --pipelines
CACHE_DIR = ROOT / "data" / "eval" / "e2e"

JUDGE_PROMPT = """You compare a student's resume with a list of requirements taken from one internship posting.

Rules:
- Use ONLY the resume text below. Never invent experience, tools, projects or numbers.
- Judge exactly the requirements in the list below, in the same order. Do not add, remove or rename any.
- Give each a status:
  "Supported": the resume clearly shows it.
  "Partially supported": the resume shows a closely related skill; name it in related_skill.
  "Not found": no evidence in the resume.
- evidence: copy up to 2 lines EXACTLY as written in the resume. If you cannot quote the
  resume, the status must be "Not found" and evidence must be empty.
- question: for "Partially supported" and "Not found", one short question asking whether the
  student has this experience (never assume they do). Otherwise leave it empty.

Reply with ONLY this JSON and nothing else:
{{"requirements": [{{"requirement": "Python", "importance": "required", "status": "Supported", "related_skill": "", "evidence": ["exact resume line"], "question": ""}}]}}

REQUIREMENTS TO JUDGE:
{requirements}

RESUME:
{resume}
"""


# ---------------------------------------------------------------- OpenAI chat with token counting

class Reply:
    def __init__(self, content):
        self.content = content
        self.response_metadata = {}


class Chat:
    """Just enough of a chat model for analysis code: invoke(prompt) -> reply.content."""

    def __init__(self, model, effort=None):
        self.model = model
        self.effort = effort  # reasoning effort for gpt-5 models (None = the API default, medium)
        self.tokens_in = 0
        self.tokens_out = 0
        self.seconds = 0.0

    def invoke_ollama(self, prompt):
        """A model running locally in Ollama (free). The name is written ollama:<tag>."""
        import urllib.request

        body = json.dumps({
            "model": self.model[len("ollama:"):], "stream": False, "format": "json",
            "messages": [{"role": "user", "content": prompt}],
            "options": {"temperature": 0, "num_ctx": 8192, "num_predict": 1800},
        }).encode("utf-8")
        started = time.time()
        for attempt in range(3):
            try:
                request = urllib.request.Request("http://localhost:11434/api/chat", data=body,
                                                 headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(request, timeout=900) as response:
                    data = json.loads(response.read().decode("utf-8"))
                self.seconds += time.time() - started
                self.tokens_in += data.get("prompt_eval_count", 0)
                self.tokens_out += data.get("eval_count", 0)
                return Reply(data.get("message", {}).get("content", ""))
            except Exception as error:  # noqa: BLE001
                print("  Ollama error:", str(error)[:100])
                time.sleep(5)
        self.seconds += time.time() - started
        return Reply("")

    def invoke(self, prompt):
        if self.model.startswith("ollama:"):
            return self.invoke_ollama(prompt)
        from openai import OpenAI

        client = OpenAI()
        options = {"model": self.model, "messages": [{"role": "user", "content": prompt}]}
        if self.model.startswith("gpt-5"):
            options["max_completion_tokens"] = 24000
            if self.effort:
                options["reasoning_effort"] = self.effort
        else:
            options["temperature"] = 0.01
            options["max_tokens"] = 1800  # the product's setting (RAG_MAX_NEW_TOKENS)
        started = time.time()
        for attempt in range(4):
            try:
                reply = client.chat.completions.create(**options)
                self.seconds += time.time() - started
                self.tokens_in += reply.usage.prompt_tokens
                self.tokens_out += reply.usage.completion_tokens
                return Reply(reply.choices[0].message.content or "")
            except Exception as error:  # noqa: BLE001 - retry on any API error
                print("  API error:", str(error)[:100])
                time.sleep(5 * (attempt + 1))
        self.seconds += time.time() - started
        return Reply("")


# ---------------------------------------------------------------- the two pipelines

def judge_requirements(chat, requirements, resume_text):
    lines = []
    for number, item in enumerate(requirements, start=1):
        lines.append(f"{number}. {item['requirement']} ({item['importance']})")
    prompt = JUDGE_PROMPT.format(requirements="\n".join(lines), resume=resume_text[:6000])
    return chat.invoke(prompt).content


def finish(reply_text, posting_text, resume_text, importance_by_name=None):
    """Parse, ground, guard and score a reply: the same steps analysis.analyze does."""
    data = analysis.parse_json_reply(reply_text)
    grounded, ungrounded = analysis.keep_grounded_requirements(data["requirements"], posting_text)
    results, removed = analysis.verify_requirements(grounded, resume_text)
    if importance_by_name is not None:  # the NER decides required / preferred, not the judge
        for result in results:
            wanted = importance_by_name.get(result["requirement"].lower())
            if wanted:
                result["importance"] = wanted
    results.sort(key=analysis._sort_key)
    summary = {analysis.SUPPORTED: 0, analysis.PARTIAL: 0, analysis.NOT_FOUND: 0}
    for result in results:
        summary[result["status"]] += 1
    score = analysis.score_requirements(results)
    return {"score": score, "summary": summary, "requirements": results,
            "unverified_quotes_removed": removed, "ungrounded_requirements_removed": ungrounded}


def run_gpt_pipeline(model, resume_text, posting_id, context):
    chat = Chat(model)
    prompt = analysis.build_prompt(context, resume_text)
    reply = chat.invoke(prompt).content
    result = finish(reply, knowledge_base.posting_text(posting_id), resume_text)
    return result, chat


def run_ner_pipeline(model, resume_text, posting_id, listed):
    chat = Chat(model)
    if not listed:
        return {"score": None, "summary": {}, "requirements": [], "unverified_quotes_removed": 0,
                "ungrounded_requirements_removed": 0}, chat
    reply = judge_requirements(chat, listed, resume_text)
    importance_by_name = {}
    for item in listed:
        importance_by_name[item["requirement"].lower()] = item["importance"]
    result = finish(reply, knowledge_base.posting_text(posting_id), resume_text, importance_by_name)
    return result, chat


def ner_requirements(ner_model, text, limit=analysis.MAX_REQUIREMENTS):
    """Requirement list from the NER: required first, then preferred, reading order, no duplicates."""
    entities = ner_model.extract(text, min_score=NER_MIN_SCORE)
    required = []
    preferred = []
    seen = set()
    for entity in entities:
        if entity["label"] not in ("REQUIRED_SKILL", "PREFERRED_SKILL"):
            continue
        name = " ".join(entity["text"].split())
        if not name or len(name.split()) > 12 or name.lower() in seen:
            continue
        seen.add(name.lower())
        if entity["label"] == "REQUIRED_SKILL":
            required.append({"requirement": name, "importance": "required"})
        else:
            preferred.append({"requirement": name, "importance": "preferred"})
    return (required + preferred)[:limit]


# ---------------------------------------------------------------- matching against the gold spans

STOP = {"and", "the", "for", "with", "from", "that", "this", "into", "such", "related", "a", "an", "of", "to",
        "in", "or", "e", "g", "eg", "using", "experience", "knowledge", "understanding", "familiarity", "skills"}


def content_words(text):
    words = []
    for word in analysis._normalize(text).split():
        if word not in STOP:
            words.append(word)
    return set(words)


def same_thing(a, b):
    """Relaxed match of two requirement phrases: most words of the shorter one are in the other."""
    set_a = content_words(a)
    set_b = content_words(b)
    if not set_a or not set_b:
        return False
    shared = len(set_a & set_b)
    return shared / min(len(set_a), len(set_b)) >= 0.75


def load_gold(split="test"):
    """posting_id -> {"skills": [(text, importance)], "any": [text of every requirement-type span]}."""
    rows = []
    with open(ROOT / "data" / "ner" / (split + ".jsonl"), "r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    gold = {}
    for row in rows:
        words = row["tokens"]
        tags = row["ner_tags"]
        spans = []
        current = None
        for index, tag in enumerate(tags):
            if tag == "O":
                if current:
                    spans.append(current)
                    current = None
                continue
            prefix, label = tag.split("-", 1)
            if prefix == "B" or current is None or current[0] != label:
                if current:
                    spans.append(current)
                current = [label, [words[index]]]
            else:
                current[1].append(words[index])
        if current:
            spans.append(current)
        skills = []
        every = []
        for label, span_words in spans:
            text = " ".join(span_words)
            if label == "REQUIRED_SKILL":
                skills.append((text, "required"))
                every.append(text)
            elif label == "PREFERRED_SKILL":
                skills.append((text, "preferred"))
                every.append(text)
            elif label in ("TECH_STACK", "EDUCATION", "EXPERIENCE_LEVEL"):
                every.append(text)
        gold[row["posting_id"]] = {"skills": skills, "any": every, "company": row.get("company", "")}
    return gold


def extraction_counts(listed, gold_entry):
    """Counts for one requirement list against one posting's gold spans."""
    gold_hit = 0
    for text, _importance in gold_entry["skills"]:
        for item in listed:
            if same_thing(text, item["requirement"]):
                gold_hit += 1
                break
    listed_hit = 0
    importance_right = 0
    importance_total = 0
    for item in listed:
        for text in gold_entry["any"]:
            if same_thing(text, item["requirement"]):
                listed_hit += 1
                break
        for text, importance in gold_entry["skills"]:
            if same_thing(text, item["requirement"]):
                importance_total += 1
                if importance == item["importance"]:
                    importance_right += 1
                break
    return {"gold": len(gold_entry["skills"]), "gold_hit": gold_hit, "listed": len(listed),
            "listed_hit": listed_hit, "importance_total": importance_total, "importance_right": importance_right}


# ---------------------------------------------------------------- running

def cache_path(pipeline, model):
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return CACHE_DIR / (pipeline + "_" + model.replace(":", "_").replace("/", "_") + ".jsonl")


def read_cache(path):
    rows = {}
    if path.exists():
        with open(path, "r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    row = json.loads(line)
                    rows[row["resume"] + "|" + row["posting_id"]] = row
    return rows


def run_all(models, resumes, posting_ids, contexts, listed_by_posting, workers):
    results = {}   # (pipeline, model) -> list of rows
    lock = threading.Lock()
    for model in models:
        for pipeline in pipelines_for(model):
            path = cache_path(pipeline, model)
            cached = read_cache(path)
            todo = []
            for resume_key in resumes:
                for posting_id in posting_ids:
                    if resume_key + "|" + posting_id not in cached:
                        todo.append((resume_key, posting_id))
            print(f"{pipeline} + {model}: {len(cached)} cached, {len(todo)} to run")

            def work(item, pipeline=pipeline, model=model, path=path, cached=cached):
                resume_key, posting_id = item
                resume_text = resumes[resume_key]["text"]
                error = None
                result = None
                chat = Chat(model)
                try:
                    if pipeline == "gpt":
                        result, chat = run_gpt_pipeline(model, resume_text, posting_id, contexts[posting_id])
                    else:
                        result, chat = run_ner_pipeline(model, resume_text, posting_id, listed_by_posting[posting_id])
                except analysis.AnalysisError as problem:
                    error = str(problem)
                row = {"resume": resume_key, "posting_id": posting_id, "pipeline": pipeline, "model": model,
                       "latency_s": chat.seconds, "tokens_in": chat.tokens_in, "tokens_out": chat.tokens_out,
                       "error": error, "result": result}
                with lock:
                    cached[resume_key + "|" + posting_id] = row
                    with open(path, "a", encoding="utf-8") as handle:
                        handle.write(json.dumps(row) + "\n")
                    print(f"  {pipeline} {model} {resume_key} {posting_id[-14:]} "
                          f"in={chat.tokens_in} out={chat.tokens_out} {chat.seconds:.0f}s"
                          + (" ERROR" if error else ""))

            pool_size = 1 if model.startswith("ollama:") else workers  # one local model, one request at a time
            with ThreadPoolExecutor(max_workers=pool_size) as pool:
                futures = []
                for item in todo:
                    futures.append(pool.submit(work, item))
                for future in futures:
                    future.result()
            ordered = []
            for resume_key in resumes:
                for posting_id in posting_ids:
                    ordered.append(cached[resume_key + "|" + posting_id])
            results[(pipeline, model)] = ordered
    return results


# ---------------------------------------------------------------- metrics

def summarize_config(rows, resumes, postings_by_id, gold, listed_by_posting, model, pipeline):
    counts = {"gold": 0, "gold_hit": 0, "listed": 0, "listed_hit": 0, "importance_total": 0, "importance_right": 0}
    n_ok = 0
    n_listed = 0
    rag_rows = []
    for row in rows:
        if row["error"] or not row["result"]:
            continue
        n_ok += 1
        listed = row["result"]["requirements"]
        n_listed += len(listed)
        if pipeline == "gpt":
            part = extraction_counts(listed, gold[row["posting_id"]])
        else:
            part = extraction_counts(listed_by_posting[row["posting_id"]], gold[row["posting_id"]])
        for key in counts:
            counts[key] += part[key]
        rag_rows.append({"resume": row["resume"], "posting_id": row["posting_id"],
                         "family": ev.role_family(postings_by_id[row["posting_id"]].get("title", "")),
                         "result": dict(row["result"], company="", title="")})
    faith = base.faithfulness(rag_rows, resumes)
    quotes = 0
    quotes_real = 0
    shown_bad = 0
    no_evidence = 0
    for key in faith:
        quotes += faith[key]["quotes_before_guard"]
        shown_bad += faith[key]["unsupported_evidence_shown"]
        no_evidence += faith[key]["supported_without_evidence"]
    req_rows = base.requirement_rows(rag_rows, resumes, {}, postings_by_id)
    oracle = base.oracle_check(req_rows)
    present = 0
    present_hit = 0
    absent = 0
    absent_claimed = 0
    for key in oracle:
        present += oracle[key]["present"]
        present_hit += oracle[key]["supported_recall_on_present"]["k"]
        absent += oracle[key]["absent"]
        absent_claimed += oracle[key]["unsupported_claim_rate_on_absent"]["k"]
    tokens_in = 0
    tokens_out = 0
    seconds = 0.0
    for row in rows:
        tokens_in += row["tokens_in"]
        tokens_out += row["tokens_out"]
        seconds += row["latency_s"]
    price_in, price_out = PRICES.get(model, (0.0, 0.0))
    cost = tokens_in / 1e6 * price_in + tokens_out / 1e6 * price_out
    return {
        "analyses": n_ok, "errors": len(rows) - n_ok, "requirements_per_analysis": n_listed / max(n_ok, 1),
        "extraction": counts, "faith": faith, "quotes_before_guard": quotes,
        "unsupported_evidence_shown": shown_bad, "supported_without_evidence": no_evidence,
        "oracle_present": present, "oracle_present_supported": present_hit,
        "oracle_absent": absent, "oracle_absent_claimed_supported": absent_claimed,
        "tokens_in": tokens_in, "tokens_out": tokens_out, "latency_total_s": seconds,
        "latency_mean_s": seconds / max(len(rows), 1), "cost_usd": cost,
        "cost_per_analysis_usd": cost / max(len(rows), 1),
        "rag_rows": rag_rows, "req_rows": req_rows,
    }


def pipeline_agreement(rows_a, rows_b):
    """Statuses of the two pipelines on requirements both list (same resume, same posting)."""
    status_a = []
    status_b = []
    by_key = {}
    for row in rows_b:
        if row["result"]:
            by_key[row["resume"] + "|" + row["posting_id"]] = row["result"]["requirements"]
    for row in rows_a:
        other = by_key.get(row["resume"] + "|" + row["posting_id"])
        if not other or not row["result"]:
            continue
        for req_a in row["result"]["requirements"]:
            for req_b in other:
                if same_thing(req_a["requirement"], req_b["requirement"]):
                    status_a.append(req_a["status"])
                    status_b.append(req_b["status"])
                    break
    if not status_a:
        return {"n": 0}
    result = ev.cohen_kappa(status_a, status_b)
    return result


def discrimination_for(config, postings_by_id):
    """Mean score of the SE resume minus the AI/ML resume on each role family (paired by posting)."""
    scores = {}
    for row in config["rag_rows"]:
        scores[(row["resume"], row["posting_id"])] = row["result"]["score"]
    out = {}
    for family, expected_resume, other_resume in (("SE", "SE", "AIML"), ("AIML", "AIML", "SE")):
        first = []
        second = []
        for posting_id in postings_by_id:
            if ev.role_family(postings_by_id[posting_id].get("title", "")) != family:
                continue
            a = scores.get((expected_resume, posting_id))
            b = scores.get((other_resume, posting_id))
            if a is None or b is None:
                continue
            first.append(a)
            second.append(b)
        if len(first) >= 3:
            out[family] = {"n": len(first), **ev.paired_comparison(first, second)}
        else:
            out[family] = {"n": len(first)}
    return out


def pipelines_for(model):
    """A local model is only tried as the judge of the NER list (the main question)."""
    if model.startswith("ollama:"):
        return ["ner"]
    return list(ACTIVE)


def named_pipelines():
    names = {"gpt": "GPT (retrieval + LLM)", "ner": "Fine-tuned NER"}
    result = []
    for pipeline in ACTIVE:
        result.append((pipeline, names[pipeline]))
    return result


def fmt_rate(successes, total):
    if not total:
        return "n/a"
    low, high = ev.wilson_interval(successes, total)
    return f"{successes / total:.0%} ({successes}/{total}) [{low:.0%}, {high:.0%}]"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ner-model", required=True, help="unzipped fine-tuned model folder")
    parser.add_argument("--models", nargs="+", default=["gpt-4o-mini", "gpt-5-mini"])
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--pipelines", nargs="+", default=["gpt", "ner"], choices=["gpt", "ner"],
                        help="which pipelines to run (a local model can run only ner to save time)")
    parser.add_argument("--limit", type=int, default=0, help="only the first N postings (a quick trial)")
    args = parser.parse_args()
    ACTIVE[:] = args.pipelines

    resumes = base.load_resumes(base.DEFAULT_RESUMES)
    gold = load_gold()
    posting_ids = list(gold.keys())
    if args.limit:
        posting_ids = posting_ids[:args.limit]
    postings = base.read_jsonl(ROOT / "data" / "parsed_postings.jsonl")
    postings_by_id = {}
    for posting in postings:
        if posting["id"] in gold:
            postings_by_id[posting["id"]] = posting
    selected = {}
    for posting_id in posting_ids:
        selected[posting_id] = postings_by_id[posting_id]
    postings_by_id = selected

    print("retrieving posting chunks and running the NER ...")
    contexts = {}
    for posting_id in posting_ids:
        contexts[posting_id] = analysis.retrieve_posting_context(posting_id)
    from internalign_rag.ner import NerModel

    ner = NerModel(args.ner_model)
    listed_by_posting = {}
    ner_started = time.time()
    for posting_id in posting_ids:
        listed_by_posting[posting_id] = ner_requirements(ner, knowledge_base.posting_text(posting_id))
    ner_seconds = (time.time() - ner_started) / len(posting_ids)
    print(f"NER: {ner_seconds:.1f}s per posting on this machine, "
          f"{sum(len(v) for v in listed_by_posting.values()) / len(posting_ids):.1f} requirements per posting")

    results = run_all(args.models, resumes, posting_ids, contexts, listed_by_posting, args.workers)

    configs = {}
    for model in args.models:
        for pipeline in pipelines_for(model):
            key = (pipeline, model)
            configs[key] = summarize_config(results[key], resumes, postings_by_id, gold, listed_by_posting,
                                            model, pipeline)

    lines = []
    lines.append(f"Postings: {len(posting_ids)} (NER test split) x 2 resumes = {len(posting_ids) * 2} analyses per row.")
    lines.append("")
    lines.append("| Reads the posting | Judge | Reqs / analysis | Recall of gold skills | Precision of listed reqs | "
                 "Required/preferred right |")
    lines.append("|---|---|---|---|---|---|")
    for model in args.models:
        for pipeline, name in named_pipelines():
            if pipeline not in pipelines_for(model):
                continue
            c = configs[(pipeline, model)]
            e = c["extraction"]
            lines.append("| {} | {} | {:.1f} | {} | {} | {} |".format(
                name, model, c["requirements_per_analysis"], fmt_rate(e["gold_hit"], e["gold"]),
                fmt_rate(e["listed_hit"], e["listed"]), fmt_rate(e["importance_right"], e["importance_total"])))
    lines.append("")
    lines.append("| Reads the posting | Judge | Quotes real before guard | Evidence shown unverified | "
                 "Supported when skill present (recall) | Supported when skill absent (over-claim) | "
                 "Latency / analysis | Tokens in / out per analysis | Cost / analysis |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for model in args.models:
        for pipeline, name in named_pipelines():
            if pipeline not in pipelines_for(model):
                continue
            c = configs[(pipeline, model)]
            quotes_kept = 0
            for key in c["faith"]:
                quotes_kept += c["faith"][key]["quote_support_rate"]["k"]
            n_all = len(results[(pipeline, model)])
            lines.append("| {} | {} | {} | {} | {} | {} | {:.1f}s | {:.0f} / {:.0f} | ${:.4f} |".format(
                name, model, fmt_rate(quotes_kept, c["quotes_before_guard"]), c["unsupported_evidence_shown"],
                fmt_rate(c["oracle_present_supported"], c["oracle_present"]),
                fmt_rate(c["oracle_absent_claimed_supported"], c["oracle_absent"]),
                c["latency_mean_s"], c["tokens_in"] / n_all, c["tokens_out"] / n_all, c["cost_per_analysis_usd"]))
    lines.append("")
    lines.append(f"NER adds about {ner_seconds:.1f}s per posting on this machine (CPU, no cost); it is run once per "
                 f"posting and shared by both resumes.")
    lines.append("")
    lines.append("Agreement of statuses on requirements both pipelines list (same judge model):")
    for model in args.models:
        if "gpt" not in pipelines_for(model) or "ner" not in pipelines_for(model):
            continue
        agreement = pipeline_agreement(results[("gpt", model)], results[("ner", model)])
        if agreement.get("n"):
            lines.append("  {}: kappa {:.2f}, raw agreement {:.0%}, n={}".format(
                model, agreement["kappa"], agreement["agreement"], agreement["n"]))
    lines.append("")
    lines.append("Does the score tell the fitting resume from the other? (mean score of the fitting resume minus the other, paired by posting)")
    for model in args.models:
        for pipeline in pipelines_for(model):
            disc = discrimination_for(configs[(pipeline, model)], postings_by_id)
            parts = []
            for family in ("SE", "AIML"):
                d = disc[family]
                if "mean_diff" in d:
                    parts.append("{} postings: {:+.1f} [{:+.1f}, {:+.1f}] (n={})".format(
                        family, d["mean_diff"], d["ci95"][0], d["ci95"][1], d["n"]))
                else:
                    parts.append(f"{family} postings: n={d['n']} (too few)")
            lines.append(f"  {pipeline} + {model}: " + "; ".join(parts))
    report = "\n".join(lines)
    print("\n" + report)

    out = ROOT / "data" / "eval"
    with open(out / "e2e_ner_vs_gpt.md", "w", encoding="utf-8") as handle:
        handle.write(report + "\n")
    summary = {}
    for key in configs:
        entry = dict(configs[key])
        entry.pop("rag_rows")
        entry.pop("req_rows")
        summary[key[0] + "+" + key[1]] = entry
    with open(out / "e2e_ner_vs_gpt.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=1, default=str)
    print("\nwrote data/eval/e2e_ner_vs_gpt.md and .json")


if __name__ == "__main__":
    main()
