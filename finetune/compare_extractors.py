"""
Compare ways of extracting the 8 entity types from a posting, on the SAME test postings and with
the SAME scoring code as finetune/evaluate_ner.py.

    python finetune/compare_extractors.py --model models/roberta-run4          # all approaches
    python finetune/compare_extractors.py --skip-llm --model models/roberta-run4  # no API calls
    python finetune/compare_extractors.py --llm gpt-4o-mini                      # one LLM only

Approaches
  rules         keyword and pattern rules (no learning): section headings from ner_text decide
                required / preferred / duty, a technology list finds skills, regexes find
                degrees, student status and GPA, the posting's own company / location fields
                find COMPANY and LOCATION
  gpt-4o-mini   one prompt per posting, JSON answer, temperature 0
  gpt-5-mini    same prompt, reasoning model (reasoning tokens are billed as output)
  fine-tuned    the RoBERTa model passed with --model (with the whole-line responsibility rule)

How a prediction is scored: every approach must give (label, text) pairs or character spans.
They are turned into word tags over the same words as the gold data, so the scores are
comparable. LLM answers are text only, so each text is searched for in the posting, in reading
order; COMPANY and LOCATION texts are marked at every place they appear (that is how the gold
data was labeled). A text that cannot be found in the posting counts as a missed span.

Costs are computed from the token counts the API returns and the prices below (USD per
1 million tokens). Raw answers are cached in data/eval/llm_cache/, so re-running costs nothing.
"""
import argparse
import json
import os
import random
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "ai-workflow"))
sys.path.insert(0, str(ROOT / "finetune"))
import evaluate_ner as E  # noqa: E402
from internalign_rag import ner_text  # noqa: E402

LABELS = E.LABELS
PRICES = {  # (input, output) USD per 1M tokens
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-5-mini": (0.25, 2.00),
}
LIST_ONCE_LABELS = ("COMPANY", "LOCATION")  # the gold data marks every mention of these

PROMPT = """You extract structured information from a software internship posting.
Return JSON: {"entities": [{"label": "...", "text": "..."}, ...]}
Rules for "text": copy it EXACTLY from the posting (same characters, no bullets, no final period).
List entities in reading order. One entry per skill or technology (split lists).

Labels:
REQUIRED_SKILL    a skill, technology or knowledge area the candidate must have (name only, not "experience with").
                  If the sentence says preferred / a plus / ideally / bonus, or it is under a preferred or
                  nice-to-have heading, use PREFERRED_SKILL instead.
PREFERRED_SKILL   same, but optional.
TECH_STACK        a technology the TEAM uses ("our stack is Python and Go"), when it is not a requirement.
EXPERIENCE_LEVEL  student status, graduation timing, years or general prior experience
                  ("currently pursuing", "graduating in 2027", "0-2 years", "prior internship experience").
EDUCATION         the degree and field ("Bachelor's in Computer Science or a related field"), or a minimum GPA.
RESPONSIBILITY    one duty of the intern: the whole phrase from the verb to the end of the bullet or sentence.
COMPANY           the hiring company's name (list it once).
LOCATION          a city / state / country where the role or offices are (list each place once).
Do not label benefits, pay, legal text, soft skills or company marketing.

Posting:
\"\"\"
{posting}
\"\"\"
"""


# ---------------------------------------------------------------- data

def load_test_rows():
    rows = E.read_jsonl(ROOT / "data" / "ner" / "test.jsonl")
    with open(ROOT / "data" / "annotations" / "final_export_labelled.json", "r", encoding="utf-8") as handle:
        export = json.load(handle)
    by_id = {}
    for task in export:
        by_id[task["data"]["posting_id"]] = task["data"]
    postings = []
    for row in rows:
        data = by_id[row["posting_id"]]
        text = data["text"]
        words, offsets = ner_text.prepare(text, markers=True)
        if words != row["tokens"]:
            raise SystemExit("word mismatch for " + row["posting_id"])
        postings.append({
            "id": row["posting_id"], "company": data.get("company", ""), "location": data.get("location", ""),
            "text": text, "words": words, "offsets": offsets, "gold": row["ner_tags"],
        })
    return postings


def spans_to_tags(postings_item, char_spans):
    """char_spans: list of (label, start, end). Overlapping spans are dropped (first one wins)."""
    ordered = sorted(char_spans, key=span_start)
    kept = []
    last_end = -1
    for span in ordered:
        if span[1] >= last_end and span[2] > span[1]:
            kept.append(span)
            last_end = span[2]
    tags = ["O"] * len(postings_item["words"])
    for label, start, end in kept:
        first = True
        for index, offset in enumerate(postings_item["offsets"]):
            if offset is None:
                continue
            middle = (offset[0] + offset[1]) / 2.0
            if start <= middle < end:
                tags[index] = ("B-" if first else "I-") + label
                first = False
    return tags


def span_start(span):
    return (span[1], span[2])


# ---------------------------------------------------------------- rule-based extractor

CASE_TECH = [
    "Python", "Java", "JavaScript", "TypeScript", "C++", "C#", "C/C++", "Go", "Golang", "Rust", "Ruby", "Swift",
    "Kotlin", "Scala", "PHP", "MATLAB", "Perl", "Haskell", "Elixir", "Bash", "SQL", "NoSQL", "GraphQL", "HTML",
    "CSS", "React", "React Native", "Angular", "Vue", "Node.js", "Django", "Flask", "FastAPI", "Spring", "Redux",
    "TensorFlow", "PyTorch", "Keras", "scikit-learn", "Pandas", "NumPy", "Spark", "Hadoop", "Kafka", "Airflow",
    "Docker", "Kubernetes", "Terraform", "AWS", "GCP", "Azure", "Linux", "Unix", "Git", "GitHub", "CI/CD",
    "Jenkins", "PostgreSQL", "MySQL", "MongoDB", "Redis", "Snowflake", "Databricks", "Tableau", "Excel", "REST",
    "REST APIs", "gRPC", "ROS", "CUDA", "OpenCV", "Verilog", "VHDL", "FPGA", "LLMs", "LLM", "NLP", "AI", "ML",
    "SQLite", "Elasticsearch", "Selenium", "Jira", "Figma", "Android", "iOS", "Unity", "Unreal Engine", "Rails",
    "Ruby on Rails", ".NET", "Bazel", "Ansible", "Prometheus", "Grafana", "RAG", "Hugging Face", "LangChain",
]
LOWER_TECH = [
    "machine learning", "deep learning", "data structures", "algorithms", "distributed systems", "operating systems",
    "computer networking", "computer science fundamentals", "software engineering fundamentals",
    "object-oriented programming", "object oriented programming", "databases", "cloud computing", "computer vision",
    "natural language processing", "reinforcement learning", "data analysis", "statistics", "web development",
    "mobile development", "embedded systems", "full-stack development", "cybersecurity", "version control",
    "unit testing", "system design", "networking", "robotics", "control systems", "signal processing",
]
PREFER_WORDS = re.compile(r"\b(preferred|a plus|is a plus|are a plus|ideally|bonus|nice to have|nice-to-have|"
                          r"desirable|big plus|added advantage|a bonus)\b", re.IGNORECASE)
STACK_WORDS = re.compile(r"(our (tech )?stack|tech stack|technologies we use|we use|our technologies|"
                         r"our tools|built (with|on)|tools we use)", re.IGNORECASE)
DEGREE = re.compile(r"\b(Bachelor|Master|PhD|Ph\.D|Doctorate|B\.S\.|M\.S\.|BS\b|MS\b|BSc|MSc|undergraduate degree|"
                    r"advanced degree|associate degree|degree)\b[^.;\n]*", re.IGNORECASE)
GPA = re.compile(r"[^\n.;]*\bGPA\b[^\n.;]*|\b[0-3]\.\d+ (GPA|or (better|higher|above))[^\n.;]*", re.IGNORECASE)
STATUS = re.compile(
    r"(currently (pursuing|enrolled|working toward|a student)|actively pursuing|currently in (a|your)|"
    r"enrolled in|pursuing (a|an|your) |entering (their|your) (junior|senior|final|last) year|"
    r"(expected |anticipated )?graduat(ion|e|ing)[^.;\n]*?(20\d\d)|\b\d+\s*[-–+]\s*\d*\s*years?\b|\b\d+\+? years?\b|"
    r"prior (internship|work|industry) experience|previous (internship|work) experience)", re.IGNORECASE)
PLACE = re.compile(r"\b([A-Z][a-z]+(?: [A-Z][a-z]+)*, (?:[A-Z]{2}|[A-Z][a-z]+))\b")
BULLET = re.compile(r"^[\s\-\*•·●▪‣◦–—>]+")


def tech_pattern(term):
    return re.compile(r"(?<![\w+#./])" + re.escape(term) + r"(?![\w+#]|\.\w)")


def build_tech_patterns():
    patterns = []
    for term in CASE_TECH:
        patterns.append(tech_pattern(term))
    for term in LOWER_TECH:
        patterns.append(re.compile(r"(?<![\w])" + re.escape(term) + r"(?![\w])", re.IGNORECASE))
    return patterns


TECH_PATTERNS = build_tech_patterns()


def company_pattern(name):
    letters = re.sub(r"[^A-Za-z0-9]", "", name)
    if not letters:
        return None
    pieces = []
    for char in letters:
        pieces.append(re.escape(char))
    return re.compile(r"(?<![A-Za-z0-9])" + r"[\s\-]?".join(pieces) + r"(?![A-Za-z0-9])", re.IGNORECASE)


def rule_extract(item):
    text = item["text"]
    spans = []
    for start, end, section in ner_text.line_sections(text):
        line = text[start:end]
        if not line.strip():
            continue
        body_offset = len(line) - len(BULLET.sub("", line))
        body_start = start + body_offset
        body = line[body_offset:]
        body_end = body_start + len(body.rstrip().rstrip(".;"))
        words_in_line = len(body.split())
        if section == "duties":
            if words_in_line >= 4 and not body.rstrip().endswith(":"):
                spans.append(("RESPONSIBILITY", body_start, body_end))
            continue
        # education, status, gpa: any section except company text
        for match in GPA.finditer(body):
            spans.append(("EDUCATION", body_start + match.start(), body_start + match.start() + len(match.group().rstrip(" ."))))
        gpa_hit = GPA.search(body) is not None
        if not gpa_hit:
            match = DEGREE.search(body)
            if match and words_in_line <= 60:
                spans.append(("EDUCATION", body_start + match.start(), body_start + match.start() + len(match.group().rstrip(" ,"))))
        for match in STATUS.finditer(body):
            spans.append(("EXPERIENCE_LEVEL", body_start + match.start(), body_start + match.end()))
        if STACK_WORDS.search(body):
            skill_label = "TECH_STACK"
        elif section == "preferred" or PREFER_WORDS.search(body):
            skill_label = "PREFERRED_SKILL"
        elif section == "required":
            skill_label = "REQUIRED_SKILL"
        else:
            skill_label = None
        if skill_label is not None:
            for pattern in TECH_PATTERNS:
                for match in pattern.finditer(body):
                    spans.append((skill_label, body_start + match.start(), body_start + match.end()))
    pattern = company_pattern(item["company"])
    if pattern is not None:
        for match in pattern.finditer(text):
            spans.append(("COMPANY", match.start(), match.end()))
    for match in PLACE.finditer(text):
        spans.append(("LOCATION", match.start(), match.end()))
    return resolve_rule_overlaps(spans)


def resolve_rule_overlaps(spans):
    """Priority when two spans overlap: duty > education > experience > skills > company > location.
    A longer span beats a shorter one of the same priority."""
    order = {"RESPONSIBILITY": 0, "EDUCATION": 1, "EXPERIENCE_LEVEL": 2, "TECH_STACK": 3, "REQUIRED_SKILL": 3,
             "PREFERRED_SKILL": 3, "COMPANY": 4, "LOCATION": 5}
    ranked = sorted(spans, key=lambda span: (order[span[0]], -(span[2] - span[1]), span[1]))
    kept = []
    for span in ranked:
        clash = False
        for other in kept:
            if span[1] < other[2] and other[1] < span[2]:
                clash = True
                break
        if not clash:
            kept.append(span)
    return kept


# ---------------------------------------------------------------- few-shot examples

def example_chunks():
    """Pick short excerpts from TRAIN postings (never test) with their gold entities.
    One excerpt must contain TECH_STACK; the others are chosen for covering many labels, one per company."""
    with open(ROOT / "data" / "annotations" / "final_export_labelled.json", "r", encoding="utf-8") as handle:
        export = json.load(handle)
    candidates = []
    for task in export:
        data = task["data"]
        if data.get("split") != "train":
            continue
        text = data["text"]
        results = task["annotations"][0]["result"]
        lines = text.split("\n")
        position = 0
        line_starts = []
        for line in lines:
            line_starts.append(position)
            position += len(line) + 1
        start_line = 0
        while start_line < len(lines):
            end_line = start_line
            while end_line < len(lines) and line_starts[end_line] + len(lines[end_line]) - line_starts[start_line] < 1300:
                end_line += 1
            begin = line_starts[start_line]
            end = line_starts[min(end_line, len(lines) - 1)] + (len(lines[min(end_line, len(lines) - 1)])
                                                                  if end_line < len(lines) else 0)
            entities = []
            for result in sorted(results, key=result_start):
                value = result["value"]
                if value["start"] >= begin and value["end"] <= end:
                    entities.append((value["labels"][0], text[value["start"]:value["end"]]))
            labels_found = set()
            for label, snippet in entities:
                labels_found.add(label)
            if len(end_chunk_text(text, begin, end)) > 200:
                candidates.append({
                    "company": data.get("company", ""), "text": end_chunk_text(text, begin, end),
                    "entities": entities, "labels": labels_found,
                })
            start_line = max(end_line, start_line + 1)
    candidates.sort(key=candidate_score, reverse=True)
    chosen = []
    used = set()
    for candidate in candidates:
        if "TECH_STACK" in candidate["labels"] and candidate["company"] not in used:
            chosen.append(candidate)
            used.add(candidate["company"])
            break
    for candidate in candidates:
        if len(chosen) >= 5:
            break
        if candidate["company"] in used:
            continue
        if len(candidate["labels"]) >= 5 and "PREFERRED_SKILL" in candidate["labels"]:
            chosen.append(candidate)
            used.add(candidate["company"])
    return chosen


def result_start(result):
    return result["value"]["start"]


def end_chunk_text(text, begin, end):
    return text[begin:end]


def candidate_score(candidate):
    return (len(candidate["labels"]), -len(candidate["text"]))


def dedupe_once_labels(entities):
    """COMPANY and LOCATION are listed once per excerpt, as the prompt asks."""
    seen = set()
    result = []
    for label, snippet in entities:
        if label in LIST_ONCE_LABELS:
            if (label, snippet.lower()) in seen:
                continue
            seen.add((label, snippet.lower()))
        result.append({"label": label, "text": snippet})
    return result


def few_shot_text():
    parts = ["Worked examples (excerpts of other postings, with the correct answer):"]
    number = 1
    for candidate in example_chunks():
        answer = json.dumps({"entities": dedupe_once_labels(candidate["entities"])}, ensure_ascii=False)
        parts.append("Example " + str(number) + " excerpt:\n\"\"\"\n" + candidate["text"] + "\n\"\"\"\nAnswer: " + answer)
        number += 1
    return "\n\n".join(parts) + "\n\n"


# ---------------------------------------------------------------- LLM extractor

def call_llm(model, posting_text, examples=""):
    """One API call. Returns (answer_json_text, input_tokens, output_tokens)."""
    from openai import OpenAI
    client = OpenAI()
    options = {
        "model": model,
        "messages": [{"role": "user", "content": PROMPT.replace("Posting:\n", examples + "Posting:\n", 1).replace("{posting}", posting_text)}],
        "response_format": {"type": "json_object"},
    }
    if model.startswith("gpt-5"):
        options["max_completion_tokens"] = 24000
    else:
        options["temperature"] = 0
        options["max_tokens"] = 12000
    for attempt in range(4):
        try:
            reply = client.chat.completions.create(**options)
            return (reply.choices[0].message.content or "", reply.usage.prompt_tokens,
                    reply.usage.completion_tokens)
        except Exception as error:  # noqa: BLE001 - retry on any API error, then give up
            print("  API error:", str(error)[:120])
            time.sleep(5 * (attempt + 1))
    return "", 0, 0


def run_llm(model, postings, few_shot=False):
    cache_dir = ROOT / "data" / "eval" / "llm_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    examples = few_shot_text() if few_shot else ""
    cache_path = cache_dir / (model + ("+fewshot" if few_shot else "") + ".json")
    cache = {}
    if cache_path.exists():
        with open(cache_path, "r", encoding="utf-8") as handle:
            cache = json.load(handle)
    for number, item in enumerate(postings):
        if item["id"] in cache:
            continue
        started = time.time()
        answer, tokens_in, tokens_out = call_llm(model, item["text"], examples)
        cache[item["id"]] = {"answer": answer, "in": tokens_in, "out": tokens_out}
        with open(cache_path, "w", encoding="utf-8") as handle:
            json.dump(cache, handle)
        print(f"  {model} {number + 1}/{len(postings)}  in={tokens_in} out={tokens_out} "
              f"{time.time() - started:.0f}s")
    total_in = 0
    total_out = 0
    for item in postings:
        total_in += cache[item["id"]]["in"]
        total_out += cache[item["id"]]["out"]
    price_in, price_out = PRICES[model]
    cost = total_in / 1e6 * price_in + total_out / 1e6 * price_out
    usage = {"input_tokens": total_in, "output_tokens": total_out, "cost_usd": cost}
    return cache, usage


def locate_entities(item, answer):
    """Turn the LLM's (label, text) list into character spans. Returns (spans, not_found)."""
    try:
        entities = json.loads(answer).get("entities", [])
    except (ValueError, AttributeError):
        return [], 0
    text = item["text"]
    spans = []
    cursor = 0
    not_found = 0
    once = []
    for entity in entities:
        if not isinstance(entity, dict):
            continue
        label = str(entity.get("label", "")).strip().upper()
        snippet = str(entity.get("text", "")).strip()
        if label not in LABELS or not snippet:
            continue
        if label in LIST_ONCE_LABELS:
            once.append((label, snippet))
            continue
        position = text.find(snippet, cursor)
        if position < 0:
            position = text.find(snippet)
        if position < 0:
            position = text.lower().find(snippet.lower())
        if position < 0:
            not_found += 1
            continue
        spans.append((label, position, position + len(snippet)))
        cursor = position + len(snippet)
    for label, snippet in once:
        found = False
        for match in re.finditer(r"(?<![A-Za-z0-9])" + re.escape(snippet) + r"(?![A-Za-z0-9])", text,
                                 re.IGNORECASE if label == "COMPANY" else 0):
            spans.append((label, match.start(), match.end()))
            found = True
        if not found:
            not_found += 1
    return resolve_llm_overlaps(spans), not_found


def resolve_llm_overlaps(spans):
    """Skills / duties keep their place; company and location only fill gaps (gold: duty wins)."""
    first = []
    second = []
    for span in spans:
        if span[0] in LIST_ONCE_LABELS:
            second.append(span)
        else:
            first.append(span)
    kept = []
    for span in first + second:
        clash = False
        for other in kept:
            if span[1] < other[2] and other[1] < span[2]:
                clash = True
                break
        if not clash:
            kept.append(span)
    return kept


# ---------------------------------------------------------------- scoring

def score_method(postings, tag_lists):
    per_posting = []
    for item, tags in zip(postings, tag_lists):
        gold = E.spans_from_tags(item["gold"])
        predicted = E.spans_from_tags(tags)
        per_posting.append(E.count_posting(gold, predicted, 0.0))
    total = E.empty_total()
    for part in per_posting:
        E.add_counts(total, part, LABELS)
    return per_posting, total


def paired_bootstrap(per_a, per_b, rounds=1000, seed=152):
    """95% interval of F1(a) - F1(b), resampling postings (strict)."""
    rng = random.Random(seed)
    size = len(per_a)
    values = []
    for _ in range(rounds):
        total_a = E.empty_total()
        total_b = E.empty_total()
        for _ in range(size):
            index = rng.randrange(size)
            E.add_counts(total_a, per_a[index], LABELS)
            E.add_counts(total_b, per_b[index], LABELS)
        values.append(E.summarize(total_a, "s", LABELS)[2] - E.summarize(total_b, "s", LABELS)[2])
    values.sort()
    return values[int(0.025 * rounds)], values[int(0.975 * rounds) - 1]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", help="folder of the fine-tuned model (unzipped)")
    parser.add_argument("--llm", action="append", help="LLM to run (default: gpt-4o-mini and gpt-5-mini)")
    parser.add_argument("--skip-llm", action="store_true")
    parser.add_argument("--few-shot", action="store_true", help="also run the LLMs with worked examples in the prompt")
    args = parser.parse_args()

    postings = load_test_rows()
    print(f"{len(postings)} test postings")
    methods = {}   # name -> tag lists
    notes = {}     # name -> extra info

    rule_tags = []
    for item in postings:
        rule_tags.append(spans_to_tags(item, rule_extract(item)))
    methods["rules"] = rule_tags
    notes["rules"] = {"cost_usd": 0.0}

    if not args.skip_llm:
        names = args.llm or ["gpt-4o-mini", "gpt-5-mini"]
        for name in names:
            print("running", name)
            cache, usage = run_llm(name, postings)
            tag_lists = []
            missing = 0
            for item in postings:
                spans, not_found = locate_entities(item, cache[item["id"]]["answer"])
                missing += not_found
                tag_lists.append(spans_to_tags(item, spans))
            methods[name] = tag_lists
            usage["texts_not_found"] = missing
            notes[name] = usage
            if args.few_shot:
                print("running", name, "(few-shot)")
                cache, usage = run_llm(name, postings, few_shot=True)
                tag_lists = []
                missing = 0
                for item in postings:
                    spans, not_found = locate_entities(item, cache[item["id"]]["answer"])
                    missing += not_found
                    tag_lists.append(spans_to_tags(item, spans))
                methods[name + " (few-shot)"] = tag_lists
                usage["texts_not_found"] = missing
                notes[name + " (few-shot)"] = usage

    if args.model:
        from internalign_rag.ner import NerModel, snap_responsibility_lines
        model = NerModel(args.model)
        tag_lists = []
        for item in postings:
            tags, scores = model.word_tags(item["words"])
            tags, scores = snap_responsibility_lines(item["words"], tags, scores)
            tag_lists.append(tags)
        methods["fine-tuned RoBERTa"] = tag_lists
        notes["fine-tuned RoBERTa"] = {"cost_usd": 0.0}

    results = {}
    per_method = {}
    for name in methods:
        per_posting, total = score_method(postings, methods[name])
        per_method[name] = per_posting
        entry = {"notes": notes[name], "per_label": {}}
        for kind, key in (("s", "strict"), ("r", "relaxed")):
            precision, recall, f1 = E.summarize(total, kind, LABELS)
            low, high = E.bootstrap(per_posting, kind, LABELS)
            entry[key] = {"precision": precision, "recall": recall, "f1": f1, "ci": [low, high]}
        for label in LABELS:
            counts = total[label]
            entry["per_label"][label] = {
                "gold": counts["s_tp"] + counts["s_fn"],
                "strict_f1": E.prf(counts["s_tp"], counts["s_fp"], counts["s_fn"])[2],
                "relaxed_f1": E.prf(counts["r_tp"], counts["r_fp"], counts["r_fn"])[2],
            }
        results[name] = entry

    reference = "fine-tuned RoBERTa" if "fine-tuned RoBERTa" in methods else None
    if reference:
        for name in methods:
            if name != reference:
                low, high = paired_bootstrap(per_method[reference], per_method[name])
                results[name]["fine_tuned_minus_this"] = {
                    "difference": results[reference]["strict"]["f1"] - results[name]["strict"]["f1"],
                    "ci": [low, high]}

    lines = []
    lines.append("| Approach | Strict P | R | F1 [95% CI] | Relaxed F1 | Cost (USD) |")
    lines.append("|---|---|---|---|---|---|")
    for name in results:
        entry = results[name]
        strict = entry["strict"]
        lines.append("| {} | {:.3f} | {:.3f} | {:.3f} [{:.3f}, {:.3f}] | {:.3f} | {} |".format(
            name, strict["precision"], strict["recall"], strict["f1"], strict["ci"][0], strict["ci"][1],
            entry["relaxed"]["f1"], "{:.4f}".format(entry["notes"]["cost_usd"])))
    lines.append("")
    header = "| Label (gold count) | " + " | ".join(results.keys()) + " |"
    lines.append(header)
    lines.append("|---|" + "---|" * len(results))
    for label in LABELS:
        gold = results[next(iter(results))]["per_label"][label]["gold"]
        cells = []
        for name in results:
            cells.append("{:.3f}".format(results[name]["per_label"][label]["strict_f1"]))
        lines.append("| {} ({}) | ".format(label, gold) + " | ".join(cells) + " |")
    table = "\n".join(lines)
    print("\n" + table)
    for name in results:
        extra = results[name]["notes"]
        if "input_tokens" in extra:
            print(f"\n{name}: {extra['input_tokens']} input tokens, {extra['output_tokens']} output tokens, "
                  f"cost ${extra['cost_usd']:.4f}, LLM texts not found in posting: {extra['texts_not_found']}")
        if "fine_tuned_minus_this" in results[name]:
            diff = results[name]["fine_tuned_minus_this"]
            print(f"fine-tuned minus {name}: {diff['difference']:+.3f} paired 95% CI "
                  f"[{diff['ci'][0]:+.3f}, {diff['ci'][1]:+.3f}]")

    out_dir = ROOT / "data" / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "compare_extractors.json", "w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)
    with open(out_dir / "compare_extractors.md", "w", encoding="utf-8") as handle:
        handle.write(table + "\n")
    print("\nwrote data/eval/compare_extractors.json and .md")


if __name__ == "__main__":
    main()
