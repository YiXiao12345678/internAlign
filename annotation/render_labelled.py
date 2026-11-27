"""
Build annotation/LABELLED_POSTING.txt from a compact list of labeled spans.

Why: the postings are inserted into the output verbatim by this script, so the text can
never contain a typo, and every labeled span is checked to really exist in its posting.

Input  annotation/llm_labels.txt   (written by hand / by Claude, one posting per block)

    === 7                          posting number, 1-based, in Label Studio order
    1|Python                       <label number>|<exact text from the posting>
    8|Qatar @@ applying based in Qatar   optional "@@ context": use the Qatar inside that phrase
    4|Currently pursuing
    @companyre: <regex>            label every regex match as COMPANY (for names that are
                                   also ordinary words, e.g. 'Epic')
    @company: Ramp | Ramp Inc      label EVERY mention of these names (label 7), except
                                   where a mention sits inside another labeled span
    === 116 SKIP near-duplicate    a posting that is skipped on purpose

  Spans are listed in reading order (the script searches forward from the previous span,
  so repeated words land on the right occurrence).

Output annotation/LABELLED_POSTING.txt, each span shown as  <number>**text**  e.g. 1**Python**

Usage (from the project root):
    python annotation/render_labelled.py
"""
import argparse
import json
import re
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent

LABELS = {
    1: "REQUIRED_SKILL",
    2: "PREFERRED_SKILL",
    3: "TECH_STACK",
    4: "EXPERIENCE_LEVEL",
    5: "EDUCATION",
    6: "RESPONSIBILITY",
    7: "COMPANY",
    8: "LOCATION",
}

# One-for-one character swaps, so matching ignores curly quotes and dash variants
# without shifting any character position.
_NORMALIZE = str.maketrans({
    "’": "'", "‘": "'", "“": '"', "”": '"',
    "–": "-", "—": "-", "‑": "-", "‐": "-", "−": "-",
    " ": " ",
})

_EDGE_PUNCTUATION = ",.;:-–— "


def normalize(text):
    return text.translate(_NORMALIZE)


def parse_labels(path):
    entries = {}
    current = None
    with open(path, "r", encoding="utf-8") as file:
        for number, raw in enumerate(file, start=1):
            line = raw.rstrip("\n")
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            if line.startswith("==="):
                parts = line[3:].strip().split(None, 1)
                index = int(parts[0])
                rest = parts[1] if len(parts) > 1 else ""
                current = {"skip": None, "spans": [], "companies": [], "regexes": [], "line": number}
                if rest.upper().startswith("SKIP"):
                    current["skip"] = rest[4:].strip() or "skipped"
                entries[index] = current
                continue
            if current is None:
                raise ValueError(f"line {number}: span before any '=== N' header")
            if line.startswith("@companyre:"):
                current["regexes"].append(line.split(":", 1)[1].strip())
                continue
            if line.startswith("@company"):
                for name in line.split(":", 1)[1].split("|"):
                    name = name.strip()
                    if name:
                        current["companies"].append(name)
                continue
            label, separator, text = line.partition("|")
            if not separator:
                raise ValueError(f"line {number}: expected '<label>|<text>', got {line!r}")
            # Optional "<text> @@ <context>": the span is the first <text> inside <context>.
            span_text, _, context = text.partition(" @@ ")
            current["spans"].append((int(label.strip()), span_text.strip(), number, context.strip()))
    return entries


def find_whole(norm, needle, begin, placed=None):
    """Find `needle` at or after `begin`, never inside a longer word (so 'Go' does not match
    'Google' and 'Java' does not match 'JavaScript'). If `placed` is given, also skip
    occurrences that overlap an existing span."""
    position = norm.find(needle, begin)
    while position >= 0:
        end = position + len(needle)
        before_ok = not (needle[0].isalnum() and position > 0 and norm[position - 1].isalnum())
        after_ok = not (needle[-1].isalnum() and end < len(norm) and norm[end].isalnum())
        free = placed is None or not overlaps(position, end, placed)
        if before_ok and after_ok and free:
            return position
        position = norm.find(needle, position + 1)
    return -1


def overlaps(start, end, spans):
    for other in spans:
        if start < other["end"] and other["start"] < end:
            return True
    return False


def place_spans(text, entry, problems, index):
    """Return the located spans for one posting, sorted by position."""
    norm = normalize(text)
    placed = []
    cursor = 0
    for label, span_text, line_number, context in entry["spans"]:
        where = f"posting {index}, labels line {line_number}"
        if label not in LABELS:
            problems.append(f"{where}: unknown label {label}")
            continue
        needle = normalize(span_text)
        if not needle:
            continue
        if "\n" in needle:
            problems.append(f"{where}: span crosses a line break: {span_text[:50]!r}")
            continue
        if context:
            context_norm = normalize(context)
            context_start = norm.find(context_norm, cursor)
            inner = context_norm.find(needle)
            if context_start < 0 or inner < 0:
                problems.append(f"{where}: context not found: {context[:60]!r}")
                continue
            start = context_start + inner
        else:
            start = find_whole(norm, needle, cursor, placed)
        if start < 0:
            # Out of order: take the first whole-word occurrence that is still free.
            position = find_whole(norm, needle, 0, placed)
            if position < 0:
                problems.append(f"{where}: NOT FOUND in the posting: {span_text[:70]!r}")
                continue
            problems.append(f"{where}: out of reading order (placed anyway): {span_text[:50]!r}")
            start = position
        end = start + len(needle)
        if overlaps(start, end, placed):
            problems.append(f"{where}: overlaps another span: {span_text[:50]!r}")
            continue
        starts_like_dotnet = text[start] == "." and end - start > 1 and text[start + 1].isalnum()
        if (text[start] in _EDGE_PUNCTUATION and not starts_like_dotnet) or text[end - 1] in _EDGE_PUNCTUATION:
            problems.append(f"{where}: span starts/ends with punctuation or space: {span_text[:50]!r}")
        placed.append({"start": start, "end": end, "label": label})
        cursor = end

    for name in entry["companies"]:
        # Not inside a longer word, an email address or a web address (careers@perpay.com).
        pattern = re.compile(
            r"(?<![A-Za-z0-9@/.])" + re.escape(normalize(name))
            + r"(?![A-Za-z0-9])(?!\.(?:com|io|ai|org|net|co)\b)"
        )
        found = 0
        for match in pattern.finditer(norm):
            if overlaps(match.start(), match.end(), placed):
                continue
            placed.append({"start": match.start(), "end": match.end(), "label": 7})
            found += 1
        if found == 0:
            problems.append(f"posting {index}: company name {name!r} not found outside other spans")
    for expression in entry["regexes"]:
        found = 0
        for match in re.finditer(expression, norm):
            if overlaps(match.start(), match.end(), placed):
                continue
            placed.append({"start": match.start(), "end": match.end(), "label": 7})
            found += 1
        if found == 0:
            problems.append(f"posting {index}: company pattern {expression!r} matched nothing")
    placed.sort(key=_by_start)
    return placed


def _by_start(span):
    return span["start"]


def mark(text, spans):
    """Insert <number>**...** around each span; show original asterisks as fullwidth."""
    pieces = []
    cursor = 0
    for span in spans:
        pieces.append(text[cursor:span["start"]].replace("**", "＊＊"))
        inner = text[span["start"]:span["end"]].replace("**", "＊＊")
        pieces.append(f"{span['label']}**{inner}**")
        cursor = span["end"]
    pieces.append(text[cursor:].replace("**", "＊＊"))
    return "".join(pieces)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--labels", default=str(HERE / "llm_labels.txt"))
    parser.add_argument("--tasks", default=str(HERE / "import_yuji.json"))
    parser.add_argument("--out", default=str(HERE / "LABELLED_POSTING.txt"))
    args = parser.parse_args()

    tasks = []
    for item in json.load(open(args.tasks, encoding="utf-8")):
        tasks.append(item["data"])
    entries = parse_labels(args.labels)

    problems = []
    blocks = []
    totals = Counter()
    labelled = 0
    skipped = 0
    for index in sorted(entries):
        entry = entries[index]
        if index < 1 or index > len(tasks):
            problems.append(f"posting {index}: no such task (1..{len(tasks)})")
            continue
        task = tasks[index - 1]
        header = (
            f"TASK {index} of {len(tasks)}  |  {task['company']}  |  {task['title']}  |  "
            f"{task['location']}  |  split: {task['split']}\n"
            f"posting_id: {task['posting_id']}"
        )
        rule = "=" * 100
        if entry["skip"] is not None:
            skipped += 1
            blocks.append(f"{rule}\n{header}\nSKIPPED: {entry['skip']}\n")
            continue
        spans = place_spans(task["text"], entry, problems, index)
        per_label = Counter()
        for span in spans:
            per_label[span["label"]] += 1
            totals[span["label"]] += 1
        counts = "  ".join(f"{n}:{per_label[n]}" for n in sorted(per_label)) or "no spans"
        labelled += 1
        blocks.append(
            f"{rule}\n{header}\nspans: {len(spans)}   ({counts})\n{'-' * 100}\n"
            f"{mark(task['text'], spans)}\n"
        )

    legend = (
        "LABELLED POSTINGS (labels written by Claude following annotation/LABELING_GUIDE.txt)\n"
        "Each highlighted span looks like  <number>**text**   for example  1**Python**\n"
        "  1 = REQUIRED_SKILL   2 = PREFERRED_SKILL   3 = TECH_STACK   4 = EXPERIENCE_LEVEL\n"
        "  5 = EDUCATION        6 = RESPONSIBILITY    7 = COMPANY      8 = LOCATION\n"
        "Anything NOT inside <number>**...** is unlabeled. Asterisks that were already in a posting\n"
        "are shown as fullwidth ＊＊ so they are not mistaken for markers.\n"
        f"Postings labelled: {labelled}   skipped on purpose: {skipped}\n"
    )
    Path(args.out).write_text(legend + "\n" + "\n".join(blocks), encoding="utf-8")

    print(f"postings labelled: {labelled} | skipped: {skipped} | spans: {sum(totals.values())}")
    print("by label: " + "  ".join(f"{n}={LABELS[n]}:{totals[n]}" for n in sorted(totals)))
    if problems:
        print(f"\n{len(problems)} problem(s):")
        for problem in problems:
            print("  -", problem)
    else:
        print("no problems found")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
