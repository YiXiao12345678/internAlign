"""
Text preparation for the DistilBERT posting extractor (pure Python, no model needed).

The model reads a posting as a list of words. Training (annotation/convert_to_bio.py) and
prediction (ner.py) must prepare the text in exactly the same way, so both use this file.

Section markers
  Whether a skill is REQUIRED or PREFERRED depends on the heading above it ("Qualifications",
  "Nice to have", "Bonus"...). A 512-token window often does not contain that heading, so the
  model cannot see it. This file finds the heading of every line and puts a one-word marker
  at the start of EVERY line saying which kind of section the line is in:

      [REQ]    requirements / qualifications / "who you are"
      [PREF]   preferred / nice to have / bonus
      [DUTY]   responsibilities / "what you'll do"
      [ABOUT]  company intro, benefits, legal text, everything else (also the default at the start)

  Markers are extra words. They are always tagged "O" in training and are skipped when
  predictions are mapped back to characters in the posting.
"""
import re

TOKEN_PATTERN = re.compile(r"\w+|[^\w\s]", re.UNICODE)

MARKERS = {
    "required": "[REQ]",
    "preferred": "[PREF]",
    "duties": "[DUTY]",
    "about": "[ABOUT]",
}
MARKER_WORDS = ["[REQ]", "[PREF]", "[DUTY]", "[ABOUT]"]

_QUOTE = "['’]?"

# Checked in this order, so "Preferred Qualifications" is preferred, not required.
_PREFERRED = re.compile(
    r"\b(preferred|nice[- ]to[- ]haves?|bonus|good to have|desirable|even better|"
    r"big differentiators|added plus|extra credit|we" + _QUOTE + r"d love if|we prefer|set you apart|"
    r"qualities that make)\b"
)
_DUTIES = re.compile(
    r"(responsibilit|what you" + _QUOTE + r"?ll (do|work on|achieve|actually do|be doing|learn)|"
    r"what you will (do|be doing)|^you will:?$|^you" + _QUOTE + r"ll be:?$|in this role|day[- ]to[- ]day|"
    r"how you" + _QUOTE + r"?ll make an impact|the impact you will have|what you might do|"
    r"what you could (do|work on)|your impact|your role|core internship|essential (duties|functions)|"
    r"what you will be doing|roles? and responsibilities|about the (role|position|internship|job)|the role|"
    r"^role$|role overview|position overview|job overview)"
)
_REQUIRED = re.compile(
    r"(required|requirements?|minimum|qualifications|what (we" + _QUOTE + r"re|we are) looking for|"
    r"what we look for|what you" + _QUOTE + r"?ll (need|bring)|what you (bring|need)|who you are|about you|"
    r"you have|you may be a good fit|must[- ]have|what it takes|skills you" + _QUOTE + r"ll need|"
    r"skills and experience|what you" + _QUOTE + r"ve got|you are ideal|key criteria|"
    r"what makes you a good fit|non-negotiables|knowledge, skills|your background|eligibility|"
    r"we" + _QUOTE + r"d love to hear from you|we" + _QUOTE + r"re looking for|you might be a strong fit|"
    r"your skills|what you will (bring|need|have)|what we require|^experience:?$)"
)
_ABOUT = re.compile(
    r"(benefits|perks|compensation|salary|\bpay\b|about (us|the company|the team|[a-z0-9 ]{1,25}$)|"
    r"who we are|why (join|intern|you" + _QUOTE + r"ll)|what we offer|equal opportunity|\beeo\b|privacy|"
    r"how to apply|our (values|culture|mission)|diversity|the process|internship details|"
    r"program details|work schedule|additional (information|details)|what to expect|"
    r"export|itar)"
)
# "Nice to have: ..." at the start of one bullet applies to that line only.
_INLINE_PREFERRED = re.compile(
    r"^\W*(preferred|bonus|nice[- ]to[- ]haves?|desirable|good to have)\b[^:]{0,40}:", re.IGNORECASE
)

_BULLET = re.compile(r"^[\s\-\*•·●▪‣◦–—>]+")
_ALNUM = re.compile(r"[A-Za-z0-9]")


def heading_section(line: str):
    """Return the section kind if this line is a heading, otherwise None."""
    plain = _BULLET.sub("", line).strip()
    if not plain:
        return None
    if ":" in plain and plain.split(":", 1)[1].strip():
        return None  # "Nice to have: Rust" is one line of content, not a heading
    words = plain.split()
    bullet = plain != line.strip()
    short = len(words) <= 12 and len(plain) <= 90
    lowered = plain.lower().rstrip(":").strip()
    if bullet:
        # A bullet is a heading only when it is nothing but a "bonus / nice to have" label.
        if len(words) <= 5 and _PREFERRED.search(lowered):
            return "preferred"
        return None
    if not short or plain.endswith("."):
        return None
    if _PREFERRED.search(lowered):
        return "preferred"
    if _DUTIES.search(lowered):
        return "duties"
    if _REQUIRED.search(lowered):
        return "required"
    if _ABOUT.search(lowered):
        return "about"
    return None


def line_sections(text: str):
    """Yield (line_start, line_end, section) for every line of the text."""
    current = "about"
    position = 0
    for line in text.split("\n"):
        start = position
        end = position + len(line)
        position = end + 1
        found = heading_section(line)
        if found is not None:
            current = found
        section = current
        inline = _INLINE_PREFERRED.match(_BULLET.sub("", line))
        if inline and found is None:
            section = "preferred"
        yield start, end, section


def prepare(text: str, markers: bool = True):
    """
    Cut a posting into words, with a section marker at the start of every line.
    Returns (words, offsets): offsets[i] = (start, end) in text, or None for a marker word.
    """
    words = []
    offsets = []
    tokens = []
    for match in TOKEN_PATTERN.finditer(text):
        tokens.append((match.group(), match.start(), match.end()))
    if not markers:
        for token in tokens:
            words.append(token[0])
            offsets.append((token[1], token[2]))
        return words, offsets

    lines = list(line_sections(text))
    line_index = 0
    last_line_marked = -1
    for token, start, end in tokens:
        while line_index + 1 < len(lines) and start > lines[line_index][1]:
            line_index += 1
        line_start, line_end, section = lines[line_index]
        if line_index != last_line_marked and _ALNUM.search(token):
            words.append(MARKERS[section])
            offsets.append(None)
            last_line_marked = line_index
        words.append(token)
        offsets.append((start, end))
    return words, offsets


def is_marker(word: str) -> bool:
    return word in MARKER_WORDS
