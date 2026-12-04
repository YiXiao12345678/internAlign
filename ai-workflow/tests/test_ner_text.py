import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from internalign_rag import ner, ner_text


# Returns the section markers found in a word list
def markers_of(words):
    found = []
    for word in words:
        if ner_text.is_marker(word):
            found.append(word)
    return found


# Tests that heading kinds
def test_heading_kinds():
    assert ner_text.heading_section("Qualifications") == "required"
    assert ner_text.heading_section("What we're looking for:") == "required"
    assert ner_text.heading_section("Preferred Qualifications") == "preferred"
    assert ner_text.heading_section("Nice to Have (Not Required)") == "preferred"
    assert ner_text.heading_section("- Bonus Points") == "preferred"
    assert ner_text.heading_section("Responsibilities:") == "duties"
    assert ner_text.heading_section("What you'll do at Acme") == "duties"
    assert ner_text.heading_section("What You'll Bring") == "required"
    assert ner_text.heading_section("WHAT YOU’LL BRING") == "required"
    assert ner_text.heading_section("What you will bring") == "required"
    assert ner_text.heading_section("We prefer:") == "preferred"
    assert ner_text.heading_section("Benefits") == "about"
    assert ner_text.heading_section("We are looking for students who like Python.") is None
    assert ner_text.heading_section("- Experience with Python and SQL") is None


# Tests that every line gets the section of its heading
def test_every_line_gets_the_section_of_its_heading():
    text = "Acme builds robots.\n\nQualifications\n- Python\n- SQL\n\nNice to have\n- Kubernetes\n"
    words, offsets = ner_text.prepare(text)
    assert markers_of(words) == ["[ABOUT]", "[REQ]", "[REQ]", "[REQ]", "[PREF]", "[PREF]"]
    index = words.index("Kubernetes")
    assert words[index - 1] == "[PREF]"
    for word, offset in zip(words, offsets):
        if offset is None:
            assert ner_text.is_marker(word)
        else:
            assert text[offset[0]:offset[1]] == word


# Tests that inline preferred applies to that line only
def test_inline_preferred_applies_to_that_line_only():
    text = "Requirements\n- Python\n- Nice to have: Rust\n- SQL\n"
    words, _ = ner_text.prepare(text)
    assert markers_of(words) == ["[REQ]", "[REQ]", "[PREF]", "[REQ]"]


# Tests that markers can be turned off
def test_markers_can_be_turned_off():
    words, offsets = ner_text.prepare("Qualifications\n- Python\n", markers=False)
    assert markers_of(words) == []
    assert None not in offsets


# Tests that decode spans joins words and skips markers
def test_decode_spans_joins_words_and_skips_markers():
    text = "[x] Python and C++ required"
    words, offsets = ner_text.prepare("Python and C++ required", markers=True)
    tags = []
    for word in words:
        tags.append("O")
    tags[1] = "B-REQUIRED_SKILL"
    tags[3] = "B-REQUIRED_SKILL"
    tags[4] = "I-REQUIRED_SKILL"
    tags[5] = "I-REQUIRED_SKILL"
    scores = []
    for word in words:
        scores.append(0.9)
    text = "Python and C++ required"
    entities = ner.decode_spans(tags, scores, offsets, text)
    assert [e["text"] for e in entities] == ["Python", "C++"]
    assert entities[1]["start"] == 11 and entities[1]["end"] == 14
    assert entities[0]["score"] == 0.9


# Tests that decode spans i tag without b starts an entity and label change splits
def test_decode_spans_i_tag_without_b_starts_an_entity_and_label_change_splits():
    text = "Go Rust"
    offsets = [(0, 2), (3, 7)]
    entities = ner.decode_spans(["I-TECH_STACK", "I-REQUIRED_SKILL"], [0.8, 0.6], offsets, text)
    assert [(e["label"], e["text"]) for e in entities] == [("TECH_STACK", "Go"), ("REQUIRED_SKILL", "Rust")]


# Tests that snap turns a mostly responsibility line into one span
def test_snap_turns_a_mostly_responsibility_line_into_one_span():
    words = ["[DUTY]", "-", "Build", "and", "test", "software", "for", "robots", "[DUTY]", "-", "Python"]
    tags = ["O", "O", "B-RESPONSIBILITY", "I-RESPONSIBILITY", "O", "O", "I-RESPONSIBILITY", "O",
            "O", "O", "B-REQUIRED_SKILL"]
    scores = [0.9] * len(words)
    new_tags, new_scores = ner.snap_responsibility_lines(words, tags, scores)
    assert new_tags[:8] == ["O", "O", "B-RESPONSIBILITY", "I-RESPONSIBILITY", "I-RESPONSIBILITY",
                            "I-RESPONSIBILITY", "I-RESPONSIBILITY", "I-RESPONSIBILITY"]
    assert new_tags[8:] == ["O", "O", "B-REQUIRED_SKILL"]


# Tests that snap leaves short or unrelated lines alone
def test_snap_leaves_short_or_unrelated_lines_alone():
    words = ["[REQ]", "Python", "and", "[REQ]", "Go"]
    tags = ["O", "B-REQUIRED_SKILL", "O", "O", "B-REQUIRED_SKILL"]
    new_tags, _ = ner.snap_responsibility_lines(words, tags, [0.9] * 5)
    assert new_tags == tags


# Tests that snap in a long paragraph only covers the duty sentence
def test_snap_in_a_long_paragraph_only_covers_the_duty_sentence():
    filler = "Our team likes " + " ".join(["games"] * 60) + " ."
    duty = "You will build and test software ."
    words = ["[DUTY]"] + filler.split() + duty.split()
    tags = []
    for word in words:
        tags.append("O")
    start = words.index("You")
    tags[start + 2] = "B-RESPONSIBILITY"
    tags[start + 3] = "I-RESPONSIBILITY"
    new_tags, _ = ner.snap_responsibility_lines(words, tags, [0.9] * len(words))
    covered = []
    for index, tag in enumerate(new_tags):
        if tag.endswith("RESPONSIBILITY"):
            covered.append(words[index])
    assert covered[0] == "You" and covered[-1] == "software"
    assert "games" not in covered
