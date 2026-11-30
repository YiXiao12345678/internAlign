"""
Run the fine-tuned DistilBERT extractor on a posting.

    from internalign_rag.ner import NerModel
    model = NerModel("models/distilbert-ner")
    for entity in model.extract(posting_text, min_score=0.5):
        print(entity["label"], entity["text"], entity["score"])

Each entity is {"label", "text", "start", "end", "score"}; start/end are character positions
in the posting text, and score is the model's average confidence over the span's words.

Prediction repeats what training did (this is why the generic Hugging Face "pipeline" gives
broken pieces like "Ku" + "##bernetes"):
  1. cut the text into words and add the section markers (ner_text.prepare),
  2. cut long postings into overlapping 512-sub-word windows,
  3. read the model's answer only at the FIRST sub-word of each word,
  4. join B-/I- tags of neighbouring words into spans.
"""
from __future__ import annotations

try:  # works inside the package and when this file is uploaded next to ner_text.py (Colab)
    from . import ner_text
except ImportError:  # pragma: no cover
    import ner_text

MAX_LEN = 512
STRIDE = 128

# Responsibilities are whole bullets, but the model often stops early or splits them.
# If at least SNAP_FRACTION of a bullet's words were tagged RESPONSIBILITY (and it has at least
# SNAP_MIN_WORDS words), the whole bullet becomes one RESPONSIBILITY span. A long line (a
# paragraph, more than SNAP_MAX_LINE_WORDS words) is handled one sentence at a time, so a single
# duty inside a paragraph never stretches over the whole paragraph. The numbers were chosen on the
# validation split of run 2 (validation F1 0.563 -> 0.627, test 0.556 -> 0.602).
SNAP_FRACTION = 0.3
SNAP_MIN_WORDS = 3
SNAP_MAX_LINE_WORDS = 50


def _sentence_groups(words, begin, end, max_words):
    """Content-word positions of one line, split into sentences when the line is long."""
    content = []
    for index in range(begin, end):
        if any_alnum(words[index]):
            content.append(index)
    if len(content) <= max_words:
        return [content]
    groups = []
    current = []
    for index in range(begin, end):
        word = words[index]
        if any_alnum(word):
            current.append(index)
            continue
        if word in (".", "!", "?") and current:
            following = ""
            for look in range(index + 1, end):
                if any_alnum(words[look]):
                    following = words[look]
                    break
            before = words[current[-1]]
            if following[:1].isupper() and len(before) > 1:  # "B.S. in" is not a sentence end
                groups.append(current)
                current = []
    if current:
        groups.append(current)
    return groups


def snap_responsibility_lines(words, tags, scores, fraction=SNAP_FRACTION, min_words=SNAP_MIN_WORDS,
                              max_line_words=SNAP_MAX_LINE_WORDS):
    """Return new (tags, scores) with mostly-responsibility bullets turned into one whole-bullet span.
    Lines are the stretches between section markers, so this only works for models trained with them."""
    tags = list(tags)
    scores = list(scores)
    starts = []
    for index, word in enumerate(words):
        if ner_text.is_marker(word):
            starts.append(index)
    starts.append(len(words))
    for position in range(len(starts) - 1):
        begin = starts[position] + 1
        end = starts[position + 1]
        for group in _sentence_groups(words, begin, end, max_line_words):
            if len(group) < min_words:
                continue
            duty = []
            for index in group:
                if tags[index].endswith("RESPONSIBILITY"):
                    duty.append(index)
            if len(duty) / len(group) < fraction:
                continue
            total = 0.0
            for index in duty:
                total += scores[index]
            group_score = total / len(duty)
            first = group[0]
            last = group[-1]
            for index in range(first, last + 1):
                tags[index] = "O"
            tags[first] = "B-RESPONSIBILITY"
            scores[first] = group_score
            for index in range(first + 1, last + 1):
                tags[index] = "I-RESPONSIBILITY"
                scores[index] = group_score
    return tags, scores


def any_alnum(word: str) -> bool:
    for char in word:
        if char.isalnum():
            return True
    return False


def decode_spans(tags: list[str], scores: list[float], offsets: list, text: str) -> list[dict]:
    """
    Join word tags into entities. `offsets[i]` is (start, end) or None for a marker word.
    An I- tag after "O" or after a different label starts a new entity.
    """
    entities = []
    current = None
    for tag, score, offset in zip(tags, scores, offsets):
        if offset is None:  # a section marker: never part of an entity
            if current is not None:
                entities.append(current)
                current = None
            continue
        if tag == "O":
            if current is not None:
                entities.append(current)
                current = None
            continue
        prefix, label = tag.split("-", 1)
        if prefix == "B" or current is None or current["label"] != label:
            if current is not None:
                entities.append(current)
            current = {"label": label, "start": offset[0], "end": offset[1], "scores": [score]}
        else:
            current["end"] = offset[1]
            current["scores"].append(score)
    if current is not None:
        entities.append(current)

    results = []
    for entity in entities:
        total = 0.0
        for value in entity["scores"]:
            total += value
        results.append({
            "label": entity["label"],
            "text": text[entity["start"]:entity["end"]],
            "start": entity["start"],
            "end": entity["end"],
            "score": round(total / len(entity["scores"]), 4),
        })
    return results


class NerModel:
    def __init__(self, model_dir: str, device: str | None = None):
        import torch
        from transformers import AutoConfig, AutoModelForTokenClassification, AutoTokenizer

        self._torch = torch
        # RoBERTa-style tokenizers need add_prefix_space=True when text is given as a list of words.
        options = {}
        if AutoConfig.from_pretrained(model_dir).model_type in ("roberta", "xlm-roberta", "deberta", "deberta-v2"):
            options["add_prefix_space"] = True
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir, **options)
        self.model = AutoModelForTokenClassification.from_pretrained(model_dir)
        self.model.eval()
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.model.to(device)
        self.id2label = {}
        for key, value in self.model.config.id2label.items():
            self.id2label[int(key)] = value
        # A model trained without markers must be fed text without markers.
        vocabulary = self.tokenizer.get_vocab()
        self.uses_markers = ner_text.MARKER_WORDS[0] in vocabulary

    def word_tags(self, words: list[str]) -> tuple[list[str], list[float]]:
        """Tag and confidence for every word (first sub-word of each word)."""
        torch = self._torch
        encoded = self.tokenizer(
            words,
            is_split_into_words=True,
            truncation=True,
            max_length=MAX_LEN,
            stride=STRIDE,
            return_overflowing_tokens=True,
            padding=True,
            return_tensors="pt",
        )
        with torch.no_grad():
            logits = self.model(
                input_ids=encoded["input_ids"].to(self.device),
                attention_mask=encoded["attention_mask"].to(self.device),
            ).logits
        probabilities = torch.softmax(logits, dim=-1).cpu()

        tags = [None] * len(words)
        scores = [0.0] * len(words)
        for window in range(probabilities.shape[0]):
            previous = None
            for position, word_id in enumerate(encoded.word_ids(batch_index=window)):
                if word_id is None or word_id == previous:
                    previous = word_id
                    continue
                previous = word_id
                if tags[word_id] is None:  # the first window that covers a word decides
                    best = int(probabilities[window, position].argmax())
                    tags[word_id] = self.id2label[best]
                    scores[word_id] = float(probabilities[window, position, best])
        for index in range(len(tags)):
            if tags[index] is None:
                tags[index] = "O"
        return tags, scores

    def extract(self, text: str, min_score: float = 0.0, snap_lines: bool = True) -> list[dict]:
        """
        Entities found in a posting, dropping any whose confidence is below min_score.
        snap_lines=True turns mostly-responsibility lines into whole-line spans (needs a model
        trained with section markers; ignored otherwise).
        """
        words, offsets = ner_text.prepare(text, markers=self.uses_markers)
        if not words:
            return []
        tags, scores = self.word_tags(words)
        if snap_lines and self.uses_markers:
            tags, scores = snap_responsibility_lines(words, tags, scores)
        entities = decode_spans(tags, scores, offsets, text)
        kept = []
        for entity in entities:
            if entity["score"] >= min_score:
                kept.append(entity)
        return kept
