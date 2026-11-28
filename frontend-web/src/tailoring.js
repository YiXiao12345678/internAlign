export const UNSAFE_TAILORING_MESSAGE =
  "No safe resume suggestion generated because this answer does not confirm substantial experience.";

const NEGATIVE_ANSWER_RE = /\b(?:i\s+)?(?:have\s+(?:not|no)|have\s+basic\s+exposure\s+to|(?:have\s+)?not\s+used|(?:have\s+)?no\s+experience|not\s+used\s+it\s+in\s+a\s+major\s+project)\b/i;

export function isSafeTailoringAnswer(answer = "") {
  return !NEGATIVE_ANSWER_RE.test(answer.trim());
}

export function canShowTailoring(analysis) {
  return analysis?.engine === "rag";
}

export function tailoringPresentation(suggestion) {
  const safe = suggestion.safe !== false && isSafeTailoringAnswer(suggestion.answer);
  return {
    ...suggestion,
    safe,
    suggested_text: safe ? suggestion.suggested_text : UNSAFE_TAILORING_MESSAGE,
    accepted: safe && Boolean(suggestion.accepted),
  };
}
