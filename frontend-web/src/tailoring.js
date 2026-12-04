export const UNSAFE_TAILORING_MESSAGE =
  "No safe resume suggestion generated because this answer does not confirm substantial experience.";

const NEGATIVE_ANSWER_RE = new RegExp([
  "^\\s*(?:no|nope|nah|none|never|not(?!\\s+only))(?![\\w-])",
  "\\bhaven['’]?t\\b|\\bhave\\s+(?:not(?!\\s+only)|no|never)\\b",
  "\\b(?:don['’]?t|do\\s+not|didn['’]?t|did\\s+not)\\s+(?:have|know|use|used|work|worked)\\b(?!\\s+to\\b)",
  "\\bnever\\s+(?:really\\s+|actually\\s+)?(?:used|worked|tried|done|built|learned|learnt|touched|had)\\b",
  "\\bnot\\s+(?:really\\s+)?(?:used|familiar|experienced)\\b",
  "\\bno\\s+(?:[\\w-]+\\s+){0,3}experience\\b",
  "\\bhave\\s+basic\\s+exposure\\s+to\\b",
].join("|"), "i");

// Checks that an answer confirms real experience
export function isSafeTailoringAnswer(answer = "") {
  return !NEGATIVE_ANSWER_RE.test(answer.trim());
}

// Allows tailoring only for AI analyses
export function canShowTailoring(analysis) {
  return analysis?.engine === "rag";
}

// Hides drafts for answers that do not confirm experience
export function tailoringPresentation(suggestion) {
  const safe = suggestion.safe !== false && isSafeTailoringAnswer(suggestion.answer);
  return {
    ...suggestion,
    safe,
    suggested_text: safe ? suggestion.suggested_text : UNSAFE_TAILORING_MESSAGE,
    accepted: safe && Boolean(suggestion.accepted),
  };
}

// Says whether a failed AI request should fall back to rules
export function shouldFallBackToRules(error) {
  return error?.status !== 401;
}

export const AI_ANALYSIS_FALLBACK_NOTICE =
  "AI analysis is unavailable right now, so we switched to rule-based analysis. Choose AI analysis to try again.";
export const AI_TAILORING_FALLBACK_NOTICE =
  "AI suggestions are unavailable right now, so these drafts are rule-based rewrites of your answers.";

// Lists the saved answers that still need an AI bullet
export function answersNeedingAi(ruleSuggestions = []) {
  return ruleSuggestions
    .filter((item) => item.safe !== false && !item.updated_at)
    .map((item) => ({ requirement: item.requirement, answer: item.answer }));
}

// Combines AI, saved and rule-based suggestions
export function mergeSuggestions(ruleSuggestions = [], ragResult = null) {
  const byRequirement = new Map();
  for (const entry of ragResult?.suggestions || []) byRequirement.set(entry.requirement, entry);
  return ruleSuggestions.map((item) => {
    const ai = byRequirement.get(item.requirement);
    const saved = Boolean(item.updated_at);
    if (!saved && ai?.status === "no_safe_suggestion" && ai.reason === UNSAFE_TAILORING_MESSAGE) {
      return { ...item, safe: false, accepted: false, suggested_text: UNSAFE_TAILORING_MESSAGE, source: "rag", original: null, reason: "" };
    }
    if (saved || !ai || ai.status !== "suggested" || !ai.suggested) {
      return { ...item, source: saved ? "saved" : "rules", original: ai?.original ?? null, reason: ai?.reason ?? "" };
    }
    return {
      ...item,
      suggested_text: `- ${ai.suggested}`,
      source: ai.source === "answer" ? "answer" : "rag",
      original: ai.original ?? null,
      reason: ai.reason || "",
    };
  });
}

export const AI_BACKUP_NOTICE =
  "Our fine-tuned model is unavailable right now, so a backup AI model read this posting.";

// Returns a message when the AI result came from the backup model
export function backupNotice(analysis) {
  if (analysis?.engine !== "rag" || !analysis.pipeline?.fallback_reason) return "";
  return AI_BACKUP_NOTICE;
}
