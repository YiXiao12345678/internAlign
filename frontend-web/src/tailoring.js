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

// ---------------------------------------------------------------------------------------------
// AI (RAG) is the main engine. These helpers decide when to fall back to the rule-based one and how
// to combine the AI's tailoring suggestions with what the student already saved.

/** True when a failed AI request should quietly fall back to rule-based (anything but "signed out"). */
export function shouldFallBackToRules(error) {
  return error?.status !== 401;
}

export const AI_ANALYSIS_FALLBACK_NOTICE =
  "AI analysis is unavailable right now, so we switched to rule-based analysis. Choose AI (RAG) to try again.";
export const AI_TAILORING_FALLBACK_NOTICE =
  "AI suggestions are unavailable right now, so these drafts are rule-based rewrites of your answers.";

/** The saved answers that still need an AI suggestion: safe, and not already saved or edited by the student. */
export function answersNeedingAi(ruleSuggestions = []) {
  return ruleSuggestions
    .filter((item) => item.safe !== false && !item.updated_at)
    .map((item) => ({ requirement: item.requirement, answer: item.answer }));
}

/**
 * ruleSuggestions: GET /tailoring/{id} (one per saved answer, with the student's saved edits).
 * ragResult: POST /rag/tailoring/{id} response, or null when the AI could not be used.
 * A text the student saved always wins; otherwise the AI bullet; otherwise the rule-based bullet.
 */
export function mergeSuggestions(ruleSuggestions = [], ragResult = null) {
  const byRequirement = new Map();
  for (const entry of ragResult?.suggestions || []) byRequirement.set(entry.requirement, entry);
  return ruleSuggestions.map((item) => {
    const ai = byRequirement.get(item.requirement);
    const saved = Boolean(item.updated_at);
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

/** One sentence for the analysis panel: which models produced this AI result. */
export function pipelineSummary(analysis) {
  if (analysis?.engine !== "rag") return "";
  const pipeline = analysis.pipeline;
  if (pipeline?.name === "structured") {
    const fixes = pipeline.judge?.relabelled || 0;
    const checked = pipeline.judge?.status === "checked"
      ? `${pipeline.judge_model} checked it${fixes ? ` (${fixes} required/preferred correction${fixes === 1 ? "" : "s"})` : ""}`
      : `${pipeline.judge_model} could not check it`;
    return `The fine-tuned RoBERTa read the posting, ${checked}, and ${pipeline.rag_model} compared it with your resume.`;
  }
  const reason = pipeline?.fallback_reason ? " The fine-tuned extractor was unavailable." : "";
  return `${analysis.model} read the whole posting.${reason}`;
}
