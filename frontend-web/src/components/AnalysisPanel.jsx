import { useEffect, useState } from "react";
import { Download, ExternalLink } from "lucide-react";
import { prettyCompany, STATUS } from "../utils";
import { api } from "../api";
import {
  AI_TAILORING_FALLBACK_NOTICE, answersNeedingAi, canShowTailoring, mergeSuggestions, pipelineSummary,
  tailoringPresentation,
} from "../tailoring";

const QUESTION_PREVIEW = 4;

function evidenceText(req) {
  if (req.status === "Supported") {
    const line = req.resume_evidence[0] || "";
    const where = req.evidence_type === "demonstrated" ? "Shown in your experience or projects" : "Listed in your skills";
    return { quote: line.length > 150 ? `${line.slice(0, 147)}…` : line, note: where };
  }
  if (req.status === "Partially supported") {
    return { note: `Your resume mentions ${req.related_skill}, a related skill, but not ${req.display_name}.` };
  }
  return { note: "No evidence found in your resume." };
}

function RequirementRow({ req }) {
  const status = STATUS[req.status];
  const { quote, note } = evidenceText(req);
  return (
    <div className="requirement">
      <div className={`requirement-icon ${status.tone}`}>{status.icon}</div>
      <div>
        <strong>{req.display_name}</strong>
        <p>{note}</p>
        {quote && <p className="evidence-quote">{quote}</p>}
      </div>
      <span className={`status-label ${status.tone}`}>{status.label}</span>
    </div>
  );
}

function EngineToggle({ engine, onChange }) {
  if (!onChange) return null;
  return (
    <div className="engine-toggle" role="group" aria-label="Analysis method">
      <button type="button" className={engine === "rules" ? "active" : ""} onClick={() => onChange("rules")}>
        Rule-based
      </button>
      <button type="button" className={engine === "rag" ? "active" : ""} onClick={() => onChange("rag")}>
        AI (RAG)
      </button>
    </div>
  );
}

export default function AnalysisPanel({ analysis, loading, error, notice, engine = "rules", onEngineChange }) {
  const [showAllQuestions, setShowAllQuestions] = useState(false);
  const [answers, setAnswers] = useState({});
  const [savingRequirement, setSavingRequirement] = useState("");
  const [answerMessage, setAnswerMessage] = useState("");
  const [answerError, setAnswerError] = useState("");
  const [tailoring, setTailoring] = useState([]);
  const [tailoringError, setTailoringError] = useState("");
  const [tailoringNotice, setTailoringNotice] = useState("");
  const [savingEdit, setSavingEdit] = useState("");
  const [downloading, setDownloading] = useState(false);
  const toggle = <EngineToggle engine={engine} onChange={onEngineChange} />;

  // The saved answers and edits come from /tailoring; the AI writes the bullets for answers the student has
  // not edited yet (POST /rag/tailoring). If the AI cannot be used, the rule-based drafts stay.
  async function loadTailoring(isCancelled = () => false) {
    if (analysis?.engine !== "rag") {
      setTailoring([]);
      setTailoringError("");
      setTailoringNotice("");
      return;
    }
    try {
      const rules = await api(`/tailoring/${encodeURIComponent(analysis.posting_id)}`);
      const base = rules.suggestions || [];
      const pending = answersNeedingAi(base);
      let ai = null;
      let notice = "";
      if (pending.length) {
        try {
          ai = await api(`/rag/tailoring/${encodeURIComponent(analysis.posting_id)}`, {
            method: "POST",
            json: { answers: pending },
          });
        } catch {
          notice = AI_TAILORING_FALLBACK_NOTICE;
        }
      }
      if (isCancelled()) return;
      setTailoring(mergeSuggestions(base, ai).map(tailoringPresentation));
      setTailoringNotice(notice);
      setTailoringError("");
    } catch (err) {
      if (!isCancelled()) setTailoringError(err.message);
    }
  }

  useEffect(() => {
    if (!analysis?.posting_id) return undefined;
    let cancelled = false;
    async function loadAnswers() {
      setAnswerMessage("");
      setAnswerError("");
      try {
        const result = await api(`/clarifications/${encodeURIComponent(analysis.posting_id)}`);
        if (cancelled) return;
        const saved = {};
        for (const item of result.answers || []) saved[item.requirement] = item.answer;
        setAnswers(saved);
      } catch (err) {
        if (!cancelled) setAnswerError(err.message);
      }
      await loadTailoring(() => cancelled);
    }
    loadAnswers();
    return () => {
      cancelled = true;
    };
  }, [analysis?.posting_id, analysis?.engine]); // eslint-disable-line react-hooks/exhaustive-deps

  function updateSuggestion(requirement, value) {
    setTailoring((current) => current.map((item) => (
      item.requirement === requirement ? { ...item, suggested_text: value } : item
    )));
  }

  async function saveSuggestion(suggestion, accepted) {
    setSavingEdit(suggestion.requirement);
    setTailoringError("");
    try {
      const saved = await api(`/tailoring/${encodeURIComponent(analysis.posting_id)}`, {
        method: "POST",
        json: {
          requirement: suggestion.requirement,
          text: suggestion.suggested_text,
          accepted,
        },
      });
      setTailoring((current) => current.map((item) => (
        item.requirement === suggestion.requirement ? { ...item, accepted: saved.accepted } : item
      )));
    } catch (err) {
      setTailoringError(err.message);
    } finally {
      setSavingEdit("");
    }
  }

  async function downloadDocx() {
    setDownloading(true);
    setTailoringError("");
    try {
      const blob = await api(`/tailoring/${encodeURIComponent(analysis.posting_id)}/export.docx`, { responseType: "blob" });
      const url = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url;
      link.download = "tailored-resume.docx";
      link.click();
      URL.revokeObjectURL(url);
    } catch (err) {
      setTailoringError(err.message);
    } finally {
      setDownloading(false);
    }
  }

  function updateAnswer(requirement, value) {
    setAnswers((current) => ({ ...current, [requirement]: value }));
    setAnswerMessage("");
    setAnswerError("");
  }

  async function saveAnswer(question) {
    const answer = (answers[question.requirement] || "").trim();
    if (!answer) {
      setAnswerError("Please enter an answer before saving.");
      return;
    }
    setSavingRequirement(question.requirement);
    setAnswerMessage("");
    setAnswerError("");
    try {
      await api(`/clarifications/${encodeURIComponent(analysis.posting_id)}`, {
        method: "POST",
        json: { requirement: question.requirement, answer },
      });
      setAnswerMessage("Your answer was saved.");
      loadTailoring(); // the AI drafts a resume bullet from the new answer
    } catch (err) {
      setAnswerError(err.message);
    } finally {
      setSavingRequirement("");
    }
  }

  if (loading) {
    return (
      <>
        {toggle}
        <div className="panel-state">
          {engine === "rag" ? "Retrieving the posting and asking the language model… this can take a little while." : "Analyzing this posting…"}
        </div>
      </>
    );
  }
  if (error) {
    return (
      <>
        {toggle}
        <div className="banner banner-error">{error}</div>
      </>
    );
  }
  if (!analysis) return <div className="panel-state">Choose a job to see how your resume lines up.</div>;

  const { score, requirements, summary, clarification_questions: questions } = analysis;
  const required = requirements.filter((r) => r.importance === "required");
  const preferred = requirements.filter((r) => r.importance === "preferred");
  const visibleQuestions = showAllQuestions ? questions : questions.slice(0, QUESTION_PREVIEW);

  return (
    <>
      {toggle}
      {notice && <div className="banner banner-warning" role="status">{notice}</div>}
      <div className="section-heading">
        <div>
          <span className="section-kicker">ANALYSIS</span>
          <h2>
            {prettyCompany(analysis.company)} · {analysis.title}
          </h2>
        </div>
        {analysis.job_url && (
          <a className="text-button" href={analysis.job_url} target="_blank" rel="noopener noreferrer">
            View posting <ExternalLink size={15} />
          </a>
        )}
      </div>

      <div className="analysis-layout">
        <div className="score-panel">
          <div
            className="score-ring"
            style={{ background: `conic-gradient(#7659d8 ${score ?? 0}%, #e5e1f6 0)` }}
          >
            <div>
              <strong>{score ?? "—"}</strong>
              {score != null && <span>/ 100</span>}
            </div>
          </div>
          <h3>{analysis.score_label}</h3>
          <p className="engine-note">Analysis mode: {analysis.engine === "rag" ? "AI (RAG)" : "Rule-based"}.</p>
          {analysis.engine === "rag" && (
            <p className="engine-note">
              {pipelineSummary(analysis)}
              {analysis.unverified_quotes_removed > 0 &&
                ` ${analysis.unverified_quotes_removed} quote(s) not found in your resume were discarded.`}
            </p>
          )}
          {analysis.note ? (
            <p>{analysis.note}</p>
          ) : (
            <p>
              {summary.Supported} supported · {summary["Partially supported"]} partial ·{" "}
              {summary["Not found"]} missing
            </p>
          )}
        </div>

        <div className="requirements-panel">
          {required.length > 0 && (
            <>
              <h3>Required skills</h3>
              {required.map((req) => (
                <RequirementRow req={req} key={req.requirement} />
              ))}
            </>
          )}
          {preferred.length > 0 && (
            <>
              <h3 className="group-title">Nice to have</h3>
              {preferred.map((req) => (
                <RequirementRow req={req} key={req.requirement} />
              ))}
            </>
          )}
        </div>
      </div>

      {questions.length > 0 && (
        <div className="questions">
          <h3>Questions to answer before tailoring</h3>
          <p className="questions-hint">
            Nothing is added to your resume unless you confirm it. Answering these will let us suggest edits
            that are true to your experience.
          </p>
          <ul>
            {visibleQuestions.map((q) => {
              const saving = savingRequirement === q.requirement;
              return (
                <li key={`${q.requirement}-${q.kind}`} className="clarification-item">
                  <span>{q.question}</span>
                  <textarea
                    rows="3"
                    maxLength="2000"
                    placeholder="Describe your experience, project, or coursework…"
                    value={answers[q.requirement] || ""}
                    onChange={(event) => updateAnswer(q.requirement, event.target.value)}
                    aria-label={`Answer for ${q.requirement}`}
                  />
                  <div className="clarification-actions">
                    <button className="secondary-button" type="button" onClick={() => saveAnswer(q)} disabled={saving}>
                      {saving ? "Saving…" : "Save answer"}
                    </button>
                    {answers[q.requirement]?.trim() && <span className="saved-answer">Answer entered</span>}
                  </div>
                </li>
              );
            })}
          </ul>
          {answerError && <div className="banner banner-error" role="alert">{answerError}</div>}
          {answerMessage && <div className="answer-success" role="status">{answerMessage}</div>}
          {questions.length > QUESTION_PREVIEW && (
            <button className="text-button" onClick={() => setShowAllQuestions((v) => !v)}>
              {showAllQuestions ? "Show fewer" : `Show all ${questions.length}`}
            </button>
          )}
        </div>
      )}

      {canShowTailoring(analysis) && tailoring.length > 0 && (
        <div className="tailoring-panel">
          <div className="tailoring-heading">
            <h3>Tailoring draft</h3>
            <button className="text-button" type="button" onClick={downloadDocx} disabled={downloading}>
              <Download size={15} />
              {downloading ? "Preparing…" : "Download DOCX"}
            </button>
          </div>
          <p className="questions-hint">
            These suggestions use only answers you confirmed. Review or revise each one before accepting it.
          </p>
          {tailoringNotice && <div className="banner banner-warning" role="status">{tailoringNotice}</div>}
          {tailoring.map((suggestion) => {
            const saving = savingEdit === suggestion.requirement;
            return (
              <div className="tailoring-edit" key={suggestion.requirement}>
                <div className="tailoring-columns">
                  <div>
                    <span className="edit-label">Confirmed answer</span>
                    <p>{suggestion.answer}</p>
                  </div>
                  <div className={suggestion.safe ? "" : "tailoring-unsafe"}>
                    <label className="edit-label" htmlFor={`tailoring-${suggestion.requirement}`}>Suggested resume text</label>
                    {suggestion.safe ? (
                      <textarea
                        id={`tailoring-${suggestion.requirement}`}
                        rows="3"
                        maxLength="2000"
                        value={suggestion.suggested_text}
                        onChange={(event) => updateSuggestion(suggestion.requirement, event.target.value)}
                      />
                    ) : <p role="status">{suggestion.suggested_text}</p>}
                    {suggestion.safe && suggestion.original && (
                      <p className="tailoring-original">
                        <span className="edit-label">Replaces or extends this line</span>
                        {suggestion.original}
                      </p>
                    )}
                    {suggestion.safe && suggestion.reason && suggestion.source === "rag" && (
                      <p className="tailoring-reason">{suggestion.reason}</p>
                    )}
                  </div>
                </div>
                {suggestion.safe && (
                  <button
                    className={suggestion.accepted ? "secondary-button accepted" : "secondary-button"}
                    type="button"
                    disabled={saving}
                    onClick={() => saveSuggestion(suggestion, !suggestion.accepted)}
                  >
                    {saving ? "Saving…" : suggestion.accepted ? "Accepted" : "Accept suggestion"}
                  </button>
                )}
              </div>
            );
          })}
          {tailoringError && <div className="banner banner-error" role="alert">{tailoringError}</div>}
        </div>
      )}
      {!canShowTailoring(analysis) && (
        <p className="engine-note" role="status">
          AI-generated tailoring suggestions will appear when AI (RAG) mode is available.
        </p>
      )}
    </>
  );
}
