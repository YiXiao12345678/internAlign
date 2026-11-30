import assert from "node:assert/strict";
import { describe, it } from "node:test";

import {
  answersNeedingAi, canShowTailoring, mergeSuggestions, pipelineSummary, shouldFallBackToRules,
  tailoringPresentation,
  UNSAFE_TAILORING_MESSAGE,
} from "./tailoring.js";

describe("tailoring presentation", () => {
  it("shows tailoring only for RAG analysis", () => {
    assert.equal(canShowTailoring({ engine: "rules" }), false);
    assert.equal(canShowTailoring({ engine: "rag" }), true);
  });

  it("blocks negative or non-experience answers", () => {
    const result = tailoringPresentation({
      answer: "I have basic exposure to Rust.",
      suggested_text: "- Basic Rust exposure",
      accepted: true,
    });
    assert.equal(result.safe, false);
    assert.equal(result.suggested_text, UNSAFE_TAILORING_MESSAGE);
    assert.equal(result.accepted, false);
  });

  it("keeps a concise confirmed positive bullet", () => {
    const result = tailoringPresentation({
      answer: "I built a Rust parser in a course project.",
      suggested_text: "- Built a Rust parser in a course project",
      accepted: false,
    });
    assert.equal(result.safe, true);
    assert.equal(result.suggested_text, "- Built a Rust parser in a course project");
  });
});

describe("AI first, rule-based as the fallback", () => {
  it("falls back for every AI failure except being signed out", () => {
    for (const status of [0, 404, 500, 502, 503]) assert.equal(shouldFallBackToRules({ status }), true);
    assert.equal(shouldFallBackToRules(new Error("network down")), true);
    assert.equal(shouldFallBackToRules({ status: 401 }), false);
  });

  const rules = [
    { requirement: "Docker", answer: "I used Docker.", suggested_text: "- Used Docker", safe: true, accepted: false, updated_at: null },
    { requirement: "SQL", answer: "I wrote SQL.", suggested_text: "- My edited SQL line", safe: true, accepted: true, updated_at: "2026-11-30T10:00:00" },
    { requirement: "Rust", answer: "I have no experience with Rust.", suggested_text: UNSAFE_TAILORING_MESSAGE, safe: false, accepted: false, updated_at: null },
  ];

  it("asks the AI only about safe answers the student has not saved yet", () => {
    assert.deepEqual(answersNeedingAi(rules), [{ requirement: "Docker", answer: "I used Docker." }]);
  });

  it("uses the AI bullet, but keeps text the student saved", () => {
    const ai = {
      suggestions: [
        { requirement: "Docker", status: "suggested", suggested: "Containerized a Flask app with Docker", original: "Built a Flask app", reason: "Posting asks for Docker.", source: "rag" },
        { requirement: "SQL", status: "suggested", suggested: "AI wording that must not win", original: null, reason: "", source: "rag" },
      ],
    };
    const [docker, sql, rust] = mergeSuggestions(rules, ai);
    assert.equal(docker.suggested_text, "- Containerized a Flask app with Docker");
    assert.equal(docker.original, "Built a Flask app");
    assert.equal(docker.source, "rag");
    assert.equal(sql.suggested_text, "- My edited SQL line");
    assert.equal(sql.source, "saved");
    assert.equal(rust.safe, false);
  });

  it("keeps the rule-based drafts when the AI was unavailable or declined", () => {
    const [docker] = mergeSuggestions(rules, null);
    assert.equal(docker.suggested_text, "- Used Docker");
    assert.equal(docker.source, "rules");
    const declined = { suggestions: [{ requirement: "Docker", status: "no_safe_suggestion", suggested: null }] };
    assert.equal(mergeSuggestions(rules, declined)[0].suggested_text, "- Used Docker");
  });
});

describe("pipeline summary", () => {
  const structured = { engine: "rag", model: "x", pipeline: { name: "structured", judge_model: "gpt-5-nano",
    rag_model: "gpt-5-mini", judge: { status: "checked", relabelled: 2 } } };

  it("names the three stages of the structured pipeline", () => {
    assert.equal(
      pipelineSummary(structured),
      "The fine-tuned RoBERTa read the posting, gpt-5-nano checked it (2 required/preferred corrections), and gpt-5-mini compared it with your resume.",
    );
  });

  it("says so when the judge could not check", () => {
    const skipped = { ...structured, pipeline: { ...structured.pipeline, judge: { status: "skipped" } } };
    assert.match(pipelineSummary(skipped), /gpt-5-nano could not check it/);
  });

  it("describes the fallback pipeline and the rule-based engine", () => {
    const direct = { engine: "rag", model: "gpt-4o-mini-2024", pipeline: { name: "direct", fallback_reason: "model missing" } };
    assert.equal(pipelineSummary(direct), "gpt-4o-mini-2024 read the whole posting. The fine-tuned extractor was unavailable.");
    assert.equal(pipelineSummary({ engine: "rules" }), "");
  });
});
