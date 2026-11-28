import assert from "node:assert/strict";
import { describe, it } from "node:test";

import { canShowTailoring, tailoringPresentation, UNSAFE_TAILORING_MESSAGE } from "./tailoring.js";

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
