import assert from "node:assert/strict";
import { describe, it } from "node:test";

import { formatDate, greeting, initials, logoColor, prettyCompany, scoreBand, STATUS } from "./utils.js";

describe("greeting", () => {
  // Dates are built from local-time parts, so these pass in any time zone.
  it("changes with the time of day", () => {
    assert.equal(greeting(new Date(2026, 0, 1, 9)), "Good morning");
    assert.equal(greeting(new Date(2026, 0, 1, 14)), "Good afternoon");
    assert.equal(greeting(new Date(2026, 0, 1, 20)), "Good evening");
  });

  it("uses the boundaries the dashboard expects", () => {
    assert.equal(greeting(new Date(2026, 0, 1, 12)), "Good afternoon");
    assert.equal(greeting(new Date(2026, 0, 1, 18)), "Good evening");
    assert.equal(greeting(new Date(2026, 0, 1, 3)), "Good evening"); // small hours
  });
});

describe("initials", () => {
  it("takes the first letter of the first two words", () => {
    assert.equal(initials("Yi Xiao"), "YX");
    assert.equal(initials("ada lovelace byron"), "AL");
  });

  it("handles one word, extra spaces and empty input", () => {
    assert.equal(initials("  madonna "), "M");
    assert.equal(initials(""), "U");
    assert.equal(initials(), "U");
  });
});

describe("logoColor", () => {
  it("is stable and always one of the known colours", () => {
    for (const name of ["databricks", "sigmacomputing", "", "niantic-spatial"]) {
      assert.ok(["purple", "blue", "orange"].includes(logoColor(name)));
      assert.equal(logoColor(name), logoColor(name));
    }
  });
});

describe("prettyCompany", () => {
  it("turns slugs into display names", () => {
    assert.equal(prettyCompany("niantic-spatial"), "Niantic Spatial");
    assert.equal(prettyCompany("sigmacomputing"), "Sigmacomputing");
    assert.equal(prettyCompany("some_company-name"), "Some Company Name");
    assert.equal(prettyCompany(""), "");
  });
});

describe("scoreBand", () => {
  it("matches the bands used by the filter dropdown", () => {
    assert.equal(scoreBand(100), "strong");
    assert.equal(scoreBand(70), "strong");
    assert.equal(scoreBand(69), "partial");
    assert.equal(scoreBand(50), "partial");
    assert.equal(scoreBand(49), "stretch");
    assert.equal(scoreBand(0), "stretch");
  });

  it("treats a missing score as its own band, not as zero", () => {
    assert.equal(scoreBand(null), "none");
    assert.equal(scoreBand(undefined), "none");
  });
});

describe("STATUS", () => {
  it("covers every status the backend and the RAG analysis can return", () => {
    for (const status of ["Supported", "Partially supported", "Not found"]) {
      assert.ok(STATUS[status], `missing ${status}`);
      assert.ok(STATUS[status].tone && STATUS[status].icon && STATUS[status].label);
    }
  });
});

describe("formatDate", () => {
  it("returns an empty string for missing dates", () => {
    assert.equal(formatDate(""), "");
    assert.equal(formatDate(null), "");
  });

  it("treats timestamps without a zone as UTC (the API stores UTC)", () => {
    assert.equal(formatDate("2026-10-21T12:00:00"), formatDate("2026-10-21T12:00:00Z"));
    assert.equal(formatDate("2026-10-21T12:00:00"), formatDate("2026-10-21T12:00:00+00:00"));
    assert.match(formatDate("2026-10-21T12:00:00"), /2026/);
  });
});
