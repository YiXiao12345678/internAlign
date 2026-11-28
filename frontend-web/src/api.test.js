import assert from "node:assert/strict";
import { afterEach, beforeEach, describe, it } from "node:test";

import { api, ApiError, session, setUnauthorizedHandler } from "./api.js";

// Node has no localStorage; a Map-backed stand-in is enough for the session helpers.
// (api.js only reads localStorage when a function is called, so defining it after the import is fine.)
const store = new Map();
// defineProperty (not plain assignment) because newer Node versions ship their own
// read-only `localStorage` global, which a plain assignment cannot replace.
Object.defineProperty(globalThis, "localStorage", {
  configurable: true,
  writable: true,
  value: {
    getItem: (key) => (store.has(key) ? store.get(key) : null),
    setItem: (key, value) => store.set(key, String(value)),
    removeItem: (key) => store.delete(key),
  },
});

const realFetch = globalThis.fetch;
let calls;

function mockFetch(handler) {
  calls = [];
  globalThis.fetch = async (url, options) => {
    calls.push({ url, options });
    return handler(url, options);
  };
}

function jsonResponse(body, status = 200) {
  return new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });
}

beforeEach(() => {
  store.clear();
  setUnauthorizedHandler(() => {});
});

afterEach(() => {
  globalThis.fetch = realFetch;
});

describe("session", () => {
  it("saves and clears the token and user", () => {
    session.save("abc", { id: 1, name: "Sam" });
    assert.equal(session.token(), "abc");
    assert.deepEqual(session.user(), { id: 1, name: "Sam" });
    session.clear();
    assert.equal(session.token(), null);
    assert.equal(session.user(), null);
  });

  it("returns null instead of throwing when the saved user is corrupted", () => {
    store.set("user", "{not json");
    assert.equal(session.user(), null);
  });
});

describe("api()", () => {
  it("sends the bearer token on protected requests", async () => {
    session.save("tok123", { id: 1 });
    mockFetch(() => jsonResponse({ ok: true }));
    await api("/matches");
    assert.equal(calls[0].options.headers.Authorization, "Bearer tok123");
    assert.equal(calls[0].options.method, "GET");
  });

  it("leaves the token off when auth is false (login, signup)", async () => {
    session.save("tok123", { id: 1 });
    mockFetch(() => jsonResponse({ access_token: "x" }));
    await api("/login", { method: "POST", auth: false, json: { email: "a@b.co", password: "pw" } });
    assert.equal(calls[0].options.headers.Authorization, undefined);
  });

  it("encodes JSON bodies and sets the content type", async () => {
    mockFetch(() => jsonResponse({}));
    await api("/login", { method: "POST", auth: false, json: { email: "a@b.co" } });
    assert.equal(calls[0].options.headers["Content-Type"], "application/json");
    assert.equal(calls[0].options.body, JSON.stringify({ email: "a@b.co" }));
  });

  it("passes FormData through without a content type (the browser adds the boundary)", async () => {
    mockFetch(() => jsonResponse({}, 201));
    const form = new FormData();
    form.append("file", new Blob(["hello"]), "resume.txt");
    await api("/resume", { method: "POST", form });
    assert.equal(calls[0].options.body, form);
    assert.equal(calls[0].options.headers["Content-Type"], undefined);
  });

  it("returns parsed JSON on success", async () => {
    mockFetch(() => jsonResponse({ total: 3 }));
    assert.deepEqual(await api("/postings"), { total: 3 });
  });

  it("returns a DOCX download as a blob", async () => {
    const document = new Blob(["docx bytes"]);
    mockFetch(() => new Response(document));
    const result = await api("/tailoring/t:1/export.docx", { responseType: "blob" });
    assert.ok(result instanceof Blob);
    assert.equal(await result.text(), "docx bytes");
  });

  it("uses the API's string error message", async () => {
    mockFetch(() => jsonResponse({ detail: "Upload a resume first." }, 404));
    await assert.rejects(api("/matches"), (err) => {
      assert.ok(err instanceof ApiError);
      assert.equal(err.status, 404);
      assert.equal(err.message, "Upload a resume first.");
      return true;
    });
  });

  it("flattens FastAPI validation errors into one readable sentence", async () => {
    mockFetch(() =>
      jsonResponse({ detail: [{ msg: "Value error, Enter a valid email address" }, { msg: "Field required" }] }, 422),
    );
    await assert.rejects(api("/signup", { method: "POST", auth: false, json: {} }), {
      message: "Enter a valid email address. Field required",
      status: 422,
    });
  });

  it("falls back to a generic message when the error body is not JSON", async () => {
    mockFetch(() => new Response("<html>Bad gateway</html>", { status: 502 }));
    await assert.rejects(api("/rag/analysis/x"), { message: "Something went wrong.", status: 502 });
  });

  it("logs the user out when a protected request returns 401", async () => {
    let loggedOut = 0;
    setUnauthorizedHandler(() => (loggedOut += 1));
    mockFetch(() => jsonResponse({ detail: "Your session has expired. Please log in again." }, 401));
    await assert.rejects(api("/me"), { status: 401 });
    assert.equal(loggedOut, 1);
  });

  it("does not log out when a login attempt itself returns 401", async () => {
    let loggedOut = 0;
    setUnauthorizedHandler(() => (loggedOut += 1));
    mockFetch(() => jsonResponse({ detail: "Incorrect email or password" }, 401));
    await assert.rejects(api("/login", { method: "POST", auth: false, json: {} }), {
      message: "Incorrect email or password",
    });
    assert.equal(loggedOut, 0);
  });

  it("explains when the backend is unreachable", async () => {
    mockFetch(() => {
      throw new TypeError("fetch failed");
    });
    await assert.rejects(api("/health"), (err) => {
      assert.equal(err.status, 0);
      assert.match(err.message, /Can't reach the server/);
      return true;
    });
  });

  it("reports a timeout separately from an unreachable server", async () => {
    // Real fetch rejects with an AbortError when the controller aborts; simulate that.
    mockFetch((_url, options) => {
      return new Promise((_resolve, reject) => {
        options.signal.addEventListener("abort", () => {
          const error = new Error("aborted");
          error.name = "AbortError";
          reject(error);
        });
      });
    });
    await assert.rejects(api("/rag/analysis/x", { timeoutMs: 20 }), (err) => {
      assert.equal(err.status, 0);
      assert.match(err.message, /took too long/);
      return true;
    });
  });
});
