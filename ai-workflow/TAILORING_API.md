# RAG tailoring API (for connecting the review page)

The bullets are written by the RAG model, **GPT-5 mini**, from the resume, the posting excerpts and the student's answer.

One route turns the student's clarification answers into suggested resume bullets, each as
`{ original, suggested, reason }`. It stores nothing: your `TailoringEdit` rows stay the source of truth for
accept / edit / reject. A ready-made request and response is in
[samples/tailoring_sample.json](samples/tailoring_sample.json) (real model output).

## Route

```
POST /rag/tailoring/{posting_id}
Authorization: Bearer <token>        (same auth as the rest of the API)
```

`posting_id` is the same id as `/rag/analysis/{posting_id}`, e.g. `greenhouse:drweng:7997729`.
The route is only there when the RAG folder loads, like `/rag/analysis`; `GET /rag/status` tells you.

## Request (JSON, every field optional)

```json
{
  "resume_id": 12,
  "answers": [
    { "requirement": "Docker", "answer": "Yes, I containerized my Flask app with Docker for a class project." },
    { "requirement": "Kubernetes", "answer": "I have basic exposure to Kubernetes from a tutorial." }
  ]
}
```

| Field | Default when left out |
|---|---|
| `resume_id` | the user's newest resume (the active one). An id that is not the user's gives `404 Resume not found`, the same as a missing one |
| `answers` | the user's saved clarification answers for this posting (the rows behind `GET /clarifications/{posting_id}`). Send `[]` to ask for nothing |

`requirement` is the requirement text from the analysis (max 100 chars), `answer` max 2000 chars, at most 12
answers. An empty string gives `422`. You can POST with no body at all to use the saved answers.

## Response (200)

```json
{
  "engine": "rag",
  "model": "gpt-4o-mini-2024-07-18",
  "posting_id": "greenhouse:drweng:7997729",
  "company": "drweng",
  "title": "Platform Engineer Intern",
  "suggestions": [
    {
      "requirement": "Python",
      "answer": "I used Python in my Flask app and to write grading scripts as a teaching assistant.",
      "original": "Helped 40 students debug Python assignments during weekly lab sessions.",
      "suggested": "Utilized Python in a Flask app and to write grading scripts as a teaching assistant.",
      "reason": "This demonstrates hands-on experience with Python, fulfilling the requirement.",
      "safe": true,
      "status": "suggested",
      "source": "rag"
    }
  ],
  "suggested_count": 1,
  "note": null
}
```

One entry per answer, in the order sent. Fields of each entry:

| Field | Meaning |
|---|---|
| `requirement`, `answer` | echoed back so you can match the entry to your `ClarificationAnswer` row |
| `original` | the resume line the bullet should replace or extend, copied from the resume. **`null` means "add this as a new line"**. Never invented: a line the model makes up is dropped |
| `suggested` | the new bullet, one line, **no leading "- "** (add your own marker). `null` when there is no safe suggestion |
| `reason` | one sentence for the review UI |
| `safe` | `true` only when `status` is `suggested`. Same meaning as your `safe` flag |
| `status` | `"suggested"` or `"no_safe_suggestion"` |
| `source` | `"rag"` = written by the model and passed the checks; `"answer"` = the student's own answer, lightly reworded, used because the model's wording added something new; `null` when there is no suggestion |

Top level: `suggested_count` counts the `suggested` entries; `note` is a sentence when nothing can be suggested
(for example "None of the answers confirm experience that can safely go on a resume."), otherwise `null`.

Map to your review model: `suggested_text` = `suggested`, `accepted` = whatever the student chose (default
`false`), and show `original` as the "before" line when it is not `null`.

## When there is no safe suggestion

This is **still a 200**. The entry looks like this and `suggested` is `null`:

```json
{
  "requirement": "Kubernetes",
  "answer": "I have basic exposure to Kubernetes from a tutorial.",
  "original": null,
  "suggested": null,
  "reason": "No safe resume suggestion generated because this answer does not confirm substantial experience.",
  "safe": false,
  "status": "no_safe_suggestion",
  "source": null
}
```

It happens when the answer is negative or hedged (same wording rule as `backend/tailoring.py`: "have no", "have not
used", "basic exposure"), or when the requirement is not part of the posting (then `reason` is "No suggestion
generated because this requirement is not part of the posting."). The model is not called for these answers. Your
`POST /tailoring/{posting_id}` already refuses to accept such an entry, so nothing needs to change there.

Safety rules the server enforces on every `suggested` bullet:
1. It may not contain a number, tool name or proper name that is in neither the resume nor the answer.
2. It may not contain outcome or praise words the answer did not use ("improved efficiency", "strong skills").
3. If either fails, the bullet is replaced by the student's own answer reworded (`source: "answer"`).

## Errors

All errors are JSON `{ "detail": "..." }`, the same codes as `/rag/analysis`.

| Status | When | `detail` (start of the text) |
|---|---|---|
| 401 | missing or bad token | from your auth |
| 404 | unknown posting | `Posting not found in the RAG index.` |
| 404 | no resume uploaded, or `resume_id` is not the user's | `Upload a resume first.` / `Resume not found` |
| 422 | empty `requirement` or `answer`, more than 12 answers | FastAPI validation list |
| **503** | FAISS index missing | `The posting index has not been built yet. Run: python ai-workflow/cli.py index` |
| **503** | API key missing | `OPENAI_API_KEY is not set. Create a key at https://platform.openai.com/api-keys and put it in .env as OPENAI_API_KEY=...` |
| 502 | the model's reply was not usable JSON | `The model's answer could not be used. ...` |
| 502 | the model request itself failed (network, quota, ...) | `The language model request failed: ...` |

Handling (already wired in `AnalysisPanel.jsx` / `Dashboard.jsx`): AI (RAG) is the default engine. If
`/rag/analysis` fails for any reason except 401, the page switches to rule-based analysis with a notice. If
`/rag/tailoring` fails, the rule-based drafts from `GET /tailoring/{posting_id}` are shown with a notice. Text the
student already saved or edited is never replaced by a new AI suggestion.

## Frontend call (reference)

```js
const res = await fetch(`${API}/rag/tailoring/${encodeURIComponent(postingId)}`, {
  method: "POST",
  headers: { "Content-Type": "application/json", Authorization: `Bearer ${token}` },
  body: JSON.stringify({ answers }),            // or omit the body to use the saved answers
});
const data = await res.json();                   // 503/502: data.detail
```

(`{posting_id:path}` accepts the colons in ids, so `encodeURIComponent` is optional.)

## Testing it

- Offline, no key: `pytest ai-workflow/tests/test_tailoring.py` (fake model; covers every row of the tables above).
- Integration sample: [samples/tailoring_sample.json](samples/tailoring_sample.json) holds `{ request, response }`.
  The `response` was produced by the real model for a made-up resume ("Jane Student"). Use `request.answers` as the
  POST body. The `original` line of an entry depends on the resume that is uploaded, so assert on the shape and on
  `status`, not on the exact wording.
- Live: with a resume uploaded and `OPENAI_API_KEY` set, `POST /rag/tailoring/greenhouse:drweng:7997729` with the
  sample body. It costs about $0.001 per call.
