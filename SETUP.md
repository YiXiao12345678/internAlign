# SETUP: from a fresh computer to a running InternAlign

This file takes you from nothing installed to a working app: sign in, upload a resume, pick an internship,
wait for the AI, read the results and the questions. **Part A** is everything you need to run the app.
**Part B** is optional: the tools behind the AI (collecting postings, labelling, fine-tuning, evaluation).
To test the app by hand, follow [TEST_CHECKLIST.md](TEST_CHECKLIST.md).

Allow about 45 minutes the first time. Most of it is downloads (PyTorch, the embedding model) and collecting postings.

---

## What you will have at the end

```
Browser (React, http://localhost:5173)  ->  API (FastAPI, http://127.0.0.1:8000)
                                              |-- accounts, resume upload       (SQLite file internalign.db)
                                              |-- rule-based analysis           (data/parsed_postings.jsonl)
                                              `-- AI (RAG) analysis + tailoring:
                                                    fine-tuned RoBERTa -> GPT-5 nano judge -> GPT-5 mini
                                                    (data/structured_postings.jsonl, data/faiss_index, data/faiss_structured)
```

**AI (RAG) is the main engine.** For every posting the **fine-tuned RoBERTa** extracts the structured requirements, a
**GPT-5 nano judge** checks them, and **GPT-5 mini** compares them with your resume. If the fine-tuned model is missing, GPT-4o-mini reads
the whole posting instead; if the AI fails altogether, the rule-based analysis takes over.

---

# Part A: run the app

## A1. Install the tools

| Tool | Version | Check with | Get it |
|---|---|---|---|
| Git | any recent | `git --version` | https://git-scm.com/downloads |
| Python | **3.12** (tested with 3.12.10) | `python3 --version` | https://www.python.org/downloads/ |
| Node.js + npm | Node 20 or newer (tested with Node 24, npm 11) | `node --version` | https://nodejs.org/ (the LTS installer) |
| About 3 GB of free disk | PyTorch (about 2 GB) and the embedding model (about 90 MB) | | |

Windows: use the same commands in PowerShell, and activate the virtual environment with `.venv\Scripts\activate`.

## A2. Get the code and install the packages

If you have the project zip, unzip it, open a terminal in the `internAlign` folder and skip the `git clone` line.

```bash
git clone https://github.com/YiXiao12345678/internAlign.git
cd internAlign

python3 -m venv .venv
source .venv/bin/activate                 # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt -r ai-workflow/requirements.txt

cd frontend-web
npm install
cd ..
```

There are two Python requirements files, installed into the one virtual environment:

| File | Installs |
|---|---|
| `requirements.txt` | the web app (FastAPI, SQLAlchemy, accounts, resume parsing) and `certifi` for the collector |
| `ai-workflow/requirements.txt` | the RAG system (LangChain, FAISS, sentence-transformers, which pulls in PyTorch, so this install is large) |

Every later command in this file is run from the project root (`internAlign/`) with the virtual environment active
(your prompt shows `(.venv)`).

## A3. Get your API keys and create `.env`

You need **one secret you generate yourself** and **one key from OpenAI**. Nothing else is needed to run the app.

**1. The app's secret key.** It signs login tokens. Generate a random one:

```bash
python -c "import secrets; print(secrets.token_urlsafe(48))"
```

**2. An OpenAI API key.** This pays for the AI analysis (GPT-5 mini and GPT-5 nano, about 0.4 cents and 25 seconds per analysis).

1. Create an account at https://platform.openai.com/ and sign in.
2. Add prepaid credit under **Billing** (a few dollars is plenty). Without credit, calls fail with a `429` error.
3. Open https://platform.openai.com/api-keys, click **Create new secret key**, and copy it. It is shown only once.

**3. Create your settings file** and paste both values in:

```bash
cp .env.example .env
```

Edit `.env` so it contains (no quotes, no spaces around `=`):

```
INTERNALIGN_SECRET_KEY=<the random string from step 1>
OPENAI_API_KEY=<your key from step 2>
RAG_LLM_PROVIDER=openai
RAG_OPENAI_MODEL=gpt-4o-mini          # only the fallback pipeline uses this
```

The AI settings you can change (all optional) are listed at the bottom of `.env.example`.

`.env` is git-ignored. **Never commit it or paste the key anywhere public.**

Optional: you can use a free model instead of OpenAI. Set `RAG_LLM_PROVIDER` to `huggingface` (free token from
https://huggingface.co/settings/tokens in `HUGGINGFACEHUB_API_TOKEN`) or `ollama` (install https://ollama.com, run
`ollama pull qwen2.5:7b-instruct`, then `pip install langchain-ollama`). OpenAI is what the project was built and tested
with; the free models were weaker judges in our tests.

## A4. The model and data (already in the project zip, skips A5)

The AI reads postings with a RoBERTa model the team fine-tuned (Part B3), called **`roberta-demo`**. Its weights are about 500 MB, so they
are not in git. The submitted **project zip already contains** it, together with the generated data:

| In the zip | What it is |
|---|---|
| `models/roberta-demo/` | the fine-tuned model |
| `data/raw_postings.jsonl`, `data/parsed_postings.jsonl` | the 322 collected postings |
| `data/faiss_index/` | the search index of the posting text |
| `data/structured_postings.jsonl`, `data/faiss_structured/` | RoBERTa's extracted fields for every posting, and their search index |
| `data/eval/` | the evaluation results |
| `annotation/label_config.xml`, `annotation/import_labelling.json` | the Label Studio setup and tasks (Part B1) |

If you unzipped the project, check that `models/roberta-demo/model.safetensors` exists, then **skip A5** and go to A6. The zip holds no keys,
accounts or resumes; you still need your own `.env` (A3). Installed packages are not included either, so do A2.

To keep the model somewhere else, set `RAG_NER_MODEL=/path/to/roberta-demo` in `.env`. **Without the model the app still works**: GPT-4o-mini reads
the whole posting instead, and the analysis says so.

## A5. Build the data yourself (only if you cloned from git)

The posting files and the search index are **not** in git (they are large and generated). The project zip already has them; if you
cloned from git, build them yourself. Run these four, in this order (step 4 needs the `roberta-demo` model folder):

```bash
python fetch_postings.py             # 1. collect internship postings -> data/raw_postings.jsonl   (a few minutes)
python -m backend.job_parser         # 2. rule-based parse            -> data/parsed_postings.jsonl
python ai-workflow/cli.py index      # 3. embed + save the FAISS index -> data/faiss_index/
python ai-workflow/cli.py extract    # 4. RoBERTa reads every posting     -> data/structured_postings.jsonl + data/faiss_structured/
```

- Step 1 reads the company list in `data/companies.csv` and the public job-board APIs of Greenhouse, Lever and Ashby. No key
  is needed. Options: `--target 350` (how many to keep) and `--max-per-company 8`.
- Step 4 needs the fine-tuned model in `models/roberta-demo` (A4). It takes about 3 minutes for 322 postings and also builds a second index of the structured
  fields (not the raw text), which the job matching uses. Postings that are not extracted in advance are extracted when first opened.
- Step 3 downloads a small embedding model (about 90 MB) the first time. Check it with `python ai-workflow/cli.py status`; it
  should say `Index built: True` and a chunk count.
- The job list and the rule-based analysis read `parsed_postings.jsonl`. The AI reads the FAISS index and the structured records. All come from
  `raw_postings.jsonl`, so run all four. Run them again whenever you want fresh postings, then restart the API.

## A6. Start the app (two terminals)

**Terminal 1, the API** (virtual environment active, project root):

```bash
uvicorn backend.api:app --reload
```

It prints `Uvicorn running on http://127.0.0.1:8000`. Open http://127.0.0.1:8000/health to see `postings_loaded`; it should
not be 0. The interactive API docs are at http://127.0.0.1:8000/docs.

**Terminal 2, the dashboard:**

```bash
cd frontend-web
npm run dev
```

Open **http://localhost:5173**. The dashboard talks to `http://127.0.0.1:8000`. To use another address, set `VITE_API_URL`
before `npm run dev`.

If Vite says port 5173 is busy and picks 5174, add that origin to `CORS_ORIGINS` in `.env` (see `.env.example`) and restart the API.

## A7. Try the whole workflow by hand

1. **Land on the homepage** and **sign up**, then log in.
2. **Upload your resume** (PDF, DOCX or TXT, up to 5 MB). Your original file is kept untouched.
3. **Pick a posting**: choose one under **Top job matches** on the Overview page (ranked by fit), or open **Browse Jobs**,
   search, select a posting and click **Analyze my resume**.
4. **Wait for the AI analysis**: about 20 to 30 seconds. The page runs AI analysis and shows a loading message.
5. **Read the result**: a score and label, then every requirement from the posting marked Supported, Partially supported or Not
   found, with the exact resume line that shows it. A note appears if the system threw out a quote or requirement it could not verify.
6. **Answer the AI's questions.** For each gap the AI asks something specific to your resume and that posting. Type a truthful
   answer and click save. If you have not done something, say so: the system will never turn that into a resume claim.
7. **Review the tailoring draft** that appears below. The AI writes one resume bullet per answer, using only facts from your resume
   and your answer. Edit it and click **Accept suggestion**, or leave it out.
8. Click **Download DOCX**. You get a new document with your original text plus the accepted suggestions.

**Test the fallback:** stop the API, remove `OPENAI_API_KEY` from `.env`, start the API again, and pick a posting. The page shows
"AI analysis is unavailable right now, so we switched to rule-based analysis" and still works. Put the key back afterwards.

**Delete your data:** **My Resume > Delete account** removes your profile, resumes, answers and drafts.

No browser? The same AI pipeline runs from the command line:

```bash
python ai-workflow/cli.py status
python ai-workflow/cli.py match   --resume path/to/resume.pdf
python ai-workflow/cli.py analyze --resume path/to/resume.pdf --posting-id "greenhouse:databricks:6865687002"
```

## A8. Check that everything works (optional)

```bash
pip install -r requirements-dev.txt
pytest                                   # 236 tests, no API key or network needed

cd frontend-web
npm test                                 # frontend tests
npm run lint
npm run build
```

For a step-by-step manual test of the app, follow [TEST_CHECKLIST.md](TEST_CHECKLIST.md).

## A9. If something goes wrong

| You see | Fix |
|---|---|
| The AI panel says the **index has not been built** (503) | Run `python ai-workflow/cli.py index`, then restart the API |
| It says **OPENAI_API_KEY is not set** (503) | Put the key in `.env` with no quotes and restart the API |
| `429 ... no credits remaining` | Add credit under Billing on the OpenAI platform |
| `502 ... answer could not be used` | The model returned bad output. Click the posting again |
| The result says "fine-tuned extractor was unavailable" | The model folder is missing (A4). The app still works through GPT-4o-mini; copy it from the project zip into `models/roberta-demo`, then `python ai-workflow/cli.py extract` |
| The page falls back to rule-based analysis | Any AI error does this. The message names the cause. Fix it, then click **AI analysis** |
| The job list is empty, or `postings_loaded: 0` at `/health` | Run `python -m backend.job_parser` (needs `data/raw_postings.jsonl` from `fetch_postings.py`) |
| "Can't reach the server at http://127.0.0.1:8000" | Start the API (terminal 1) |
| The browser console shows CORS errors | Add your dashboard address to `CORS_ORIGINS` in `.env` and restart the API |
| Port 8000 already in use | `uvicorn backend.api:app --reload --port 8010` and `VITE_API_URL=http://127.0.0.1:8010 npm run dev` |
| `fetch_postings.py` fails on SSL certificates | `pip install -r requirements.txt` (it includes `certifi`) |
| `ModuleNotFoundError` | The virtual environment is not active. Run `source .venv/bin/activate` |
| The first AI request is very slow | The embedding model loads once per API start. Later requests are faster |

---

# Part B: the AI workflow tools (optional)

You do **not** need any of this to run the app. These steps rebuild the AI's training data and models.

| Step | What it does | Where |
|---|---|---|
| 1. Collect | Fetches postings from public job boards | `fetch_postings.py` (Part A5) |
| 2. Label | You mark skills, education, company and so on in each posting | `annotation/` and Label Studio |
| 3. Convert | Turns the labels into training files | `annotation/convert_to_bio.py` |
| 4. Fine-tune | Trains **roberta-base** to read postings; the app uses the result | `finetune/ner_colab.ipynb` on Google Colab |
| 5. Evaluate | Scores the model against rules and GPT | `finetune/evaluate_ner.py`, `finetune/compare_extractors.py`, `ai-workflow/compare_pipelines.py` |

**The fine-tuned model is part of the app.** The result of steps 2 to 4 is the RoBERTa folder that Part A4 puts in `models/roberta-demo` (the Colab download, unzipped).
The app runs RoBERTa on each posting, GPT-5 nano checks its output, and GPT-5 mini does the gap analysis (see `ai-workflow/README.md`).

## B1. Label postings (Label Studio)

Install and start Label Studio as described at the end of `requirements.txt` (it uses its own environment, `.label_venv`).

Create an account (it is local only; any email works), create a **Named Entity Recognition** project and paste in
`annotation/label_config.xml` as the labelling configuration. Import `annotation/import_labelling.json` (429 postings; most carry
LLM-suggested labels to review). Label, then use **Export > JSON** and save it as
`data/annotations/final_export_labelled.json`. Both files in `annotation/` are git-ignored but included in the project zip.

The 8 labels are `REQUIRED_SKILL`, `PREFERRED_SKILL`, `TECH_STACK`, `EXPERIENCE_LEVEL`, `EDUCATION`, `RESPONSIBILITY`, `COMPANY` and `LOCATION`.

## B2. Convert the labels to training data

```bash
python annotation/convert_to_bio.py --input data/annotations/final_export_labelled.json
```

This writes `data/ner/train.jsonl`, `val.jsonl`, `test.jsonl`, `labels.json` and `markers.json`. Whole companies stay on one side of the
train/test split, so near-identical postings never leak across it.

## B3. Fine-tune roberta-base on Google Colab

1. Open https://colab.research.google.com/ with a Google account and upload `finetune/ner_colab.ipynb`.
2. **Runtime > Change runtime type** and pick a GPU (a free T4 works, but is slower).
3. When the notebook asks, upload `train.jsonl`, `val.jsonl`, `test.jsonl`, `labels.json` and `markers.json` from `data/ner/`, and
   `ner_text.py` and `ner.py` from `ai-workflow/internalign_rag/`.
4. Run the cells top to bottom. The model is set in the second code cell: `MODEL_NAME = "roberta-base"`. Change `RUN_NAME` for a new run.
5. At the end, download the zip (Colab names it after the run, for example `internalign-roberta-base-run4.zip`) and unzip it into
   `models/roberta-demo/`, the folder the app looks for. `models/` is git-ignored because the weights are large.

## B4. Evaluate the model

These need the model folder (`models/roberta-demo`). The comparison scripts also need `OPENAI_API_KEY`, and those that judge resumes need two resumes of
your own (none are included): save a software-engineering one as `data/resume/yuji_n_resume_SE.pdf` and an AI/ML one as
`data/resume/yuji_n_resume.pdf`, or change `DEFAULT_RESUMES` in `ai-workflow/evaluate.py`.

The team's results are already in `data/eval/` (in the zip; summarised in [README.md](README.md)). Rerunning a script
overwrites its result file, so copy the folder first if you want to compare.

```bash
# Scores on the 32 held-out test postings, with confidence intervals
python finetune/evaluate_ner.py --model models/roberta-demo --data data/ner --split test --snap

# Rules vs GPT-4o-mini vs GPT-5 mini vs the fine-tuned model (costs about $0.5 with GPT-5 mini)
python finetune/compare_extractors.py --model models/roberta-demo

# End to end: GPT reads the posting vs the fine-tuned model reads it, with GPT judges
python ai-workflow/compare_pipelines.py --ner-model models/roberta-demo --models gpt-4o-mini gpt-5-nano

# The pipeline the app runs (RoBERTa -> GPT-5 nano judge -> GPT-5 mini): score the judge, then the whole pipeline
python ai-workflow/evaluate_judge.py --split test --runs 2
python ai-workflow/evaluate_pipeline.py
```

Results are written to `data/eval/`. Most result files and the caches are git-ignored, as is `models/`. The `human_check_*`
files record the comparison with a human labeller; the commands above do not regenerate them.

## B5. Where things live

| Folder or file | What it is |
|---|---|
| `backend/` | the API: accounts, resumes, rule-based analysis, tailoring |
| `frontend-web/` | the React dashboard |
| `ai-workflow/` | the RAG system: `internalign_rag/` (code), `cli.py`, evaluation scripts, `TAILORING_API.md`, tests |
| `annotation/` | Label Studio config and task file (in the zip, git-ignored) and the script that converts the exported labels |
| `finetune/` | the Colab notebook and the evaluation scripts |
| `data/` | companies, postings, labels, training files, evaluation results (generated files are mostly git-ignored) |
| `TEST_CHECKLIST.md` | the manual test checklist |
| `tests/` | web-app tests |
