# InternAlign Test Checklist

Manual tests for the app. Finish [SETUP.md](SETUP.md) Part A first, and use a clean browser session.

Sections 1 to 5 work with or without the AI. Section 6 needs the AI on (a valid `OPENAI_API_KEY` in `.env`).
Sections 7 and 9 need it off (blank `OPENAI_API_KEY`). Restart the backend after changing `.env`.

## 1. Start the application

- [ ] From the project root, start the backend:

  ```bash
  source .venv/bin/activate
  uvicorn backend.api:app --reload
  ```

- [ ] In a second terminal, start the frontend:

  ```bash
  cd frontend-web
  npm run dev
  ```

- [ ] Open `http://localhost:5173`.
- [ ] Confirm the backend terminal reports that the application started successfully.

## 2. Account and session

- [ ] Sign up with a new email address.
- [ ] Confirm the user reaches the dashboard after signup.
- [ ] Log out and log back in.
- [ ] Replace the saved token with an invalid value in the browser console:

  ```js
  localStorage.setItem("token", "abc")
  ```

- [ ] Reload the page and confirm the app returns to login instead of showing a broken dashboard.

## 3. Resume upload validation

Test each file separately. After every rejection, confirm another file can be selected immediately.

- [ ] Empty file: shows a readable empty-file message.
- [ ] Fake PDF: shows a readable PDF parsing message.
- [ ] Unsupported file such as `notes.exe`: shows an unsupported-file-type message.
- [ ] File larger than 5 MB: shows a readable size-limit message.
- [ ] Valid PDF, DOCX, or TXT resume: uploads successfully.
- [ ] Dashboard shows the uploaded filename and resume skills.

## 4. Browse and analyze a posting

- [ ] Open **Browse Jobs**.
- [ ] Confirm postings appear even before a resume is uploaded.
- [ ] Search by company, title, location, or skill.
- [ ] Open a posting and confirm its details appear.
- [ ] With a valid resume uploaded, click **Analyze my resume**.
- [ ] Confirm the analysis shows a score and match label.
- [ ] Confirm each requirement shows Supported, Partially supported, or Not found.
- [ ] Confirm resume evidence is shown for supported requirements.
- [ ] With the AI off, confirm the message says it switched to rule-based analysis.

## 5. Clarification answers

- [ ] Confirm missing or partial requirements produce clarification questions.
- [ ] Click **Show all** when more than four questions exist.
- [ ] Try saving an empty answer and confirm a readable validation message appears.
- [ ] Enter an answer and click **Save answer**.
- [ ] Confirm **Your answer was saved** appears.
- [ ] Refresh the page and confirm the answer remains.
- [ ] Switch to another posting and back; confirm answers stay associated with the original posting.

## 6. AI analysis and tailoring (AI on)

- [ ] Open a posting, click **Analyze my resume** and confirm an analysis appears (about 20 to 30 seconds).
- [ ] Save a truthful answer to one question and confirm a **Tailoring draft** appears.
- [ ] Save an answer such as "I have never used it" to another question and confirm no resume bullet is suggested for it.
- [ ] Edit a suggestion and click **Accept suggestion**.
- [ ] Click **Download DOCX** and confirm the file holds your resume text plus the accepted suggestion.

## 7. AI fallback (AI off)

- [ ] Click **AI analysis** when the RAG dependencies or API key are unavailable.
- [ ] Confirm a friendly warning appears.
- [ ] Confirm the app automatically switches to rule-based analysis and says so.
- [ ] Confirm the rule-based analysis still loads and the page does not remain broken.

## 8. Backend unavailable

- [ ] Stop the backend with `Ctrl+C`.
- [ ] Reload the frontend.
- [ ] Confirm a readable server-unavailable message appears.
- [ ] Restart the backend and reload the page.

## 9. Final happy path (AI off)

- [ ] New user signs up.
- [ ] User uploads a valid resume.
- [ ] User opens **Browse Jobs**.
- [ ] User searches for and opens a posting.
- [ ] User analyzes the resume in rule-based mode.
- [ ] User answers and saves clarification questions.
- [ ] User refreshes and confirms the answers persist.
- [ ] User can log out successfully.

## 10. Delete account

- [ ] Log in, open **My Resume** and click **Delete account**, then confirm.
- [ ] Confirm the app returns to login and the deleted account can no longer log in.

## Automated checks

From the project root, with the virtual environment active:

```bash
pip install -r requirements.txt -r ai-workflow/requirements.txt -r requirements-dev.txt
python3 -m pytest -q
```

From `frontend-web`:

```bash
npm install
npm test
npm run lint
npm run build
```
