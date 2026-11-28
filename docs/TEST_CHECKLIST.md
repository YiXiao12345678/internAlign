# InternAlign Demo Test Checklist

Use this checklist with a clean browser session and the rule-based analysis mode.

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
- [ ] Confirm the page says **Analysis mode: Rule-based**.

## 5. Clarification answers

- [ ] Confirm missing or partial requirements produce clarification questions.
- [ ] Click **Show all** when more than four questions exist.
- [ ] Try saving an empty answer and confirm a readable validation message appears.
- [ ] Enter an answer and click **Save answer**.
- [ ] Confirm **Your answer was saved** appears.
- [ ] Refresh the page and confirm the answer remains.
- [ ] Switch to another posting and back; confirm answers stay associated with the original posting.

## 6. RAG fallback

- [ ] Click **AI (RAG)** when the RAG dependencies or API key are unavailable.
- [ ] Confirm a friendly warning appears.
- [ ] Confirm the app automatically switches back to **Rule-based**.
- [ ] Confirm the rule-based analysis still loads and the page does not remain broken.

## 7. Backend unavailable

- [ ] Stop the backend with `Ctrl+C`.
- [ ] Reload the frontend.
- [ ] Confirm a readable server-unavailable message appears.
- [ ] Restart the backend and reload the page.

## 8. Final happy path

- [ ] New user signs up.
- [ ] User uploads a valid resume.
- [ ] User opens **Browse Jobs**.
- [ ] User searches for and opens a posting.
- [ ] User analyzes the resume in rule-based mode.
- [ ] User answers and saves clarification questions.
- [ ] User refreshes and confirms the answers persist.
- [ ] User can log out successfully.

## Automated checks

From the project root:

```bash
python3 -m pytest -q
```

From `frontend-web`:

```bash
npm test
npm run lint
npm run build
```
