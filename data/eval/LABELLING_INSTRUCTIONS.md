# Labelling instructions: does the resume show this requirement?

**Time needed:** about 45–60 minutes for 50 rows. **File to fill in:** `labeling_sheet.csv` (open it in Excel, Numbers or Google Sheets and keep the CSV format when you save).

## What this is for

InternAlign reads an internship posting, lists its requirements, and tells a student whether their resume shows each one. We need a person to check those judgements, so we can report how often the system is right. Your answers are the reference that the system is compared against. There is no passing or failing: we want your honest reading of the resume.

## What you need
- `labeling_sheet.csv` (50 rows).
- The two resumes, named in the `resume` column: `AIML` = `yuji_n_resume.pdf`, `SE` = `yuji_n_resume_SE.pdf` (both in `data/resume/`). Keep both open.

## The task, for each row
1. Read the **requirement** (column F). It is one thing the posting asks for.
2. Look in the **resume named in column B**. Use only that resume.
3. Choose one answer for **`human_status`** (column K), typed exactly:

| Answer | Use it when |
|---|---|
| `Supported` | The resume clearly shows this skill or experience. A reasonable recruiter would say "yes, they have this". |
| `Partially supported` | The resume shows something closely related but not the thing itself, or shows it only weakly. |
| `Not found` | Nothing in the resume shows it. |

4. If you were unsure, write a few words in **`notes`** (column L). Notes are optional.

## Do not look at these columns until you have answered
`rag_status`, `evidence` and `oracle` are the system's own answers. If you read them first you will be nudged toward agreeing. Hide the columns, or cover them, until `human_status` is filled in.

## How to decide

**Judge the resume, not the quote.** The system also shows a quote from the resume as evidence. Do not mark a row `Supported` just because there is a quote. Check that the quote, or something else in the resume, really shows the requirement.

**Named tools and skills need the thing, or something equivalent.**
- Requirement "Python", resume lists Python in a project: `Supported`.
- Requirement "TensorFlow", resume shows PyTorch only: `Partially supported` (same kind of skill, different tool).
- Requirement "Kubernetes", resume never mentions containers or orchestration: `Not found`.

**Soft or broad requirements.** Be reasonable but not generous. Judge by what the resume actually shows.
- "Strong problem-solving skills": a resume line describing a concrete hard problem that the student solved can count as `Supported`. A list of unrelated results does not.
- "Strong communication skills": `Supported` only if the resume shows something like presenting, writing, teaching or leading a team. Otherwise `Not found`.

**Education and status requirements** (degree, GPA, graduation date, "currently enrolled"): compare against the education section. A requirement met on the resume is `Supported`, one that is clearly not met is `Not found`.

**"Preferred", "bonus" or "a plus" does not change the answer.** Label whether the resume shows it, regardless of whether it was optional.

**Coursework counts, but at its own level.** A course named in the resume as the topic of the requirement (for example "Database Management Systems" for a database requirement) can be `Supported` if the requirement asks for coursework or familiarity. If it asks for hands-on production experience and only a course is shown, use `Partially supported`.

**Several items in one requirement** ("databases, distributed systems, cloud computing, or compilers"): if the sentence says "or", one clear match is enough. If it says "and", all parts matter; showing some of them is `Partially supported`.

**Do not assume.** If the resume does not show it, the answer is `Not found`, even if the student probably has the skill. Do not use outside knowledge about the person.

## Short examples (made up, not from the sheet)

| Requirement | What the resume says | Answer |
|---|---|---|
| Experience with SQL | "Built a reporting dashboard querying PostgreSQL" | `Supported` |
| Experience with React | "Built a website using Vue.js" | `Partially supported` |
| Experience with Rust | Lists C++ and Go only | `Not found` |
| Currently pursuing a BS in Computer Science | "B.S. Computer Science, expected May 2027" | `Supported` |
| Experience leading a team | "Member of the robotics club" (no leadership shown) | `Partially supported` |
| Familiarity with cloud platforms | No cloud, deployment or hosting anywhere | `Not found` |

## When you are not sure
Pick the answer you believe is more likely and add a note. Do not leave the cell empty. If a requirement is itself unclear or a duplicate of another row, answer as best you can and say so in `notes`.

## When you are done
Save as CSV with the same file name, and send it back. Please do not change any other columns or reorder the rows.
