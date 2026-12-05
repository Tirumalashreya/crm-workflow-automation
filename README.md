# CRM Workflow Automation with AI

A working AI-powered CRM workflow assistant prototype built with Python, Streamlit, Pandas, SQLite, and the Google Gemini API. It helps a small sales team keep lead records clean, prioritize urgent opportunities, catch overdue or missing follow-ups, analyze free-text customer notes, and require explicit human approval before modifying important CRM dates.

## Demo Video

- **Walkthrough Video (2–3 min):** [Watch Demo Video](YOUR_VIDEO_LINK_HERE)
  *(Replace `YOUR_VIDEO_LINK_HERE` with your Loom / Google Drive / YouTube link, or drag and drop an `.mp4` file directly into this section on GitHub.)*

---

## Project Overview

Sales teams handling inbound leads from websites, LinkedIn, and referrals often run into three recurring problems:
1. **Missed or delayed follow-ups** on high-intent buyers.
2. **Duplicate customer records** created by repeat form submissions.
3. **Unstructured free-text notes** that hide urgency or concrete next steps.

This application combines **deterministic business rules** (for repeatable, auditable checks like duplicate matching, overdue calculations, and priority scoring) with **Gemini LLM natural-language understanding** (to summarize customer notes and suggest next actions). All approved updates and workflow audits are persisted in SQLite.

---

## Key Features

- **Deterministic Lead Priority Engine (`priority_engine.py`)**: Classifies every lead as `High`, `Medium`, or `Low` based on buying intent and urgency keywords, with an explainable reason and recommended attention level.
- **Duplicate Detection (`duplicate_detector.py`)**: Normalizes email addresses (lowercase, whitespace removed) and phone numbers (spaces and punctuation stripped while preserving country digits). Flags matching pairs side by side for manual review—never automatically deletes or merges records.
- **Follow-up Reminder & Approval Workflow (`followup_manager.py`)**: Identifies overdue follow-ups and leads missing a follow-up date relative to a configurable reference date (default `2026-12-04`). Suggests sensible dates and actions, preserves existing dates, and updates a lead only after a salesperson clicks **Approve**.
- **AI Lead Assistant (`ai_assistant.py`)**: Sends lead context and customer notes to the Gemini API (`google-genai`) requesting structured JSON output (`summary`, `buying_intent`, `suggested_next_action`, `reason`). Validates responses with Pydantic, caches results in SQLite by note hash, and degrades gracefully on missing keys, rate limits, or invalid responses.
- **Persistent SQLite Storage & Activity Log (`db.py`, `activity_logger.py`)**: Stores live lead records, approved follow-up updates, AI analysis cache, and an immutable audit trail of CRM check runs, duplicate detections, overdue detections, AI calls, and human approvals.
- **Interactive SaaS Dashboard (`app.py`)**: Clean white/navy/blue Streamlit dashboard featuring KPI overview cards, a prominent **Run CRM Checks** button, search/filterable lead table, side-by-side duplicate review, approval controls, AI insights, and filterable activity logs.

---

## Architecture

```
data/leads.csv (Seed Dataset)
       │
       ▼
   db.py (SQLite: leads, ai_analyses, activity_logs)
       │
       ▼
crm_workflow.py (Orchestrates "Run CRM Checks")
  ├── priority_engine.py      -> Deterministic High / Medium / Low + reason
  ├── duplicate_detector.py   -> Normalized email/phone matching (flag only)
  ├── followup_manager.py     -> Overdue/missing detection + human approval
  ├── ai_assistant.py         -> Gemini structured JSON note analysis + fallback
  └── activity_logger.py      -> Persistent SQLite audit trail
       │
       ▼
    app.py (Streamlit SaaS Dashboard)
```

---

## Technology Stack

- **Python** 3.11+
- **Streamlit** (interactive frontend)
- **Pandas** (CSV ingestion and tabular data formatting)
- **Google Gemini API** via `google-genai` SDK + `pydantic` structured validation
- **SQLite** (`sqlite3` standard library for persistence and audit logs)
- **python-dotenv** (environment variable management)
- **Pytest** (automated unit and workflow tests)

---

## Folder Structure

```text
crm/
├── .streamlit/
│   └── config.toml         # Light SaaS theme configuration
├── data/
│   └── leads.csv           # 5 sample leads (seeded into SQLite on first run)
├── tests/
│   └── test_crm.py         # Pytest suite covering rules, approvals, and AI failures
├── .env.example            # Template for GEMINI_API_KEY and reference date
├── .gitignore              # Excludes .env, SQLite db, caches, virtualenvs
├── activity_logger.py      # SQLite activity log writer/reader
├── ai_assistant.py         # Gemini structured JSON integration & error handling
├── app.py                  # Streamlit dashboard UI
├── crm_workflow.py         # End-to-end CRM check pipeline & AI cache integration
├── db.py                   # SQLite schema, CSV seeding, and record updates
├── duplicate_detector.py   # Email/phone normalization & duplicate group flagging
├── followup_manager.py     # Overdue/missing follow-up detection & human approvals
├── priority_engine.py      # Deterministic lead priority scoring engine
├── pytest.ini              # Pytest configuration
├── requirements.txt        # Python dependencies
└── README.md               # Documentation
```

---

## Setup & Installation

### 1. Create and Activate a Virtual Environment

```bash
python3 -m venv .venv
source .venv/bin/activate        # macOS / Linux
# .venv\Scripts\activate         # Windows PowerShell
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure the Gemini API Key

Copy `.env.example` to `.env` and add your Gemini API key from Google AI Studio:

```bash
cp .env.example .env
```

Edit `.env`:

```env
GEMINI_API_KEY=your_real_gemini_api_key
GEMINI_MODEL=gemini-2.5-flash
CRM_REFERENCE_DATE=2026-12-04
```

> **Security Note:** Never commit `.env` or hardcode API keys in source code. If `GEMINI_API_KEY` is omitted or invalid, the dashboard displays a clear notice while all deterministic CRM checks continue operating normally.

---

## Running the Application

Start the Streamlit dashboard locally:

```bash
streamlit run app.py
```

Then open the local URL printed in the terminal (typically `http://localhost:8501`) and click **Run CRM Checks**.

---

## Running Tests

The test suite mocks Gemini API responses so no real API key or network access is required:

```bash
pytest -v
```

---

## Sample Expected Results (Reference Date: `2026-12-04`)

| Lead ID | Name | Company | Expected Priority | Follow-up Audit | Duplicate Flag |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **L-101** | Kabir Shah | BrightPath Consulting | **High** (demo by Dec 7, decision-maker joining) | **Overdue** (`2026-12-02`, 2 days overdue) | Clear |
| **L-102** | Mira Joshi | EchoWorks | **Medium** (active studio inquiry, no hard deadline) | **Missing** (suggests `2026-12-05`) | Clear |
| **L-103** | Riya Shah | Northstar Media | **Low** (exploring options for next quarter) | **Missing** (suggests `2026-12-11`) | Clear |
| **L-104** | Aarav Mehta | PixelNest Studio | **High** (20+ episodes/month + pricing inquiry) | **Scheduled** (`2026-12-05`) | **Duplicate** (matches `L-105`) |
| **L-105** | Aarav Mehta | PixelNest Studio | **Medium** (repeat form submission) | **Missing** (suggests `2026-12-05` after dup review) | **Duplicate** (matches `L-104`) |

---

## Design Decisions & Limitations

- **Deterministic Rules vs. LLM**: Priority scoring, duplicate detection, and overdue date math run in pure Python so results are 100% reproducible, explainable, and resilient to LLM downtime. Gemini is used strictly for summarizing free-text customer notes and recommending contextual next actions.
- **Human-in-the-Loop Safety**: Duplicate records are flagged side by side (`Pending Manual Review`) rather than deleted or merged. Follow-up dates are never overwritten automatically; a salesperson must click **Approve** to commit a date change to SQLite.
- **Caching & Cost Control**: Successful Gemini responses are cached in SQLite (`ai_analyses`) keyed by a SHA-256 hash of the lead fields and model name, avoiding repeat API calls on unchanged notes unless manually refreshed.
- **Prototype Scope**: Uses local CSV seeding + SQLite rather than external CRM webhooks or email sending. Keyword-based priority rules work cleanly for typical B2B notes and can be extended easily via `priority_engine.py`.
