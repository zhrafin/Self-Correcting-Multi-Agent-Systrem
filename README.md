# Self-Correcting Multi-Agent System

A FastAPI application that runs a self-correcting AI agent workflow using three agents:

- **Writer Agent**: Creates a beginner-friendly answer.
- **Reviewer Agent**: Checks the answer using quality rules.
- **Reviser Agent**: Improves the answer based on reviewer feedback.

The system repeats the review and revision cycle until the answer passes or reaches the maximum revision limit.

---

## Workflow Pipeline

![Agent Workflow](images/workflow.png)

```text
User Topic
    ↓
Writer Agent
    ↓
Reviewer Agent
    ↓
 ┌───────────────┐
 │               │
PASS          REVISE
 │               │
 ↓               ↓
Final        Reviser Agent
Answer            ↓
              Reviewer Agent
````

---

## Screenshots

### Home Interface

![Home Page](images/home-page.png)

### Agent Execution Trace

![Execution Trace](images/execution-trace.png)

### Final Answer Output

![Final Output](images/final-output.png)

---

## Features

* FastAPI web application
* LangGraph agent workflow
* Writer → Reviewer → Reviser loop
* Automatic answer evaluation
* Self-correction through feedback
* Configurable AI models
* Revision limit control
* Agent execution timeline

---

## Project Structure

```text
.
├── app.py
├── backend.py
├── templates/
│   └── index.html
├── static/
│   ├── app.js
│   └── style.css
├── .env
└── README.md
```

---

## Setup

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Configure Environment Variables

Create a `.env` file:

```env
GROQ_API_KEY=your_key

DO_WRITER_MODEL=openai/gpt-oss-20b
DO_REVIEWER_MODEL=qwen/qwen3.8-27b
DO_REVISER_MODEL=openai/gpt-oss-120b

MAX_REVISIONS=3
```

---

## Run Application

```bash
python app.py
```

Open:

```text
http://localhost:8000
```

---

## Reviewer Rules

The Reviewer checks:

1. The answer is easy for beginners.
2. The answer contains an everyday analogy.
3. The answer contains a small concrete example.
4. The answer stays focused on the requested topic.

If any rule fails, the Reviewer sends feedback to the Reviser Agent.

---

## Tech Stack

* Python
* FastAPI
* LangGraph
* LangChain
* ChatGroq
* HTML
* CSS
* JavaScript

```
```
