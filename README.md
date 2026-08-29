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
