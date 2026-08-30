import json
import os
import re
from typing import Literal, TypedDict

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field, ValidationError

load_dotenv()

# multi agent er jonno multiple, models niye ashchi
DEFAULT_MODEL = os.getenv("DO_MODEL", "llama-3.1-8b-instant")
WRITER_MODEL = os.getenv("DO_WRITER_MODEL", "DEFAULT_MODEL")
REVIEWER_MODEL = os.getenv("DO_REVIEWER_MODEL", "DEFAULT_MODEL")
REVISER_MODEL = os.getenv("DO_REVISER_MODEL", "DEFAULT_MODEL")

MAX_REVISIONS = int(os.getenv("MAX_REVISIONS", "3"))

# built the model ekhane  amra writer reviser and reviewr tin tai create korte
def build_model(model_name: str) -> ChatGroq:

    return ChatGroq(
        model= model_name,
        api_key=os.getenv("GROQ_API_KEY"),
        temperature= 0,
        max_retries= 2,
        timeout = 90,
    )

def writer_model() -> ChatGroq:
    return build_model(WRITER_MODEL)

def reviewer_model() -> ChatGroq:
    return build_model(REVIEWER_MODEL)

def reviser_model() -> ChatGroq:
    return build_model(REVISER_MODEL)


class Review(BaseModel):
    decision: Literal["PASS", "REVISE"] = Field(
        description="PASS only if the answer satisfies every review rule; otherwise REVISE."
    ) 
    feedback: str = Field(
        description="Short, specific feedback. EMpty string when decision is PASS"
    )

#egula shob graph er nodes
class State(TypedDict):
    topic: str #user query
    draft: str
    feedback: str # reviewr agent er jonno
    decision: str
    revision_count: str


def content_to_text(content) -> str:
    """Normalize LangChain response content to plain text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict):
                text = item.get("text") or item.get("content")
                if text:
                    parts.append(str(text))
            else:
                parts.append(str(item))
        return "\n".join(parts).strip()
    return str(content)



# reviewer er text niye oitake check kore correct format e deya
def parse_review(raw_text: str) -> Review:
    """
    Convert reviewer AI response into a validated Review object.
    """

    # Remove extra spaces
    text = raw_text.strip()

    # Step 2: Remove ```json and ```
    text = text.replace("```json", "")
    text = text.replace("```", "")
    text = text.strip()

    # Convert JSON text into Python dictionary
    try:
        review_data = json.loads(text)

    except json.JSONDecodeError:
        raise ValueError(
            "Reviewer did not return valid JSON."
        )


    try:
        review = Review.model_validate(review_data) #data format thik ase naki sheta check using pydantic mode_validate 

    except ValidationError:
        raise ValueError(
            "Reviewer returned the wrong data format."
        )

   
    if review.decision == "PASS": # decision pass ashle feedback lagbe na
        review.feedback = ""

    
    return review



def writer(state: State):
    response = writer_model().invoke(
        [
            {
                "role": "system",
                "content": (
                    "You are the WRITER agent in a self-correcting multi-agent system. "
                    "You are a beginner-friendly teacher. Explain the topic in 120-160 words. "
                    "Use simple language, one everyday analogy, and one tiny example."
                ),
            },
            {"role": "user", "content": f"Explain: {state['topic']}"},
        ]
    )
    return {
        "draft": content_to_text(response.content),
        "feedback": "",
        "decision": "",
        "revision_count": 0,
    }




def reviewer(state: State):
    response = reviewer_model().invoke(
        [
            {
                "role": "system",
                "content": (
                    "You are the REVIEWER agent in a self-correcting multi-agent system. "
                    "Check the answer using ONLY these rules:\n"
                    "1. It is easy for a beginner.\n"
                    "2. It contains an everyday analogy.\n"
                    "3. It contains a tiny concrete example.\n"
                    "4. It stays focused on the requested topic.\n"
                    "If any rule fails, choose REVISE and give one or two precise improvements.\n\n"
                    "Return ONLY valid JSON in exactly this shape:\n"
                    '{"decision":"PASS|REVISE","feedback":"..."}\n'
                    "When the decision is PASS, feedback must be an empty string."
                ),
            },
            {
                "role": "user",
                "content": f"Topic: {state['topic']}\n\nAnswer:\n{state['draft']}",
            },
        ]
    )
    review = parse_review(content_to_text(response.content))
    return {
            "decision": review.decision, 
            "feedback": review.feedback
    }





def reviser(state: State):
    response = reviser_model().invoke(
        [
            {
                "role": "system",
                "content": (
                    "You are the REVISER agent in a self-correcting multi-agent system. "
                    "Improve the answer using the reviewer feedback. Keep it beginner-friendly "
                    "and concise. Return only the improved answer."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Topic: {state['topic']}\n\n"
                    f"Current answer:\n{state['draft']}\n\n"
                    f"Reviewer feedback:\n{state['feedback']}"
                ),
            },
        ]
    )
    return {
        "draft": content_to_text(response.content),
        "revision_count": state["revision_count"] + 1,
    }


# review korar por
def route_after_review(state: State):
    """self-correction loop controller function."""
    if state["decision"] == "PASS":
        return "done"
    if state["revision_count"] >= MAX_REVISIONS:
        return "done"
    return "revise"




builder = StateGraph(State)
builder.add_node("writer", writer)
builder.add_node("reviewer", reviewer)
builder.add_node("reviser", reviser)
builder.add_edge(START, "writer")
builder.add_edge("writer", "reviewer")
builder.add_conditional_edges(
    "reviewer",
    route_after_review,
    {"revise": "reviser", "done": END},
)
builder.add_edge("reviser", "reviewer")
graph = builder.compile()


def get_runtime_info() -> dict:
    return {
        "provider": "ChatGroq",
        "writer_model": WRITER_MODEL,
        "reviewer_model": REVIEWER_MODEL,
        "reviser_model": REVISER_MODEL,
        "max_revisions": MAX_REVISIONS,
    }

def run_workflow(topic: str):
    """Run the graph and return data that both the CLI and FastAPI UI can use."""
    initial_state: State = {
        "topic": topic,
        "draft": "",
        "feedback": "",
        "decision": "",
        "revision_count": 0,
    }

    final_state = initial_state.copy()
    events = []

    for update in graph.stream(initial_state, stream_mode="updates"):
        for node_name, values in update.items():
            final_state.update(values)
            model_for_agent = {
                "writer": WRITER_MODEL,
                "reviewer": REVIEWER_MODEL,
                "reviser": REVISER_MODEL,
            }.get(node_name, DEFAULT_MODEL)

            events.append(
                {
                    "agent": node_name,
                    "draft": values.get("draft", ""),
                    "decision": values.get("decision", ""),
                    "feedback": values.get("feedback", ""),
                    "revision_count": final_state["revision_count"],
                    "provider": "DigitalOcean Serverless Inference",
                    "model": model_for_agent,
                }
            )
    info = get_runtime_info()
    return {
        "topic": topic,
        "events": events,
        "final_answer": final_state["draft"],
        "final_decision": final_state["decision"],
        "revision_count": final_state["revision_count"],
        **info,

    }



if __name__ == "__main__":
    topic = input("Enter a topic (example: What is an AI agent?): ").strip()
    if not topic:
        topic = "What is an AI agent?"
    