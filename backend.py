import json
import os
import re
from typing import Literal, TypedDict

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field, ValidationError

load_dotenv()


DEFAULT_MODEL = os.getenv("DO_MODEL", "llama-3.1-8b-instant")
WRITER_MODEL = os.getenv("DO_WRITER_MODEL", "DEFAULT_MODEL")
REVIEWER_MODEL = os.getenv("DO_REVIEWER_MODEL", "DEFAULT_MODEL")
REVISER_MODEL = os.getenv("DO_REVISER_MODEL", "DEFAULT_MODEL")

MAX_REVISIONS = int(os.getenv("MAX_REVISIONS", "3"))

def effective_model(direct_model: str) -> str:
    return direct_model


def build_model() -> ChatGroq:

    return ChatGroq(
        model= "llama-3.1-8b-instant",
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


class State(TypedDict):
    topic: str
    draft: str
    feedback: str # reviewr agent er jonno
    decision: str
    revision_count: str


