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

def build_model() -> ChatGroq:

    return ChatGroq(
        model= "llama-3.1-8b-instant",
        temperature= 0,
        max_retries= 2,
        timeout = 90,
    )


class State(TypedDict):
    topic: str
    draft: str
    feedback: str # reviewr agent er jonno
    decision: str
    revision_count: str