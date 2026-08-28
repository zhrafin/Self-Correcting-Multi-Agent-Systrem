import json
import os
import re
from typing import Literal, TypedDict

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field, ValidationError

load_dotenv()


def build_model() -> ChatGroq:

    return ChatGroq(
        model="llama-3.1-8b-instant",
        temperature= 0,
        max_retries= 2,
        timeout = 90,
    )