# so now we are creating a ghraph so first thing we need to create is a state

import os

# 1) typed dictionary -> most common approach

from typing import TypedDict

class State(TypedDict):
    topic : str
    summary : str
    score : str

# 2) pydantic approach -> it is good for validation and type checking

from pydantic import BaseModel, field_validator

class State(BaseModel):
    topic : str
    summary : str= ""
    score : int

    @field_validator("score")
    def score_positive(cls, v):
        if v < 0:
            raise ValueError("Score must be positive")
        return v

# python data classes
# standard python dataclass but rearly used

from dataclasses import dataclass,feild

@dataclass
class state:
    topic : str = ""
    summary : str = ""
    message: list = feild(default_factory=list)

from langgraph.graph import MessageState

class State(MessageState):
    # just add the attributes you want to add to the state
    user_name : str = ""
    language : str = "en"
   