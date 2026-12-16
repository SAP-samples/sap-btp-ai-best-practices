"""Single source of truth for the LLM model used by every endpoint.

All routers (simple LLM demo, LangGraph agent demo, UI agent) import the model
name and reasoning effort from here instead of hardcoding them, so switching
the model for the whole API is one environment variable.

Environment variables:
    LLM_MODEL: Gen AI Hub proxy model name. Defaults to ``gpt-6-luna``.
    LLM_REASONING_EFFORT: Reasoning effort sent to the OpenAI Responses API
        (``none``, ``minimal``, ``low``, ``medium``, ``high``). Defaults to ``low``.
"""

import os

from dotenv import load_dotenv

# Load api/.env before reading the variables, matching the other modules
load_dotenv()

DEFAULT_MODEL = os.getenv("LLM_MODEL", "gpt-6-luna")
DEFAULT_REASONING_EFFORT = os.getenv("LLM_REASONING_EFFORT", "low")
