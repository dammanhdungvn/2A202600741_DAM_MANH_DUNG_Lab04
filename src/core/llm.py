"""
Core LLM provider module for the OrderDesk Agent Lab.

Architecture:
- Provider pattern: each provider is a function that returns a LangChain chat model.
- Adding a new provider requires only adding a new branch in `build_chat_model`.
- All providers share the same interface: (model_name, temperature) → ChatModel.

Security:
- API keys are loaded exclusively from environment variables.
- No secrets are hardcoded or logged.

Supported providers:
- "google"  → langchain_google_genai.ChatGoogleGenerativeAI
- "ollama"  → langchain_ollama.ChatOllama  (local)
- "qwen"    → langchain_openai.ChatOpenAI  (Alibaba DashScope compatible-mode)
"""

from __future__ import annotations

import json
import os
import re
from typing import Any

from dotenv import load_dotenv

# Load .env once at import time so all callers benefit immediately.
load_dotenv(override=True)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SUPPORTED_PROVIDERS = ("google", "ollama", "qwen")

# Qwen DashScope compatible-mode base URL (international / Singapore region).
# Override via QWEN_BASE_URL env var if you use a different endpoint.
_QWEN_DEFAULT_BASE_URL = "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _require_env(key: str) -> str:
    """Return environment variable value or raise a clear error."""
    value = os.getenv(key)
    if not value:
        raise EnvironmentError(
            f"Required environment variable '{key}' is not set. "
            "Add it to your .env file before running the agent."
        )
    return value


# ---------------------------------------------------------------------------
# Public utilities
# ---------------------------------------------------------------------------


def normalize_content(raw: Any) -> str:
    """
    Safely coerce any LangChain message content to a plain string.

    Handles:
    - Plain strings (most models)
    - Dicts with a ``text`` key (some Gemini responses)
    - Lists of mixed content blocks (multi-modal responses)
    """
    if isinstance(raw, str):
        return raw.strip()
    if isinstance(raw, dict):
        text = raw.get("text")
        return str(text).strip() if text is not None else str(raw).strip()
    if isinstance(raw, list):
        parts: list[str] = []
        for item in raw:
            text = normalize_content(item)
            if text:
                parts.append(text)
        return "\n".join(parts).strip()
    return str(raw).strip()


def extract_json_object(raw: Any) -> dict[str, Any]:
    """
    Extract the first JSON object from a model response.

    Strips markdown code fences before parsing so the judge model can
    return bare JSON or fenced JSON interchangeably.
    """
    text = normalize_content(raw)
    if "```" in text:
        blocks = re.findall(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
        if blocks:
            text = blocks[0].strip()
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("No JSON object found in model output.")
    return json.loads(text[start : end + 1])


# ---------------------------------------------------------------------------
# Provider factory
# ---------------------------------------------------------------------------


def build_chat_model(
    *,
    provider: str = "google",
    model_name: str | None = None,
    temperature: float = 0.0,
    allow_fallbacks: bool = True,
):
    """
    Build and return a LangChain-compatible chat model for the given provider.

    Parameters
    ----------
    provider:
        One of ``"google"``, ``"ollama"``, or ``"qwen"``.
        To add a new provider in the future, add a new branch here and
        create the corresponding ``langchain_*`` import.
    model_name:
        Override the default model.  When ``None``, the model is read from
        the environment variable for that provider.
    temperature:
        Sampling temperature.  Use 0.0 for deterministic grading.
    allow_fallbacks:
        If True, returns a model wrapped with automatic fallback providers
        to resist rate-limiting (429) or quota exhaustion (403) errors.

    Returns
    -------
    A LangChain ``BaseChatModel`` or Runnable wrapper.
    """
    load_dotenv(override=True)
    env_use_model = os.getenv("USE_MODEL")
    if env_use_model:
        model_lower = env_use_model.lower()
        if "qwen" in model_lower:
            detected_provider = "qwen"
        elif "gemini" in model_lower or "google" in model_lower:
            detected_provider = "google"
        elif "ollama" in model_lower:
            detected_provider = "ollama"
        else:
            detected_provider = "google"
        
        provider = detected_provider
        if model_name is None or "gemini" in str(model_name) or "google" in str(model_name):
            model_name = env_use_model

    if provider == "google":
        from langchain_google_genai import ChatGoogleGenerativeAI  # type: ignore[import]

        model = ChatGoogleGenerativeAI(
            model=model_name or os.getenv("LLM_MODEL", "gemini-2.5-flash-lite"),
            temperature=temperature,
            google_api_key=_require_env("GOOGLE_API_KEY"),
        )

    elif provider == "ollama":
        from langchain_ollama import ChatOllama  # type: ignore[import]

        model = ChatOllama(
            model=model_name or os.getenv("OLLAMA_MODEL", "qwen3.5:3b"),
            base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
            temperature=temperature,
        )

    elif provider == "qwen":
        from langchain_openai import ChatOpenAI  # type: ignore[import]

        target_model = model_name or os.getenv("QWEN_MODEL", "qwen-mt-flash")
        if target_model in ("qwen3.5-flash", "qwen-mt-flash"):
            target_model = "qwen-turbo"

        base_url = os.getenv("QWEN_BASE_URL", _QWEN_DEFAULT_BASE_URL)
        model = ChatOpenAI(
            model=target_model,
            api_key=_require_env("QWEN_API_KEY"),
            base_url=base_url,
            temperature=temperature,
        )
    else:
        raise ValueError(
            f"Unsupported provider: {provider!r}. "
            f"Choose one of: {', '.join(SUPPORTED_PROVIDERS)}."
        )

    # Implement fallback chain for fault tolerance (only if allowed and keys are set)
    if allow_fallbacks:
        fallbacks = []
        # Build Qwen fallback
        if provider != "qwen" and os.getenv("QWEN_API_KEY"):
            try:
                fallback_qwen = build_chat_model(
                    provider="qwen",
                    model_name=os.getenv("QWEN_MODEL", "qwen-turbo"),
                    temperature=temperature,
                    allow_fallbacks=False,
                )
                fallbacks.append(fallback_qwen)
            except Exception:
                pass
        # Build Google fallback
        if provider != "google" and os.getenv("GOOGLE_API_KEY"):
            try:
                fallback_google = build_chat_model(
                    provider="google",
                    model_name=os.getenv("LLM_MODEL", "gemini-2.5-flash-lite"),
                    temperature=temperature,
                    allow_fallbacks=False,
                )
                fallbacks.append(fallback_google)
            except Exception:
                pass

        if fallbacks:
            return model.with_fallbacks(fallbacks)

    return model


# ---------------------------------------------------------------------------
# LLM-as-judge helper (used by grade/scoring.py)
# ---------------------------------------------------------------------------


def judge_answer_with_llm(
    *,
    query: str,
    answer: str,
    rubric: str,
    provider: str,
    model_name: str | None = None,
) -> dict[str, Any]:
    """
    Ask the LLM to grade a student answer against a rubric.

    Returns a dict with keys: ``score`` (0–10), ``verdict``, ``feedback``.
    This function is called by the grader and should not be called by the agent.
    """
    model = build_chat_model(provider=provider, model_name=model_name, temperature=0.0)
    prompt = f"""
You are grading a student order-agent answer.
Return JSON only with:
- score: integer from 0 to 10
- verdict: short string
- feedback: short list of strings

Rubric:
{rubric}

User query:
{query}

Student answer:
{answer}
""".strip()
    payload = extract_json_object(model.invoke(prompt).content)
    score = max(0, min(10, int(payload.get("score", 0))))
    return {
        "score": score,
        "verdict": str(payload.get("verdict", "")).strip(),
        "feedback": [str(item).strip() for item in payload.get("feedback", []) if str(item).strip()],
    }
