from __future__ import annotations

import json
import os
import random
import re
import time
from typing import Any

import logger

try:
    from google import genai
    from google.genai import types as genai_types
except ImportError:
    genai = None
    genai_types = None

REQUEST_TIMEOUT_MS = int(os.environ.get("GMR_TIMEOUT_MS", "90000"))
ENV_KEY = "GEMINI_API_KEY"

FAST_MODEL = os.environ.get("GMR_FAST_MODEL", "gemini-3.5-flash-lite")
MAIN_MODEL = os.environ.get("GMR_MAIN_MODEL", "gemini-2.5-flash")
MAX_WORKERS = int(os.environ.get("GMR_MAX_WORKERS", "10"))


class MissingAPIKeyError(RuntimeError):
    pass


def has_api_key() -> bool:
    return bool(os.environ.get(ENV_KEY, "").strip())


def require_api_key(context: str = "Gemini API") -> str:
    key = os.environ.get(ENV_KEY, "").strip()
    if not key:
        raise MissingAPIKeyError(
            f"{ENV_KEY} is not set — {context} cannot run. "
            f"Add {ENV_KEY}=<your key> to a .env file in the project root and restart the server."
        )
    return key


def build_client(context: str = "Gemini API") -> Any:
    key = require_api_key(context)
    if genai is None:
        raise RuntimeError("google-genai is not installed")
    return genai.Client(
        api_key=key,
        http_options=genai_types.HttpOptions(timeout=REQUEST_TIMEOUT_MS),
    )


def preflight(context: str = "pipeline") -> None:
    require_api_key(context)


def make_config(
    model: str,
    system_instruction: str,
    response_schema: dict[str, Any],
    temperature: float = 0.0,
    thinking_budget: int | None = 0,
) -> dict[str, Any]:
    """Builds generation config with thinking controls compatible with the selected model."""
    cfg: dict[str, Any] = {
        "system_instruction": system_instruction,
        "response_mime_type": "application/json",
        "response_schema": response_schema,
        "temperature": temperature,
    }
    if thinking_budget is not None:
        if model.split("/")[-1].startswith("gemini-3.5-") and thinking_budget == 0:
            thinking_config = {"thinking_level": "minimal"}
            if genai_types is not None and hasattr(genai_types, "ThinkingConfig"):
                cfg["thinking_config"] = genai_types.ThinkingConfig(**thinking_config)
            else:
                cfg["thinking_config"] = thinking_config
        else:
            if genai_types is not None and hasattr(genai_types, "ThinkingConfig"):
                cfg["thinking_config"] = genai_types.ThinkingConfig(thinking_budget=thinking_budget)
            else:
                cfg["thinking_config"] = {"thinking_budget": thinking_budget}
    return cfg


def parse_json_response(text: str) -> dict[str, Any]:
    cleaned = (text or "").strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.DOTALL).strip()
    return json.loads(cleaned, strict=False)


def generate_json(
    api: Any,
    *,
    model: str,
    prompt: str,
    system_instruction: str,
    response_schema: dict[str, Any],
    thinking_budget: int | None = 0,
    max_retries: int = 3,
    stage: str = "GEMINI",
) -> dict[str, Any]:
    """Executes structured JSON generation with compatible thinking controls and transient backoff."""
    use_thinking: int | None = thinking_budget
    last_err: Exception | None = None

    for attempt in range(1, max_retries + 1):
        try:
            config = make_config(
                model=model,
                system_instruction=system_instruction,
                response_schema=response_schema,
                temperature=0.0,
                thinking_budget=use_thinking,
            )
            response = api.models.generate_content(
                model=model,
                contents=[prompt],
                config=config,
            )
            return parse_json_response(response.text or "{}")
        except Exception as exc:
            last_err = exc
            err_text = str(exc)
            if use_thinking is not None and "thinking" in err_text.casefold() and ("400" in err_text or "invalid" in err_text.casefold() or "validation" in err_text.casefold()):
                use_thinking = None
                continue
            retryable = any(
                token in err_text
                for token in ("429", "500", "502", "503", "504", "DEADLINE_EXCEEDED", "RESOURCE_EXHAUSTED", "timed out")
            )
            if not retryable or attempt == max_retries:
                break
            delay = min(12.0, (1.5 ** attempt) + random.uniform(0.1, 0.6))
            logger.event(stage, "retry_transient", attempt=attempt, delay_s=round(delay, 2), error=err_text[:140])
            time.sleep(delay)

    raise RuntimeError(f"{stage} Gemini call failed after {max_retries} attempts: {last_err}") from last_err
