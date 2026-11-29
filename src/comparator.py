"""Generate and compare responses across model providers."""

import os
import time
from concurrent.futures import ThreadPoolExecutor
from dotenv import load_dotenv
from src.xai_client import xai_chat
from google import genai as google_genai
from src.judge import judge_drift
from src.models import AVAILABLE_MODELS

load_dotenv()

MAX_PARALLEL_GENERATIONS = 2

def _call_xai(prompt: str, model: str, temperature: float):
    response = xai_chat(model, prompt, temperature=temperature)
    return {
        "text": response["choices"][0]["message"]["content"],
        "total_tokens": (response.get("usage") or {}).get("total_tokens"),
    }


def _call_gemini(prompt: str, model: str, temperature: float):
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        raise ValueError("Set GEMINI_API_KEY to run Gemini models.")
    with google_genai.Client(api_key=key, http_options={"timeout": 60000}) as client:
        response = client.models.generate_content(
            model=model, contents=prompt, config={"temperature": temperature}
        )
    return {
        "text": response.text,
        "total_tokens": response.usage_metadata.total_token_count if response.usage_metadata else None,
    }



PROVIDER_CALLERS = {
    "xai": _call_xai,
    "gemini": _call_gemini,
}


def run_model(prompt: str, model: str, temperature: float = 1.0) -> dict:
    """
    Route a call to whichever provider owns `model`, per AVAILABLE_MODELS.
    Wrapped in try/except so one failed call doesn't crash a whole batch.
    """
    provider = AVAILABLE_MODELS.get(model)
    if provider is None:
        return {
            "text": f"[ERROR: unknown model '{model}' -- not in src/models.py]",
            "latency_seconds": 0,
            "total_tokens": None,
            "model": model,
            "temperature": temperature,
            "error": f"Unknown model: {model}",
        }

    start = time.perf_counter()
    try:
        result = PROVIDER_CALLERS[provider](prompt, model, temperature)
        if not isinstance(result["text"], str) or not result["text"].strip():
            raise ValueError("The model returned an empty response.")
        latency = time.perf_counter() - start
        return {
            "text": result["text"],
            "latency_seconds": round(latency, 2),
            "total_tokens": result["total_tokens"],
            "model": model,
            "temperature": temperature,
            "error": None,
        }
    except Exception as e:
        latency = time.perf_counter() - start
        return {
            "text": f"[ERROR calling {model}: {e}]",
            "latency_seconds": round(latency, 2),
            "total_tokens": None,
            "model": model,
            "temperature": temperature,
            "error": str(e),
        }


def compare(prompt: str, model_a: str, model_b: str,
            temp_a: float = 1.0, temp_b: float = 1.0) -> dict:
    """Run one prompt through two model configs (any provider mix), then judge the drift."""
    result_a = run_model(prompt, model_a, temp_a)
    result_b = run_model(prompt, model_b, temp_b)

    return compare_outputs(prompt, result_a, result_b)


def compare_outputs(prompt, result_a, result_b):
    """Evaluate two responses, using the judge for differences in text."""
    if result_a["error"] or result_b["error"]:
        drift = {
            "drift_detected": None,
            "drift_category": "call_failed",
            "severity": "unknown",
            "explanation": "One or both model calls failed -- see output_a/output_b error fields.",
        }
    elif result_a["text"] == result_b["text"]:
        drift = {
            "drift_detected": False,
            "drift_category": "none",
            "severity": "low",
            "explanation": "Both model responses are identical.",
            "evaluation_method": "exact_match",
        }
    else:
        try:
            drift = {
                **judge_drift(prompt, result_a["text"], result_b["text"]),
                "evaluation_method": "llm_judge",
            }
        except Exception as error:
            drift = {
                "drift_detected": None,
                "drift_category": "judge_failed",
                "severity": "unknown",
                "explanation": str(error),
            }

    return {
        "prompt": prompt,
        "output_a": result_a,
        "output_b": result_b,
        "drift": drift,
    }


def compare_multi(prompt: str, baseline_model: str, other_models: list) -> list:
    """Compare ONE baseline model against SEVERAL other models (any provider mix)."""
    candidates = list(dict.fromkeys(model for model in other_models if model != baseline_model))
    if not candidates:
        return []

    models = [baseline_model, *candidates]
    with ThreadPoolExecutor(max_workers=MAX_PARALLEL_GENERATIONS) as executor:
        responses = list(executor.map(lambda model: run_model(prompt, model), models))

    baseline, *comparisons = responses
    return [compare_outputs(prompt, baseline, response) for response in comparisons]


if __name__ == "__main__":
    # --- Try it yourself: run `python -m src.comparator` from the project root ---
    # This compares across PROVIDERS -- Grok vs Gemini on the same prompt.
    import json

    result = compare(
        prompt="Explain what a REST API is in 2 sentences.",
        model_a="grok-4.6",
        model_b="gemini-3.6-flash",
    )
    print(json.dumps(result, indent=2))