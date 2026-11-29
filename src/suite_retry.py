"""Retry incomplete comparisons from an existing test-suite run."""

from src.comparator import compare_outputs, run_model


def retry_unscored(results):
    """Keep scored rows and reuse every successful response from the original run."""
    baselines = {}
    updated = []
    for result in results:
        if result["drift"].get("drift_detected") is not None:
            updated.append(result)
            continue

        prompt = result["prompt"]
        baseline = result["output_a"]
        candidate = result["output_b"]
        if baseline["error"]:
            key = (result["prompt_id"], baseline["model"], baseline["temperature"])
            if key not in baselines:
                baselines[key] = run_model(prompt, baseline["model"], baseline["temperature"])
            baseline = baselines[key]
        if not baseline["error"] and candidate["error"]:
            candidate = run_model(prompt, candidate["model"], candidate["temperature"])

        updated.append({**result, **compare_outputs(prompt, baseline, candidate)})
    return updated
