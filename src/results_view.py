"""Review and summarize a completed comparison run."""

import pandas as pd
import streamlit as st

CATEGORY_LABELS = {
    "factual_change": "Facts changed",
    "format_break": "Format changed",
    "length_change": "Length changed",
    "refusal_change": "Refusal changed",
    "tone_shift": "Tone changed",
    "call_failed": "Response unavailable",
    "judge_failed": "Judge unavailable",
    "parse_error": "Invalid judge response",
    "none": "No meaningful change",
}
OUTCOMES = ("Drift flagged", "No drift", "Unscored")
SEVERITY_RANK = {"high": 0, "medium": 1, "low": 2}


def outcome(result):
    verdict = result["drift"].get("drift_detected")
    if verdict is True:
        return "Drift flagged"
    if verdict is False:
        return "No drift"
    return "Unscored"


def category_label(result):
    category = result["drift"].get("drift_category", "none")
    return CATEGORY_LABELS.get(category, category.replace("_", " ").capitalize())


def review_priority(result):
    status = outcome(result)
    if status == "Drift flagged":
        return SEVERITY_RANK.get(result["drift"].get("severity"), 2)
    return 3 if status == "Unscored" else 4


def render_comparison(result, saved_baseline):
    labels = ("Saved response", "Current response") if saved_baseline else ("Baseline", "Comparison")
    for column, label, output in zip(st.columns(2), labels, (result["output_a"], result["output_b"])):
        with column:
            st.markdown(f"**{label}**")
            st.caption(output["model"])
            if output.get("error"):
                st.error(output["error"])
            else:
                tokens = output.get("total_tokens")
                usage = f"{tokens:,} total tokens" if isinstance(tokens, int) else "Token usage unavailable"
                st.caption(f"{output['latency_seconds']:.2f} s response time · {usage}")
                st.write(output["text"])

    st.markdown("**Drift verdict**")
    drift = result["drift"]
    status = outcome(result)
    explanation = f"**{category_label(result)}** · {drift.get('explanation', '')}"
    if status == "Drift flagged":
        severity = drift.get("severity", "unknown").capitalize()
        st.warning(f"**{severity} severity** · {explanation}")
    elif status == "Unscored":
        st.error(explanation)
    else:
        st.success(explanation)

    if drift.get("evaluation_method") == "exact_match":
        st.caption("Evaluated locally by exact text match.")
    elif drift.get("fallback_from"):
        st.caption(f"Evaluated by {drift['judge_model']} after {drift['fallback_from']} failed.")
    elif drift.get("judge_model"):
        st.caption(f"Evaluated by {drift['judge_model']}.")


def render_results(results, *, key, saved_baseline=False):
    if not results:
        return

    rows = pd.DataFrame([
        {
            "Model": result["output_b"]["model"],
            "Outcome": outcome(result),
            "Change": category_label(result),
            "Response time (s)": (
                result["output_b"]["latency_seconds"] if not result["output_b"].get("error") else None
            ),
        }
        for result in results
    ])
    total = len(results)
    flagged = int(rows["Outcome"].eq("Drift flagged").sum())
    unscored = int(rows["Outcome"].eq("Unscored").sum())
    scored = total - unscored
    high = sum(outcome(result) == "Drift flagged" and result["drift"].get("severity") == "high"
               for result in results)
    skipped = sum(result["drift"].get("evaluation_method") == "exact_match" for result in results)

    st.divider()
    st.header("Run results")
    st.caption(f"Baseline model · {results[0]['output_a']['model']}")
    with st.container(border=True):
        rate, coverage, urgent = st.columns(3)
        rate.metric("Drift rate", f"{flagged / scored:.0%}" if scored else "Unavailable",
                    help="Flagged comparisons divided by scored comparisons.")
        rate.caption(f"{flagged} of {scored} scored comparisons flagged" if scored else "No comparisons scored")
        coverage.metric("Scored comparisons", f"{scored} / {total}")
        coverage.caption(f"{unscored} unscored" if unscored else "Every comparison has a verdict")
        urgent.metric("High-severity changes", high)
        urgent.caption("Start your review here" if high else "None flagged in this run")

    if unscored:
        st.warning(f"{unscored} comparison(s) had no verdict and are excluded from the drift rate. "
                   "Select Unscored under Model responses to see the errors.")

    review, overview = st.tabs(["Model responses", "Overview"])
    with overview:
        left, right = st.columns(2)
        with left:
            st.subheader("Comparison outcomes")
            outcome_counts = rows["Outcome"].value_counts().reindex(OUTCOMES, fill_value=0)
            st.bar_chart(outcome_counts.rename("Comparisons"))
        with right:
            st.subheader("What changed")
            changes = rows.loc[rows["Outcome"] == "Drift flagged", "Change"].value_counts()
            if changes.empty:
                st.caption("No drift categories recorded for this run.")
            else:
                st.bar_chart(changes.rename("Flagged comparisons"))

        st.subheader("By comparison model")
        model_rows = []
        for model, group in rows.groupby("Model", sort=False):
            counts = group["Outcome"].value_counts()
            model_flagged = counts.get("Drift flagged", 0)
            model_unscored = counts.get("Unscored", 0)
            model_scored = len(group) - model_unscored
            median = group["Response time (s)"].median() if group["Response time (s)"].notna().any() else None
            model_rows.append({
                "Model": model,
                "Flagged / scored": f"{model_flagged} / {model_scored}",
                "Unscored": model_unscored,
                "Median response time (s)": round(median, 2) if median is not None else None,
            })
        st.dataframe(model_rows, hide_index=True)
        st.caption("Response time is for successful comparison-model requests. "
                   f"Identical responses skipped {skipped} judge call(s).")

    with review:
        prompts = list(dict.fromkeys(result["prompt"] for result in results))
        prompt = None
        if len(prompts) > 1:
            prompt = st.selectbox("Prompt", [None, *prompts], key=f"{key}_prompt",
                                  format_func=lambda value: "All prompts" if value is None else value)
        filter_col, model_col = st.columns(2)
        status = filter_col.selectbox("Outcome", ("All outcomes", *OUTCOMES), key=f"{key}_outcome")
        models = rows["Model"].unique().tolist()
        model = model_col.selectbox("Comparison model", ["All models", *models], key=f"{key}_model")
        visible = [
            result for result in sorted(results, key=review_priority)
            if (prompt is None or result["prompt"] == prompt)
            and (status == "All outcomes" or outcome(result) == status)
            and (model == "All models" or result["output_b"]["model"] == model)
        ]
        st.caption(f"Showing {len(visible)} of {total} comparisons")
        for index, result in enumerate(visible):
            prompt_preview = " ".join(result["prompt"].split())
            if len(prompt_preview) > 68:
                prompt_preview = prompt_preview[:67] + "…"
            label = f"{outcome(result)} · {result['output_b']['model']} · {prompt_preview}"
            with st.expander(label, expanded=index == 0):
                st.markdown("**Prompt**")
                st.text(result["prompt"])
                render_comparison(result, saved_baseline)
