from src.suite_retry import retry_unscored
import json
import os
import streamlit as st
from src.results_view import render_results
from src.judge import default_judge_model
from src.comparator import compare_multi, compare_outputs, run_model
from src.report import BASELINE_TEMPERATURE, SUITE_PATH, capture_baseline, load_baseline
from src.models import AVAILABLE_MODELS, DEFAULT_BASELINE

st.set_page_config(page_title="LLM Drift Detector", layout="wide", page_icon=":material/analytics:")
st.title("LLM Drift Detector")
st.caption("Compare model responses and review changes in facts, format, tone, and more.")

with st.sidebar:
    st.header("⚙️ Configuration")
    provider_keys = {"gemini": "GEMINI_API_KEY", "xai": "XAI_API_KEY"}
    configured_models = [
        model for model, provider in AVAILABLE_MODELS.items()
        if os.getenv(provider_keys[provider])
    ]
    model_names = configured_models or list(AVAILABLE_MODELS)
    default_model = DEFAULT_BASELINE if DEFAULT_BASELINE in model_names else model_names[0]
    judge_model = default_judge_model()
    if judge_model:
        st.caption(f"Judge: {judge_model}")
    else:
        st.warning("Set GEMINI_API_KEY or XAI_API_KEY to run and score comparisons.")
    mode = st.radio("Test mode", ["Custom prompt", "Full test suite", "Saved baseline"])
    st.divider()
    baseline_model = st.selectbox(
        "Baseline model", model_names, index=model_names.index(default_model),
        help="The reference model whose responses are compared with each candidate.",
    )
    compare_models = []
    if mode != "Saved baseline":
        candidates = [model for model in model_names if model != baseline_model]
        compare_models = st.multiselect("Comparison models", candidates, default=candidates[:2])
        if not os.getenv(provider_keys["xai"]):
            st.caption("Grok is unavailable. Set XAI_API_KEY in .env and restart Streamlit to enable it.")

# --- Mode 1: Custom prompt, baseline vs N models ---
if mode == "Custom prompt":
    st.subheader("Test a prompt")
    user_prompt = st.text_area("Enter a prompt to test", height=100,
                                placeholder="e.g. Explain quantum computing in 2 sentences.")
    run = st.button("Compare", type="primary")

    if run and (not user_prompt.strip() or not compare_models):
        st.warning("Select at least one comparison model and enter a prompt.")

    if run and user_prompt.strip() and compare_models:
        with st.spinner(f"Comparing {baseline_model} against {len(compare_models)} model(s)..."):
            results = compare_multi(user_prompt, baseline_model, compare_models)
        st.session_state["custom_results"] = results

    render_results(st.session_state.get("custom_results"), key="custom")

# --- Mode 2: Full test suite, baseline vs N models, every prompt ---
elif mode == "Full test suite":
    with SUITE_PATH.open(encoding="utf-8") as f:
        prompt_suite = json.load(f)

    st.subheader("Run the test suite")
    st.caption(f"{len(prompt_suite)} prompts · {len(prompt_suite) * len(compare_models)} planned comparisons")
    if st.button("Run full suite", type="primary", disabled=not compare_models):
        all_results = []
        progress = st.progress(0, text="Running...")
        for i, item in enumerate(prompt_suite):
            results = compare_multi(item["prompt"], baseline_model, compare_models)
            for r in results:
                r["category"] = item["category"]
                r["prompt_id"] = item["id"]
            all_results.extend(results)
            progress.progress((i + 1) / len(prompt_suite), text=f"Running... {item['id']}")
        progress.empty()
        st.session_state["suite_results"] = all_results

    suite_results = st.session_state.get("suite_results", [])
    unscored = sum(result["drift"].get("drift_detected") is None for result in suite_results)
    if unscored:
        retry_slot = st.empty()
        with retry_slot.container():
            st.caption("Retry uses the models from the last run and keeps its scored results.")
            retry = st.button("Retry unscored comparisons")
        if retry:
            with st.spinner(f"Retrying {unscored} unscored comparison(s)..."):
                suite_results = retry_unscored(suite_results)
            st.session_state["suite_results"] = suite_results
            remaining = sum(result["drift"].get("drift_detected") is None for result in suite_results)
            if not remaining:
                retry_slot.empty()
            st.info(f"{unscored - remaining} newly scored · {remaining} still unscored.")
    render_results(suite_results, key="suite")

else:
    with SUITE_PATH.open(encoding="utf-8") as suite_file:
        prompt_suite = json.load(suite_file)

    st.subheader("Compare model behavior over time")
    st.caption("Capture the test suite today and upload the snapshot when you want to check the same model again.")
    if st.button(f"Capture baseline for {baseline_model}"):
        progress = st.progress(0.0, text="Capturing baseline...")
        snapshot = capture_baseline(baseline_model, prompt_suite, progress.progress)
        progress.empty()
        st.session_state["baseline_snapshot"] = snapshot

    if "baseline_snapshot" in st.session_state:
        snapshot = st.session_state["baseline_snapshot"]
        failures = [item for item in snapshot["outputs"] if item["output"]["error"]]
        if failures:
            st.error(f"Baseline capture for {snapshot['model']} failed for {len(failures)} prompt(s).")
            st.write(failures[0]["output"]["error"])
        else:
            st.download_button(
                f"Download {snapshot['model']} baseline",
                json.dumps(snapshot, ensure_ascii=False, indent=2),
                file_name=f"{snapshot['model']}-baseline.json",
                mime="application/json",
            )

    uploaded = st.file_uploader("Upload a baseline snapshot", type=["json"])
    if uploaded is not None:
        data = uploaded.getvalue()
        try:
            saved = load_baseline(data, prompt_suite)
        except (ValueError, UnicodeError) as error:
            st.error(str(error))
        else:
            st.caption(f"Saved model: {saved['model']} | Captured: {saved.get('created_at', 'Unknown')}")
            if saved["model"] not in AVAILABLE_MODELS:
                st.error("This baseline model is no longer configured.")
            elif saved["model"] not in configured_models:
                st.error("Set the API key for this snapshot's model before comparing it.")
            elif st.button("Compare with current responses", type="primary"):
                results = []
                progress = st.progress(0.0)
                for index, entry in enumerate(saved["outputs"], start=1):
                    current = run_model(entry["prompt"], saved["model"], BASELINE_TEMPERATURE)
                    result = compare_outputs(entry["prompt"], entry["output"], current)
                    results.append(result)
                    progress.progress(index / len(prompt_suite))
                progress.empty()
                st.session_state["baseline_comparison"] = (data, results)

            comparison = st.session_state.get("baseline_comparison")
            if comparison is not None and comparison[0] == data:
                render_results(comparison[1], key="snapshot", saved_baseline=True)
