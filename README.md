# LLM Drift Detector

Compare Grok and Gemini responses in Streamlit, or save a test-suite snapshot and check the same model again later. The dashboard shows side-by-side responses, latency, token usage, and an LLM judge's verdict on meaningful differences.

## Run locally on Windows

From the folder containing app.py, use Python 3.11 or newer.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Use your installed Python version in the first command. Set GEMINI_API_KEY in a local .env file to compare Gemini models and score them with the Gemini judge. If XAI_API_KEY is set, Grok is available for comparison and becomes the default judge.

## Workflows

- **Custom prompt** compares a single baseline response against the selected models.
- **Full test suite** runs the prompts in prompts/test_suite.json through the same comparison workflow.
- **Saved baseline** captures responses for one model and lets you download the snapshot as JSON. Upload it in a later session and select **Compare with current responses**. The app uses the model and temperature recorded in the snapshot and checks that the prompt suite still matches.

A drift verdict flags a response difference for review. Model output can vary between requests even at temperature zero. Failed or invalid verdicts are shown as unscored and excluded from the drift-rate denominator.

## Read the results

**Drift rate** is flagged comparisons divided by scored comparisons. **Scored comparisons** shows how much of the run received a verdict. **Overview** shows outcomes, change categories, and median response time by comparison model. **Model responses** opens first and shows the exact prompt, both generated answers, and the verdict explanation. Filter by prompt, outcome, or model.

## Evaluation and request usage

For each live prompt, the baseline is generated once and reused across candidates. The app runs up to two generation requests at a time and keeps judge requests sequential. Identical response text is evaluated locally and counts toward **Judge calls skipped**. Differences, including changes in output format, are evaluated by the configured judge. Each result shows the evaluation method or judge model.
