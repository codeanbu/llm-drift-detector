"""Send xAI chat requests using the project's HTTP client."""

import os

import httpx


def xai_chat(model, prompt, **options):
    key = os.getenv("XAI_API_KEY")
    if not key:
        raise ValueError("Set XAI_API_KEY to use Grok.")
    response = httpx.post(
        "https://api.x.ai/v1/chat/completions",
        headers={"Authorization": f"Bearer {key}"},
        json={"model": model, "messages": [{"role": "user", "content": prompt}], **options},
        timeout=60,
    )
    response.raise_for_status()
    return response.json()
