"""Offline/mock and optional live chat-completion client."""

import os
import time

import mock_llm
import requests


BASE_DELAY = 0.05


def call_llm(messages, temperature=0.0, max_tokens=300):
    """Call the configured chat endpoint and return response text."""
    key = os.getenv("LLM_API_KEY", "mock-key")
    headers = {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": "openai/gpt-4o-mini",
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    for retry_number in range(4):
        if os.getenv("LLM_MODE", "mock").lower() == "live":
            url = os.getenv("LLM_URL")
            if not url:
                raise RuntimeError("LLM_URL must be set when LLM_MODE=live")
            response = requests.post(url, headers=headers, json=payload, timeout=30)
        else:
            response = mock_llm.post(mock_llm.URL, headers=headers, json=payload)

        if response.status_code == 200:
            body = response.json()
            choice = body["choices"][0]
            finish_reason = choice.get("finish_reason")
            if finish_reason == "length":
                print("Warning: model response was truncated (finish_reason=length).")
            return choice["message"]["content"]

        if response.status_code == 429:
            if retry_number < 3:
                time.sleep(BASE_DELAY * (2 ** retry_number))
                continue
            raise RuntimeError("LLM request failed with status 429 after 3 retries")

        if response.status_code in (400, 401, 404):
            detail = ""
            try:
                detail = response.text
            except AttributeError:
                pass
            raise RuntimeError(
                f"LLM request failed with status {response.status_code}"
                + (f": {detail}" if detail else "")
            )

        raise RuntimeError(
            f"LLM request failed with unexpected status {response.status_code}"
        )

