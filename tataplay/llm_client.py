"""llm_client.py -- a reliable client for the chat-completion API (offline mock by default, live endpoint by configuration)."""
import logging
import os
import time

import mock_llm

log = logging.getLogger("llm_client")
MODEL = "openai/gpt-4o-mini"
BASE_DELAY = 0.05          # seconds; wait before retry n is BASE_DELAY * 2**n
MAX_RETRIES = 3
LIVE_URL = "https://openrouter.ai/api/v1/chat/completions"
STATS = {"rate_limited": 0, "length": 0}      # rate-limited responses recovered; replies cut by max_tokens
LAST = {"finish_reason": None}                # finish_reason of the most recent successful call


class LLMError(RuntimeError):
    """Raised for a non-retryable failure (400, 401, 404) or when retries on 429 are exhausted."""


def reset_stats():
    """Zero the recovered-rate-limit and length counters."""
    STATS["rate_limited"] = 0
    STATS["length"] = 0


def _transport():
    """Return (post_function, url, api_key): the mock by default, requests against the real URL when LLM_MODE=live."""
    if os.environ.get("LLM_MODE", "").lower() == "live":
        import requests                                   # only needed for the live endpoint
        return requests.post, LIVE_URL, os.environ.get("OPENROUTER_API_KEY", "")
    return mock_llm.post, mock_llm.URL, "mock-key"        # any non-empty text is accepted by the mock; not a secret


def call_llm(messages, temperature=0.0, max_tokens=300, url=None, api_key=None):
    """Send a chat request and return the reply text.

    Retries only on HTTP 429 (at most 3 retries, waiting BASE_DELAY * 2**n before retry n); raises LLMError at once for
    400, 401, 404 and any other non-200 status; logs a note when finish_reason is "length". `url` and `api_key` can be
    overridden to demonstrate the error paths.
    """
    post, default_url, default_key = _transport()
    url = default_url if url is None else url
    key = default_key if api_key is None else api_key
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    payload = {"model": MODEL, "messages": messages, "temperature": temperature, "max_tokens": max_tokens}
    for n in range(MAX_RETRIES + 1):
        resp = post(url, headers=headers, json=payload, timeout=30)
        if resp.status_code == 200:
            choice = resp.json()["choices"][0]
            LAST["finish_reason"] = choice["finish_reason"]
            if choice["finish_reason"] == "length":
                STATS["length"] += 1
                log.warning("reply was cut off by max_tokens=%s (finish_reason=length)", max_tokens)
            return choice["message"]["content"]
        if resp.status_code == 429:
            if n < MAX_RETRIES:
                STATS["rate_limited"] += 1
                time.sleep(BASE_DELAY * 2 ** n)
                continue
            raise LLMError("rate limited (429): still failing after 3 retries")
        reasons = {400: "bad request", 401: "unauthorised: missing or invalid API key", 404: "not found: wrong URL"}
        raise LLMError(f"HTTP {resp.status_code} {reasons.get(resp.status_code, 'unexpected error')}: {resp.text}")
    raise LLMError("unreachable")
