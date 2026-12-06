"""demo_client.py -- Part D task 1 demonstrations (a)-(d) for the README."""
import mock_llm
import llm_client as lc

PAY = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}


def main():
    """Run the four demonstrations, calling mock_llm.reset() before each."""
    mock_llm.reset()
    r401 = mock_llm.post(mock_llm.URL, headers={}, json=PAY).status_code
    mock_llm.reset()
    r404 = mock_llm.post("https://example.com/x", headers={"Authorization": "Bearer k"}, json=PAY).status_code
    print("(a) no Authorization header ->", r401, "| wrong URL ->", r404)
    for label, kw in [("empty key", {"api_key": ""}), ("wrong url", {"url": "https://example.com/x"})]:
        mock_llm.reset()
        try:
            lc.call_llm([{"role": "user", "content": "hi"}], **kw)
        except lc.LLMError as e:
            print(f"    client raises LLMError for {label}: {e}")
    mock_llm.reset()
    resp = mock_llm.post(mock_llm.URL, headers={"Authorization": "Bearer k"},
                         json={**PAY, "max_tokens": 3, "messages": [{"role": "user", "content": "hello"}]})
    print("(b) max_tokens=3 -> finish_reason", resp.json()["choices"][0]["finish_reason"],
          "| text:", repr(resp.json()["choices"][0]["message"]["content"]))
    mock_llm.reset()
    alone = lc.call_llm([{"role": "user", "content": "What is my name?"}])
    mock_llm.reset()
    withmem = lc.call_llm([{"role": "user", "content": "My name is Asha."},
                           {"role": "assistant", "content": "Nice to meet you, Asha."},
                           {"role": "user", "content": "What is my name?"}])
    print("(c) alone ->", alone, "| with history ->", withmem)
    mock_llm.reset()
    lc.reset_stats()
    for _ in range(30):
        lc.call_llm([{"role": "user", "content": "Say hello"}])
    print("(d) 30 calls: recovered rate limits", lc.STATS["rate_limited"], "| total post calls", mock_llm._state["calls"])


if __name__ == "__main__":
    main()
