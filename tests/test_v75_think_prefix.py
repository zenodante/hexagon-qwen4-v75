#!/usr/bin/env python3
"""Exercise an isolated v75 server launched with Q4_KVCACHE=0."""

import argparse
import json
import time
import urllib.request


def complete(base_url, messages, *, preserve_thinking=None, max_tokens=128):
    payload = {
        "model": "qwen4-35b-a3b",
        "messages": messages,
        "temperature": 0,
        "max_tokens": max_tokens,
        "enable_thinking": True,
    }
    if preserve_thinking is not None:
        payload["preserve_thinking"] = preserve_thinking
    request = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    start = time.monotonic()
    with urllib.request.urlopen(request, timeout=240) as response:
        result = json.load(response)
    usage = result["usage"]
    return (
        result["choices"][0]["message"],
        usage["prompt_tokens"],
        usage["prompt_tokens_details"]["cached_tokens"],
        result["timings"]["prefill_ms"],
        time.monotonic() - start,
    )


def user(content):
    return {"role": "user", "content": content}


def without_reasoning(message):
    return {key: value for key, value in message.items() if key != "reasoning_content"}


def report(label, result):
    _, prompt, cached, prefill_ms, wall_s = result
    print(f"{label}: cached={cached}, prompt={prompt}, prefill_ms={prefill_ms:.1f}, wall_s={wall_s:.2f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base_url", help="URL of the isolated test server")
    parser.add_argument("--context-lines", type=int, default=0, help="Prepend synthetic records to the first user prompt")
    args = parser.parse_args()

    context = "".join(
        f"Record {i}: Edge service ID {1000 + i} in region west uses retry budget {i % 5 + 1}.\n"
        for i in range(args.context_lines)
    )
    history = [user(context + "What is 2 + 3? Give the final answer as just the number.")]
    first = complete(args.base_url, history)
    report("turn 1", first)
    assert first[2] == 0 and first[0].get("reasoning_content"), first[:3]

    follow_up = user("What is 8 + 5? Give the final answer as just the number.")
    second = complete(args.base_url, [*history, first[0], follow_up], preserve_thinking=False)
    report("turn 2, server strips reasoning", second)
    assert second[2] == first[1], (second[2], first[1])
    assert second[0].get("content", "").strip(), second[0]
    assert second[0].get("reasoning_content"), second[0]

    stripped = [*history, without_reasoning(first[0]), follow_up]
    third = complete(args.base_url, [*stripped, without_reasoning(second[0]), user("What is 6 + 5? Just the number.")])
    report("turn 3, client omits reasoning", third)
    assert third[2] == second[1], (third[2], second[1])

    changed = complete(args.base_url, [user("What is 1 + 1? Just the number.")], max_tokens=8)
    report("unrelated prompt", changed)
    assert changed[2] == 0, changed[2]

    cold = complete(args.base_url, stripped)
    report("turn 2, fresh prefill", cold)
    assert cold[2] == 0 and cold[1] == second[1], (cold[1:3], second[1:3])
    assert cold[0].get("content") == second[0].get("content"), (cold[0], second[0])


if __name__ == "__main__":
    main()
