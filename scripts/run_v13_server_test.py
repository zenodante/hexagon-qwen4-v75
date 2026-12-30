#!/usr/bin/env python3
"""V13 Persistent Server Acceptance & Suffix Macro-Prefill Verification Suite."""

import json
import re
import sys
import time
import urllib.request

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8080"


def req(method: str, path: str, body=None, timeout: int = 300):
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    r = urllib.request.Request(BASE + path, data=data, headers=headers, method=method)
    with urllib.request.urlopen(r, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8", "replace")
        return resp.status, raw


def main() -> int:
    # 1. Check /v1/status & Web UI 0 CJK
    code, html = req("GET", "/")
    cjk = re.findall(r"[\u4e00-\u9fff]", html)
    print(f"[1] GET / -> HTTP {code}, len={len(html)}, CJK_chars={len(cjk)}")
    assert code == 200 and len(cjk) == 0, f"Web UI CJK found: {cjk[:10]}"

    code, st_raw = req("GET", "/v1/status")
    st = json.loads(st_raw)
    print("[2] GET /v1/status:", json.dumps({
        k: st.get(k) for k in [
            "mode", "routing_deterministic", "full_output_reproducible",
            "tokenizer", "a55_part_gu", "a55_part_gu_mode", "suffix_macro_prefill", "incr_prefill_max"
        ]
    }))
    assert st.get("routing_deterministic") is True
    assert st.get("full_output_reproducible") is False
    assert st.get("tokenizer") == "gguf_bpe"
    assert st.get("a55_part_gu") == 9
    assert st.get("suffix_macro_prefill") is True
    assert st.get("incr_prefill_max") == 16

    # 2. Reset & Turn 1: V13 Fast 256-token decode (en_qa)
    req("POST", "/v1/reset")
    msgs = [
        {"role": "user", "content": (
            "Provide a thorough technical comparison of sliding-window attention with compressed "
            "long-range KV memory versus standard full-context paged KV caches for single-stream "
            "autoregressive decoding on memory-constrained edge SoCs."
        )}
    ]
    _, r1_raw = req("POST", "/v1/chat/completions", {
        "model": "deepseek-v4.1-flash-fast", "messages": msgs,
        "max_tokens": 256, "temperature": 0.0, "stream": False
    })
    r1 = json.loads(r1_raw)
    t1 = r1["timings"]
    ans1 = r1["choices"][0]["message"]["content"]
    print(f"[3] Turn 1 (V13 Fast, 256 tok): decode={t1['tok_s']:.2f} tok/s | TTFT={t1['ttft_ms']:.1f}ms | cached={t1['cached_tokens']}({t1['reuse_reason']}) | hit={t1['hit_rate']:.1f}% | ssd={t1['ssd_gb_tok']:.3f}")
    msgs.append({"role": "assistant", "content": ans1})

    # 3. Turn 2: Short follow-up (delta <= 16 -> exact_prefix_incr!)
    msgs.append({"role": "user", "content": "Top two bottlenecks?"})
    _, r2_raw = req("POST", "/v1/chat/completions", {
        "model": "deepseek-v4.1-flash-fast", "messages": msgs,
        "max_tokens": 64, "temperature": 0.0, "stream": False
    })
    r2 = json.loads(r2_raw)
    t2 = r2["timings"]
    ans2 = r2["choices"][0]["message"]["content"]
    d2 = r2["usage"]["prompt_tokens"] - t2["cached_tokens"]
    print(f"[4] Turn 2 (Short delta={d2} -> incr): decode={t2['tok_s']:.2f} tok/s | TTFT={t2['ttft_ms']:.1f}ms | prompt={r2['usage']['prompt_tokens']} cached={t2['cached_tokens']}({t2['reuse_reason']})")
    assert t2["reuse_reason"] == "exact_prefix_incr" and t2["cached_tokens"] > 0 and d2 <= 16
    msgs.append({"role": "assistant", "content": ans2})

    # 4. Turn 3: Long follow-up (delta > 16 -> exact_prefix_suffix_macro!)
    long_followup = (
        "Now design a concrete Linux C implementation plan for an embedded NVMe-backed MoE inference engine "
        "on a 16 GB LPDDR5X-8533 SoC with 4 Cortex-A78C cores, 4 Cortex-A55 cores, and a 48 TOPS INT8 NPU. "
        "Cover: (a) io_uring O_DIRECT submission overlap, (b) LRFU cache eviction with lru_evict protection, "
        "(c) A55 partial gate/up work-stealing without tail latency spikes, and (d) exact prefix KV invalidation "
        "when switching from Fast to Standard k=6."
    )
    msgs.append({"role": "user", "content": long_followup})
    _, r3_raw = req("POST", "/v1/chat/completions", {
        "model": "deepseek-v4.1-flash-fast", "messages": msgs,
        "max_tokens": 256, "temperature": 0.0, "stream": False
    })
    r3 = json.loads(r3_raw)
    t3 = r3["timings"]
    ans3 = r3["choices"][0]["message"]["content"]
    d3 = r3["usage"]["prompt_tokens"] - t3["cached_tokens"]
    print(f"[5] Turn 3 (Long delta={d3} -> suffix_macro): decode={t3['tok_s']:.2f} tok/s | TTFT={t3['ttft_ms']:.1f}ms | prompt={r3['usage']['prompt_tokens']} cached={t3['cached_tokens']}({t3['reuse_reason']})")
    assert t3["reuse_reason"] == "exact_prefix_suffix_macro" and t3["cached_tokens"] > 0 and d3 > 16
    msgs.append({"role": "assistant", "content": ans3})

    # 5. Turn 4: Fast -> Standard mode_mismatch invalidation check
    msgs.append({"role": "user", "content": "Give a one-sentence summary of the safety invariant."})
    _, r4_raw = req("POST", "/v1/chat/completions", {
        "model": "deepseek-v4.1-flash-standard", "messages": msgs,
        "max_tokens": 32, "temperature": 0.0, "stream": False
    })
    r4 = json.loads(r4_raw)
    t4 = r4["timings"]
    print(f"[6] Turn 4 (Fast->Standard invalidation): decode={t4['tok_s']:.2f} tok/s | TTFT={t4['ttft_ms']:.1f}ms | cached={t4['cached_tokens']}({t4['reuse_reason']})")
    assert t4["reuse_reason"] == "mode_mismatch" and t4["cached_tokens"] == 0

    # 6. Live mode switch to fast-v12 rollback and back to fast + 256-tok Chinese turn
    _, m1 = req("POST", "/v1/mode", {"mode": "fast-v12"})
    print("[7] Switch -> fast-v12:", m1)
    _, m2 = req("POST", "/v1/mode", {"mode": "fast"})
    print("[8] Switch -> fast:", m2)
    req("POST", "/v1/reset")
    zh_msgs = [{"role": "user", "content": "请系统分析在 16GB 内存的嵌入式边缘 SoC 上部署超大规模稀疏混合专家（MoE）语言模型时，如何协同优化 NVMe PCIe Gen4 异步直读、大核/小核异构调度以及专家 RAM 缓存淘汰策略。"}]
    _, r5_raw = req("POST", "/v1/chat/completions", {
        "model": "deepseek-v4.1-flash-fast", "messages": zh_msgs,
        "max_tokens": 256, "temperature": 0.0, "stream": False
    })
    r5 = json.loads(r5_raw)
    t5 = r5["timings"]
    print(f"[9] Turn 5 (V13 Fast ZH, 256 tok): decode={t5['tok_s']:.2f} tok/s | TTFT={t5['ttft_ms']:.1f}ms | hit={t5['hit_rate']:.1f}% | ssd={t5['ssd_gb_tok']:.3f}")

    # Check Fast decode mean across the three 256-tok turns
    avg_fast = (t1["tok_s"] + t3["tok_s"] + t5["tok_s"]) / 3.0
    print(f"\n[SERVER SUMMARY] V13 Fast 256-tok turns: T1={t1['tok_s']:.2f}, T3={t3['tok_s']:.2f}, T5={t5['tok_s']:.2f} | mean={avg_fast:.2f} tok/s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
