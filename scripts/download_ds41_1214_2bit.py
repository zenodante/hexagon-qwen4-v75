#!/usr/bin/env python3
"""Resumable multi-connection downloader for DeepSeek-V4.1-Flash-1214 2-bit (IQ2_XXS).

Downloads the pinned ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF 2.00 bpw
shards + shared IQ4_NL Engram table + chat_template.jinja directly onto the
VENTUNO Q NVMe SSD, with chunk-level resume and exact LFS SHA-256 verification.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

REPO = "ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF"
BASE_URL = f"https://huggingface.co/{REPO}/resolve/main"

# Exact sizes and LFS SHA-256 digests verified from HuggingFace API (2026-12-28)
FILES: List[Dict[str, object]] = [
    {
        "name": "chat_template.jinja",
        "size": 17392,
        "sha256": None,  # non-LFS small text file
    },
    {
        "name": "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00001-of-00005.gguf",
        "size": 5779751,
        "sha256": "821a0a6fed78fd0e20cddb78a2fca1b48279dc68041f0d7d15b6b25dad69cbbf",
    },
    {
        "name": "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00005-of-00005.gguf",
        "size": 20934862400,
        "sha256": "d94ab5ae0c9d0ec6807d1c47b485c1afd6af512b7202835c7ac459b63b4f4f5d",
    },
    {
        "name": "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00004-of-00005.gguf",
        "size": 38856356416,
        "sha256": "440ee858b909d66a2e1cb09a39dbda60901ad2a25ce2d919e777ff4249988735",
    },
    {
        "name": "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00003-of-00005.gguf",
        "size": 39185697280,
        "sha256": "d1e2283185acfb61d0829f524f5397dbbdbdffaadd0491705c7b8415847099d7",
    },
    {
        "name": "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00002-of-00005.gguf",
        "size": 39822993184,
        "sha256": "735a420392c1d334efeeb51d6e419aae7ddd8ed72489c8d2f9f35293933db723",
    },
    {
        "name": "DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf",
        "size": 110595290720,
        "sha256": "ddac0174e07f396ddf1933e651b6e595681cadee1bb8719179ccae79fd3c214a",
    },
]

STOP_EVENT = threading.Event()


def handle_signal(signum: int, _frame: object) -> None:
    STOP_EVENT.set()
    log(f"Received signal {signum}, stopping cleanly after in-flight chunks...")


def log(msg: str) -> None:
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    buf = bytearray(8 * 1024 * 1024)
    mv = memoryview(buf)
    with open(path, "rb") as f:
        while True:
            n = f.readinto(buf)
            if not n:
                break
            h.update(mv[:n])
    return h.hexdigest()


class RedirectCache:
    """Caches resolved HuggingFace CDN redirect URLs for 20 minutes."""

    def __init__(self, orig_url: str, ttl_s: float = 1200.0) -> None:
        self.orig_url = orig_url
        self.ttl_s = ttl_s
        self._lock = threading.Lock()
        self._resolved: Optional[str] = None
        self._ts: float = 0.0

    def get(self, force_refresh: bool = False) -> str:
        with self._lock:
            now = time.monotonic()
            if not force_refresh and self._resolved and (now - self._ts) < self.ttl_s:
                return self._resolved
            cmd = [
                "curl", "-sS", "-I", "--max-time", "20",
                "--connect-timeout", "10", self.orig_url,
            ]
            res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            loc = None
            for line in res.stdout.splitlines():
                if line.lower().startswith("location:"):
                    loc = line.split(":", 1)[1].strip()
                    break
            if loc:
                if loc.startswith("/"):
                    loc = "https://huggingface.co" + loc
                self._resolved = loc
                self._ts = now
                return loc
            return self.orig_url


def fetch_chunk(rcache: RedirectCache, start: int, end: int, expected_len: int) -> bytes:
    """Fetch [start, end] inclusive via curl with retries & CDN redirect refresh."""
    attempt = 0
    while not STOP_EVENT.is_set():
        attempt += 1
        force = attempt > 1
        url = rcache.get(force_refresh=force)
        cmd = [
            "curl", "-sS", "-L", "--fail",
            "--connect-timeout", "20",
            "--speed-limit", "32768", "--speed-time", "30",
            "--max-time", "600",
            "-r", f"{start}-{end}",
            url,
        ]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if res.returncode == 0 and len(res.stdout) == expected_len:
            return res.stdout
        if STOP_EVENT.is_set():
            raise InterruptedError("Stopped by signal")
        wait = min(30, 2 ** min(attempt, 5))
        err = res.stderr.decode("utf-8", errors="replace").strip().splitlines()
        err_msg = err[-1] if err else f"rc={res.returncode} got={len(res.stdout)}/{expected_len}"
        if attempt <= 3 or attempt % 5 == 0:
            log(f"  retry #{attempt} range {start}-{end}: {err_msg} (sleep {wait}s)")
        time.sleep(wait)
    raise InterruptedError("Stopped by signal")


def write_status(status_path: Path, data: Dict[str, object]) -> None:
    tmp = status_path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, status_path)


def download_one(
    entry: Dict[str, object],
    dest_dir: Path,
    workers: int,
    chunk_mb: int,
    overall_done_before: int,
    overall_total: int,
    status_path: Path,
    file_states: Dict[str, str],
) -> int:
    name = str(entry["name"])
    size = int(entry["size"])
    expected_sha = entry["sha256"]
    final_path = dest_dir / name
    part_path = dest_dir / f"{name}.part"
    meta_path = dest_dir / f"{name}.progress.json"

    if final_path.exists() and final_path.stat().st_size == size:
        file_states[name] = "done"
        log(f"SKIP (already complete): {name} ({size / 1e9:.3f} GB)")
        return size

    url = f"{BASE_URL}/{name}"
    rcache = RedirectCache(url)
    file_states[name] = "downloading"

    # Small files (< chunk_mb): single shot + verify
    chunk_size = chunk_mb * 1024 * 1024
    if size <= chunk_size:
        log(f"Downloading small file: {name} ({size} B)")
        data = fetch_chunk(rcache, 0, size - 1, size)
        with open(part_path, "wb") as f:
            f.write(data)
        if expected_sha:
            got = hashlib.sha256(data).hexdigest()
            if got != expected_sha:
                raise RuntimeError(f"SHA-256 mismatch for {name}: {got} != {expected_sha}")
        os.replace(part_path, final_path)
        file_states[name] = "done"
        log(f"DONE (verified): {name}")
        return size

    n_chunks = (size + chunk_size - 1) // chunk_size
    done_set = set()
    if meta_path.exists() and part_path.exists() and part_path.stat().st_size == size:
        try:
            saved = json.loads(meta_path.read_text(encoding="utf-8"))
            if saved.get("size") == size and saved.get("chunk_size") == chunk_size:
                done_set = set(saved.get("done", []))
        except Exception:
            done_set = set()

    fd = os.open(part_path, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        st = os.fstat(fd)
        if st.st_size != size:
            os.ftruncate(fd, size)
            done_set.clear()

        pending = [i for i in range(n_chunks) if i not in done_set]
        bytes_done = sum(
            min(chunk_size, size - i * chunk_size) for i in done_set
        )
        log(
            f"Downloading {name}: {size / 1e9:.3f} GB "
            f"({len(done_set)}/{n_chunks} chunks resumed, {len(pending)} left, workers={workers})"
        )

        lock = threading.Lock()
        t_start = time.monotonic()
        bytes_session = 0
        last_log_t = t_start

        def save_meta() -> None:
            tmp = meta_path.with_suffix(".tmp")
            with open(tmp, "w", encoding="utf-8") as mf:
                json.dump(
                    {"size": size, "chunk_size": chunk_size, "done": sorted(done_set)},
                    mf,
                )
            os.replace(tmp, meta_path)

        def worker_task(idx: int) -> Tuple[int, int]:
            start = idx * chunk_size
            end = min(size - 1, start + chunk_size - 1)
            expected_len = end - start + 1
            data = fetch_chunk(rcache, start, end, expected_len)
            written = 0
            while written < expected_len:
                n = os.pwrite(fd, data[written:], start + written)
                if n <= 0:
                    raise OSError(f"pwrite failed at {start + written}")
                written += n
            return idx, expected_len

        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            fut_map = {}
            it = iter(pending)

            def submit_more() -> None:
                while len(fut_map) < workers * 2 and not STOP_EVENT.is_set():
                    try:
                        idx = next(it)
                    except StopIteration:
                        break
                    fut_map[ex.submit(worker_task, idx)] = idx

            submit_more()
            while fut_map:
                done_futs, _ = concurrent.futures.wait(
                    fut_map.keys(),
                    timeout=10.0,
                    return_when=concurrent.futures.FIRST_COMPLETED,
                )
                for fut in done_futs:
                    idx = fut_map.pop(fut)
                    try:
                        c_idx, clen = fut.result()
                    except InterruptedError:
                        continue
                    with lock:
                        done_set.add(c_idx)
                        bytes_done += clen
                        bytes_session += clen
                        save_meta()
                submit_more()

                now = time.monotonic()
                if now - last_log_t >= 15.0 or not fut_map:
                    dt = max(now - t_start, 1e-3)
                    spd = bytes_session / dt
                    overall_now = overall_done_before + bytes_done
                    rem_all = max(0, overall_total - overall_now)
                    eta_h = (rem_all / spd / 3600.0) if spd > 0 else -1.0
                    pct_f = bytes_done / size * 100.0
                    pct_a = overall_now / overall_total * 100.0
                    log(
                        f"  {name}: {bytes_done/1e9:.2f}/{size/1e9:.2f} GB ({pct_f:.1f}%) | "
                        f"total {overall_now/1e9:.2f}/{overall_total/1e9:.2f} GB ({pct_a:.1f}%) | "
                        f"{spd/1e6:.2f} MB/s | ETA {eta_h:.2f}h"
                    )
                    write_status(
                        status_path,
                        {
                            "pid": os.getpid(),
                            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                            "current_file": name,
                            "file_bytes_done": bytes_done,
                            "file_bytes_total": size,
                            "overall_bytes_done": overall_now,
                            "overall_bytes_total": overall_total,
                            "overall_pct": round(pct_a, 2),
                            "session_speed_mb_s": round(spd / 1e6, 2),
                            "eta_hours": round(eta_h, 2),
                            "files": file_states,
                        },
                    )
                    last_log_t = now

        if STOP_EVENT.is_set():
            os.fsync(fd)
            save_meta()
            sys.exit(130)

        os.fsync(fd)
    finally:
        os.close(fd)

    if expected_sha:
        file_states[name] = "verifying_sha256"
        log(f"Verifying SHA-256 of {name} ({size / 1e9:.3f} GB)...")
        got_sha = sha256_file(part_path)
        if got_sha != expected_sha:
            file_states[name] = "sha256_mismatch"
            raise RuntimeError(f"SHA-256 MISMATCH for {name}: got {got_sha}, expected {expected_sha}")
        log(f"SHA-256 OK: {name} ({got_sha[:16]}...)")

    os.replace(part_path, final_path)
    if meta_path.exists():
        meta_path.unlink()
    file_states[name] = "done"
    log(f"COMPLETED: {name}")
    return size


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", required=True, help="Destination directory on NVMe SSD")
    ap.add_argument("--workers", type=int, default=8, help="Concurrent HTTP range workers")
    ap.add_argument("--chunk-mb", type=int, default=32, help="Chunk size in MiB")
    args = ap.parse_args()

    signal.signal(signal.SIGTERM, handle_signal)
    signal.signal(signal.SIGINT, handle_signal)

    dest_dir = Path(args.dest)
    dest_dir.mkdir(parents=True, exist_ok=True)
    status_path = dest_dir / "download_status.json"

    sums_lines = [
        f"{e['sha256']}  {e['name']}\n" for e in FILES if e["sha256"]
    ]
    (dest_dir / "SHA256SUMS").write_text("".join(sums_lines), encoding="utf-8")

    overall_total = sum(int(e["size"]) for e in FILES)
    file_states = {str(e["name"]): "pending" for e in FILES}

    # Pre-account already completed files
    done_before = 0
    for e in FILES:
        p = dest_dir / str(e["name"])
        if p.exists() and p.stat().st_size == int(e["size"]):
            file_states[str(e["name"])] = "done"
            done_before += int(e["size"])

    log(
        f"Starting DeepSeek-V4.1-Flash-1214 2-bit (IQ2_XXS + Engram) download to {dest_dir} "
        f"(total {overall_total/1e9:.2f} GB, already done {done_before/1e9:.2f} GB, "
        f"workers={args.workers}, chunk={args.chunk_mb} MiB)"
    )

    acc_done = 0
    for e in FILES:
        if STOP_EVENT.is_set():
            break
        n = str(e["name"])
        sz = int(e["size"])
        if file_states[n] == "done":
            acc_done += sz
            continue
        acc_done += download_one(
            e, dest_dir, args.workers, args.chunk_mb, acc_done, overall_total, status_path, file_states
        )

    if not STOP_EVENT.is_set():
        write_status(
            status_path,
            {
                "pid": os.getpid(),
                "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "current_file": None,
                "overall_bytes_done": overall_total,
                "overall_bytes_total": overall_total,
                "overall_pct": 100.0,
                "state": "ALL_DONE_VERIFIED",
                "files": file_states,
            },
        )
        log("ALL FILES DOWNLOADED AND SHA-256 VERIFIED!")


if __name__ == "__main__":
    main()
