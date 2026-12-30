#!/usr/bin/env python3
"""
DeepSeek-V4.1-Flash-1214 (2-bit GSQ-RCO IQ2_XXS) Interactive CLI Server Launcher
for Arduino VENTUNO Q (Qualcomm QCS8275 / Hexagon v75).

Modeled directly after qwen4_launcher.py (`./qwen4-serve`).
Zero-dependency Python 3 TUI & CLI launcher for `ds41_ventuno --serve`:
  - Interactive menu to select Standard (k=6 lossless) or Fast (Dynamic k=0.70) mode
  - OpenAI-compatible API (/v1/models, /v1/chat/completions, /v1/status, /v1/mode, /v1/stop, /v1/reset)
  - Built-in Web Chat UI at http://<host>:<port>/ with live mode switcher
  - Non-interactive CLI launch (--preset standard|fast|fast-k4|turbo-k3|v8d-baseline) & --dry-run
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import select
import shlex
import signal
import socket
import subprocess
import sys
import tempfile
import termios
import threading
import time
import tty
import urllib.error
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple


# ----------------------------- ANSI Helpers -----------------------------

class C:
    RESET   = "\033[0m"
    BOLD    = "\033[1m"
    DIM     = "\033[2m"
    CYAN    = "\033[36m"
    GREEN   = "\033[32m"
    YELLOW  = "\033[33m"
    RED     = "\033[31m"
    WHITE   = "\033[97m"
    BG_SEL  = "\033[48;5;24m"
    CLEAR   = "\033[2J\033[H"
    SHOW_CU = "\033[?25h"


def use_color() -> bool:
    return sys.stdout.isatty() and os.environ.get("NO_COLOR") is None


def clr(text: str, *codes: str) -> str:
    if not use_color() or not codes:
        return text
    return "".join(codes) + text + C.RESET


# ----------------------------- Presets -----------------------------

@dataclasses.dataclass(frozen=True)
class Preset:
    key: str
    mode_flag: str
    title: str
    menu_name: str
    summary: str
    detail_line: str
    decode_top_k: int
    decode_dyn_k: float
    cache_policy: str     # lrfu | alru
    pipe_hmx_mqa: bool
    a55_min_k: int
    a55_smart: int = 0
    dyn_k_min: int = 2
    layer_dyn_k: str = ""
    cold4_relax: float = 0.0
    cold4_layers: str = ""
    lookahead: int = 0
    cache_mb: int = 8750
    prefill_macro: int = 2048


STANDARD_PRESET = Preset(
    key="standard",
    mode_flag="standard",
    title="Standard (k=6 lossless)",
    menu_name="Full 6-expert lossless routing",
    summary="Full 6-expert lossless routing + Ghost-LRFU + Pipelined HMX MQA + V12 Prefill QFix. Best for maximum accuracy.",
    detail_line="k=6 lossless   ·   ~2.0-2.2 tok/s   ·   0.61-0.69 GB/tok SSD   ·   Engram ON",
    decode_top_k=6,
    decode_dyn_k=0.0,
    cache_policy="lrfu",
    pipe_hmx_mqa=True,
    a55_min_k=5,
)

FAST_PRESET = Preset(
    key="fast",
    mode_flag="fast",
    title="Fast V13 (Deterministic)",
    menu_name="V13 deterministic 3+ tok/s (Recommended)",
    summary="V13 deterministic routing + SDK Hexagon NPU power lock + A55 partial gate/up work-stealing + GGUF BPE + suffix macro-prefill.",
    detail_line="V13-Fast (avg_k~3.40)   ·   3.0+ tok/s   ·   0.33 GB/tok SSD   ·   Routing Deterministic",
    decode_top_k=6,
    decode_dyn_k=0.0,
    cache_policy="lrfu",
    pipe_hmx_mqa=True,
    a55_min_k=3,
    a55_smart=2,
    dyn_k_min=3,
    layer_dyn_k="default=0.68,0-4=k3,5-9=0.66,15-19=k3,25-34=k3,35-39=k4",
)

MENU_PRESETS: Tuple[Preset, ...] = (
    STANDARD_PRESET,
    FAST_PRESET,
)

CLI_PRESETS: Tuple[Preset, ...] = (
    Preset(
        key="fast-v12",
        mode_flag="fast-v12",
        title="Fast V12 (Rollback)",
        menu_name="V12 Fast rollback (no A55 partial gate/up)",
        summary="V12 layer-wise deterministic routing without A55 partial gate/up work-stealing (rollback reference).",
        detail_line="V12-det rollback   ·   ~2.9 tok/s   ·   0.33 GB/tok SSD   ·   Routing Deterministic",
        decode_top_k=6,
        decode_dyn_k=0.0,
        cache_policy="lrfu",
        pipe_hmx_mqa=True,
        a55_min_k=3,
        a55_smart=2,
        dyn_k_min=3,
        layer_dyn_k="default=0.68,0-4=k3,5-9=0.66,15-19=k3,25-34=k3,35-39=k4",
    ),
    Preset(
        key="fast-cold4",
        mode_flag="fast-cold4",
        title="Fast-Cold4 (3+ tok/s, Cache-Aware)",
        menu_name="V12 cache-aware 3+ tok/s (Non-deterministic)",
        summary="V12 layer-wise routing + cold-4th relax=0.08 on L5-14,20-24 (3.07 tok/s, holdout dNLL +1.28%; cache-state dependent).",
        detail_line="V12-cold4 (avg_k~3.35)   ·   ~3.07 tok/s   ·   0.27 GB/tok SSD   ·   Cache-Aware",
        decode_top_k=6,
        decode_dyn_k=0.0,
        cache_policy="lrfu",
        pipe_hmx_mqa=True,
        a55_min_k=3,
        a55_smart=2,
        dyn_k_min=3,
        layer_dyn_k="default=0.68,0-4=k3,15-19=k3,25-34=k3,35-39=k4",
        cold4_relax=0.08,
        cold4_layers="5-14,20-24",
    ),
    Preset(
        key="fast-v11",
        mode_flag="fast-v11",
        title="Fast V11 (Global dyn 0.70 Rollback)",
        menu_name="V11 global dynamic routing (Rollback reference)",
        summary="V11 global dynamic k=0.70 (k in {2,3,4,6}, avg_k~3.82, ~2.67-2.78 tok/s; rollback reference).",
        detail_line="V11 dyn_k=0.70   ·   ~2.70 tok/s   ·   0.33-0.37 GB/tok SSD   ·   Rollback ref",
        decode_top_k=6,
        decode_dyn_k=0.70,
        cache_policy="lrfu",
        pipe_hmx_mqa=True,
        a55_min_k=3,
    ),
    Preset(
        key="fast-k4",
        mode_flag="fast-k4",
        title="Fast Fixed k=4",
        menu_name="Fixed 4-expert decode",
        summary="Fixed k=4 decode after k=6 prefill (~2.69 tok/s, 0.36 GB/tok SSD).",
        detail_line="fixed k=4   ·   ~2.69 tok/s   ·   0.36 GB/tok SSD   ·   Engram ON",
        decode_top_k=4,
        decode_dyn_k=0.0,
        cache_policy="lrfu",
        pipe_hmx_mqa=True,
        a55_min_k=3,
        a55_smart=2,
    ),
    Preset(
        key="turbo-k3",
        mode_flag="turbo-k3",
        title="Turbo Fixed k=3 (Speed Priority)",
        menu_name="Fixed 3-expert peak speed",
        summary="Fixed k=3 decode for peak speed (~3.18 tok/s, 0.24 GB/tok SSD; holdout dNLL +4.62%).",
        detail_line="fixed k=3   ·   ~3.18 tok/s   ·   0.24 GB/tok SSD   ·   Speed priority",
        decode_top_k=3,
        decode_dyn_k=0.0,
        cache_policy="lrfu",
        pipe_hmx_mqa=True,
        a55_min_k=3,
        a55_smart=2,
    ),
    Preset(
        key="v8d-baseline",
        mode_flag="v8d-baseline",
        title="V8d Baseline (Rollback Reference)",
        menu_name="V8d frozen Anchor+LRU baseline",
        summary="Exact V8d Anchor+LRU k=6 flags without Ghost-LRFU or pipelined HMX MQA (rollback / A-B testing).",
        detail_line="k=6 Anchor+LRU   ·   ~1.84 tok/s   ·   0.78 GB/tok SSD   ·   V8d baseline",
        decode_top_k=6,
        decode_dyn_k=0.0,
        cache_policy="alru",
        pipe_hmx_mqa=False,
        a55_min_k=5,
    ),
)

PRESET_BY_KEY: Dict[str, Preset] = {p.key: p for p in (*MENU_PRESETS, *CLI_PRESETS)}
MENU_KEYS: Dict[str, Preset] = {str(i): p for i, p in enumerate(MENU_PRESETS, 1)}
CTX_OPTIONS: Tuple[int, ...] = (4096, 8192, 16384)
DEFAULT_MODEL_NAME = "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS"


# ----------------------------- Runtime State -----------------------------

@dataclasses.dataclass
class LaunchConfig:
    preset: Preset = FAST_PRESET
    bin_dir: str = ""
    model_dir: str = ""
    port: int = 8765
    bind: str = "127.0.0.1"
    ctx: int = 4096
    cache_mb: int = 8750
    engram: bool = True


# ----------------------------- Path Persistence & Auto-Detection -----------------------------

def settings_path() -> Path:
    config = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    return Path(config) / "ds41-serve" / "paths.json"


def load_paths() -> Dict[str, str]:
    try:
        data = json.loads(settings_path().read_text())
        if isinstance(data, dict):
            return {k: v for k, v in data.items() if isinstance(v, str)}
    except (OSError, ValueError):
        pass
    return {}


def remember_path(key: str, value: str) -> str:
    path = settings_path()
    try:
        paths = load_paths()
        paths[key] = value
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
            pending = Path(stream.name)
            json.dump(paths, stream)
        pending.replace(path)
    except OSError as error:
        return f"Could not save path preference: {error}"
    return ""


def binary_supports_serve(binary: Path) -> bool:
    try:
        return binary.is_file() and os.access(binary, os.X_OK) and (b"--serve" in binary.read_bytes())
    except OSError:
        return False


def detect_bin_dir(explicit: Optional[str]) -> str:
    script_dir = Path(__file__).resolve().parent
    repo_root = script_dir.parent
    override = explicit or os.environ.get("DS41_BIN_DIR") or load_paths().get("bin_dir")
    if override:
        return str(Path(override).expanduser().resolve())
    candidates = [
        Path.cwd(),
        script_dir,
        repo_root,
        repo_root / "v10-exp",
        repo_root / "build-ds41-srv",
        repo_root / "build-ds41-v10",
        repo_root / "build-ds41",
        Path.home() / "ventuno-q-qwen4" / "experiments" / "ds41-flash-2bit" / "v10-exp",
        Path.home() / "ventuno-q-qwen4" / "experiments" / "ds41-flash-2bit",
        Path.home() / "ventuno-q-qwen4" / "ds41-flash-2bit",
    ]
    for p in candidates:
        if binary_supports_serve(p / "ds41_ventuno") and (p / "libqwen4_skel.so").is_file():
            return str(p.resolve())
    for p in candidates:
        if (p / "ds41_ventuno").is_file() and (p / "libqwen4_skel.so").is_file():
            return str(p.resolve())
    for p in candidates:
        if (p / "ds41_ventuno").is_file():
            return str(p.resolve())
    return str((Path.home() / "ventuno-q-qwen4" / "experiments" / "ds41-flash-2bit" / "v10-exp").resolve())


def model_dir_ready(path: Path) -> bool:
    if not path.is_dir():
        return False
    dense = path / "ds41_dense_t32.bin"
    if not dense.is_file() or dense.stat().st_size == 0:
        return False
    return next(path.glob("*.gguf"), None) is not None


def detect_model_dir(explicit: Optional[str]) -> str:
    if explicit:
        return str(Path(explicit).expanduser().resolve())
    env_dir = os.environ.get("DS41_MODEL_DIR")
    if env_dir:
        return str(Path(env_dir).expanduser().resolve())
    saved = load_paths().get("model_dir")
    if saved and model_dir_ready(Path(saved).expanduser()):
        return str(Path(saved).expanduser().resolve())
    script_dir = Path(__file__).resolve().parent
    repo_root = script_dir.parent
    candidates = [
        Path.home() / "ventuno-q-qwen4" / "models" / DEFAULT_MODEL_NAME,
        repo_root.parent / "models" / DEFAULT_MODEL_NAME,
        Path.cwd() / "models" / DEFAULT_MODEL_NAME,
        Path.cwd(),
    ]
    for p in candidates:
        if model_dir_ready(p):
            return str(p.resolve())
    return str((Path.home() / "ventuno-q-qwen4" / "models" / DEFAULT_MODEL_NAME).resolve())


def get_lan_ip() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.settimeout(0.3)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except OSError:
        return "127.0.0.1"


def validate_launch(cfg: LaunchConfig) -> List[str]:
    errs: List[str] = []
    bdir = Path(cfg.bin_dir)
    binary = bdir / "ds41_ventuno"
    skel = bdir / "libqwen4_skel.so"
    if not binary.is_file() or not os.access(binary, os.X_OK):
        errs.append(f"Engine binary unavailable: {binary}")
    if not skel.is_file() or skel.stat().st_size == 0:
        errs.append(f"Hexagon v75 DSP library unavailable: {skel}")
    mdir = Path(cfg.model_dir)
    if not (mdir / "ds41_dense_t32.bin").is_file():
        errs.append(f"Missing dense weights: {mdir / 'ds41_dense_t32.bin'}")
    if next(mdir.glob("*.gguf"), None) is None:
        errs.append(f"No .gguf shards found in: {mdir}")
    return errs


def build_command(cfg: LaunchConfig) -> Tuple[List[str], Dict[str, str]]:
    p = cfg.preset
    bin_path = Path(cfg.bin_dir) / "ds41_ventuno"
    dense_path = Path(cfg.model_dir) / "ds41_dense_t32.bin"

    cmd: List[str] = [
        str(bin_path),
        "--dir", cfg.model_dir,
        "--dense", str(dense_path),
        "--serve", str(cfg.port),
        "--bind", cfg.bind,
        "--mode", p.mode_flag,
        "--ctx", str(cfg.ctx),
        "--cache-mb", str(cfg.cache_mb),
        "--prefill-macro", str(p.prefill_macro),
        "--hmx-prefill",
        "--io-uring",
        "--no-sqpoll",
        "--a55-moe",
        "--no-npu-moe",
        "--no-spec",
        "--top-k", "6",
        "--cache-policy", p.cache_policy,
        "--pipe-hmx-mqa" if p.pipe_hmx_mqa else "--no-pipe-hmx-mqa",
        "--a55-min-k", str(p.a55_min_k),
        "--a55-smart", str(p.a55_smart),
        "--dyn-k-min", str(p.dyn_k_min),
        "--lookahead", str(p.lookahead),
    ]
    if p.layer_dyn_k:
        cmd += ["--layer-dyn-k", p.layer_dyn_k]
    if p.cold4_relax > 0.0:
        cmd += ["--cold4-relax", f"{p.cold4_relax:.2f}"]
        if p.cold4_layers:
            cmd += ["--cold4-layers", p.cold4_layers]
    if p.decode_dyn_k > 0.0:
        cmd += ["--decode-dyn-k", f"{p.decode_dyn_k:.2f}"]
    elif p.decode_top_k != 6:
        cmd += ["--decode-top-k", str(p.decode_top_k)]
    if not cfg.engram:
        cmd.append("--no-engram")

    env = os.environ.copy()
    ld_parts = [cfg.bin_dir]
    if env.get("LD_LIBRARY_PATH"):
        ld_parts.append(env["LD_LIBRARY_PATH"])
    env["LD_LIBRARY_PATH"] = ":".join(dict.fromkeys(x for x in ld_parts if x))

    adsp_parts = [
        cfg.bin_dir,
        "/usr/lib/rfsa/adsp",
        "/usr/share/qcom/qcs8275/Arduino/ventunoq/dsp/cdsp",
        "/dsp/cdsp",
    ]
    if env.get("ADSP_LIBRARY_PATH"):
        adsp_parts.append(env["ADSP_LIBRARY_PATH"])
    env["ADSP_LIBRARY_PATH"] = ";".join(dict.fromkeys(x for x in adsp_parts if x))
    return cmd, env


def format_shell_cmd(cmd: List[str], env: Dict[str, str]) -> str:
    env_parts = []
    for k in ("LD_LIBRARY_PATH", "ADSP_LIBRARY_PATH"):
        if k in env:
            env_parts.append(f"{k}={shlex.quote(env[k])}")
    quoted = " ".join(shlex.quote(x) for x in cmd)
    return f"{' '.join(env_parts)} \\\n  {quoted}"


# ----------------------------- Interactive TUI -----------------------------

def read_key() -> str:
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setraw(fd, termios.TCSANOW)
        ch = os.read(fd, 1)
        if not ch:
            return "ESC"
        if ch == b"\x1b":
            if not select.select([fd], [], [], 0.05)[0] or os.read(fd, 1) not in (b"[", b"O"):
                return "ESC"
            if not select.select([fd], [], [], 0.05)[0]:
                return "ESC"
            return {b"A": "UP", b"B": "DOWN", b"C": "RIGHT", b"D": "LEFT"}.get(os.read(fd, 1), "ESC")
        if ch in (b"\r", b"\n"):
            return "ENTER"
        if ch == b"\x03":
            return "CTRL_C"
        return ch.decode("utf-8", errors="ignore")
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


def prompt_line(label: str, default: str) -> str:
    sys.stdout.write(C.SHOW_CU)
    sys.stdout.write(f"\n{clr(label, C.BOLD, C.CYAN)} [{default}]: ")
    sys.stdout.flush()
    try:
        val = input().strip()
    except (EOFError, KeyboardInterrupt):
        return default
    return val if val else default


def render_tui(cfg: LaunchConfig, errs: List[str], notice: str, tty_mode: bool) -> None:
    if tty_mode:
        sys.stdout.write(C.CLEAR)
    out = [
        clr("VENTUNO Q   /   DeepSeek-V4.1-Flash (2-bit GSQ-RCO IQ2_XXS)", C.BOLD, C.CYAN),
        f"  Weights  {cfg.model_dir}",
        f"  Engine   {cfg.bin_dir}",
        "",
        clr("  Choose a mode", C.BOLD),
    ]
    for key, preset in MENU_KEYS.items():
        selected = cfg.preset is preset and not errs
        prefix = " > " if selected else "   "
        row = f"{prefix}[{key}] {preset.title:<26} {preset.menu_name}"
        if errs:
            out.append(clr(row, C.DIM))
        elif selected:
            out.append(clr(row, C.BOLD, C.WHITE, C.BG_SEL))
        else:
            out.append(row)
    out.append("")
    if errs:
        out.extend(clr(f"  {e}", C.YELLOW) for e in errs)
    else:
        out.append(f"  {cfg.preset.summary}")
        out.append(clr(f"  {cfg.preset.detail_line}   ·   {cfg.ctx // 1024}K ctx", C.CYAN))
    out += [
        "",
        f"  Server   http://{cfg.bind}:{cfg.port}   [p] Port   [b] Bind (local/LAN)   [x] Context ({cfg.ctx // 1024}K)",
        "  [d] Weights folder   [e] Engine folder   [c] Preview command   [q] Quit",
    ]
    if notice:
        out.append(clr(f"  {notice}", C.YELLOW, C.BOLD))
    print("\n".join(out), flush=True)


def run_interactive_menu(cfg: LaunchConfig) -> bool:
    tty_mode = sys.stdin.isatty() and sys.stdout.isatty()
    notice = ""
    if cfg.preset not in MENU_PRESETS:
        cfg.preset = FAST_PRESET
    try:
        while True:
            errs = validate_launch(cfg)
            render_tui(cfg, errs, notice, tty_mode)
            notice = ""
            if tty_mode:
                print("\n  1-2 or Up/Down to select   ·   Enter to start", flush=True)
                key = read_key()
                if len(key) == 1:
                    key = key.lower()
            else:
                key = input("Select 1 (Standard) or 2 (Fast) [Enter for current, q to quit]: ").strip().lower()
                key = key or "ENTER"

            if key in ("q", "ESC", "CTRL_C"):
                return False
            if key in ("UP", "k", "DOWN", "j"):
                idx = MENU_PRESETS.index(cfg.preset)
                delta = -1 if key in ("UP", "k") else 1
                cfg.preset = MENU_PRESETS[(idx + delta) % len(MENU_PRESETS)]
            elif key in MENU_KEYS:
                cfg.preset = MENU_KEYS[key]
                if not tty_mode:
                    key = "ENTER"
            elif key == "b":
                cfg.bind = "0.0.0.0" if cfg.bind == "127.0.0.1" else "127.0.0.1"
            elif key == "x":
                cur_i = CTX_OPTIONS.index(cfg.ctx) if cfg.ctx in CTX_OPTIONS else 0
                cfg.ctx = CTX_OPTIONS[(cur_i + 1) % len(CTX_OPTIONS)]
            elif key == "p":
                raw = prompt_line("Enter listen port (1-65535)", str(cfg.port))
                if raw.isascii() and raw.isdecimal() and 1 <= len(raw) <= 5 and 1 <= int(raw) <= 65535:
                    cfg.port = int(raw)
                else:
                    notice = f"Invalid port: {raw}"
            elif key == "d":
                raw = prompt_line("Model GGUF + ds41_dense_t32.bin directory", cfg.model_dir)
                directory = str(Path(raw).expanduser().resolve())
                if directory != cfg.model_dir:
                    cfg.model_dir = directory
                    notice = remember_path("model_dir", directory)
            elif key == "e":
                raw = prompt_line("Engine (ds41_ventuno + libqwen4_skel.so) directory", cfg.bin_dir)
                directory = str(Path(raw).expanduser().resolve())
                if directory != cfg.bin_dir:
                    cfg.bin_dir = directory
                    notice = remember_path("bin_dir", directory)
            elif key == "c":
                cmd, env = build_command(cfg)
                print(format_shell_cmd(cmd, env), flush=True)
                if tty_mode:
                    print("Press any key to return.")
                    read_key()
            if key == "ENTER":
                errs = validate_launch(cfg)
                if not errs:
                    return True
                notice = " | ".join(errs)
    except (EOFError, KeyboardInterrupt):
        return False


# ----------------------------- Server Runner -----------------------------

def wait_and_print_ready(cfg: LaunchConfig, stop_ev: threading.Event) -> None:
    url = f"http://127.0.0.1:{cfg.port}/v1/status"
    deadline = time.time() + 120.0
    while not stop_ev.is_set() and time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=1.0) as resp:
                if resp.status == 200:
                    data = json.loads(resp.read().decode("utf-8", errors="ignore"))
                    lan_ip = get_lan_ip()
                    print("")
                    print(clr("========================================================================", C.GREEN))
                    print(clr(f"  [READY] DeepSeek-V4.1-Flash Server Active ({cfg.preset.title})", C.BOLD, C.GREEN))
                    print(f"    Web UI    : http://127.0.0.1:{cfg.port}/")
                    print(f"    OpenAI API: http://127.0.0.1:{cfg.port}/v1 (model: deepseek-v4.1-flash)")
                    if cfg.bind == "0.0.0.0" and lan_ip != "127.0.0.1":
                        print(f"    LAN Web UI: http://{lan_ip}:{cfg.port}/")
                        print(f"    LAN API   : http://{lan_ip}:{cfg.port}/v1")
                    print(
                        f"    Status    : mode={data.get('mode')} dec_k={data.get('decode_top_k')} "
                        f"dyn_k={data.get('decode_dyn_k')} cache={data.get('cache_policy')} "
                        f"npu={data.get('npu_layers')}/40L engram={data.get('engram')} "
                        f"ctx={data.get('max_ctx')} rss={data.get('peak_rss_mb')} MiB"
                    )
                    print(clr("  Quick Test Commands:", C.CYAN))
                    print(f"    curl -s http://127.0.0.1:{cfg.port}/v1/models")
                    print(
                        f"    curl -s http://127.0.0.1:{cfg.port}/v1/mode "
                        f"-H 'Content-Type: application/json' -d '{{\"mode\":\"fast\"}}'"
                    )
                    print(
                        f"    curl -s http://127.0.0.1:{cfg.port}/v1/chat/completions "
                        f"-H 'Content-Type: application/json' "
                        f"-d '{{\"model\":\"deepseek-v4.1-flash\",\"messages\":[{{\"role\":\"user\",\"content\":\"Explain Hexagon HVX in two concise sentences.\"}}],\"max_tokens\":64}}'"
                    )
                    print(clr("  Press Ctrl+C to stop gracefully and release Hexagon NPU resources.", C.DIM))
                    print(clr("========================================================================", C.GREEN))
                    print("", flush=True)
                    return
        except (urllib.error.URLError, OSError, ValueError):
            time.sleep(0.5)


def launch_server(cfg: LaunchConfig, dry_run: bool = False) -> int:
    errs = validate_launch(cfg)
    if errs and not dry_run:
        for e in errs:
            print(clr(f"[ERROR] {e}", C.RED, C.BOLD), file=sys.stderr)
        print("Run ./ds41-serve --menu to configure engine or weights directories.", file=sys.stderr)
        return 1

    cmd, env = build_command(cfg)
    if dry_run:
        print(format_shell_cmd(cmd, env))
        return 0

    print(C.CLEAR if sys.stdout.isatty() else "", end="")
    print(clr(f"[LAUNCHER] Model : {cfg.model_dir}", C.BOLD, C.GREEN))
    print(clr(f"[LAUNCHER] Mode  : {cfg.preset.title} ({cfg.preset.menu_name})", C.BOLD, C.CYAN))
    print(clr("[LAUNCHER] Command:", C.DIM))
    print(format_shell_cmd(cmd, env))
    print("", flush=True)

    try:
        proc = subprocess.Popen(cmd, env=env)
    except OSError as error:
        print(clr(f"[ERROR] {error}", C.RED, C.BOLD), file=sys.stderr)
        return 1

    stop_ev = threading.Event()
    probe = threading.Thread(target=wait_and_print_ready, args=(cfg, stop_ev), daemon=True)
    probe.start()

    def forward_sig(signum: int, _frame: object) -> None:
        stop_ev.set()
        if proc.poll() is None:
            print(clr("\n[LAUNCHER] Signal received, shutting down server and releasing NPU/RAM...", C.YELLOW))
            proc.send_signal(signum)

    signal.signal(signal.SIGINT, forward_sig)
    signal.signal(signal.SIGTERM, forward_sig)

    try:
        rc = proc.wait()
    finally:
        stop_ev.set()
    return rc


# ----------------------------- CLI Entrypoint -----------------------------

def parse_args(argv: List[str]) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Serve DeepSeek-V4.1-Flash-1214 (2-bit) on Arduino VENTUNO Q with Standard / Fast mode menu.",
    )
    ap.add_argument("--menu", action="store_true", help="Open interactive mode selector (Standard / Fast)")
    ap.add_argument("--preset", choices=list(PRESET_BY_KEY.keys()),
                    help="Launch directly in a mode: standard, fast, fast-cold4, fast-v11, fast-k4, turbo-k3, v8d-baseline")
    ap.add_argument("--list", action="store_true", help="List menu modes and additional command-line presets")
    ap.add_argument("--dir", dest="model_dir", help="Model directory containing GGUF shards + ds41_dense_t32.bin")
    ap.add_argument("--bin-dir", dest="bin_dir", help="Directory containing ds41_ventuno and libqwen4_skel.so")
    ap.add_argument("--port", type=int, default=8765, help="HTTP/SSE server port (default: 8765)")
    ap.add_argument("--bind", default="127.0.0.1", help="Bind IP address (default: 127.0.0.1; use 0.0.0.0 for LAN)")
    ap.add_argument("--ctx", type=int, default=4096, help="Max KV context length (default: 4096)")
    ap.add_argument("--cache-mb", type=int, default=8750, help="Expert RAM cache budget in MiB (default: 8750)")
    ap.add_argument("--no-engram", action="store_true", help="Disable Engram lookup tables")
    ap.add_argument("--dry-run", action="store_true", help="Print resolved launch command without running")
    return ap.parse_args(argv)


def main(argv: List[str]) -> int:
    args = parse_args(argv)

    if args.list:
        print("Menu modes (./ds41-serve --menu)")
        for key, preset in MENU_KEYS.items():
            print(f"  [{key}] {preset.title:<26} {preset.menu_name}   --preset {preset.key}")
            print(f"      {preset.summary}")
        print("\nAdditional command-line presets")
        for preset in CLI_PRESETS:
            print(f"  --preset {preset.key:<16} {preset.title}")
            print(f"      {preset.summary}")
        return 0

    preset = PRESET_BY_KEY[args.preset] if args.preset else STANDARD_PRESET
    cfg = LaunchConfig(
        preset=preset,
        bin_dir=detect_bin_dir(args.bin_dir),
        model_dir=detect_model_dir(args.model_dir),
        port=args.port,
        bind=args.bind,
        ctx=args.ctx,
        cache_mb=args.cache_mb,
        engram=not args.no_engram,
    )

    # Show interactive Standard/Fast menu whenever --menu is passed, or when run interactively with no --preset.
    open_menu = args.menu or (args.preset is None and not args.dry_run and sys.stdin.isatty() and sys.stdout.isatty())
    if open_menu and not args.dry_run:
        if not run_interactive_menu(cfg):
            print("Launch cancelled.")
            return 0

    return launch_server(cfg, dry_run=args.dry_run)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
