#!/usr/bin/env python3
"""
hexagon-qwen4-v75 Interactive CLI Server Launcher (Arduino VENTUNO Q / Hexagon v75)

Zero-dependency Python 3 TUI & CLI launcher for `qwen4_ventuno --serve`.
Supports arrow-key / hotkey preset selection, live option tuning, hardware/weight
auto-detection, command preview, and direct non-interactive launch for scripts/systemd.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import shlex
import shutil
import signal
import socket
import subprocess
import sys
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
    MAGENTA = "\033[35m"
    BLUE    = "\033[34m"
    WHITE   = "\033[97m"
    BG_SEL  = "\033[48;5;24m"
    CLEAR   = "\033[2J\033[H"
    HIDE_CU = "\033[?25l"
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
    title: str
    badge: str
    summary: str
    metrics: str
    dense: str
    use_npu: bool
    threads: int
    cache_mb: int
    t2_mb: int
    max_seq: int
    top_k: int
    eq4: bool
    mtp: int
    spec_p: int
    loop_mode: str        # off | auto | t2 | t3
    vision_file: str      # qwen4_vision.bin | qwen4_vision_q4.bin
    vit_split: int        # 0..100
    router_bias: float = 0.0
    requires_loop: bool = False


PRESETS: List[Preset] = [
    Preset(
        key="fast",
        title="Fast Daily (k=4 + Eq. 4)",
        badge="Recommended",
        summary="4-bit Dense + Hexagon v75 NPU + k=4 Eq. 4 + Dual-BF16 + MTP K=2 + Prewarm + Q8 ViT",
        metrics="Decode 13.5 tok/s (14.5 JSON/C, 12.99 @ temp=0.6) | 2K Prefill 60.3 tok/s (HMX) | ViT 3.83s | 128K KV",
        dense="qwen4_dense_q4.bin",
        use_npu=True,
        threads=4,
        cache_mb=2100,
        t2_mb=4096,
        max_seq=131072,
        top_k=4,
        eq4=True,
        mtp=2,
        spec_p=2,
        loop_mode="off",
        vision_file="qwen4_vision.bin",
        vit_split=72,
    ),
    Preset(
        key="turbo",
        title="Turbo Low-IO (k=4 + Bias 0.15)",
        badge="Turbo / SSD",
        summary="Fast Daily + cache-aware router bias (0.15, unbiased weights) for peak speed & low NVMe wear",
        metrics="Decode 13.6-15.1 tok/s (14.8-15.1 JSON) | -45% to -50% NVMe moe_io (93-95% hit) | Dual-BF16 | 128K KV",
        dense="qwen4_dense_q4.bin",
        use_npu=True,
        threads=4,
        cache_mb=2100,
        t2_mb=4096,
        max_seq=131072,
        top_k=4,
        eq4=True,
        mtp=2,
        spec_p=2,
        loop_mode="off",
        vision_file="qwen4_vision.bin",
        vit_split=72,
        router_bias=0.15,
    ),
    Preset(
        key="stock",
        title="Stock Routing (k=8)",
        badge="Full MoE",
        summary="Full 8-expert stock MoE routing + 4-bit Dense + NPU + Dual-BF16 + MTP + Q8 ViT",
        metrics="Decode 10.1-10.6 tok/s (Dual-BF16 + Prewarm) | 2K Prefill 51.6 tok/s (HMX) | ViT 3.83s | 128K KV",
        dense="qwen4_dense_q4.bin",
        use_npu=True,
        threads=4,
        cache_mb=2100,
        t2_mb=4096,
        max_seq=131072,
        top_k=8,
        eq4=False,
        mtp=2,
        spec_p=2,
        loop_mode="off",
        vision_file="qwen4_vision.bin",
        vit_split=72,
    ),
    Preset(
        key="loop-auto",
        title="Adaptive Recurrent Depth (Auto, 40->~63L)",
        badge="Deep Reason",
        summary="k=4 Eq. 4 + 22.8 MiB Q4LP Auto Loop + Loop-Aware Strict MTP in 1.00x KV RAM",
        metrics="Decode 10.56 tok/s | T_avg=1.85 (~54-63 effective layers, 0 extra KV) | 128K KV",
        dense="qwen4_dense_q4.bin",
        use_npu=True,
        threads=4,
        cache_mb=2100,
        t2_mb=4096,
        max_seq=131072,
        top_k=4,
        eq4=True,
        mtp=2,
        spec_p=2,
        loop_mode="auto",
        vision_file="qwen4_vision.bin",
        vit_split=72,
        requires_loop=True,
    ),
    Preset(
        key="loop-3x",
        title="Full 72-Layer Recurrent Depth (Loop 3x)",
        badge="Max Depth",
        summary="k=4 Eq. 4 + Q4LP forced 3x core loop (72 effective layers) + Strict MTP for hard code/math",
        metrics="Decode 8.76 tok/s | Full 72 effective layers (1.00x KV, sidecar 2.33 ms/tok) | 128K KV",
        dense="qwen4_dense_q4.bin",
        use_npu=True,
        threads=4,
        cache_mb=2100,
        t2_mb=4096,
        max_seq=131072,
        top_k=4,
        eq4=True,
        mtp=2,
        spec_p=2,
        loop_mode="t3",
        vision_file="qwen4_vision.bin",
        vit_split=72,
        requires_loop=True,
    ),
    Preset(
        key="precision",
        title="Precision 8-bit Dense (k=8)",
        badge="High Prec",
        summary="Original 8-bit dense weights (qwen4_dense.bin) + full k=8 routing + NPU + Lossless Q8 ViT",
        metrics="Decode ~4.8-5.5 tok/s | Full 8-bit Dense + k=8 reference precision | 128K KV",
        dense="qwen4_dense.bin",
        use_npu=True,
        threads=4,
        cache_mb=1024,
        t2_mb=4096,
        max_seq=131072,
        top_k=8,
        eq4=False,
        mtp=2,
        spec_p=2,
        loop_mode="off",
        vision_file="qwen4_vision.bin",
        vit_split=72,
    ),
    Preset(
        key="compact",
        title="Low-RAM Compact (64K + Q4 ViT)",
        badge="Low RAM",
        summary="Reduced T1/T2 caches (1G+1G) + 64K KV + 4-bit compact vision (277 MB) for tighter RAM budgets",
        metrics="Half RAM cache footprint | ViT 2.37s (Q4 HMX 277 MB, falls back to Q8) | 64K KV",
        dense="qwen4_dense_q4.bin",
        use_npu=True,
        threads=4,
        cache_mb=1024,
        t2_mb=1024,
        max_seq=65536,
        top_k=4,
        eq4=True,
        mtp=2,
        spec_p=2,
        loop_mode="off",
        vision_file="qwen4_vision_q4.bin",
        vit_split=90,
    ),
]

PRESET_BY_KEY: Dict[str, Preset] = {p.key: p for p in PRESETS}


# ----------------------------- Runtime State -----------------------------

@dataclasses.dataclass
class LaunchConfig:
    preset_idx: int = 0
    bin_dir: str = ""
    model_dir: str = ""
    port: int = 8765
    bind: str = "127.0.0.1"
    max_seq: int = 131072
    vision_file: str = "qwen4_vision.bin"
    vit_split: int = 72
    embed_file: str = "qwen4_embed.bin"
    engram_file: str = "qwen4_engram.bin"
    mtp_k: int = 3
    router_bias: float = 0.0
    prewarm: bool = True
    preload: bool = True
    idle_unload: int = 0   # 0 = keep resident; 300 = 5m auto-unload
    pin_workers: bool = True

    def preset(self) -> Preset:
        return PRESETS[self.preset_idx]

    def apply_preset(self, idx: int) -> None:
        self.preset_idx = idx % len(PRESETS)
        p = self.preset()
        self.max_seq = p.max_seq
        self.vision_file = p.vision_file
        self.vit_split = p.vit_split
        self.mtp_k = p.mtp
        self.router_bias = p.router_bias
        # Graceful fallback if compact preset's Q4 vision file is not packed yet
        if self.model_dir and not (Path(self.model_dir) / self.vision_file).is_file():
            if (Path(self.model_dir) / "qwen4_vision.bin").is_file():
                self.vision_file = "qwen4_vision.bin"
                self.vit_split = 72


# ----------------------------- Auto-Detection -----------------------------

def detect_bin_dir(explicit: Optional[str]) -> str:
    script_dir = Path(__file__).resolve().parent
    repo_root = script_dir.parent
    candidates = [
        explicit,
        os.environ.get("QWEN4_BIN_DIR"),
        str(script_dir),
        str(repo_root / "build-ventuno-v75"),
        str(repo_root),
        str(Path.home() / "ventuno-q-qwen4" / "hexagon-qwen4"),
        str(Path.home() / "hexagon-qwen4"),
        str(Path.cwd()),
    ]
    for c in candidates:
        if not c:
            continue
        p = Path(c).expanduser()
        if (p / "qwen4_ventuno").is_file() or (p / "qwen4_engine").is_file():
            return str(p.resolve())
    return str((repo_root / "build-ventuno-v75").resolve())


def detect_model_dir(explicit: Optional[str]) -> str:
    script_dir = Path(__file__).resolve().parent
    repo_root = script_dir.parent
    candidates = [
        explicit,
        os.environ.get("QWEN4_PACKED_DIR"),
        str(Path.home() / "ventuno-q-qwen4" / "models" / "qwen4-packed"),
        str(Path.home() / "qwen4-packed"),
        str(repo_root / "packed"),
        str(Path.cwd() / "packed"),
    ]
    for c in candidates:
        if not c:
            continue
        p = Path(c).expanduser()
        if (p / "qwen4_tok.bin").is_file() or (p / "qwen4_experts.bin").is_file():
            return str(p.resolve())
    return str(Path.home() / "ventuno-q-qwen4" / "models" / "qwen4-packed")


def detect_binary_path(bin_dir: str) -> Path:
    p = Path(bin_dir)
    for name in ("qwen4_ventuno", "qwen4_engine"):
        if (p / name).is_file():
            return p / name
    return p / "qwen4_ventuno"


def embed_bf16_ready(model_dir: str) -> bool:
    p = Path(model_dir) / "qwen4_embed_bf16.bin"
    return p.is_file() and p.stat().st_size >= 1017118720


def engram_bf16_ready(model_dir: str) -> bool:
    p = Path(model_dir) / "qwen4_engram_bf16.bin"
    ckpt = Path(model_dir) / "qwen4_engram_bf16.bin.done.json"
    return p.is_file() and not ckpt.is_file() and p.stat().st_size >= 40960917504


def probe_files(model_dir: str, bin_dir: str) -> Dict[str, bool]:
    mp = Path(model_dir)
    bp = Path(bin_dir)
    return {
        "bin":      detect_binary_path(bin_dir).is_file(),
        "skel":     (bp / "libqwen4_skel.so").is_file(),
        "tok":      (mp / "qwen4_tok.bin").is_file(),
        "experts":  (mp / "qwen4_experts.bin").is_file(),
        "dense_q4": (mp / "qwen4_dense_q4.bin").is_file(),
        "dense_q8": (mp / "qwen4_dense.bin").is_file(),
        "mtp":      (mp / "qwen4_mtp_dense_q4.bin").is_file() or (mp / "qwen4_mtp_dense.bin").is_file(),
        "loop":     (mp / "qwen4_loop.bin").is_file(),
        "vit_q8":   (mp / "qwen4_vision.bin").is_file(),
        "vit_q4":   (mp / "qwen4_vision_q4.bin").is_file(),
        "emb_bf16": embed_bf16_ready(model_dir),
        "eng_bf16": engram_bf16_ready(model_dir),
        "hot_exp":  (mp / "qwen4_hot_experts.bin").is_file(),
    }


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


def build_command(cfg: LaunchConfig) -> Tuple[List[str], Dict[str, str]]:
    p = cfg.preset()
    bin_path = detect_binary_path(cfg.bin_dir)
    cmd: List[str] = []

    cmd += [
        str(bin_path),
        "--dir", cfg.model_dir,
        "--dense", p.dense,
        "--serve", str(cfg.port),
        "--bind", cfg.bind,
        "--threads", str(p.threads),
        "--cache-mb", str(p.cache_mb),
        "--t2-mb", str(p.t2_mb),
        "--max-seq", str(cfg.max_seq),
        "--mtp", str(cfg.mtp_k),
        "--spec-p", str(p.spec_p),
        "--idle-unload", str(cfg.idle_unload),
    ]

    if not cfg.pin_workers:
        cmd.append("--no-pin")
    if p.use_npu:
        cmd += ["--npu", "--skel-dir", cfg.bin_dir]

    if p.top_k != 8:
        cmd += ["--top-k", str(p.top_k)]
    if p.eq4:
        cmd += ["--eq4"]

    if p.loop_mode != "off":
        cmd += ["--loop-mode", p.loop_mode]

    if cfg.embed_file and cfg.embed_file != "qwen4_embed.bin":
        cmd += ["--embed", cfg.embed_file]
    if cfg.engram_file and cfg.engram_file != "qwen4_engram.bin":
        cmd += ["--engram", cfg.engram_file]
    if cfg.router_bias > 0.0:
        cmd += ["--router-bias", f"{cfg.router_bias:.2f}"]
    if cfg.prewarm:
        cmd += ["--prewarm", "--save-hot"]

    if cfg.vision_file:
        cmd += ["--vision", cfg.vision_file]
    if p.use_npu:
        if cfg.vit_split <= 0:
            cmd += ["--cpu-vision"]
        else:
            cmd += ["--vit-split", str(cfg.vit_split)]

    if cfg.preload:
        cmd += ["--preload"]

    env = os.environ.copy()
    adsp_parts = [
        cfg.bin_dir,
        "/usr/lib/rfsa/adsp",
        "/usr/share/qcom/qcs8275/Arduino/ventunoq/dsp/cdsp",
        "/dsp/cdsp",
    ]
    existing_adsp = env.get("ADSP_LIBRARY_PATH", "")
    if existing_adsp:
        adsp_parts.append(existing_adsp)
    dedup: List[str] = []
    for part in adsp_parts:
        if part and part not in dedup:
            dedup.append(part)
    env["ADSP_LIBRARY_PATH"] = ";".join(dedup)
    return cmd, env


def format_shell_cmd(cmd: List[str], env: Dict[str, str]) -> str:
    adsp = env.get("ADSP_LIBRARY_PATH", "")
    quoted = " ".join(shlex.quote(x) for x in cmd)
    return f"ADSP_LIBRARY_PATH={shlex.quote(adsp)} \\\n  {quoted}"


def validate_launch(cfg: LaunchConfig) -> List[str]:
    p = cfg.preset()
    st = probe_files(cfg.model_dir, cfg.bin_dir)
    errs: List[str] = []
    if not st["bin"]:
        errs.append(f"Engine binary not found: {detect_binary_path(cfg.bin_dir)}")
    if p.use_npu and not st["skel"]:
        errs.append(f"Hexagon v75 DSP library not found: {Path(cfg.bin_dir) / 'libqwen4_skel.so'}")
    if not st["tok"] or not st["experts"]:
        errs.append(f"Model dir missing qwen4_tok.bin or qwen4_experts.bin: {cfg.model_dir}")
    dense_path = Path(cfg.model_dir) / p.dense
    if not dense_path.is_file():
        errs.append(f"Selected preset requires dense weights: {dense_path}")
    if p.requires_loop and not st["loop"]:
        errs.append(f"Selected loop preset requires sidecar: {Path(cfg.model_dir) / 'qwen4_loop.bin'}")
    return errs


# ----------------------------- Interactive TUI -----------------------------

def read_key() -> str:
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setraw(fd)
        ch = os.read(fd, 1)
        if ch == b"\x1b":
            os.set_blocking(fd, False)
            try:
                rest = os.read(fd, 8)
            except BlockingIOError:
                rest = b""
            finally:
                os.set_blocking(fd, True)
            seq = ch + rest
            if seq in (b"\x1b[A", b"\x1bOA"):
                return "UP"
            if seq in (b"\x1b[B", b"\x1bOB"):
                return "DOWN"
            if seq in (b"\x1b[C", b"\x1bOC"):
                return "RIGHT"
            if seq in (b"\x1b[D", b"\x1bOD"):
                return "LEFT"
            return "ESC"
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


def badge_str(ok: bool, name: str) -> str:
    if ok:
        return clr(f"[OK] {name}", C.GREEN)
    return clr(f"[--] {name}", C.DIM)


def render_tui(cfg: LaunchConfig, notice: str = "") -> None:
    st = probe_files(cfg.model_dir, cfg.bin_dir)
    p = cfg.preset()
    cols = shutil.get_terminal_size((96, 30)).columns
    w = min(max(cols - 2, 76), 104)
    line = "-" * (w - 2)

    out: List[str] = [C.CLEAR]
    out.append(clr(f"+{line}+", C.CYAN))
    title = " hexagon-qwen4-v75 | Arduino VENTUNO Q (QCS8275 / Hexagon v75) Server Launcher "
    pad = max(0, (w - 2) - len(title))
    out.append(clr("|", C.CYAN) + clr(title[:w - 2], C.BOLD, C.WHITE) + (" " * pad) + clr("|", C.CYAN))
    out.append(clr(f"+{line}+", C.CYAN))

    # Environment status bar
    badges = "  ".join([
        badge_str(st["bin"], "Engine"),
        badge_str(st["skel"], "v75-DSP"),
        badge_str(st["dense_q4"], "DenseQ4"),
        badge_str(st["dense_q8"], "DenseQ8"),
        badge_str(st["mtp"], "MTP"),
        badge_str(st["loop"], "Loop72L"),
        badge_str(st["vit_q8"], "ViT-Q8"),
        badge_str(st["emb_bf16"], "Emb-BF16"),
        badge_str(st["eng_bf16"], "Eng-BF16"),
        badge_str(st["hot_exp"], "HotExp"),
    ])
    out.append(f"  {clr('Model Dir', C.DIM)} : {cfg.model_dir}")
    out.append(f"  {clr('Bin Dir  ', C.DIM)} : {cfg.bin_dir}")
    out.append(f"  {clr('Detected ', C.DIM)} : {badges}")
    out.append("")

    # Preset list
    out.append(clr("  [Configuration Presets]  Up/Down or 1-7 to select, Enter to launch", C.BOLD, C.YELLOW))
    for i, item in enumerate(PRESETS):
        sel = (i == cfg.preset_idx)
        missing = (item.requires_loop and not st["loop"]) or not (Path(cfg.model_dir) / item.dense).is_file()
        prefix = " > " if sel else "   "
        tag = f"[{item.badge}]"
        warn = " (missing weights)" if missing else ""
        row = f"{prefix}{i + 1}. {item.title:<42} {tag}{warn}"
        if sel:
            out.append(clr(row, C.BOLD, C.WHITE, C.BG_SEL))
        elif missing:
            out.append(clr(row, C.DIM))
        else:
            out.append(row)

    out.append("")
    # Selected preset details
    out.append(clr(f"  +-- Selected: {p.title} ", C.CYAN))
    out.append(f"  | Summary  : {p.summary}")
    out.append(f"  | Measured : {clr(p.metrics, C.GREEN)}")
    out.append(
        f"  | Params   : dense={p.dense} | top_k={p.top_k}{' + Eq.4' if p.eq4 else ''} "
        f"| MTP={p.mtp} | Loop={p.loop_mode} | T1={p.cache_mb}MB / T2={p.t2_mb}MB"
    )
    out.append(clr("  +" + "-" * (w - 4), C.CYAN))
    out.append("")

    # Runtime options
    bind_desc = "0.0.0.0 (LAN)" if cfg.bind == "0.0.0.0" else f"{cfg.bind} (localhost)"
    ctx_desc = f"{cfg.max_seq // 1024}K ({cfg.max_seq})"
    vit_desc = f"{cfg.vision_file} (NPU {cfg.vit_split}%)" if cfg.vit_split > 0 else f"{cfg.vision_file} (CPU)"
    preload_desc = "On (eager load)" if cfg.preload else "Off (lazy load)"
    idle_desc = "Disabled (resident)" if cfg.idle_unload == 0 else f"{cfg.idle_unload}s auto-unload"
    pin_desc = "Compute 0-3 / I/O 4-7" if cfg.pin_workers else "Off"
    eng_desc = (
        ("BF16" if "bf16" in cfg.embed_file.lower() else "Q8") + " Emb / " +
        ("BF16" if "bf16" in cfg.engram_file.lower() else "Q4") + " Eng"
    )
    bias_desc = f"K={cfg.mtp_k} | bias={cfg.router_bias:.2f} | prewarm={'On' if cfg.prewarm else 'Off'}"

    out.append(clr("  [Runtime Options]  Press hotkey to toggle or edit", C.BOLD, C.YELLOW))
    out.append(f"    {clr('[p]', C.CYAN)} Port        : {clr(f'{cfg.port:<20}', C.BOLD)} {clr('[b]', C.CYAN)} Bind        : {clr(bind_desc, C.BOLD)}")
    out.append(f"    {clr('[m]', C.CYAN)} Max Context : {clr(f'{ctx_desc:<20}', C.BOLD)} {clr('[v]', C.CYAN)} Vision      : {clr(vit_desc, C.BOLD)}")
    out.append(f"    {clr('[l]', C.CYAN)} Preload     : {clr(f'{preload_desc:<20}', C.BOLD)} {clr('[i]', C.CYAN)} Idle Unload : {clr(idle_desc, C.BOLD)}")
    out.append(f"    {clr('[a]', C.CYAN)} CPU Pinning : {clr(f'{pin_desc:<20}', C.BOLD)} {clr('[n]', C.CYAN)} Tables      : {clr(eng_desc, C.BOLD)}")
    out.append(f"    {clr('[r]', C.CYAN)} MTP/Router  : {clr(bias_desc, C.BOLD)}   {clr('[t]', C.CYAN)} MTP K  {clr('[w]', C.CYAN)} Prewarm")
    out.append(f"    {clr('[d]', C.CYAN)} Model Dir    {clr('[e]', C.CYAN)} Bin Dir      {clr('[c]', C.CYAN)} Preview Cmd    {clr('[q]', C.CYAN)} Quit")

    if notice:
        out.append("")
        out.append("  " + clr(f"! {notice}", C.YELLOW, C.BOLD))

    sys.stdout.write("\n".join(out) + "\n")
    sys.stdout.flush()


def run_interactive_menu(cfg: LaunchConfig) -> bool:
    if not sys.stdin.isatty():
        print("=== hexagon-qwen4-v75 Server Launcher (non-TTY mode) ===")
        for i, p in enumerate(PRESETS, 1):
            print(f"  {i}. [{p.key}] {p.title} -- {p.metrics}")
        ans = input("Select preset number [1]: ").strip()
        if ans.isdigit() and 1 <= int(ans) <= len(PRESETS):
            cfg.apply_preset(int(ans) - 1)
        return True

    notice = ""
    sys.stdout.write(C.HIDE_CU)
    try:
        while True:
            render_tui(cfg, notice)
            notice = ""
            key = read_key()

            if key in ("q", "Q", "ESC", "CTRL_C"):
                return False
            elif key in ("UP", "k", "K"):
                cfg.apply_preset(cfg.preset_idx - 1)
            elif key in ("DOWN", "j", "J"):
                cfg.apply_preset(cfg.preset_idx + 1)
            elif key in ("1", "2", "3", "4", "5", "6", "7"):
                cfg.apply_preset(int(key) - 1)
            elif key in ("b", "B"):
                cfg.bind = "0.0.0.0" if cfg.bind == "127.0.0.1" else "127.0.0.1"
            elif key in ("m", "M"):
                cfg.max_seq = 65536 if cfg.max_seq >= 131072 else 131072
            elif key in ("n", "N"):
                if cfg.engram_file == "qwen4_engram.bin":
                    if engram_bf16_ready(cfg.model_dir):
                        cfg.engram_file = "qwen4_engram_bf16.bin"
                        if embed_bf16_ready(cfg.model_dir):
                            cfg.embed_file = "qwen4_embed_bf16.bin"
                    else:
                        notice = "qwen4_engram_bf16.bin not ready (run download_engram_bf16.py)"
                else:
                    cfg.engram_file = "qwen4_engram.bin"
                    cfg.embed_file = "qwen4_embed.bin"
            elif key in ("r", "R"):
                cycle = [0.0, 0.15, 0.30]
                idx_r = next((idx for idx, val in enumerate(cycle) if abs(val - cfg.router_bias) < 1e-3), 0)
                cfg.router_bias = cycle[(idx_r + 1) % len(cycle)]
            elif key in ("t", "T"):
                cfg.mtp_k = 3 if cfg.mtp_k == 2 else (0 if cfg.mtp_k == 3 else 2)
            elif key in ("w", "W"):
                cfg.prewarm = not cfg.prewarm
            elif key in ("v", "V"):
                if cfg.vision_file == "qwen4_vision.bin":
                    cfg.vision_file = "qwen4_vision_q4.bin"
                    cfg.vit_split = 75
                else:
                    cfg.vision_file = "qwen4_vision.bin"
                    cfg.vit_split = 72
            elif key in ("l", "L"):
                cfg.preload = not cfg.preload
            elif key in ("i", "I"):
                cycle = [0, 300, 900]
                nxt = (cycle.index(cfg.idle_unload) + 1) % len(cycle) if cfg.idle_unload in cycle else 0
                cfg.idle_unload = cycle[nxt]
            elif key in ("a", "A"):
                cfg.pin_workers = not cfg.pin_workers
            elif key in ("p", "P"):
                raw = prompt_line("Enter listen port (1-65535)", str(cfg.port))
                sys.stdout.write(C.HIDE_CU)
                if raw.isdigit() and 1 <= int(raw) <= 65535:
                    cfg.port = int(raw)
                else:
                    notice = f"Invalid port: {raw}"
            elif key in ("d", "D"):
                raw = prompt_line("Enter packed model directory (--dir)", cfg.model_dir)
                sys.stdout.write(C.HIDE_CU)
                cfg.model_dir = str(Path(raw).expanduser())
            elif key in ("e", "E"):
                raw = prompt_line("Enter binary & libqwen4_skel.so directory", cfg.bin_dir)
                sys.stdout.write(C.HIDE_CU)
                cfg.bin_dir = str(Path(raw).expanduser())
            elif key in ("c", "C"):
                cmd, env = build_command(cfg)
                sys.stdout.write(C.CLEAR + C.SHOW_CU)
                print(clr("=== Launch Command Preview ===", C.BOLD, C.CYAN))
                print()
                print(format_shell_cmd(cmd, env))
                print()
                print(clr("Press any key to return to menu...", C.DIM))
                read_key()
                sys.stdout.write(C.HIDE_CU)
            elif key in ("ENTER", "s", "S"):
                errs = validate_launch(cfg)
                if errs:
                    notice = " | ".join(errs)
                else:
                    return True
    finally:
        sys.stdout.write(C.SHOW_CU)
        sys.stdout.flush()


# ----------------------------- Server Runner -----------------------------

def wait_and_print_ready(cfg: LaunchConfig, stop_ev: threading.Event) -> None:
    url = f"http://127.0.0.1:{cfg.port}/v1/status"
    deadline = time.time() + 90.0
    while not stop_ev.is_set() and time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=1.0) as resp:
                if resp.status == 200:
                    data = json.loads(resp.read().decode("utf-8", errors="ignore"))
                    lan_ip = get_lan_ip()
                    print("")
                    print(clr("========================================================================", C.GREEN))
                    print(clr(f"  [READY] Qwen4-35B-A3B Server Active ({cfg.preset().title})", C.BOLD, C.GREEN))
                    print(f"    Local URL : http://127.0.0.1:{cfg.port}")
                    print(f"    OpenAI API: http://127.0.0.1:{cfg.port}/v1 (model: qwen4-35b-a3b)")
                    if cfg.bind == "0.0.0.0" and lan_ip != "127.0.0.1":
                        print(f"    LAN URL   : http://{lan_ip}:{cfg.port}/v1")
                    print(
                        f"    Status    : loaded={data.get('loaded')} npu={data.get('npu_ready')} "
                        f"mode={data.get('mode')} top_k={data.get('top_k')} eq4={data.get('eq4')} "
                        f"loop={data.get('loop_mode')} max_seq={data.get('max_seq')} "
                        f"t1={data.get('t1_slots')} t2={data.get('t2_slots')} "
                        f"vision={data.get('vision_file')}({data.get('vit_split')}%)"
                    )
                    print(clr("  Quick Test Commands:", C.CYAN))
                    print(f"    curl -s http://127.0.0.1:{cfg.port}/v1/models")
                    print(
                        f"    curl -s http://127.0.0.1:{cfg.port}/v1/chat/completions "
                        f"-H 'Content-Type: application/json' "
                        f"-d '{{\"model\":\"qwen4-35b-a3b\",\"messages\":[{{\"role\":\"user\",\"content\":\"Explain Hexagon HVX in 2 sentences.\"}}],\"max_tokens\":64}}'"
                    )
                    print(clr("  Press Ctrl+C to stop gracefully and release Hexagon NPU resources.", C.DIM))
                    print(clr("========================================================================", C.GREEN))
                    print("")
                    return
        except (urllib.error.URLError, OSError, ValueError):
            time.sleep(0.4)


def launch_server(cfg: LaunchConfig, dry_run: bool = False) -> int:
    errs = validate_launch(cfg)
    if errs and not dry_run:
        for e in errs:
            print(clr(f"[ERROR] {e}", C.RED, C.BOLD), file=sys.stderr)
        return 1

    cmd, env = build_command(cfg)
    if dry_run:
        print(format_shell_cmd(cmd, env))
        return 0

    print(C.CLEAR if sys.stdout.isatty() else "", end="")
    print(clr(f"[LAUNCHER] Preset: {cfg.preset().title}", C.BOLD, C.CYAN))
    print(clr("[LAUNCHER] Command:", C.DIM))
    print(format_shell_cmd(cmd, env))
    print("")

    proc = subprocess.Popen(cmd, env=env)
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
        description="hexagon-qwen4-v75 Interactive CLI/TUI Server Launcher (Arduino VENTUNO Q / Hexagon v75)",
    )
    ap.add_argument("--preset", choices=list(PRESET_BY_KEY.keys()), help="Launch preset directly (skip interactive TUI)")
    ap.add_argument("--list", action="store_true", help="List all optimized configuration presets")
    ap.add_argument("--dir", dest="model_dir", help="Packed model directory (auto-detected or $QWEN4_PACKED_DIR)")
    ap.add_argument("--bin-dir", dest="bin_dir", help="Directory containing qwen4_ventuno and libqwen4_skel.so")
    ap.add_argument("--port", type=int, default=8765, help="HTTP/SSE server port (default: 8765)")
    ap.add_argument("--bind", default="127.0.0.1", help="Bind IP address (default: 127.0.0.1; use 0.0.0.0 for LAN)")
    ap.add_argument("--max-seq", type=int, help="Override max KV context length (e.g., 65536 or 131072)")
    ap.add_argument("--vision", help="Override vision weights file (qwen4_vision.bin or qwen4_vision_q4.bin)")
    ap.add_argument("--vit-split", type=int, help="Override Dual-Chip ViT NPU percentage (default: 72; 0=CPU, 100=NPU)")
    ap.add_argument("--embed", help="Override input embedding file (qwen4_embed.bin Q8 or qwen4_embed_bf16.bin BF16)")
    ap.add_argument("--engram", help="Override Engram table file (qwen4_engram.bin Q4 or qwen4_engram_bf16.bin BF16)")
    ap.add_argument("--mtp", type=int, choices=[0, 1, 2, 3], help="Override MTP speculative draft depth (0..3)")
    ap.add_argument("--router-bias", type=float, default=None, help="Override cache-aware router logit bias (0.0=stock, e.g. 0.15)")
    ap.add_argument("--no-prewarm", action="store_true", help="Disable hot-expert Tier-1 prewarm & persistence")
    ap.add_argument("--no-preload", action="store_true", help="Disable eager preload (lazy-load on first chat request)")
    ap.add_argument("--idle-unload", type=int, default=0, help="Idle auto-unload timeout in seconds (0=keep resident)")
    ap.add_argument("--no-pin", action="store_true", help="Leave worker affinity to the OS")
    ap.add_argument("--dry-run", action="store_true", help="Print resolved launch command without running")
    return ap.parse_args(argv)


def main(argv: List[str]) -> int:
    args = parse_args(argv)

    if args.list:
        print("hexagon-qwen4-v75 Optimized Configuration Presets:\n")
        for i, p in enumerate(PRESETS, 1):
            print(f"  {i}. {p.key:<10} | {p.title} [{p.badge}]")
            print(f"     {p.summary}")
            print(f"     Measured: {p.metrics}\n")
        return 0

    cfg = LaunchConfig(
        bin_dir=detect_bin_dir(args.bin_dir),
        model_dir=detect_model_dir(args.model_dir),
        port=args.port,
        bind=args.bind,
        preload=not args.no_preload,
        idle_unload=args.idle_unload,
        pin_workers=not args.no_pin,
    )

    if args.preset:
        idx = next(i for i, p in enumerate(PRESETS) if p.key == args.preset)
        cfg.apply_preset(idx)
    else:
        cfg.apply_preset(0)

    if args.max_seq is not None:
        cfg.max_seq = args.max_seq
    if args.vision is not None:
        cfg.vision_file = args.vision
    if args.vit_split is not None:
        cfg.vit_split = args.vit_split
    if args.embed is not None:
        cfg.embed_file = args.embed
    elif embed_bf16_ready(cfg.model_dir):
        cfg.embed_file = "qwen4_embed_bf16.bin"
    if args.engram is not None:
        cfg.engram_file = args.engram
    elif engram_bf16_ready(cfg.model_dir):
        cfg.engram_file = "qwen4_engram_bf16.bin"
    if args.mtp is not None:
        cfg.mtp_k = args.mtp
    if args.router_bias is not None:
        cfg.router_bias = args.router_bias
    cfg.prewarm = not args.no_prewarm

    if not args.preset:
        if not run_interactive_menu(cfg):
            print("Launch cancelled.")
            return 0

    return launch_server(cfg, dry_run=args.dry_run)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
