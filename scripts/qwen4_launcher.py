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
import signal
import socket
import subprocess
import sys
import termios
import tempfile
import threading
import time
import tty
import urllib.error
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from qwen4_weights import (
    BASE_ORIGIN, BASE_REV, DOWNLOAD_ERRORS, DOWNLOADS, EMBED, EMBED_BF16, ENGRAM, ENGRAM_BF16,
    LOOP, MTP_DENSE_Q4, MTP_DENSE_Q8, MTP_EXPERTS, VISION_Q4, VISION_Q8,
    download_destination, download_status, install_weights, weight_ready,
)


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
    lm_split: Optional[int] = None
    io_coord: Optional[bool] = None
    adaptive_prefetch: bool = False
    demand_first: bool = False
    save_hot: bool = True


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

VISION_OFF = "none"
PRESETS.extend([
    dataclasses.replace(
        PRESETS[0], key="text", title="Fast Text", badge="Base weights",
        summary="Q4 Dense + k=4 Eq. 4, text only, MTP off",
        metrics="128K KV", mtp=0, vision_file=VISION_OFF, vit_split=0,
    ),
    dataclasses.replace(
        PRESETS[0], key="text-mtp", title="Fast Text + MTP", badge="Text",
        summary="Q4 Dense + k=4 Eq. 4 + MTP K=2, text only",
        metrics="128K KV", vision_file=VISION_OFF, vit_split=0,
    ),
    dataclasses.replace(
        PRESETS[5], key="precision-text", title="Precision Text (Q8 Dense)", badge="Text",
        summary="Q8 Dense + stock k=8 routing, text only, MTP off",
        metrics="128K KV", mtp=0, vision_file=VISION_OFF, vit_split=0,
    ),
    dataclasses.replace(
        PRESETS[6], key="compact-text", title="Low-RAM Text (64K)", badge="Text",
        summary="Q4 Dense + k=4 Eq. 4, 1 GB T1 + 1 GB T2, text only, MTP off",
        metrics="64K KV", mtp=0, vision_file=VISION_OFF, vit_split=0,
    ),
])

STEP2B_PRESET = Preset(
    key="step2b",
    title="Step 2B (Q6 Tile32 + MTP K=2)",
    badge="Reference",
    summary="Q4 experts and dense + k=4 Eq. 4 + 100% NPU output head + MTP K=2 + SAM K=3",
    metrics="19.74 tok/s historical CLI peak on one prompt; 14.98–15.78 tok/s on reruns",
    dense="qwen4_dense_q4.bin",
    use_npu=True,
    threads=4,
    cache_mb=2048,
    t2_mb=2048,
    max_seq=131072,
    top_k=4,
    eq4=True,
    mtp=2,
    spec_p=2,
    loop_mode="off",
    vision_file=VISION_OFF,
    vit_split=0,
    lm_split=100,
    io_coord=False,
    save_hot=False,
)
VENTUNO_TEXT_PRESET = dataclasses.replace(
    STEP2B_PRESET,
    key="v75",
    title="VENTUNO Q Fast Text",
    badge="Text",
    summary="Q4 dense and experts + k=4 Eq. 4 + 100% NPU output head + adaptive expert prefetch + MTP and SAM",
    metrics="17.04 tok/s mean across four short API tasks on the Stock weights",
    t2_mb=6144,
    spec_p=4,
    io_coord=True,
    adaptive_prefetch=True,
)
VENTUNO_DEMAND_PRESET = dataclasses.replace(
    VENTUNO_TEXT_PRESET,
    key="v75-demand",
    title="VENTUNO Q Fast Text + Demand-First I/O",
    badge="Default",
    summary=VENTUNO_TEXT_PRESET.summary + " + demand-first expert reads",
    metrics="17.05 tok/s mean across four short API tasks on the Stock weights",
    demand_first=True,
)
TILE32_TEXT_ENV = {
    "Q4_PREFILL_HMX": "fp16",
    "Q4_TILE32_DENSE": "1",
    "Q4_LM_TILE32": "1",
    "Q4_VTCM_PRELOAD": "0",
    "Q4_SAM": "on",
    "Q4_SAM_K": "3",
    "Q4_SAM_MIN": "4",
    "Q4_SAM_COOLDOWN": "6",
}
PRESETS[:0] = [VENTUNO_DEMAND_PRESET, VENTUNO_TEXT_PRESET, STEP2B_PRESET]
PRESET_BY_KEY: Dict[str, Preset] = {p.key: p for p in PRESETS}
PRESET_KEYS = "fuz123456789xy"
MODEL_VARIANTS: Tuple[Tuple[str, str, str], ...] = (
    ("stock", "Stock (oQ4e-mtp)", "qwen4-stock-packed"),
    ("obliterated", "Obliterated (oQ4e-mtp)", "qwen4-packed"),
)
MODEL_VARIANT_BY_KEY: Dict[str, Tuple[str, str]] = {
    key: (label, dirname) for key, label, dirname in MODEL_VARIANTS
}
TABLE_CHOICES = (
    ("Auto (preset preference)", None, None),
    ("Q8 Embedding + Q4 Engram", EMBED, ENGRAM),
    ("BF16 Embedding + Q4 Engram", EMBED_BF16, ENGRAM),
    ("Q8 Embedding + BF16 Engram", EMBED, ENGRAM_BF16),
    ("Dual BF16", EMBED_BF16, ENGRAM_BF16),
)


# ----------------------------- Runtime State -----------------------------

@dataclasses.dataclass
class LaunchConfig:
    preset_idx: int = 0
    bin_dir: str = ""
    model_dir: str = ""
    port: int = 8765
    bind: str = "127.0.0.1"
    max_seq: int = 131072
    vision_file: str = VENTUNO_DEMAND_PRESET.vision_file
    vit_split: int = VENTUNO_DEMAND_PRESET.vit_split
    embed_file: str = EMBED
    engram_file: str = ENGRAM
    auto_embed: bool = True
    auto_engram: bool = True
    mtp_k: int = VENTUNO_DEMAND_PRESET.mtp
    router_bias: float = 0.0
    prewarm: bool = True
    preload: bool = True
    idle_unload: int = 0   # 0 = keep resident; 300 = 5m auto-unload
    pin_workers: bool = True

    def preset(self) -> Preset:
        return PRESETS[self.preset_idx]

    def apply_preset(self, idx: int, *, vision_fallback: bool = True) -> None:
        self.preset_idx = idx
        p = self.preset()
        self.max_seq = p.max_seq
        self.vision_file = p.vision_file
        self.vit_split = p.vit_split
        self.mtp_k = p.mtp
        self.router_bias = p.router_bias
        if vision_fallback and self.model_dir:
            model = Path(self.model_dir)
            if p.vision_file == VISION_Q4 and not weight_ready(model / VISION_Q4) and weight_ready(model / VISION_Q8):
                self.vision_file = VISION_Q8
                self.vit_split = 72
            elif p.vision_file == VISION_Q8 and not weight_ready(model / VISION_Q8) and weight_ready(model / VISION_Q4):
                self.vision_file = VISION_Q4
                self.vit_split = 90
        self.refresh_tables()

    def refresh_tables(self) -> None:
        model = Path(self.model_dir)
        prefer_quantized = self.preset() is STEP2B_PRESET
        if self.auto_embed:
            if prefer_quantized and weight_ready(model / EMBED):
                self.embed_file = EMBED
            else:
                self.embed_file = EMBED_BF16 if weight_ready(model / EMBED_BF16) else EMBED
        if self.auto_engram:
            if prefer_quantized and weight_ready(model / ENGRAM):
                self.engram_file = ENGRAM
            else:
                self.engram_file = ENGRAM_BF16 if weight_ready(model / ENGRAM_BF16) else ENGRAM


# ----------------------------- Auto-Detection -----------------------------

def settings_path() -> Path:
    config = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    return Path(config) / "qwen4-serve" / "paths.json"


def load_paths() -> Dict[str, str]:
    try:
        paths = json.loads(settings_path().read_text())
        if isinstance(paths, dict):
            return {key: value for key, value in paths.items() if isinstance(value, str)}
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
        return f"Could not remember the directory: {error}"
    return ""


def detect_bin_dir(explicit: Optional[str]) -> str:
    script_dir = Path(__file__).resolve().parent
    repo_root = script_dir.parent
    override = explicit or os.environ.get("QWEN4_BIN_DIR") or load_paths().get("bin_dir")
    if override:
        return str(Path(override).expanduser().resolve())
    candidates = [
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


def model_search_roots(current_model_dir: str = "") -> List[Path]:
    script_dir = Path(__file__).resolve().parent
    repo_root = script_dir.parent
    roots: List[Path] = []
    if current_model_dir:
        cur = Path(current_model_dir).expanduser()
        if cur.parent != cur:
            roots.append(cur.parent)
    roots += [
        Path.home() / "ventuno-q-qwen4" / "models",
        repo_root.parent / "models",
        Path.cwd() / "models",
        script_dir,
        repo_root,
        Path.cwd(),
        Path.home(),
    ]
    out: List[Path] = []
    seen = set()
    for root in roots:
        key = str(root)
        if key not in seen:
            seen.add(key)
            out.append(root)
    return out


def model_dir_has_core(path: Path) -> bool:
    return weight_ready(path / "qwen4_tok.bin") and weight_ready(path / "qwen4_experts.bin")


def resolve_model_variant_dir(variant_key: str, current_model_dir: str = "") -> Path:
    _, dirname = MODEL_VARIANT_BY_KEY[variant_key]
    if variant_key == "stock" and current_model_dir:
        current = Path(current_model_dir).expanduser()
        try:
            if (current / BASE_ORIGIN).read_text().strip() == BASE_REV and model_dir_has_core(current):
                return current.resolve()
        except (OSError, UnicodeError):
            pass
    roots = model_search_roots(current_model_dir)
    for root in roots:
        cand = root / dirname
        if model_dir_has_core(cand):
            return cand.resolve()
    for root in roots:
        cand = root / dirname
        if cand.is_dir():
            return cand.resolve()
    return (Path.home() / "ventuno-q-qwen4" / "models" / dirname).resolve()


def discover_model_variants(current_model_dir: str) -> List[Tuple[str, str, Path, bool]]:
    variants: List[Tuple[str, str, Path, bool]] = []
    seen = set()
    for key, label, _ in MODEL_VARIANTS:
        path = resolve_model_variant_dir(key, current_model_dir)
        variants.append((key, label, path, model_dir_has_core(path)))
        seen.add(str(path))
    if current_model_dir:
        cur = Path(current_model_dir).expanduser().resolve()
        if str(cur) not in seen:
            variants.append(("custom", f"Custom ({cur.name})", cur, model_dir_has_core(cur)))
    return variants


def model_variant_label(model_dir: str) -> str:
    name = Path(model_dir).name
    for _, label, dirname in MODEL_VARIANTS:
        if name == dirname:
            return label
    return name or model_dir


def detect_model_dir(explicit: Optional[str], model_variant: Optional[str] = None,
                     *, prefer_obliterated: bool = False) -> str:
    if explicit:
        return str(Path(explicit).expanduser().resolve())
    if model_variant:
        return str(resolve_model_variant_dir(model_variant, load_paths().get("model_dir", "")))
    env_dir = os.environ.get("QWEN4_PACKED_DIR")
    if env_dir:
        return str(Path(env_dir).expanduser().resolve())
    saved = load_paths().get("model_dir")
    if saved:
        saved_path = Path(saved).expanduser().resolve()
        if model_dir_has_core(saved_path):
            return str(saved_path)
    if prefer_obliterated:
        oblit = resolve_model_variant_dir("obliterated")
        if model_dir_has_core(oblit):
            return str(oblit)
    script_dir = Path(__file__).resolve().parent
    repo_root = script_dir.parent
    default_stock = Path.home() / "ventuno-q-qwen4" / "models" / "qwen4-stock-packed"
    default_oblit = Path.home() / "ventuno-q-qwen4" / "models" / "qwen4-packed"
    candidates = [
        default_stock,
        repo_root.parent / "models" / "qwen4-stock-packed",
        Path.cwd() / "models" / "qwen4-stock-packed",
        script_dir / "packed",
        repo_root / "packed",
        repo_root.parent / "models" / "qwen4-packed",
        Path.cwd() / "packed",
        Path.cwd() / "models" / "qwen4-packed",
        default_oblit,
        Path.home() / "qwen4-packed",
    ]
    for p in dict.fromkeys(candidates):
        if (p / "qwen4_tok.bin").is_file() or (p / "qwen4_experts.bin").is_file():
            return str(p.resolve())
    for p in candidates:
        if next(p.glob("qwen4_*.bin"), None) is not None or (p / ".qwen4-downloads").is_dir():
            return str(p.resolve())
    return str(default_oblit if prefer_obliterated else default_stock)


def detect_binary_path(bin_dir: str) -> Path:
    p = Path(bin_dir)
    for name in ("qwen4_ventuno", "qwen4_engine"):
        if (p / name).is_file():
            return p / name
    return p / "qwen4_ventuno"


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
    if p.lm_split is not None:
        cmd += ["--lm-split", str(p.lm_split)]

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
        cmd.append("--prewarm")
        if p.save_hot:
            cmd.append("--save-hot")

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
    if p.io_coord is not None:
        env.update(TILE32_TEXT_ENV)
        env["Q4_IO_COORD"] = env["Q4_L1_LOOKAHEAD"] = str(int(p.io_coord))
    if p.demand_first:
        env["Q4_ADAPTIVE_PREFETCH"] = str(int(p.adaptive_prefetch))
        env["Q4_DEMAND_FIRST"] = "1"
    elif p.adaptive_prefetch:
        env.setdefault("Q4_ADAPTIVE_PREFETCH", "1")
        env.setdefault("Q4_DEMAND_FIRST", "0")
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
    keys = (
        "ADSP_LIBRARY_PATH", *TILE32_TEXT_ENV, "Q4_IO_COORD", "Q4_L1_LOOKAHEAD",
        "Q4_ADAPTIVE_PREFETCH", "Q4_DEMAND_FIRST",
    )
    settings = " ".join(f"{key}={shlex.quote(env[key])}" for key in keys if key in env)
    quoted = " ".join(shlex.quote(x) for x in cmd)
    return f"{settings} \\\n  {quoted}"


def missing_mtp(model: Path) -> List[str]:
    # The engine opens readable Q4 first and only falls back if Q4 is absent/unreadable.
    q4 = model / MTP_DENSE_Q4
    dense = MTP_DENSE_Q4 if os.access(q4, os.R_OK) else MTP_DENSE_Q8
    missing = [] if weight_ready(model / dense) else [
        MTP_DENSE_Q4 if dense == MTP_DENSE_Q4 else f"{MTP_DENSE_Q4} or {MTP_DENSE_Q8}"
    ]
    if not weight_ready(model / MTP_EXPERTS):
        missing.append(MTP_EXPERTS)
    return missing


def missing_weights(cfg: LaunchConfig, *, require_features: bool = True) -> List[str]:
    p = cfg.preset()
    model = Path(cfg.model_dir)
    files = ["qwen4_tok.bin", "qwen4_experts.bin", p.dense, cfg.embed_file, cfg.engram_file]
    if p.requires_loop:
        files.append(LOOP)
    if require_features and cfg.vision_file not in ("", VISION_OFF):
        files.append(cfg.vision_file)
    missing = [name for name in files if not weight_ready(model / name)]
    if require_features and cfg.mtp_k > 0:
        missing.extend(missing_mtp(model))
    return missing


def runtime_errors(cfg: LaunchConfig) -> List[str]:
    binary = detect_binary_path(cfg.bin_dir)
    skel = Path(cfg.bin_dir) / "libqwen4_skel.so"
    errs = []
    if not binary.is_file() or not os.access(binary, os.X_OK):
        errs.append(f"Engine unavailable: {binary}")
    if cfg.preset().use_npu and not weight_ready(skel):
        errs.append(f"Hexagon v75 DSP library unavailable: {skel}")
    return errs


def validate_launch(cfg: LaunchConfig, *, require_features: bool = True) -> List[str]:
    errs = runtime_errors(cfg)
    missing = missing_weights(cfg, require_features=require_features)
    if missing:
        errs.append(f"Missing or incomplete weights in {cfg.model_dir}: {', '.join(missing)}")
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
        if ch == b"\t":
            return "TAB"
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


def menu_choice(title: str, options: List[Tuple[str, str]]) -> Optional[int]:
    if sys.stdout.isatty():
        sys.stdout.write(C.CLEAR + C.SHOW_CU)
    print(f"\n{title}")
    for i, (label, unavailable) in enumerate(options, 1):
        row = f"  {i}. {label}" + (f" [{unavailable}]" if unavailable else "")
        print(clr(row, C.DIM) if unavailable else row)
    try:
        choice = input("Select a number or press Enter to go back: ").strip()
    except (EOFError, KeyboardInterrupt):
        return None
    if not choice.isdecimal() or len(choice) > 3 or not 1 <= int(choice) <= len(options):
        return None
    index = int(choice) - 1
    if options[index][1]:
        return None
    return index


def download_menu(cfg: LaunchConfig) -> str:
    model, binary = Path(cfg.model_dir), Path(cfg.bin_dir)
    options = [(job.label, download_status(job, model, binary)) for job in DOWNLOADS]
    index = menu_choice(f"Download weights into {model}", options)
    if index is None:
        return ""
    job = DOWNLOADS[index]
    try:
        destination = download_destination(job, model)
        print(f"\nSource: {job.source}\nDestination: {destination}")
        if input("Start downloading? [y/N] ").strip().lower() not in ("y", "yes"):
            return "Download cancelled."
        install_weights(job, destination, binary)
    except (EOFError, KeyboardInterrupt):
        return "Download cancelled. Select it again to retry."
    except DOWNLOAD_ERRORS as error:
        return f"Download failed: {error}"
    notice = f"Installed: {job.label}"
    if destination != model:
        cfg.model_dir = str(destination)
        settings_error = remember_path("model_dir", cfg.model_dir)
        if settings_error:
            notice += f" | {settings_error}"
    return notice


def weight_options(cfg: LaunchConfig, key: str) -> None:
    model = Path(cfg.model_dir)
    if key == "v":
        variants = ((VISION_OFF, 0), (VISION_Q4, 90), (VISION_Q8, 72))
        options = [
            ("Text only", ""),
            ("Q4 vision", "" if weight_ready(model / VISION_Q4) else f"Missing {VISION_Q4}"),
            ("Q8 vision", "" if weight_ready(model / VISION_Q8) else f"Missing {VISION_Q8}"),
        ]
        index = menu_choice("Vision", options)
        if index is not None:
            cfg.vision_file, cfg.vit_split = variants[index]
    elif key == "t":
        missing = ", ".join(missing_mtp(model))
        disabled = f"Missing {missing}" if missing else ""
        index = menu_choice("MTP draft depth", [("Off", ""), ("K=2", disabled), ("K=3", disabled)])
        if index is not None:
            cfg.mtp_k = (0, 2, 3)[index]
    else:
        options = []
        for label, embed, engram in TABLE_CHOICES:
            missing = [name for name in (embed, engram) if name and not weight_ready(model / name)]
            options.append((label, "Missing " + ", ".join(missing) if missing else ""))
        index = menu_choice("Embedding and Engram", options)
        if index is not None:
            _, embed, engram = TABLE_CHOICES[index]
            cfg.auto_embed, cfg.auto_engram = embed is None, engram is None
            cfg.embed_file, cfg.engram_file = embed or EMBED, engram or ENGRAM
            cfg.refresh_tables()


def preset_availability(cfg: LaunchConfig) -> List[List[str]]:
    missing = []
    for index in range(len(PRESETS)):
        candidate = dataclasses.replace(cfg)
        candidate.apply_preset(index)
        missing.append(missing_weights(candidate))
    return missing


def select_first_available(cfg: LaunchConfig) -> None:
    if missing_weights(cfg):
        available = preset_availability(cfg)
        for index, missing in enumerate(available):
            if not missing:
                cfg.apply_preset(index)
                return


def apply_model_dir(cfg: LaunchConfig, directory: str) -> str:
    resolved = str(Path(directory).expanduser().resolve())
    if resolved == cfg.model_dir:
        return ""
    cfg.model_dir = resolved
    err = remember_path("model_dir", resolved)
    cfg.apply_preset(cfg.preset_idx)
    select_first_available(cfg)
    label = model_variant_label(resolved)
    return f"Switched model to {label}" + (f" | {err}" if err else "")


def switch_model_menu(cfg: LaunchConfig) -> str:
    variants = discover_model_variants(cfg.model_dir)
    cur = str(Path(cfg.model_dir).expanduser().resolve())
    options: List[Tuple[str, str]] = []
    for _, label, path, ready in variants:
        tag = " [Active]" if str(path) == cur else ""
        options.append((f"{label}  ({path}){tag}", "" if ready else "Missing weights"))
    index = menu_choice(f"Select model weights (current: {model_variant_label(cfg.model_dir)})", options)
    if index is None:
        return ""
    return apply_model_dir(cfg, str(variants[index][2]))


def cycle_model_variant(cfg: LaunchConfig) -> str:
    ready_variants = [v for v in discover_model_variants(cfg.model_dir) if v[3]]
    if len(ready_variants) < 2:
        return "Only one ready model weight directory found (press [w] or [d] to configure)."
    cur = str(Path(cfg.model_dir).expanduser().resolve())
    idx = next((i for i, v in enumerate(ready_variants) if str(v[2]) == cur), -1)
    nxt = ready_variants[(idx + 1) % len(ready_variants)]
    return apply_model_dir(cfg, str(nxt[2]))


def render_tui(cfg: LaunchConfig, missing: List[List[str]], runtime: List[str],
               notice: str, tty_mode: bool) -> None:
    if tty_mode:
        sys.stdout.write(C.CLEAR)
    variant = model_variant_label(cfg.model_dir)
    out = [
        clr("VENTUNO Q | Qwen4 Server", C.BOLD, C.CYAN),
        f"Model:   {clr(variant, C.BOLD, C.GREEN)}  ({cfg.model_dir})",
        f"Engine:  {cfg.bin_dir}",
        "",
        clr("  [0] Download weights", C.BOLD, C.CYAN) +
        "   " + clr("[w] Switch model", C.BOLD, C.GREEN) +
        "   [d] Weights folder   [e] Engine folder   [q] Quit",
    ]
    for i, (item, unavailable) in enumerate(zip(PRESETS, missing)):
        selected = i == cfg.preset_idx and not unavailable and not runtime
        prefix = " > " if selected else "   "
        row = f"{prefix}[{PRESET_KEYS[i]}] {item.title}"
        if unavailable:
            detail = unavailable[0]
            if len(unavailable) > 1:
                detail += f" +{len(unavailable) - 1}"
            out.append(clr(f"{row}  [Missing {detail}]", C.DIM))
        elif runtime:
            out.append(clr(f"{row}  [Engine unavailable]", C.DIM))
        elif selected:
            out.append(clr(row, C.BOLD, C.WHITE, C.BG_SEL))
        else:
            out.append(clr(row, C.GREEN))
    vision = "Text only" if cfg.vision_file == VISION_OFF else f"{cfg.vision_file} / NPU {cfg.vit_split}%"
    mtp = f"K={cfg.mtp_k}" if cfg.mtp_k else "Off"
    if runtime and " | ".join(runtime) != notice:
        out.extend(clr(f"  {error}", C.YELLOW) for error in runtime)
    out += [
        "",
        f"  [v] Vision {vision}   [t] MTP {mtp}   [m] Context {cfg.max_seq // 1024}K",
        f"  [n] Tables {cfg.embed_file} / {cfg.engram_file}",
        f"  [?] Options  [c] Command   Server {cfg.bind}:{cfg.port}",
    ]
    if notice:
        out.append(clr(f"  {notice}", C.YELLOW, C.BOLD))
    print("\n".join(out), flush=True)


def run_interactive_menu(cfg: LaunchConfig) -> bool:
    tty_mode = sys.stdin.isatty() and sys.stdout.isatty()
    notice = ""
    cfg.refresh_tables()
    select_first_available(cfg)
    try:
        while True:
            cfg.refresh_tables()
            missing = preset_availability(cfg)
            runtime = runtime_errors(cfg)
            enabled = [] if runtime else [i for i, absent in enumerate(missing) if not absent]
            render_tui(cfg, missing, runtime, notice, tty_mode)
            notice = ""
            if tty_mode:
                print("  Up/Down or a shortcut to select · Tab/[w] to switch model · Enter to launch", flush=True)
                key = read_key()
                if len(key) == 1:
                    key = key.lower()
            else:
                key = input("Select a shortcut (Enter to launch, w to switch model, q to quit): ").strip().lower()
                key = key or "ENTER"

            if key in ("q", "ESC", "CTRL_C"):
                return False
            if key in ("UP", "k", "DOWN", "j") and enabled:
                delta = -1 if key in ("UP", "k") else 1
                if cfg.preset_idx in enabled:
                    index = (enabled.index(cfg.preset_idx) + delta) % len(enabled)
                else:
                    index = 0 if delta > 0 else len(enabled) - 1
                cfg.apply_preset(enabled[index])
            elif len(key) == 1 and key in PRESET_KEYS:
                index = PRESET_KEYS.index(key)
                if missing[index]:
                    notice = "Missing or incomplete: " + ", ".join(missing[index])
                elif runtime:
                    notice = " | ".join(runtime)
                else:
                    cfg.apply_preset(index)
                    if not tty_mode:
                        key = "ENTER"
            elif key in ("0", "g"):
                notice = download_menu(cfg)
                cfg.refresh_tables()
                select_first_available(cfg)
            elif key in ("v", "t", "n"):
                weight_options(cfg, key)
            elif key == "w":
                notice = switch_model_menu(cfg)
            elif key == "TAB":
                notice = cycle_model_variant(cfg)
            elif key == "?":
                notice = (
                    f"[p] Port   [b] Bind   [r] Router bias {cfg.router_bias:.2f}\n"
                    f"  [l] Preload {'on' if cfg.preload else 'off'}   "
                    f"[h] Prewarm {'on' if cfg.prewarm else 'off'}   "
                    f"[a] CPU pinning {'on' if cfg.pin_workers else 'off'}   "
                    f"[i] Idle {'off' if not cfg.idle_unload else str(cfg.idle_unload) + 's'}"
                )
            elif key == "b":
                cfg.bind = "0.0.0.0" if cfg.bind == "127.0.0.1" else "127.0.0.1"
            elif key == "m":
                cfg.max_seq = 65536 if cfg.max_seq >= 131072 else 131072
            elif key == "r":
                cycle = [0.0, 0.15, 0.30]
                idx = next((i for i, val in enumerate(cycle) if abs(val - cfg.router_bias) < 1e-3), 0)
                cfg.router_bias = cycle[(idx + 1) % len(cycle)]
            elif key == "h":
                cfg.prewarm = not cfg.prewarm
            elif key == "l":
                cfg.preload = not cfg.preload
            elif key == "i":
                cycle = [0, 300, 900]
                cfg.idle_unload = cycle[(cycle.index(cfg.idle_unload) + 1) % len(cycle)] if cfg.idle_unload in cycle else 0
            elif key == "a":
                cfg.pin_workers = not cfg.pin_workers
            elif key == "p":
                raw = prompt_line("Enter listen port (1-65535)", str(cfg.port))
                if raw.isascii() and raw.isdecimal() and 1 <= len(raw) <= 5 and 1 <= int(raw) <= 65535:
                    cfg.port = int(raw)
                else:
                    notice = f"Invalid port: {raw}"
            elif key == "d":
                raw = prompt_line("Packed model directory", cfg.model_dir)
                directory = str(Path(raw).expanduser().resolve())
                if directory != cfg.model_dir:
                    cfg.model_dir = directory
                    notice = remember_path("model_dir", directory)
                cfg.refresh_tables()
                select_first_available(cfg)
            elif key == "e":
                raw = prompt_line("Engine and DSP library directory", cfg.bin_dir)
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
            if key in ("ENTER", "s"):
                errors = validate_launch(cfg)
                if not errors:
                    return True
                notice = " | ".join(errors)
    except (EOFError, KeyboardInterrupt):
        return False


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
                    print(clr(f"  [READY] Qwen4-35B-A3B Server Active ({cfg.preset().title} | {model_variant_label(cfg.model_dir)})", C.BOLD, C.GREEN))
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
                    print("", flush=True)
                    return
        except (urllib.error.URLError, OSError, ValueError):
            time.sleep(0.4)


def launch_server(cfg: LaunchConfig, dry_run: bool = False, *, require_features: bool = True) -> int:
    errs = validate_launch(cfg, require_features=require_features)
    if errs and not dry_run:
        for e in errs:
            print(clr(f"[ERROR] {e}", C.RED, C.BOLD), file=sys.stderr)
        print("Run ./qwen4-serve --menu to set up weights or select the engine directory.", file=sys.stderr)
        return 1

    cmd, env = build_command(cfg)
    if dry_run:
        print(format_shell_cmd(cmd, env))
        return 0

    print(C.CLEAR if sys.stdout.isatty() else "", end="")
    print(clr(f"[LAUNCHER] Model : {model_variant_label(cfg.model_dir)} ({cfg.model_dir})", C.BOLD, C.GREEN))
    print(clr(f"[LAUNCHER] Preset: {cfg.preset().title}", C.BOLD, C.CYAN))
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
        description="Serve Qwen4 on Arduino VENTUNO Q. The default launch uses v75-demand with Stock weights.",
    )
    ap.add_argument("--menu", action="store_true", help="Open the interactive configuration and weight setup menu")
    ap.add_argument("--preset", choices=list(PRESET_BY_KEY.keys()), help="Select a launch preset (default: v75-demand)")
    ap.add_argument("--model", choices=list(MODEL_VARIANT_BY_KEY.keys()), help="Select model weights variant: stock or obliterated")
    ap.add_argument("--list", action="store_true", help="List all optimized configuration presets")
    ap.add_argument("--dir", dest="model_dir", help="Packed model directory (overrides --model / auto-detection)")
    ap.add_argument("--bin-dir", dest="bin_dir", help="Directory containing qwen4_ventuno and libqwen4_skel.so")
    ap.add_argument("--port", type=int, default=8765, help="HTTP/SSE server port (default: 8765)")
    ap.add_argument("--bind", default="127.0.0.1", help="Bind IP address (default: 127.0.0.1; use 0.0.0.0 for LAN)")
    ap.add_argument("--max-seq", type=int, help="Override max KV context length (e.g., 65536 or 131072)")
    ap.add_argument("--vision", help="Override vision weights file or use 'none' for text only")
    ap.add_argument("--vit-split", type=int, help="Override Dual-Chip ViT NPU percentage (default: 72; 0=CPU, 100=NPU)")
    ap.add_argument("--embed", help="Override input embedding file (qwen4_embed.bin Q8 or qwen4_embed_bf16.bin BF16)")
    ap.add_argument("--engram", help="Override Engram table file (qwen4_engram.bin Q4 or qwen4_engram_bf16.bin BF16)")
    ap.add_argument("--mtp", type=int, choices=[0, 1, 2, 3], help="Override MTP speculative draft depth (0..3)")
    ap.add_argument("--router-bias", type=float, default=None, help="Override cache-aware router logit bias (0.0=stock, e.g. 0.15)")
    ap.add_argument("--no-prewarm", action="store_true", help="Disable hot-expert Tier-1 prewarm")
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

    preset = PRESET_BY_KEY[args.preset] if args.preset else VENTUNO_DEMAND_PRESET
    model_variant = args.model
    if not args.preset and not args.menu and model_variant is None:
        model_variant = "stock"
    cfg = LaunchConfig(
        bin_dir=detect_bin_dir(args.bin_dir),
        model_dir=detect_model_dir(args.model_dir, model_variant, prefer_obliterated=preset is STEP2B_PRESET),
        port=args.port,
        bind=args.bind,
        preload=not args.no_preload,
        idle_unload=args.idle_unload,
        pin_workers=not args.no_pin,
    )

    cfg.apply_preset(PRESETS.index(preset), vision_fallback=bool(args.preset))

    if args.max_seq is not None:
        cfg.max_seq = args.max_seq
    if args.vision is not None:
        cfg.vision_file = args.vision
    if args.vit_split is not None:
        cfg.vit_split = args.vit_split
    if args.embed is not None:
        cfg.embed_file = args.embed
        cfg.auto_embed = False
    if args.engram is not None:
        cfg.engram_file = args.engram
        cfg.auto_engram = False
    if args.mtp is not None:
        cfg.mtp_k = args.mtp
    if args.router_bias is not None:
        cfg.router_bias = args.router_bias
    cfg.prewarm = not args.no_prewarm

    if args.menu and not args.dry_run:
        if not run_interactive_menu(cfg):
            print("Launch cancelled.")
            return 0

    require_features = args.menu or preset in (VENTUNO_DEMAND_PRESET, VENTUNO_TEXT_PRESET, STEP2B_PRESET)
    return launch_server(cfg, dry_run=args.dry_run, require_features=require_features)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
