#!/usr/bin/env python3
"""
hexagon-qwen4-v75 Interactive CLI Server Launcher (Arduino VENTUNO Q / Hexagon v75)

Zero-dependency Python 3 TUI & CLI launcher for `qwen4_ventuno --serve`.
Six interactive modes for everyday use. The CLI also exposes tuning options,
reference presets, command preview, and non-interactive launch for scripts/systemd.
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
    summary: str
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
    menu_name: str = ""


CLI_PRESETS: List[Preset] = [
    Preset(
        key="fast",
        title="Fast Daily (k=4 + Eq. 4)",
        summary="4-bit Dense + Hexagon v75 NPU + k=4 Eq. 4 + Dual-BF16 + MTP K=2 + Prewarm + Q8 ViT",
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
        summary="Fast Daily + cache-aware router bias (0.15, unbiased weights) for peak speed & low NVMe wear",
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
        summary="Full 8-expert stock MoE routing + 4-bit Dense + NPU + Dual-BF16 + MTP + Q8 ViT",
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
        summary="k=4 Eq. 4 + 22.8 MiB Q4LP Auto Loop + Loop-Aware Strict MTP in 1.00x KV RAM",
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
        summary="k=4 Eq. 4 + Q4LP forced 3x core loop (72 effective layers) + Strict MTP for hard code/math",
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
        summary="Original 8-bit dense weights (qwen4_dense.bin) + full k=8 routing + NPU + Lossless Q8 ViT",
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
        summary="Reduced T1/T2 caches (1G+1G) + 64K KV + 4-bit compact vision (277 MB) for tighter RAM budgets",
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
CLI_PRESETS.extend([
    dataclasses.replace(
        CLI_PRESETS[0], key="text", title="Fast Text",
        summary="Q4 Dense + k=4 Eq. 4, text only, MTP off",
        mtp=0, vision_file=VISION_OFF, vit_split=0,
    ),
    dataclasses.replace(
        CLI_PRESETS[0], key="text-mtp", title="Fast Text + MTP",
        summary="Q4 Dense + k=4 Eq. 4 + MTP K=2, text only",
        vision_file=VISION_OFF, vit_split=0,
    ),
    dataclasses.replace(
        CLI_PRESETS[5], key="precision-text", title="Precision Text (Q8 Dense)",
        summary="Q8 Dense + stock k=8 routing, text only, MTP off",
        mtp=0, vision_file=VISION_OFF, vit_split=0,
    ),
    dataclasses.replace(
        CLI_PRESETS[6], key="compact-text", title="Low-RAM Text (64K)",
        summary="Q4 Dense + k=4 Eq. 4, 1 GB T1 + 1 GB T2, text only, MTP off",
        mtp=0, vision_file=VISION_OFF, vit_split=0,
    ),
])

STEP2B_PRESET = Preset(
    key="step2b",
    title="Step 2B (Q6 Tile32 + MTP K=2)",
    summary="Q4 experts and dense + k=4 Eq. 4 + 100% NPU output head + MTP K=2 + SAM K=3",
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
    summary="Q4 dense and experts + k=4 Eq. 4 + 100% NPU output head + adaptive expert prefetch + MTP and SAM",
    t2_mb=6144,
    spec_p=4,
    io_coord=True,
    adaptive_prefetch=True,
)
VENTUNO_DEMAND_PRESET = dataclasses.replace(
    VENTUNO_TEXT_PRESET,
    key="v75-demand",
    title="Fast text",
    menu_name="日常高速纯文本",
    summary="Quick replies for chat, writing and code.  适合对话、写作和编程。",
    demand_first=True,
)

# Only this tuple controls the menu order, shortcuts and availability checks.
# Keep the existing CLI profiles intact for scripts and benchmark reproduction.
MENU_PRESETS = (
    VENTUNO_DEMAND_PRESET,
    dataclasses.replace(
        VENTUNO_DEMAND_PRESET, key="v75-vision", title="Everyday multimodal", menu_name="日常多模态",
        summary="Ask about photos or screenshots.  适合看图问答和截图分析。",
        vision_file=VISION_Q4, vit_split=90,
    ),
    dataclasses.replace(
        VENTUNO_DEMAND_PRESET, key="v75-stock", title="Full routing", menu_name="原生完整路由",
        summary="Use all eight experts for each token.  每个词元都使用完整的八专家路由。",
        top_k=8, eq4=False,
    ),
    dataclasses.replace(
        VENTUNO_DEMAND_PRESET, key="v75-loop-auto", title="Adaptive reasoning", menu_name="自适应推理",
        summary="Adjust reasoning depth automatically.  根据任务自动调整推理深度。",
        loop_mode="auto", requires_loop=True,
    ),
    dataclasses.replace(
        VENTUNO_DEMAND_PRESET, key="v75-loop-3x", title="Maximum depth", menu_name="最大深度推理",
        summary="Run three passes for harder tasks.  核心层固定执行三遍，耗时较长。",
        loop_mode="t3", requires_loop=True,
    ),
    dataclasses.replace(
        VENTUNO_DEMAND_PRESET, key="v75-precision", title="High-precision multimodal", menu_name="高精度多模态",
        summary="Read fine details with Q8 vision.  适合识别小字和图像细节。",
        dense="qwen4_dense.bin", top_k=8, eq4=False, vision_file=VISION_Q8, vit_split=72,
        # Keep the lower cache budget of the original Q8 profile.
        cache_mb=1024, t2_mb=4096, lm_split=None,
    ),
)
CLI_PRESETS[:0] = [VENTUNO_TEXT_PRESET, STEP2B_PRESET]
PRESET_BY_KEY = {p.key: p for p in (*MENU_PRESETS, *CLI_PRESETS)}
MENU_KEYS = {str(i): p for i, p in enumerate(MENU_PRESETS, 1)}

V75_ENV = {
    "Q4_PREFILL_HMX": "fp16",
    "Q4_TILE32_DENSE": "1",
    "Q4_LM_TILE32": "1",
    "Q4_VTCM_PRELOAD": "0",
    "Q4_SAM": "on",
    "Q4_SAM_K": "3",
    "Q4_SAM_MIN": "4",
    "Q4_SAM_COOLDOWN": "6",
}
MODEL_VARIANTS: Tuple[Tuple[str, str, str], ...] = (
    ("stock", "Stock (oQ4e-mtp)", "qwen4-stock-packed"),
    ("obliterated", "Obliterated (oQ4e-mtp)", "qwen4-packed"),
)
MODEL_VARIANT_BY_KEY: Dict[str, Tuple[str, str]] = {
    key: (label, dirname) for key, label, dirname in MODEL_VARIANTS
}


# ----------------------------- Runtime State -----------------------------

@dataclasses.dataclass(frozen=True)
class Overrides:
    """Explicit CLI settings apply to every selection, including availability checks."""
    max_seq: Optional[int] = None
    vision: Optional[str] = None
    vit_split: Optional[int] = None
    embed: Optional[str] = None
    engram: Optional[str] = None
    mtp: Optional[int] = None
    router_bias: Optional[float] = None


@dataclasses.dataclass
class LaunchConfig:
    preset: Preset = VENTUNO_DEMAND_PRESET
    overrides: Overrides = dataclasses.field(default_factory=Overrides)
    bin_dir: str = ""
    model_dir: str = ""
    port: int = 8765
    bind: str = "127.0.0.1"
    prewarm: bool = True
    preload: bool = True
    idle_unload: int = 0   # 0 = keep resident; 300 = 5m auto-unload
    pin_workers: bool = True

    # Resolved from the selected profile, CLI overrides and installed files.
    max_seq: int = dataclasses.field(init=False)
    mtp_k: int = dataclasses.field(init=False)
    router_bias: float = dataclasses.field(init=False)
    vision_file: str = dataclasses.field(init=False)
    vit_split: int = dataclasses.field(init=False)
    embed_file: str = dataclasses.field(init=False)
    engram_file: str = dataclasses.field(init=False)

    def __post_init__(self) -> None:
        self.apply_preset(self.preset)

    def apply_preset(self, p: Preset) -> None:
        self.preset = p
        opts = self.overrides
        model = Path(self.model_dir)
        self.max_seq = p.max_seq if opts.max_seq is None else opts.max_seq
        self.mtp_k = p.mtp if opts.mtp is None else opts.mtp
        self.router_bias = p.router_bias if opts.router_bias is None else opts.router_bias
        self.vision_file, self.vit_split = p.vision_file, p.vit_split
        if self.model_dir and p.vision_file != VISION_OFF and not weight_ready(model / p.vision_file):
            if p.vision_file == VISION_Q4 and weight_ready(model / VISION_Q8):
                self.vision_file, self.vit_split = VISION_Q8, 72
            elif p.vision_file == VISION_Q8 and p in CLI_PRESETS and weight_ready(model / VISION_Q4):
                # Legacy commands allow either ViT. High-precision mode requires Q8.
                self.vision_file, self.vit_split = VISION_Q4, 90
        if opts.vision is not None:
            self.vision_file = opts.vision
        if opts.vit_split is not None:
            self.vit_split = opts.vit_split

        def table(quantized: str, bf16: str) -> str:
            if p is STEP2B_PRESET and weight_ready(model / quantized):
                return quantized
            return bf16 if weight_ready(model / bf16) else quantized

        self.embed_file = opts.embed or table(EMBED, EMBED_BF16)
        self.engram_file = opts.engram or table(ENGRAM, ENGRAM_BF16)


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
    p = cfg.preset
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
        env.update(V75_ENV)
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
        "ADSP_LIBRARY_PATH", *V75_ENV, "Q4_IO_COORD", "Q4_L1_LOOKAHEAD",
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
    p = cfg.preset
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
    if cfg.preset.use_npu and not weight_ready(skel):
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
        # Keep keystrokes already queued during a redraw (e.g. a number and Enter).
        tty.setraw(fd, termios.TCSANOW)
        ch = os.read(fd, 1)
        if not ch:
            return "ESC"
        if ch == b"\x1b":
            # Consume only the arrow sequence, even if more keys arrived with it.
            if not select.select([fd], [], [], 0.05)[0] or os.read(fd, 1) not in (b"[", b"O"):
                return "ESC"
            if not select.select([fd], [], [], 0.05)[0]:
                return "ESC"
            return {b"A": "UP", b"B": "DOWN", b"C": "RIGHT", b"D": "LEFT"}.get(os.read(fd, 1), "ESC")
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


def preset_availability(cfg: LaunchConfig) -> Dict[str, List[str]]:
    missing = {}
    for key, preset in MENU_KEYS.items():
        candidate = dataclasses.replace(cfg, preset=preset)
        missing[key] = missing_weights(candidate)
    return missing


def select_first_available(cfg: LaunchConfig) -> None:
    # Re-resolve weight preferences after switching folders or installing files.
    cfg.apply_preset(cfg.preset)
    if missing_weights(cfg):
        for key, missing in preset_availability(cfg).items():
            if not missing:
                cfg.apply_preset(MENU_KEYS[key])
                return


def apply_model_dir(cfg: LaunchConfig, directory: str) -> str:
    resolved = str(Path(directory).expanduser().resolve())
    if resolved == cfg.model_dir:
        select_first_available(cfg)
        return ""
    cfg.model_dir = resolved
    err = remember_path("model_dir", resolved)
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


def render_tui(cfg: LaunchConfig, missing: Dict[str, List[str]], runtime: List[str],
               notice: str, tty_mode: bool) -> None:
    if tty_mode:
        sys.stdout.write(C.CLEAR)
    out = [
        clr("VENTUNO Q   /   Qwen4", C.BOLD, C.CYAN),
        f"  Model    {model_variant_label(cfg.model_dir)}    [w] Switch model",
        f"  Weights  {cfg.model_dir}",
        f"  Engine   {cfg.bin_dir}",
        "",
        clr("  Choose a mode   选择使用场景", C.BOLD),
    ]
    for key, preset in MENU_KEYS.items():
        selected = cfg.preset is preset and not missing[key] and not runtime
        prefix = " > " if selected else "   "
        row = f"{prefix}[{key}] {preset.title:<26} {preset.menu_name}"
        if missing[key]:
            detail = missing[key][0]
            if len(missing[key]) > 1:
                detail += f" +{len(missing[key]) - 1}"
            out.append(clr(f"{row}  [Missing {detail}]", C.DIM))
        elif runtime:
            out.append(clr(row, C.DIM))
        elif selected:
            out.append(clr(row, C.BOLD, C.WHITE, C.BG_SEL))
        else:
            out.append(row)
    out.append("")
    if runtime:
        out.extend(clr(f"  {error}", C.YELLOW) for error in runtime)
    elif all(missing.values()):
        out.append(clr("  No mode available. Download weights [0] or choose a folder [d].", C.YELLOW))
    else:
        out.append(f"  {cfg.preset.summary}")
        vision = {VISION_OFF: "Text only", VISION_Q4: "Q4 vision", VISION_Q8: "Q8 vision"}
        out.append(clr(f"  {vision.get(cfg.vision_file, cfg.vision_file)}   ·   "
                       f"{cfg.preset.top_k} experts   ·   {cfg.max_seq // 1024}K context", C.CYAN))
    out += [
        "",
        f"  Server   {cfg.bind}:{cfg.port}   [p] Port   [b] Bind address",
        "  [0] Download weights   [d] Weights folder   [e] Engine folder",
        "  [c] Preview command    [q] Quit",
    ]
    if notice:
        out.append(clr(f"  {notice}", C.YELLOW, C.BOLD))
    print("\n".join(out), flush=True)


def run_interactive_menu(cfg: LaunchConfig) -> bool:
    tty_mode = sys.stdin.isatty() and sys.stdout.isatty()
    notice = ""
    select_first_available(cfg)
    try:
        while True:
            missing = preset_availability(cfg)
            runtime = runtime_errors(cfg)
            enabled = [p for k, p in MENU_KEYS.items() if not missing[k] and not runtime]
            render_tui(cfg, missing, runtime, notice, tty_mode)
            notice = ""
            if tty_mode:
                print("\n  1–6 or ↑/↓ to select   ·   Enter to start   选择后按回车启动", flush=True)
                key = read_key()
                if len(key) == 1:
                    key = key.lower()
            else:
                key = input("Select 1-6 to start (Enter for selection, q to quit): ").strip().lower()
                key = key or "ENTER"

            if key in ("q", "ESC", "CTRL_C"):
                return False
            if key in ("UP", "k", "DOWN", "j") and enabled:
                delta = -1 if key in ("UP", "k") else 1
                if cfg.preset in enabled:
                    index = (enabled.index(cfg.preset) + delta) % len(enabled)
                else:
                    index = 0 if delta > 0 else -1
                cfg.apply_preset(enabled[index])
            elif key in MENU_KEYS:
                if missing[key]:
                    notice = "Missing or incomplete: " + ", ".join(missing[key])
                elif runtime:
                    notice = " | ".join(runtime)
                else:
                    cfg.apply_preset(MENU_KEYS[key])
                    if not tty_mode:
                        key = "ENTER"
            elif key in ("0", "g"):
                notice = download_menu(cfg)
                select_first_available(cfg)
            elif key == "w":
                notice = switch_model_menu(cfg)
            elif key == "TAB":
                notice = cycle_model_variant(cfg)
            elif key == "b":
                cfg.bind = "0.0.0.0" if cfg.bind == "127.0.0.1" else "127.0.0.1"
            elif key == "p":
                raw = prompt_line("Enter listen port (1-65535)", str(cfg.port))
                if raw.isascii() and raw.isdecimal() and 1 <= len(raw) <= 5 and 1 <= int(raw) <= 65535:
                    cfg.port = int(raw)
                else:
                    notice = f"Invalid port: {raw}"
            elif key == "d":
                raw = prompt_line("Packed model directory", cfg.model_dir)
                notice = apply_model_dir(cfg, raw)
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
            if key == "ENTER":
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
                    print(clr(f"  [READY] Qwen4-35B-A3B Server Active ({cfg.preset.title} | {model_variant_label(cfg.model_dir)})", C.BOLD, C.GREEN))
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
    print(clr(f"[LAUNCHER] Preset: {cfg.preset.title}", C.BOLD, C.CYAN))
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
    ap.add_argument("--menu", action="store_true", help="Choose one of six modes or set up weights")
    ap.add_argument("--preset", choices=list(PRESET_BY_KEY.keys()), help="Select a launch preset (default: v75-demand)")
    ap.add_argument("--model", choices=list(MODEL_VARIANT_BY_KEY.keys()), help="Select model weights variant: stock or obliterated")
    ap.add_argument("--list", action="store_true", help="List menu modes and additional command-line presets")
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
    args = ap.parse_args(argv)
    if args.menu and args.preset and PRESET_BY_KEY[args.preset] not in MENU_PRESETS:
        ap.error(f"{args.preset} is a command-line preset. Run --preset {args.preset} without --menu.")
    return args


def main(argv: List[str]) -> int:
    args = parse_args(argv)

    if args.list:
        print("Menu modes (./qwen4-serve --menu)")
        for key, preset in MENU_KEYS.items():
            print(f"  [{key}] {preset.title:<26} {preset.menu_name}   --preset {preset.key}")
            print(f"      {preset.summary}")
        print("\nAdditional command-line presets")
        for preset in CLI_PRESETS:
            print(f"  --preset {preset.key:<16} {preset.title}")
            print(f"      {preset.summary}")
        return 0

    preset = PRESET_BY_KEY[args.preset] if args.preset else VENTUNO_DEMAND_PRESET
    model_variant = args.model
    if not args.preset and not args.menu and model_variant is None:
        model_variant = "stock"
    cfg = LaunchConfig(
        preset=preset,
        overrides=Overrides(max_seq=args.max_seq, vision=args.vision, vit_split=args.vit_split,
                            embed=args.embed, engram=args.engram, mtp=args.mtp, router_bias=args.router_bias),
        prewarm=not args.no_prewarm,
        bin_dir=detect_bin_dir(args.bin_dir),
        model_dir=detect_model_dir(args.model_dir, model_variant, prefer_obliterated=preset is STEP2B_PRESET),
        port=args.port,
        bind=args.bind,
        preload=not args.no_preload,
        idle_unload=args.idle_unload,
        pin_workers=not args.no_pin,
    )

    if args.menu and not args.dry_run:
        if not run_interactive_menu(cfg):
            print("Launch cancelled.")
            return 0

    require_features = cfg.preset in MENU_PRESETS or cfg.preset in (VENTUNO_TEXT_PRESET, STEP2B_PRESET)
    return launch_server(cfg, dry_run=args.dry_run, require_features=require_features)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
