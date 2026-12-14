"""Packed weight checks and the VENTUNO Q launcher's download actions."""

from __future__ import annotations

import dataclasses
import fcntl
import hashlib
import http.client
import importlib.util
import json
import os
import re
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
EMBED = "qwen4_embed.bin"
ENGRAM = "qwen4_engram.bin"
EMBED_BF16 = "qwen4_embed_bf16.bin"
ENGRAM_BF16 = "qwen4_engram_bf16.bin"
VISION_Q8 = "qwen4_vision.bin"
VISION_Q4 = "qwen4_vision_q4.bin"
LOOP = "qwen4_loop.bin"
MTP_DENSE_Q4 = "qwen4_mtp_dense_q4.bin"
MTP_DENSE_Q8 = "qwen4_mtp_dense.bin"
MTP_EXPERTS = "qwen4_mtp_experts.bin"
EXACT_BYTES = {
    "qwen4_experts.bin": 40 * 256 * 1769472,
    MTP_EXPERTS: 256 * 1769472,
    EMBED: 248320 * 2176,
    EMBED_BF16: 248320 * 4096,
    ENGRAM: 160003584 * 80,
    ENGRAM_BF16: 160003584 * 256,
}
FILE_MAGIC = {
    "qwen4_tok.bin": b"Q4TOK001",
    "qwen4_dense.bin": b"Q4DENSE1",
    "qwen4_dense_q4.bin": b"Q4DENSE1",
    MTP_DENSE_Q4: b"Q4DENSE1",
    MTP_DENSE_Q8: b"Q4DENSE1",
    VISION_Q4: b"Q4VS",
    VISION_Q8: b"Q4VS",
    LOOP: b"Q4LP",
}
BASE_FILES = (
    "qwen4_tok.bin", "qwen4_experts.bin", "qwen4_dense.bin", "qwen4_dense_q4.bin",
    EMBED, ENGRAM, MTP_DENSE_Q4, MTP_DENSE_Q8, MTP_EXPERTS,
    VISION_Q4, VISION_Q8,
)
BASE_REPO = "mlx-community/Qwen4-35B-A3B-oQ4e-mtp"
BASE_REV = "b2ba2a33a33b9885ec2795ad418bcf54735499d1"
LOOP_REPO = "rapid-mlx/Adaptive-Looped-Qwen4-35B-A3B-4bit-MLX"
LOOP_REV = "83f77bb001bd2238c7ba0007dc510dab3b2bf6eb"
BASE_ORIGIN = ".qwen4-base-revision"
BASE_SOURCES = ("tiktoken.model", "tokenizer_config.json") + tuple(
    f"model-{i:05d}-of-00007.safetensors" for i in range(1, 8)
)
LOOP_SOURCES = ("loop_adapter_mlx.json", "loop_adapter_mlx.safetensors")


def weight_ready(path: Path) -> bool:
    """Check file type, fixed-size formats and the headers of packed containers."""
    try:
        if not path.is_file():
            return False
        size = path.stat().st_size
        if size <= 0 or size != EXACT_BYTES.get(path.name, size):
            return False
        if path.name == ENGRAM_BF16 and path.with_suffix(".bin.done.json").exists():
            return False
        magic = FILE_MAGIC.get(path.name)
        if magic is None:
            return os.access(path, os.R_OK)
        with path.open("rb") as stream:
            if stream.read(len(magic)) != magic:
                return False
            if magic == b"Q4DENSE1":
                # The final tensor must fit, including in files copied by hand.
                length = int.from_bytes(stream.read(8), "little")
                if not 0 < length < min(size - 16, 4 * 1024 * 1024):
                    return False
                tensors = json.loads(stream.read(length))
                return bool(tensors) and size >= tensors[-1]["offset"] + tensors[-1]["size"]
            if magic == b"Q4VS":
                # Header offsets are in engine order. The last payload is the merger bias.
                version, depth, hidden, heads, inter, padded, output = struct.unpack("<7I", stream.read(28))
                expected_version = 2 if path.name == VISION_Q4 else 1
                if (version, depth, hidden, heads, inter, padded, output) != (expected_version, 27, 1152, 16, 4304, 4352, 2048):
                    return False
                stream.seek(48 + 12 * 8)
                merger_bias, = struct.unpack("<Q", stream.read(8))
                return 16384 <= merger_bias <= size - output * 4
            if magic == b"Q4LP":
                version, start, end, hc, hidden, rank, passes, mixers = struct.unpack("<8I", stream.read(32))
                if (version, hc, hidden) != (1, 4, 2048) or not (
                    0 <= start < end <= 40 and 1 <= rank <= 256 and 2 <= passes <= 4 and mixers <= 8
                ):
                    return False
                vector_count = 2 * passes + mixers * (2 * passes - 1)
                matrix_count = 3 + 2 * mixers
                return size == 256 + hc * hidden * (4 * vector_count + 2 * rank * matrix_count)
            limit, count = struct.unpack("<2I", stream.read(8))
            return 0 < count <= limit <= 248320 and size >= 16 + count * 6
    except (OSError, ValueError, TypeError, KeyError, IndexError, struct.error):
        return False


@dataclasses.dataclass(frozen=True)
class Download:
    label: str
    files: tuple[str, ...]
    source: str
    scripts: tuple[str, ...]
    tools: tuple[str, ...] = ()


DOWNLOADS = (
    Download(
        "Base model + MTP + Q4/Q8 vision (35 GB download, ~72 GB peak)",
        BASE_FILES, BASE_REPO,
        ("pack_tok.py", "pack_qwen4.py", "pack_mtp.py", "pack_vision.py",
         "pack_mtp_draft_head.py", "ventuno_zh_shortlist.py"),
        ("requant_dense_q4", "pack_engram_fast", "pack_vision_fast"),
    ),
    Download("BF16 Embedding (1.02 GB)", (EMBED_BF16,), "Qwen/Qwen4-35B-A3B",
             ("download_embed_bf16.py",)),
    Download("BF16 Engram (40.96 GB, resumable)", (ENGRAM_BF16,), "Qwen/Qwen4-35B-A3B",
             ("download_engram_bf16.py",)),
    Download("Adaptive Loop sidecar (24 MB download)", (LOOP,), LOOP_REPO,
             ("pack_loop_sidecar.py",)),
)


def download_status(job: Download, model_dir: Path, bin_dir: Path) -> str:
    if all(weight_ready(model_dir / name) for name in job.files):
        return "Installed"
    missing = [name for name in job.scripts if not (SCRIPT_DIR / name).is_file()]
    missing.extend(name for name in job.tools if not os.access(bin_dir / name, os.X_OK))
    if job.files == (LOOP,) and importlib.util.find_spec("numpy") is None:
        missing.append("Python NumPy")
    return "Missing " + ", ".join(missing) if missing else ""


def download_destination(job: Download, model_dir: Path) -> Path:
    if job.files != BASE_FILES:
        return model_dir
    # Keep incomplete packs of unknown origin intact. The main and MTP weights
    # in a new install must come from the same snapshot.
    while any(weight_ready(model_dir / name) for name in BASE_FILES):
        marker = model_dir / BASE_ORIGIN
        if marker.is_file() and marker.read_text().strip() == BASE_REV:
            break
        model_dir /= "mlx-oQ4e-mtp"
    return model_dir


def hf_snapshot(repo: str, revision: str, names: tuple[str, ...], cache: Path) -> Path:
    """Download only the files the local packers consume."""
    endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    with urllib.request.urlopen(
        f"{endpoint}/api/models/{repo}/revision/{revision}?blobs=true", timeout=30,
    ) as response:
        metadata = json.load(response)
    files = {item["rfilename"]: item for item in metadata["siblings"]}
    source = cache / revision
    source.mkdir(parents=True, exist_ok=True)
    for name in names:
        item = files[name]
        size = item["size"]
        lfs = item.get("lfs")
        checksum = lfs["sha256"] if lfs else item["blobId"]
        download_file(f"{endpoint}/{repo}/resolve/{revision}/{name}", source / name,
                      size, checksum, git_blob=not lfs)
    return source


def download_file(url: str, target: Path, size: int, checksum: str, *, git_blob: bool) -> None:
    # Only checksum-verified files are renamed from .part into this revision's cache.
    if target.is_file() and target.stat().st_size == size:
        return
    part = target.with_suffix(target.suffix + ".part")
    offset = part.stat().st_size if part.is_file() else 0
    offset = offset if offset <= size else 0
    if offset < size:
        print(f"Downloading {target.name} ({offset / 1e9:.2f}/{size / 1e9:.2f} GB)", flush=True)
        req = urllib.request.Request(url, headers={"Range": f"bytes={offset}-"} if offset else {})
        with urllib.request.urlopen(req, timeout=60) as response:
            if response.status == 206:
                match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
                if not match or tuple(map(int, match.groups())) != (offset, size - 1, size):
                    raise RuntimeError(f"Unexpected HTTP range for {target.name}.")
            elif response.status == 200:
                offset = 0
            else:
                raise RuntimeError(f"Unexpected HTTP status {response.status} for {target.name}.")
            last_update = time.monotonic()
            with part.open("ab" if offset else "wb") as stream:
                while offset < size:
                    chunk = response.read(min(4 * 1024 * 1024, size - offset))
                    if not chunk:
                        raise RuntimeError(f"Incomplete download for {target.name}. Select it again to resume.")
                    stream.write(chunk)
                    offset += len(chunk)
                    if time.monotonic() - last_update >= 5:
                        print(f"  {offset / size:.0%} ({offset / 1e9:.2f}/{size / 1e9:.2f} GB)", flush=True)
                        last_update = time.monotonic()
                if response.read(1):
                    raise RuntimeError(f"Unexpected extra data for {target.name}.")
    digest = hashlib.sha1() if git_blob else hashlib.sha256()
    if git_blob:
        digest.update(f"blob {size}\0".encode())
    with part.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != checksum:
        part.unlink()
        raise RuntimeError(f"Checksum mismatch for {target.name}. Select it again to retry.")
    part.replace(target)


def run_packer(command: list[str], env: dict[str, str] | None = None) -> None:
    with subprocess.Popen(command, env=env, start_new_session=True) as process:
        try:
            code = process.wait()
        except KeyboardInterrupt:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            raise
    if code:
        raise RuntimeError(f"{Path(command[1] if command[0] == sys.executable else command[0]).name} exited with code {code}.")


def pack_base(source: Path, stage: Path, bin_dir: Path) -> None:
    env = dict(os.environ, QWEN4_MODEL_DIR=str(source), QWEN4_PACKED_DIR=str(stage),
               PACK_ENGRAM_BIN=str(bin_dir / "pack_engram_fast"),
               PACK_VISION_BIN=str(bin_dir / "pack_vision_fast"))
    for script in ("pack_tok.py", "pack_qwen4.py", "pack_mtp.py"):
        run_packer([sys.executable, str(SCRIPT_DIR / script)], env)
    for source_name, target_name in (("qwen4_dense.bin", "qwen4_dense_q4.bin"),
                                     (MTP_DENSE_Q8, MTP_DENSE_Q4)):
        run_packer([str(bin_dir / "requant_dense_q4"), str(stage / source_name),
                    str(stage / target_name)])
    for vision, flags in ((VISION_Q4, ["--q4"]), (VISION_Q8, [])):
        run_packer([sys.executable, str(SCRIPT_DIR / "pack_vision.py"),
                    str(source), str(stage / vision), *flags], env)
    for script in ("pack_mtp_draft_head.py", "ventuno_zh_shortlist.py"):
        run_packer([sys.executable, str(SCRIPT_DIR / script), str(stage)], env)


def install_weights(job: Download, model_dir: Path, bin_dir: Path) -> None:
    model_dir, bin_dir = model_dir.resolve(), bin_dir.resolve()
    cache = model_dir / ".qwen4-downloads"
    cache.mkdir(parents=True, exist_ok=True)
    with (cache / "install.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Another download is running in this model directory.") from None
        status = download_status(job, model_dir, bin_dir)
        if status == "Installed":
            return
        if status:
            raise RuntimeError(status)

        if job.files[0] in (EMBED_BF16, ENGRAM_BF16):
            name = job.files[0]
            previous = model_dir / (name + ".done.json")
            target = model_dir / name if previous.is_file() else cache / name
            run_packer([sys.executable, str(SCRIPT_DIR / job.scripts[0]), str(target)])
            if not weight_ready(target):
                raise RuntimeError(f"{name} was not completed.")
            if target.parent == cache:
                target.replace(model_dir / name)
            return

        base = job.files == BASE_FILES
        if base:
            (model_dir / BASE_ORIGIN).write_text(BASE_REV + "\n")
            source = hf_snapshot(BASE_REPO, BASE_REV, BASE_SOURCES, cache)
        else:
            source = hf_snapshot(LOOP_REPO, LOOP_REV, LOOP_SOURCES, cache)
        with tempfile.TemporaryDirectory(prefix="pack-", dir=cache) as directory:
            stage = Path(directory)
            if base:
                pack_base(source, stage, bin_dir)
            else:
                run_packer([sys.executable, str(SCRIPT_DIR / "pack_loop_sidecar.py"),
                            str(source), "-o", str(stage / LOOP)])
            for name in job.files:
                if not weight_ready(stage / name):
                    raise RuntimeError(f"Packing did not produce a complete {name}.")
            names = (*job.files, "qwen4_mtp_head.bin", "qwen4_shortlist.bin") if base else job.files
            for name in names:
                if not weight_ready(model_dir / name):
                    (stage / name).replace(model_dir / name)
        shutil.rmtree(source)


DOWNLOAD_ERRORS = (OSError, http.client.HTTPException, ValueError, KeyError, RuntimeError)
