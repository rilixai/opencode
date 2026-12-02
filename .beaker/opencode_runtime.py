"""Pinned Bun 1.3.13 bootstrap and flocked candidate OpenCode dependency installation."""

from __future__ import annotations

import asyncio
import fcntl
import os
import platform
import shutil
import signal
import tempfile
import urllib.request
import zipfile
from pathlib import Path

BUN_VERSION = "1.3.13"


def log_tail(path: Path, max_bytes: int = 4000) -> str:
    if not path.is_file():
        return ""
    data = path.read_bytes()
    if len(data) > max_bytes:
        data = data[-max_bytes:]
    return data.decode("utf-8", errors="replace").strip()


async def stop_process(process: asyncio.subprocess.Process) -> None:
    if process.returncode is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        await asyncio.wait_for(process.wait(), timeout=5.0)
    except TimeoutError:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        try:
            await asyncio.wait_for(process.wait(), timeout=5.0)
        except TimeoutError:
            pass


def ensure_bun(version: str = BUN_VERSION) -> Path:
    """Return a pinned Bun executable, downloading once into a shared host cache if absent."""
    override = os.environ.get("BEAKER_BUN_BIN", "").strip()
    if override and Path(override).is_file():
        return Path(override)

    cache_dir = Path(tempfile.gettempdir()) / f"beaker-bun-{version}"
    bun_bin = cache_dir / "bun"
    if bun_bin.is_file():
        return bun_bin

    cache_dir.parent.mkdir(parents=True, exist_ok=True)
    lock_path = cache_dir.parent / f".beaker-bun-{version}.lock"
    with lock_path.open("a+b") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        if bun_bin.is_file():
            return bun_bin

        machine = platform.machine().lower()
        arch = "aarch64" if machine in ("arm64", "aarch64") else "x64"
        asset = f"bun-linux-{arch}.zip"
        url = f"https://github.com/oven-sh/bun/releases/download/bun-v{version}/{asset}"

        with tempfile.TemporaryDirectory(prefix="bun-dl-", dir=cache_dir.parent) as tmp_str:
            tmp = Path(tmp_str)
            zip_path = tmp / asset
            req = urllib.request.Request(url, headers={"User-Agent": "beaker-multiverse/0.1.0"})
            with urllib.request.urlopen(req, timeout=180) as resp, zip_path.open("wb") as out:
                shutil.copyfileobj(resp, out, length=1024 * 1024)
            with zipfile.ZipFile(zip_path) as zf:
                zf.extractall(tmp / "extracted")
            candidates = list((tmp / "extracted").rglob("bun"))
            bin_src = next((c for c in candidates if c.is_file()), None)
            if bin_src is None:
                raise RuntimeError(f"Could not locate bun binary in {url}")
            cache_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(bin_src, bun_bin)
            os.chmod(bun_bin, 0o755)
    return bun_bin


async def prepare_opencode_checkout(root: Path, *, run_dir: Path, env: dict[str, str]) -> Path:
    """Ensure Bun is installed and candidate node_modules are prepared once per tree."""
    bun = await asyncio.to_thread(ensure_bun)
    setup_env = {
        k: v
        for k, v in env.items()
        if k not in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY", "OPENROUTER_API_KEY")
    }
    setup_env["PATH"] = os.pathsep.join((str(bun.parent), setup_env.get("PATH", os.defpath)))

    lock_path = root / "bun.lock"
    marker = root / "node_modules/.beaker-bun-installed"
    with lock_path.open("rb") as lock:
        while True:
            try:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                await asyncio.sleep(0.1)

        if not marker.is_file():
            log_path = run_dir / "bun-install.log"
            with log_path.open("wb") as out:
                proc = await asyncio.create_subprocess_exec(
                    str(bun),
                    "install",
                    "--no-save",
                    "--ignore-scripts",
                    cwd=root,
                    env=setup_env,
                    stdout=out,
                    stderr=asyncio.subprocess.STDOUT,
                    start_new_session=True,
                )
                try:
                    await asyncio.wait_for(proc.wait(), timeout=600)
                except TimeoutError as exc:
                    await stop_process(proc)
                    raise RuntimeError(f"bun install timed out: {log_tail(log_path)}") from exc
                except BaseException:
                    await stop_process(proc)
                    raise
            if proc.returncode != 0:
                raise RuntimeError(f"bun install failed (exit {proc.returncode}): {log_tail(log_path)}")
            marker.parent.mkdir(parents=True, exist_ok=True)
            marker.write_text("ok\n", encoding="utf-8")
    return bun
