"""Run llama-server for a local translation model"""

import shutil
import socket
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Optional

import httpx

from aitranscript.utils.logger import get_logger

logger = get_logger(__name__)

HOST = "127.0.0.1"

# Enough for one translation request. A larger context takes more GPU memory.
CONTEXT_TOKENS = 8192

# A large model on a slow disk can take more than a minute to load.
START_TIMEOUT_S = 300
STOP_TIMEOUT_S = 10


class LlamaServerError(Exception):
    """Raised when llama-server can't be started"""


class LlamaServer:
    """Context manager that runs llama-server with one model on the GPU

    Example:
        >>> with LlamaServer(Path("llama-server"), Path("model.gguf")) as url:
        ...     print(url)
        'http://127.0.0.1:40123/v1'
    """

    def __init__(self, server_path: Path, model_path: Path):
        """Check that both files exist, without starting the server

        Raises:
            LlamaServerError: If a file is missing
        """
        self.server_path = Path(server_path)
        self.model_path = Path(model_path)
        for name, path in (
            ("llama-server program", self.server_path),
            ("Translation model", self.model_path),
        ):
            if not path.is_file():
                raise LlamaServerError(f"{name} not found: {path}")

    def __enter__(self) -> str:
        """Start the server and wait until the model is loaded

        Returns:
            Base URL of the API

        Raises:
            LlamaServerError: If the model does not fit on the GPU or fails to load
        """
        self._check_free_memory()
        port = _free_port()
        self._log = tempfile.TemporaryFile()
        logger.info(f"Starting llama-server with {self.model_path.name}")
        self._process = subprocess.Popen(  # noqa: S603 (the paths are the user's settings)
            [
                str(self.server_path),
                *("--model", str(self.model_path)),
                *("--host", HOST, "--port", str(port)),
                *("--gpu-layers", "99", "--flash-attn", "on"),
                *("--ctx-size", str(CONTEXT_TOKENS), "--parallel", "1"),
                # With thinking on, a reply can be empty or take minutes.
                *("--chat-template-kwargs", '{"enable_thinking": false}'),
            ],
            stdin=subprocess.DEVNULL,
            stdout=self._log,
            stderr=subprocess.STDOUT,
        )
        try:
            self._wait_until_ready(f"http://{HOST}:{port}/health")
        except BaseException:
            self._stop()
            raise
        return f"http://{HOST}:{port}/v1"

    def __exit__(self, *exc_info: object) -> None:
        """Stop the server, which frees its GPU memory"""
        self._stop()

    def _check_free_memory(self) -> None:
        """Raise if the model does not fit into the free GPU memory

        The Windows driver, which WSL also uses, does not report this as an error. It
        moves the rest into normal memory, and the translation takes hours.
        """
        free = _free_gpu_memory()
        needed = self.model_path.stat().st_size
        if free is not None and free < needed:
            raise LlamaServerError(
                f"Not enough GPU memory: {self.model_path.name} needs "
                f"{needed / 1e9:.1f} GB, but only {free / 1e9:.1f} GB are free. Close "
                f"other programs that use the GPU, such as another llama-server."
            )

    def _wait_until_ready(self, health_url: str) -> None:
        """Wait until the server answers, or raise if it stops before that"""
        deadline = time.monotonic() + START_TIMEOUT_S
        while time.monotonic() < deadline:
            if self._process.poll() is not None:
                raise LlamaServerError(
                    f"llama-server stopped while loading the model. "
                    f"Last messages:\n{self._last_messages()}"
                )
            try:
                if httpx.get(health_url, timeout=5).is_success:
                    return
            except httpx.TransportError:
                pass  # The server does not accept connections yet.
            time.sleep(0.5)
        raise LlamaServerError(
            f"llama-server was not ready after {START_TIMEOUT_S} s. "
            f"Last messages:\n{self._last_messages()}"
        )

    def _last_messages(self, lines: int = 5) -> str:
        """Return the end of the server's log"""
        self._log.seek(0)
        log = self._log.read().decode(errors="replace")
        return "\n".join(log.strip().splitlines()[-lines:])

    def _stop(self) -> None:
        """Stop the process and delete its log"""
        self._process.terminate()
        try:
            self._process.wait(STOP_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            self._process.kill()
            self._process.wait()
        self._log.close()


def _free_gpu_memory() -> Optional[int]:
    """Return the free memory of all NVIDIA GPUs in bytes, or None if unknown

    Asks nvidia-smi, because torch.cuda.mem_get_info() ignores the memory that other
    programs use when it runs in WSL.
    """
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi is None:
        return None
    result = subprocess.run(  # noqa: S603 (fixed arguments)
        [nvidia_smi, "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
    )
    try:
        free_mib = [int(line) for line in result.stdout.split()]
    except ValueError:  # An error message instead of numbers
        return None
    return sum(free_mib) * 2**20 if free_mib else None


def _free_port() -> int:
    """Return a port that no other program uses"""
    with socket.socket() as s:
        s.bind((HOST, 0))
        return s.getsockname()[1]
