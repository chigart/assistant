"""Optional host and GPU resource sampling for local benchmarks."""

import asyncio
import importlib.util
import shutil
import subprocess
from dataclasses import dataclass

_MEBIBYTE = 1024 * 1024


@dataclass(frozen=True)
class ResourceSummary:
    host_cpu_peak_percent: float | None
    host_memory_peak_mb: float | None
    process_tree_rss_peak_mb: float | None
    gpu_vram_peak_mb: float | None
    host_error: str | None
    gpu_error: str | None


class ResourceSampler:
    def __init__(self, interval_seconds: float = 1.0) -> None:
        self._interval_seconds = interval_seconds
        self._stop = asyncio.Event()
        self._task: asyncio.Task[None] | None = None
        self._cpu_samples: list[float] = []
        self._memory_samples: list[float] = []
        self._rss_samples: list[float] = []
        self._gpu_samples: list[float] = []
        self._host_error: str | None = None
        self._gpu_error: str | None = None

    async def __aenter__(self) -> ResourceSampler:
        self._task = asyncio.create_task(self._run())
        return self

    async def __aexit__(self, *_exc_info: object) -> None:
        self._stop.set()
        if self._task is not None:
            await self._task
        await self._sample()

    @property
    def summary(self) -> ResourceSummary:
        return ResourceSummary(
            host_cpu_peak_percent=max(self._cpu_samples, default=None),
            host_memory_peak_mb=max(self._memory_samples, default=None),
            process_tree_rss_peak_mb=max(self._rss_samples, default=None),
            gpu_vram_peak_mb=max(self._gpu_samples, default=None),
            host_error=self._host_error,
            gpu_error=self._gpu_error,
        )

    async def _run(self) -> None:
        while not self._stop.is_set():
            await self._sample()
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=self._interval_seconds)
            except TimeoutError:
                continue

    async def _sample(self) -> None:
        if self._host_error is None:
            try:
                cpu_percent, memory_mb, process_rss_mb = await asyncio.to_thread(
                    _read_host_resources
                )
            except (OSError, RuntimeError) as error:
                self._host_error = str(error)
            else:
                self._cpu_samples.append(cpu_percent)
                self._memory_samples.append(memory_mb)
                self._rss_samples.append(process_rss_mb)

        if self._gpu_error is None:
            try:
                gpu_memory_mb = await asyncio.to_thread(_read_gpu_vram)
            except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
                self._gpu_error = str(error)
            else:
                if gpu_memory_mb is not None:
                    self._gpu_samples.append(gpu_memory_mb)


def _read_host_resources() -> tuple[float, float, float]:
    if importlib.util.find_spec("psutil") is None:
        raise RuntimeError(
            "psutil is not installed; install the benchmark extra with "
            "`python -m pip install -e '.[benchmark]'`"
        )
    import psutil

    try:
        process = psutil.Process()
        processes = (process, *process.children(recursive=True))
        process_rss = 0
        for item in processes:
            try:
                process_rss += item.memory_info().rss
            except psutil.Error, OSError:
                continue
        return (
            psutil.cpu_percent(interval=0.1),
            psutil.virtual_memory().used / _MEBIBYTE,
            process_rss / _MEBIBYTE,
        )
    except psutil.Error as error:
        raise RuntimeError(f"psutil resource sampling failed: {error}") from error


def _read_gpu_vram() -> float:
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi is None:
        raise RuntimeError("nvidia-smi is not available")
    result = subprocess.run(
        (
            nvidia_smi,
            "--query-gpu=memory.used",
            "--format=csv,noheader,nounits",
        ),
        check=True,
        capture_output=True,
        text=True,
        timeout=3,
    )
    values = [int(line.strip()) for line in result.stdout.splitlines() if line.strip()]
    if not values:
        raise RuntimeError("nvidia-smi returned no GPU memory measurements")
    return float(sum(values))
