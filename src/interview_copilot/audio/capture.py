"""Capture system audio from a PipeWire monitor source."""

import asyncio
import logging
import re
from collections.abc import AsyncIterator
from dataclasses import dataclass

logger = logging.getLogger(__name__)

SAMPLE_RATE_HZ = 16_000
CHANNEL_COUNT = 1
SAMPLE_WIDTH_BYTES = 2
CHUNK_DURATION_MS = 100
CHUNK_SIZE_BYTES = SAMPLE_RATE_HZ * SAMPLE_WIDTH_BYTES * CHUNK_DURATION_MS // 1000
DEFAULT_QUEUE_SIZE = 10
_STDERR_LIMIT_BYTES = 4096
_COMMAND_TIMEOUT_SECONDS = 5


class AudioCaptureError(RuntimeError):
    """Raised when PipeWire audio capture cannot be started or maintained."""


@dataclass(frozen=True)
class MonitorSource:
    """A PipeWire output whose monitor is eligible for system-audio capture."""

    name: str
    description: str


async def discover_monitor_sources(pw_cli: str = "pw-cli") -> tuple[MonitorSource, ...]:
    """Return PipeWire outputs that can expose their monitor through pw-record."""

    try:
        process = await asyncio.create_subprocess_exec(
            pw_cli,
            "ls",
            "Node",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
    except OSError as error:
        raise AudioCaptureError(f"Could not start PipeWire source discovery: {error}") from error

    try:
        stdout, stderr = await asyncio.wait_for(
            process.communicate(),
            timeout=_COMMAND_TIMEOUT_SECONDS,
        )
    except asyncio.CancelledError:
        await _kill_and_reap(process)
        raise
    except TimeoutError as error:
        await _kill_and_reap(process)
        raise AudioCaptureError("PipeWire source discovery timed out") from error

    if process.returncode != 0:
        detail = stderr.decode(errors="replace").strip()
        suffix = f": {detail}" if detail else ""
        raise AudioCaptureError(
            f"PipeWire source discovery failed with exit code {process.returncode}{suffix}"
        )

    return _parse_monitor_sources(stdout.decode(errors="replace"))


def _parse_monitor_sources(output: str) -> tuple[MonitorSource, ...]:
    sources: list[MonitorSource] = []
    node_blocks = re.split(
        r"(?=^\s*id \d+, type PipeWire:Interface:Node(?:/\d+)?)",
        output,
        flags=re.MULTILINE,
    )
    for block in node_blocks:
        name = _node_property(block, "node.name")
        media_class = _node_property(block, "media.class")
        if name is not None and media_class == "Audio/Sink":
            sources.append(
                MonitorSource(
                    name=name,
                    description=_node_property(block, "node.description") or name,
                )
            )
    return tuple(sorted(sources, key=lambda source: source.name))


def _node_property(block: str, property_name: str) -> str | None:
    match = re.search(
        rf'^\s*{re.escape(property_name)}\s*=\s*"([^"]*)"',
        block,
        flags=re.MULTILINE,
    )
    return match.group(1) if match is not None else None


def select_monitor_source(
    sources: tuple[MonitorSource, ...],
    configured_source: str | None = None,
) -> MonitorSource:
    """Select one discovered monitor source or raise a configuration error."""

    if configured_source is not None:
        for source in sources:
            if source.name == configured_source:
                return source
        available = ", ".join(source.name for source in sources) or "none"
        raise AudioCaptureError(
            f"AUDIO_SOURCE '{configured_source}' is not an available PipeWire monitor "
            f"source (available monitor sources: {available})"
        )

    selected_source = next(iter(sources), None)
    if selected_source is None:
        raise AudioCaptureError(
            "No PipeWire monitor sources are available; refusing to capture an audio input"
        )
    if len(sources) > 1:
        available = ", ".join(source.name for source in sources)
        raise AudioCaptureError(
            f"Multiple PipeWire monitor sources are available; set AUDIO_SOURCE to one of: "
            f"{available}"
        )
    return selected_source


class AudioCapture:
    """Stream bounded, fixed-size PCM chunks from a PipeWire monitor source."""

    def __init__(
        self,
        source_name: str | None = None,
        queue_size: int = DEFAULT_QUEUE_SIZE,
        pw_cli: str = "pw-cli",
        pw_record: str = "pw-record",
    ) -> None:
        if queue_size <= 0:
            raise ValueError("queue_size must be greater than zero")
        self._source_name = source_name
        self._queue_size = queue_size
        self._pw_cli = pw_cli
        self._pw_record = pw_record

    async def stream_chunks(self) -> AsyncIterator[bytes]:
        """Yield PCM chunks, keeping only a bounded amount of unread audio."""

        source = select_monitor_source(
            await discover_monitor_sources(self._pw_cli),
            configured_source=self._source_name,
        )
        try:
            process = await asyncio.create_subprocess_exec(
                self._pw_record,
                "--raw",
                "--rate",
                str(SAMPLE_RATE_HZ),
                "--channels",
                str(CHANNEL_COUNT),
                "--format",
                "s16",
                "--properties",
                '{"stream.capture.sink": true}',
                "--target",
                source.name,
                "-",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
        except OSError as error:
            raise AudioCaptureError(f"Could not start PipeWire audio recorder: {error}") from error

        if process.stdout is None or process.stderr is None:
            process.kill()
            await process.wait()
            raise AudioCaptureError("PipeWire audio recorder did not provide capture streams")

        queue: asyncio.Queue[bytes] = asyncio.Queue(maxsize=self._queue_size)
        available = asyncio.Event()
        stopping = asyncio.Event()
        stderr_task = asyncio.create_task(_read_stderr_tail(process.stderr))
        reader_task = asyncio.create_task(
            _read_pcm_chunks(process, queue, available, stopping, stderr_task)
        )
        logger.info(
            "Capturing system audio from the monitor of PipeWire output '%s'.",
            source.name,
        )

        try:
            while True:
                if not queue.empty():
                    yield queue.get_nowait()
                    continue
                if reader_task.done():
                    await reader_task
                    return

                available.clear()
                if not queue.empty() or reader_task.done():
                    continue
                await available.wait()
        finally:
            stopping.set()
            await _stop_process(process)
            if not reader_task.done():
                reader_task.cancel()
                try:
                    await reader_task
                except asyncio.CancelledError:
                    pass
            await stderr_task


async def _read_pcm_chunks(
    process: asyncio.subprocess.Process,
    queue: asyncio.Queue[bytes],
    available: asyncio.Event,
    stopping: asyncio.Event,
    stderr_task: asyncio.Task[str],
) -> None:
    if process.stdout is None:
        raise AudioCaptureError("PipeWire audio recorder stdout is unavailable")

    dropped_chunks = 0
    try:
        while True:
            is_final_chunk = False
            try:
                chunk = await process.stdout.readexactly(CHUNK_SIZE_BYTES)
            except asyncio.IncompleteReadError as error:
                chunk = error.partial
                if not chunk:
                    break
                is_final_chunk = True

            if len(chunk) % SAMPLE_WIDTH_BYTES:
                raise AudioCaptureError("PipeWire recorder returned an incomplete PCM sample")
            if is_final_chunk:
                chunk = chunk.ljust(CHUNK_SIZE_BYTES, b"\x00")
            if queue.full():
                queue.get_nowait()
                dropped_chunks += 1
                if dropped_chunks == 1 or dropped_chunks % 100 == 0:
                    logger.warning(
                        "Audio consumer fell behind; dropped %d oldest PCM chunks.",
                        dropped_chunks,
                    )
            queue.put_nowait(chunk)
            available.set()

            if is_final_chunk:
                break

        return_code = await process.wait()
        detail = await stderr_task
        if not stopping.is_set():
            suffix = f": {detail}" if detail else ""
            raise AudioCaptureError(
                f"PipeWire audio recorder stopped unexpectedly with exit code {return_code}{suffix}"
            )
    finally:
        available.set()


async def _read_stderr_tail(stream: asyncio.StreamReader) -> str:
    tail = bytearray()
    while chunk := await stream.read(1024):
        tail.extend(chunk)
        if len(tail) > _STDERR_LIMIT_BYTES:
            del tail[: len(tail) - _STDERR_LIMIT_BYTES]
    return tail.decode(errors="replace").strip()


async def _kill_and_reap(process: asyncio.subprocess.Process) -> None:
    if process.returncode is None:
        process.kill()
    await process.communicate()


async def _stop_process(process: asyncio.subprocess.Process) -> None:
    if process.returncode is not None:
        return

    process.terminate()
    try:
        await asyncio.wait_for(process.wait(), timeout=2)
    except TimeoutError:
        process.kill()
        await process.wait()
