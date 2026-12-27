import asyncio

import pytest

import interview_copilot.audio.capture as capture_module
from interview_copilot.audio.capture import (
    CHUNK_SIZE_BYTES,
    AudioCapture,
    AudioCaptureError,
    MonitorSource,
    _parse_monitor_sources,
    select_monitor_source,
)


def test_parse_monitor_sources_selects_outputs_and_excludes_microphones() -> None:
    output = """\
 id 56, type PipeWire:Interface:Node/3
     node.name = "speakers"
     node.description = "System output"
     media.class = "Audio/Sink"
 id 57, type PipeWire:Interface:Node/3
     node.name = "alsa_input.microphone"
     media.class = "Audio/Source"
 id 58, type PipeWire:Interface:Node/3
     node.name = "youtube"
     media.class = "Stream/Output/Audio"
"""

    assert _parse_monitor_sources(output) == (MonitorSource("speakers", "System output"),)


def test_select_monitor_source_requires_explicit_choice_when_ambiguous() -> None:
    sources = (
        MonitorSource("speakers", "Speakers"),
        MonitorSource("hdmi", "HDMI"),
    )

    with pytest.raises(AudioCaptureError, match="set AUDIO_SOURCE"):
        select_monitor_source(sources)

    assert select_monitor_source(sources, "hdmi") == sources[1]


def test_select_monitor_source_never_falls_back_to_microphone() -> None:
    with pytest.raises(AudioCaptureError, match="refusing to capture"):
        select_monitor_source(())
    with pytest.raises(AudioCaptureError, match="not an available"):
        select_monitor_source((MonitorSource("speakers", "Speakers"),), "microphone")


class StubProcess:
    def __init__(self, audio: bytes | None, returncode: int = 0) -> None:
        self.stdout = asyncio.StreamReader()
        if audio is not None:
            self.stdout.feed_data(audio)
            self.stdout.feed_eof()
        self.stderr = asyncio.StreamReader()
        self.stderr.feed_eof()
        self.returncode: int | None = None
        self.final_returncode = returncode

    async def wait(self) -> int:
        if self.returncode is None:
            self.returncode = self.final_returncode
        return self.returncode

    def terminate(self) -> None:
        self.returncode = -15

    def kill(self) -> None:
        self.returncode = -9


def test_stream_chunks_uses_monitor_target_and_bounds_backlog(monkeypatch, caplog) -> None:
    source = MonitorSource("speakers", "Speakers")
    audio = b"".join(bytes([sample]) * CHUNK_SIZE_BYTES for sample in range(4))
    command: list[str] = []
    processes: list[StubProcess] = []

    async def discover(_: str) -> tuple[MonitorSource, ...]:
        return (source,)

    async def create_process(
        *args: str,
        stdout: int,
        stderr: int,
    ) -> StubProcess:
        assert stdout == asyncio.subprocess.PIPE
        assert stderr == asyncio.subprocess.PIPE
        command.extend(args)
        process = StubProcess(audio)
        processes.append(process)
        return process

    monkeypatch.setattr(capture_module, "discover_monitor_sources", discover)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", create_process)

    chunks = asyncio.run(_collect_chunks(AudioCapture(queue_size=1)))

    assert chunks == [bytes([3]) * CHUNK_SIZE_BYTES]
    assert processes[0].returncode == 0
    assert command[0] == "pw-record"
    assert command[command.index("--properties") + 1] == "stream.capture.sink=true"
    assert command[command.index("--target") + 1] == "speakers"
    assert command[-1] == "-"
    assert "dropped 1 oldest PCM chunks" in caplog.text


def test_stream_chunks_reports_recorder_failure(monkeypatch) -> None:
    async def discover(_: str) -> tuple[MonitorSource, ...]:
        return (MonitorSource("speakers", "Speakers"),)

    async def create_process(
        *args: str,
        stdout: int,
        stderr: int,
    ) -> StubProcess:
        assert args[0] == "pw-record"
        assert stdout == asyncio.subprocess.PIPE
        assert stderr == asyncio.subprocess.PIPE
        return StubProcess(b"", returncode=7)

    monkeypatch.setattr(capture_module, "discover_monitor_sources", discover)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", create_process)

    with pytest.raises(AudioCaptureError, match="exited with code 7"):
        asyncio.run(_collect_chunks(AudioCapture()))


def test_stream_chunks_rejects_incomplete_pcm_sample(monkeypatch) -> None:
    async def discover(_: str) -> tuple[MonitorSource, ...]:
        return (MonitorSource("speakers", "Speakers"),)

    async def create_process(
        *args: str,
        stdout: int,
        stderr: int,
    ) -> StubProcess:
        assert args[0] == "pw-record"
        assert stdout == asyncio.subprocess.PIPE
        assert stderr == asyncio.subprocess.PIPE
        return StubProcess(b"\x01")

    monkeypatch.setattr(capture_module, "discover_monitor_sources", discover)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", create_process)

    with pytest.raises(AudioCaptureError, match="incomplete PCM sample"):
        asyncio.run(_collect_chunks(AudioCapture()))


def test_stream_chunks_terminates_recorder_when_consumer_is_cancelled(monkeypatch) -> None:
    processes: list[StubProcess] = []

    async def discover(_: str) -> tuple[MonitorSource, ...]:
        return (MonitorSource("speakers", "Speakers"),)

    async def create_process(
        *args: str,
        stdout: int,
        stderr: int,
    ) -> StubProcess:
        assert args[0] == "pw-record"
        assert stdout == asyncio.subprocess.PIPE
        assert stderr == asyncio.subprocess.PIPE
        process = StubProcess(None)
        processes.append(process)
        return process

    async def cancel_consumer() -> None:
        stream = AudioCapture().stream_chunks()

        async def consume_next_chunk() -> bytes:
            return await anext(stream)

        consumer = asyncio.create_task(consume_next_chunk())
        await asyncio.sleep(0)
        consumer.cancel()
        with pytest.raises(asyncio.CancelledError):
            await consumer

    monkeypatch.setattr(capture_module, "discover_monitor_sources", discover)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", create_process)

    asyncio.run(cancel_consumer())

    assert processes[0].returncode == -15


async def _collect_chunks(capture: AudioCapture) -> list[bytes]:
    return [chunk async for chunk in capture.stream_chunks()]
