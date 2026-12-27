import asyncio

import pytest

import interview_copilot.audio.capture as capture_module
from interview_copilot.audio.capture import (
    CHUNK_SIZE_BYTES,
    AudioCapture,
    AudioCaptureError,
    MonitorSource,
    _parse_monitor_sources,
    discover_monitor_sources,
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

    chunks, error = asyncio.run(_collect_until_capture_error(AudioCapture(queue_size=1)))

    assert chunks == [bytes([3]) * CHUNK_SIZE_BYTES]
    assert "stopped unexpectedly with exit code 0" in str(error)
    assert processes[0].returncode == 0
    assert command[0] == "pw-record"
    assert command[command.index("--properties") + 1] == '{"stream.capture.sink": true}'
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

    with pytest.raises(AudioCaptureError, match="stopped unexpectedly with exit code 7"):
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


def test_stream_chunks_pads_final_partial_pcm_block(monkeypatch) -> None:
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
        return StubProcess(b"\x01\x02")

    monkeypatch.setattr(capture_module, "discover_monitor_sources", discover)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", create_process)

    chunks, error = asyncio.run(_collect_until_capture_error(AudioCapture()))

    assert len(chunks) == 1
    assert chunks[0] == b"\x01\x02" + bytes(CHUNK_SIZE_BYTES - 2)
    assert "stopped unexpectedly with exit code 0" in str(error)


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


def test_discovery_kills_and_reaps_process_when_cancelled(monkeypatch) -> None:
    class BlockingProcess:
        def __init__(self) -> None:
            self.returncode: int | None = None
            self.killed = False
            self.reaped = False
            self.communicate_calls = 0

        async def communicate(self) -> tuple[bytes, bytes]:
            self.communicate_calls += 1
            if self.communicate_calls == 1:
                await asyncio.Event().wait()
            self.reaped = True
            return b"", b""

        def kill(self) -> None:
            self.killed = True
            self.returncode = -9

    process = BlockingProcess()

    async def start_discovery(
        program: str,
        *args: str,
        stdout: int,
        stderr: int,
    ) -> BlockingProcess:
        assert (program, *args) == ("pw-cli", "ls", "Node")
        assert stdout == asyncio.subprocess.PIPE
        assert stderr == asyncio.subprocess.PIPE
        return process

    async def cancel_discovery() -> None:
        task = asyncio.create_task(discover_monitor_sources())
        await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    monkeypatch.setattr(asyncio, "create_subprocess_exec", start_discovery)

    asyncio.run(cancel_discovery())

    assert process.killed
    assert process.reaped
    assert process.communicate_calls == 2


async def _collect_chunks(capture: AudioCapture) -> list[bytes]:
    return [chunk async for chunk in capture.stream_chunks()]


async def _collect_until_capture_error(
    capture: AudioCapture,
) -> tuple[list[bytes], AudioCaptureError]:
    chunks: list[bytes] = []
    try:
        async for chunk in capture.stream_chunks():
            chunks.append(chunk)
    except AudioCaptureError as error:
        return chunks, error
    raise AssertionError("finite recorder completed without a capture error")
