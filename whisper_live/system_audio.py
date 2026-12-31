"""Stream a named PulseAudio output monitor to a WhisperLive server."""

import argparse
import json
import select
import subprocess
import threading
from contextlib import suppress

from websocket import WebSocketConnectionClosedException

from whisper_live.client import StreamingTranscriptionClient


def _monitors():
    data = subprocess.check_output(
        ["pactl", "--format=json", "list", "sinks"], text=True, timeout=5
    )
    sinks = json.loads(data)
    if not isinstance(sinks, list):
        raise ValueError("Expected a list of sinks from pactl")
    return {
        sink["name"]: sink["monitor_source"]
        for sink in sinks
        if isinstance(sink, dict)
        and isinstance(sink.get("name"), str) and sink["name"]
        and isinstance(sink.get("monitor_source"), str) and sink["monitor_source"]
    }


def _stream(client, monitor, disconnected):
    if disconnected.is_set():
        raise RuntimeError("Connection closed before capture")
    recorder = subprocess.Popen(
        ["parec", "--device=" + monitor, "--raw", "--rate=16000", "--channels=1",
         "--format=s16ne", "--latency-msec=100"],
        stdout=subprocess.PIPE, bufsize=0,
    )
    try:
        while not disconnected.is_set():
            # A suspended sink can stay silent indefinitely after a disconnect.
            ready, _, _ = select.select([recorder.stdout], [], [], 0.25)
            if ready and not disconnected.is_set():
                chunk = recorder.stdout.read(3200)
                if not chunk:
                    raise RuntimeError("parec stopped producing audio")
                client.send(chunk, pcm_format="int16")
        raise RuntimeError("Server disconnected during capture")
    finally:
        recorder.stdout.close()
        if recorder.poll() is None:
            recorder.terminate()
        try:
            recorder.wait(timeout=2)
        except subprocess.TimeoutExpired:
            recorder.kill()
            recorder.wait()


def main(argv=None):
    """List output devices or transcribe one of them until Ctrl+C."""
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--list-sinks", action="store_true", help="List available outputs and exit")
    source.add_argument("--sink", help="Output name as shown by --list-sinks")
    parser.add_argument("--server", default="localhost")
    parser.add_argument("--port", type=int, default=9090)
    parser.add_argument("--model", default="small")
    parser.add_argument("--lang", help="Language code (default: auto-detect)")
    parser.add_argument("--use-wss", action="store_true", help="Use a secure WebSocket")
    args = parser.parse_args(argv)

    try:
        monitors = _monitors()
        if args.list_sinks:
            for name in monitors:
                print(name)
            return
        if args.sink not in monitors:
            parser.error("No monitor for that output. Choose a name from --list-sinks.")
        disconnected = threading.Event()
        client = StreamingTranscriptionClient(
            args.server, args.port, lang=args.lang, model=args.model, use_wss=args.use_wss,
            on_committed_transcript=lambda text, segments: print(text, flush=True),
            on_close=disconnected.set, on_error=lambda error: disconnected.set(),
        )
        try:
            client.connect()
            _stream(client, monitors[args.sink], disconnected)
        except KeyboardInterrupt:
            pass
        finally:
            with suppress(WebSocketConnectionClosedException):
                client.close()
    except FileNotFoundError as exc:
        parser.error(f"{exc.filename} not found. Install pulseaudio-utils.")
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError,
            WebSocketConnectionClosedException) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
