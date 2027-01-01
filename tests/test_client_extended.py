import contextlib
import itertools
import json
import os
import shutil
import signal
import tempfile
import threading
import time
import unittest
import wave
from unittest.mock import patch, MagicMock, PropertyMock

import av
import numpy as np
import pyaudio
import websocket

from whisper_live.client import Client, TranscriptionClient, TranscriptionTeeClient


class TestClientStatusMessages(unittest.TestCase):
    """Tests for Client.handle_status_messages() and on_message() branches."""

    @patch("whisper_live.client.websocket.WebSocketApp")
    @patch("whisper_live.client.pyaudio.PyAudio")
    def setUp(self, mock_pyaudio, mock_websocket):
        mock_pyaudio.return_value.open.return_value = MagicMock()
        self.client = Client(host="localhost", port=9090, lang="en")

    def tearDown(self):
        self.client.close_websocket()

    def test_wait_status(self):
        msg = {"uid": self.client.uid, "status": "WAIT", "message": 5.0}
        self.client.handle_status_messages(msg)
        self.assertTrue(self.client.waiting)

    def test_error_status(self):
        msg = {"uid": self.client.uid, "status": "ERROR", "message": "model not found"}
        self.client.handle_status_messages(msg)
        self.assertTrue(self.client.server_error)

    def test_warning_status_no_side_effects(self):
        msg = {"uid": self.client.uid, "status": "WARNING", "message": "fallback backend"}
        self.client.handle_status_messages(msg)
        self.assertFalse(self.client.server_error)
        self.assertFalse(self.client.waiting)

    def test_on_message_wrong_uid_ignored(self):
        msg = json.dumps({"uid": "wrong-uid", "segments": [{"start": 0, "end": 1, "text": "hi", "completed": True}]})
        self.client.on_message(MagicMock(), msg)
        self.assertEqual(len(self.client.transcript), 0)

    def test_on_message_disconnect(self):
        self.client.recording = True
        msg = json.dumps({"uid": self.client.uid, "message": "DISCONNECT"})
        self.client.on_message(MagicMock(), msg)
        self.assertFalse(self.client.recording)

    def test_on_message_server_ready(self):
        msg = json.dumps({
            "uid": self.client.uid,
            "message": "SERVER_READY",
            "backend": "faster_whisper",
        })
        self.client.on_message(MagicMock(), msg)
        self.assertTrue(self.client.recording)
        self.assertEqual(self.client.server_backend, "faster_whisper")

    def test_on_message_language_detection(self):
        msg = json.dumps({
            "uid": self.client.uid,
            "language": "fr",
            "language_prob": 0.95,
        })
        self.client.on_message(MagicMock(), msg)
        self.assertEqual(self.client.language, "fr")


class TestClientTranslationFlow(unittest.TestCase):
    """Tests for the translation-related client functionality."""

    @patch("whisper_live.client.websocket.WebSocketApp")
    @patch("whisper_live.client.pyaudio.PyAudio")
    def setUp(self, mock_pyaudio, mock_websocket):
        mock_pyaudio.return_value.open.return_value = MagicMock()
        self.client = Client(
            host="localhost",
            port=9090,
            lang="en",
            enable_translation=True,
            target_language="es",
        )
        # simulate SERVER_READY so server_backend is set
        ready_msg = json.dumps({
            "uid": self.client.uid,
            "message": "SERVER_READY",
            "backend": "faster_whisper",
        })
        self.client.on_message(MagicMock(), ready_msg)

    def tearDown(self):
        self.client.close_websocket()

    def test_on_open_includes_translation_fields(self):
        mock_ws = MagicMock()
        self.client.on_open(mock_ws)
        sent = json.loads(mock_ws.send.call_args[0][0])
        self.assertTrue(sent["enable_translation"])
        self.assertEqual(sent["target_language"], "es")

    def test_translated_segments_processed(self):
        msg = json.dumps({
            "uid": self.client.uid,
            "translated_segments": [
                {"start": "0.000", "end": "1.000", "text": "Hola mundo", "completed": True},
            ],
        })
        self.client.on_message(MagicMock(), msg)
        self.assertEqual(len(self.client.translated_transcript), 1)
        self.assertEqual(self.client.translated_transcript[0]["text"], "Hola mundo")

    def test_translation_callback_invoked(self):
        callback = MagicMock()
        self.client.translation_callback = callback
        msg = json.dumps({
            "uid": self.client.uid,
            "translated_segments": [
                {"start": "0.000", "end": "1.000", "text": "Hola", "completed": True},
            ],
        })
        self.client.on_message(MagicMock(), msg)
        callback.assert_called_once()

    def test_translation_callback_exception_handled(self):
        callback = MagicMock(side_effect=RuntimeError("callback broke"))
        self.client.translation_callback = callback
        msg = json.dumps({
            "uid": self.client.uid,
            "translated_segments": [
                {"start": "0.000", "end": "1.000", "text": "Hola", "completed": True},
            ],
        })
        # should not raise
        self.client.on_message(MagicMock(), msg)


class TestClientTranscriptionCallback(unittest.TestCase):
    """Tests for the transcription callback feature."""

    @patch("whisper_live.client.websocket.WebSocketApp")
    @patch("whisper_live.client.pyaudio.PyAudio")
    def setUp(self, mock_pyaudio, mock_websocket):
        mock_pyaudio.return_value.open.return_value = MagicMock()
        self.callback = MagicMock()
        self.client = Client(
            host="localhost",
            port=9090,
            lang="en",
            transcription_callback=self.callback,
        )
        ready_msg = json.dumps({
            "uid": self.client.uid,
            "message": "SERVER_READY",
            "backend": "faster_whisper",
        })
        self.client.on_message(MagicMock(), ready_msg)

    def tearDown(self):
        self.client.close_websocket()

    def test_callback_receives_text_and_segments(self):
        msg = json.dumps({
            "uid": self.client.uid,
            "segments": [
                {"start": "0.000", "end": "1.000", "text": "Hello", "completed": True},
            ],
        })
        self.client.on_message(MagicMock(), msg)
        self.callback.assert_called_once()
        text_arg, segments_arg = self.callback.call_args[0]
        self.assertIn("Hello", text_arg)
        self.assertIsInstance(segments_arg, list)

    def test_callback_exception_does_not_crash(self):
        self.callback.side_effect = ValueError("boom")
        msg = json.dumps({
            "uid": self.client.uid,
            "segments": [
                {"start": "0.000", "end": "1.000", "text": "Test", "completed": True},
            ],
        })
        # should not raise
        self.client.on_message(MagicMock(), msg)


class TestTranscriptionClientResult(unittest.TestCase):
    @patch.object(TranscriptionTeeClient, "__call__")
    def test_call_returns_completed_transcript(self, mock_call):
        client = object.__new__(TranscriptionClient)
        client.client = MagicMock(
            transcript=[
                {"text": " Hello "},
                {"text": "world"},
            ]
        )

        result = client(audio="sample.wav")

        self.assertEqual(result, "Hello world")
        mock_call.assert_called_once_with(
            audio="sample.wav", rtsp_url=None, hls_url=None, save_file=None
        )


class TestClientSrtWriting(unittest.TestCase):
    """Tests for Client.write_srt_file() edge cases."""

    @patch("whisper_live.client.websocket.WebSocketApp")
    @patch("whisper_live.client.pyaudio.PyAudio")
    def setUp(self, mock_pyaudio, mock_websocket):
        mock_pyaudio.return_value.open.return_value = MagicMock()
        self.client = Client(host="localhost", port=9090, lang="en")
        self.client.server_backend = "faster_whisper"

    def tearDown(self):
        self.client.close_websocket()
        import os
        for f in ["test_out.srt"]:
            if os.path.exists(f):
                os.remove(f)

    def test_openvino_keeps_completed_segments_and_writes_subtitles(self):
        self.client.enable_translation = True
        self.client.log_transcription = False
        uid = self.client.uid
        self.client.on_message(None, json.dumps({"uid": uid, "message": "SERVER_READY", "backend": "openvino"}))
        segment = {"start": "0.000", "end": "1.500", "text": "Hello", "completed": True}
        translation = dict(segment, text="Hola")
        for _ in range(2):  # The server resends recent segments.
            self.client.on_message(None, json.dumps({"uid": uid, "segments": [segment]}))
            self.client.on_message(None, json.dumps({"uid": uid, "translated_segments": [translation]}))

        self.assertEqual(self.client.transcript, [segment])
        self.assertEqual(self.client.translated_transcript, [translation])
        with tempfile.TemporaryDirectory() as directory:
            original = os.path.join(directory, "source.srt")
            self.client.translation_srt_file_path = os.path.join(directory, "translation.srt")
            self.client.write_srt_file(original)
            for path, text in [(original, "Hello"), (self.client.translation_srt_file_path, "Hola")]:
                with open(path, encoding="utf-8") as subtitles:
                    self.assertEqual(subtitles.read(), f"1\n00:00:00,000 --> 00:00:01,500\n{text}\n\n")

    def test_keeps_segments_that_repeat_the_previous_text(self):
        # Japanese, Chinese and translated segments have no leading space.
        segments = [
            {"start": "0.000", "end": "1.000", "text": "はい", "completed": True},
            {"start": "1.000", "end": "2.000", "text": "はい", "completed": True},
        ]
        partial = {"start": "2.000", "end": "3.000", "text": "はい", "completed": False}
        for _ in range(2):  # The server resends recent segments.
            self.client.on_message(None, json.dumps({"uid": self.client.uid, "segments": segments + [partial]}))
            self.client.on_message(None, json.dumps({"uid": self.client.uid, "translated_segments": segments}))

        self.assertEqual(self.client.transcript, segments)
        self.assertEqual(self.client.translated_transcript, segments)
        self.assertEqual(self.client.last_segment, partial)

    def test_write_srt_empty_transcript_with_last_segment(self):
        self.client.transcript = []
        self.client.last_segment = {"start": "0.000", "end": "1.000", "text": "final"}
        self.client.write_srt_file("test_out.srt")
        self.assertEqual(len(self.client.transcript), 1)
        self.assertEqual(self.client.transcript[0]["text"], "final")

    def test_write_srt_appends_last_segment_if_different(self):
        self.client.transcript = [{"start": "0.000", "end": "1.000", "text": "first"}]
        self.client.last_segment = {"start": "1.000", "end": "2.000", "text": "second"}
        self.client.write_srt_file("test_out.srt")
        self.assertEqual(len(self.client.transcript), 2)

    def test_write_srt_no_duplicate_last_segment(self):
        self.client.transcript = [{"start": "0.000", "end": "1.000", "text": "same"}]
        self.client.last_segment = {"start": "0.000", "end": "1.000", "text": "same"}
        self.client.write_srt_file("test_out.srt")
        self.assertEqual(len(self.client.transcript), 1)

    def test_write_srt_skips_partial_that_was_completed(self):
        for segments in (
            [{"start": "0.000", "end": "1.000", "text": " Hello wor", "completed": False}],
            [{"start": "0.000", "end": "1.200", "text": " Hello world.", "completed": True}],
        ):
            self.client.on_message(MagicMock(), json.dumps({"uid": self.client.uid, "segments": segments}))
        self.assertIsNone(self.client.last_segment)
        self.client.write_srt_file("test_out.srt")
        self.assertEqual([seg["text"] for seg in self.client.transcript], [" Hello world."])


class TestWaitBeforeDisconnect(unittest.TestCase):
    """Tests for Client.wait_before_disconnect()."""

    @patch("whisper_live.client.websocket.WebSocketApp")
    @patch("whisper_live.client.pyaudio.PyAudio")
    def setUp(self, mock_pyaudio, mock_websocket):
        mock_pyaudio.return_value.open.return_value = MagicMock()
        self.client = Client(host="localhost", port=9090, lang="en")

    def tearDown(self):
        self.client.close_websocket()

    def test_raises_if_no_response(self):
        self.client.last_response_received = None
        with self.assertRaises(AssertionError):
            self.client.wait_before_disconnect()

    def test_returns_immediately_if_timeout_elapsed(self):
        self.client.last_response_received = time.time() - 100
        self.client.disconnect_if_no_response_for = 15
        start = time.time()
        self.client.wait_before_disconnect()
        elapsed = time.time() - start
        self.assertLess(elapsed, 1.0)


class TestTeeClientEdgeCases(unittest.TestCase):
    """Edge cases for TranscriptionTeeClient."""

    def test_empty_clients_raises(self):
        with self.assertRaises(Exception):
            TranscriptionTeeClient([])


class TestRecordMicrophoneRate(unittest.TestCase):
    def setUp(self):
        self.mock_pyaudio = patch("whisper_live.client.pyaudio.PyAudio").start()
        self.addCleanup(patch.stopall)
        self.audio = self.mock_pyaudio.return_value
        self.audio.get_default_input_device_info.return_value = {"defaultSampleRate": 48000.0}
        self.stream = MagicMock()
        self.client = MagicMock(recording=True)
        self.tee = TranscriptionTeeClient([self.client])

    def _record_chunks(self, n_chunks):
        audio_packets = []

        def send_packet_to_server(packet):
            audio_packets.append(packet)
            if len(audio_packets) == n_chunks:
                self.client.recording = False

        self.client.send_packet_to_server.side_effect = send_packet_to_server
        self.stream.read.side_effect = lambda n_frames, exception_on_overflow: np.zeros(n_frames, dtype=np.int16).tobytes()
        self.tee.record()
        return sum(len(packet) for packet in audio_packets) // np.dtype(np.float32).itemsize

    def test_16khz_microphone_is_sent_unchanged(self):
        self.audio.open.return_value = self.stream
        sent_samples = self._record_chunks(3)
        self.assertEqual(self.audio.open.call_args.kwargs["rate"], 16000)
        self.assertEqual(sent_samples, 3 * self.tee.chunk)

    def test_invalid_sample_rate_falls_back_to_device_rate(self):
        self.audio.open.side_effect = [OSError(pyaudio.paInvalidSampleRate, "Invalid sample rate"), self.stream]
        sent_samples = self._record_chunks(3)
        self.assertEqual(self.audio.open.call_args.kwargs["rate"], 48000)
        # 48 kHz to 16 kHz keeps a third of the samples, minus the resampler's filter delay
        self.assertAlmostEqual(sent_samples, self.tee.chunk, delta=64)

    def test_other_microphone_errors_are_raised(self):
        self.audio.open.side_effect = OSError(pyaudio.paDeviceUnavailable, "Device unavailable")
        with self.assertRaises(OSError):
            self.tee.record()


class TestRecordOutputRecording(unittest.TestCase):
    """The microphone recording is saved when record() ends on its own, not only on Ctrl+C."""

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(directory.name)
        self.mock_pyaudio = patch("whisper_live.client.pyaudio.PyAudio").start()
        self.addCleanup(patch.stopall)
        self.stream = MagicMock()
        self.stream.read.side_effect = self._read
        self.mock_pyaudio.return_value.open.return_value = self.stream
        self.client = MagicMock(recording=True)
        self.tee = TranscriptionTeeClient([self.client], save_output_recording=True)

    def _read(self, n_frames, exception_on_overflow):
        # the samples of each read are its number, so that lost, repeated or misplaced audio shows
        return np.full(n_frames, self.stream.read.call_count, dtype=np.int16).tobytes()

    def _stop_after(self, n_chunks):
        def send_packet_to_server(packet):
            if self.stream.read.call_count == n_chunks:
                self.client.recording = False
        self.client.send_packet_to_server.side_effect = send_packet_to_server

    def _assert_samples(self, file_names, n_reads):
        data = b""
        for file_name in file_names:
            with wave.open(file_name, "rb") as wav_in:
                data += wav_in.readframes(wav_in.getnframes())
        np.testing.assert_array_equal(
            np.frombuffer(data, dtype=np.int16), np.repeat(np.arange(1, n_reads + 1), self.tee.chunk))

    def _assert_recorded(self, n_reads):
        self._assert_samples([self.tee.output_recording_filename], n_reads)
        self.assertFalse(os.path.exists("chunks"))

    def test_recording_saved_when_server_stops(self):
        self._stop_after(3)
        self.tee.record()
        self._assert_recorded(3)

    def test_recording_saved_when_record_seconds_elapse(self):
        self.tee.record_seconds = 5.5 * self.tee.chunk / self.tee.rate
        self.tee.record()
        self._assert_recorded(5)

    def test_recording_keeps_saved_chunks(self):
        # 300 chunks of 4096 samples are about 77 s, so earlier audio is already in chunk files
        self._stop_after(300)
        self.tee.record()
        self._assert_recorded(300)

    def test_recording_saved_on_keyboard_interrupt(self):
        def read_until_interrupt(n_frames, exception_on_overflow):
            if self.stream.read.call_count > 3:
                raise KeyboardInterrupt
            return self._read(n_frames, exception_on_overflow)
        self.stream.read.side_effect = read_until_interrupt
        self.tee.record()
        self._assert_recorded(3)
        self.client.close_websocket.assert_called_once_with()
        self.client.write_srt_file.assert_called_once()

    def test_recording_saved_when_the_microphone_fails(self):
        def read_until_unplugged(n_frames, exception_on_overflow):
            if self.stream.read.call_count > 3:
                raise OSError(pyaudio.paUnanticipatedHostError, "Unanticipated host error")
            return self._read(n_frames, exception_on_overflow)
        self.stream.read.side_effect = read_until_unplugged
        with self.assertRaises(OSError):
            self.tee.record()
        self._assert_recorded(3)

    def test_chunks_keep_all_audio_when_the_output_cannot_be_written(self):
        self.tee.output_recording_filename = "missing_directory/output.wav"
        self._stop_after(300)
        with self.assertRaises(FileNotFoundError):
            self.tee.record()
        self._assert_samples(["chunks/0.wav", "chunks/1.wav", "chunks/2.wav"], 300)
        self.stream.close.assert_called_once_with()
        self.client.write_srt_file.assert_called_once()

    def test_recording_without_audio_keeps_the_previous_one(self):
        self._stop_after(3)
        self.tee.record()
        self.tee.record()  # the server has already stopped
        self._assert_recorded(3)

    def test_second_recording_starts_empty(self):
        self._stop_after(3)
        self.tee.record()
        self.stream.read.reset_mock()
        self.client.recording = True
        self.tee.record()
        self._assert_recorded(3)

    def test_recording_saved_outside_the_main_thread(self):
        self._stop_after(3)
        thread = threading.Thread(target=self.tee.record)
        thread.start()
        thread.join()
        self._assert_recorded(3)

    def _record_with_interrupt_at(self, step, n_reads, ended_by):
        """
        Record n_reads reads, then press Ctrl+C at the given step of what follows: a WAV file being opened, the
        chunks being deleted, the stream being closed or a transcript being written. Returns whether it was reached.
        """
        self.tee = TranscriptionTeeClient([self.client], save_output_recording=True)
        self.stream.read.reset_mock()
        self.client.close_websocket.reset_mock()
        self.client.recording = True
        ended = False
        steps = itertools.count(1)
        reached = False

        def interrupt_at_step(function):
            def wrapper(*args, **kwargs):
                nonlocal reached
                if ended and threading.current_thread() is threading.main_thread() and next(steps) == step:
                    reached = True
                    signal.raise_signal(signal.SIGINT)
                return function(*args, **kwargs)
            return wrapper

        def send_packet_to_server(packet):
            nonlocal ended
            if self.stream.read.call_count == n_reads:
                ended = True
                if ended_by == "Ctrl+C":
                    signal.raise_signal(signal.SIGINT)
                elif ended_by == "lost connection":
                    raise websocket.WebSocketConnectionClosedException
                else:
                    self.client.recording = False

        self.client.send_packet_to_server.side_effect = send_packet_to_server
        self.client.write_srt_file.side_effect = interrupt_at_step(lambda path: None)
        self.stream.close.side_effect = interrupt_at_step(lambda: None)
        with patch("whisper_live.client.wave.open", interrupt_at_step(wave.open)), \
                patch("whisper_live.client.shutil.rmtree", interrupt_at_step(shutil.rmtree)), \
                contextlib.suppress(KeyboardInterrupt, websocket.WebSocketConnectionClosedException):
            self.tee.record()
        return reached

    def test_interrupt_after_the_recording_ends_keeps_all_audio(self):
        handler = signal.getsignal(signal.SIGINT)
        # 236 reads of 4096 samples fill two chunk files exactly, 300 leave audio in memory
        for n_reads, ended_by in itertools.product((3, 236, 300), ("server", "Ctrl+C", "lost connection")):
            for step in itertools.count(1):
                reached = False
                with self.subTest(n_reads=n_reads, ended_by=ended_by, step=step):
                    reached = self._record_with_interrupt_at(step, n_reads, ended_by)
                    self._assert_recorded(n_reads)
                    self.assertIs(signal.getsignal(signal.SIGINT), handler)
                    if reached and ended_by != "Ctrl+C":
                        self.client.close_websocket.assert_called_once_with()
                    os.remove(self.tee.output_recording_filename)
                if not reached:
                    break
            self.assertGreater(step, 3)

    def test_interrupt_while_a_chunk_is_saved_keeps_all_audio(self):
        save_chunk = self.tee.save_chunk

        def save_chunk_with_interrupts(n_audio_file):
            signal.raise_signal(signal.SIGINT)
            save_chunk(n_audio_file)
            signal.raise_signal(signal.SIGINT)
        with patch.object(self.tee, "save_chunk", save_chunk_with_interrupts):
            self.tee.record()
        # the read that made the frames longer than 60 * 16000 bytes is the last one
        self._assert_recorded(118)

    def test_interrupt_ends_a_blocked_send(self):
        def blocked_send(packet):
            signal.raise_signal(signal.SIGINT)
            time.sleep(0.01)
            self.fail("Ctrl+C did not end the send")
        self.client.send_packet_to_server.side_effect = blocked_send
        self.tee.record()
        self._assert_recorded(1)
        self.client.close_websocket.assert_called_once_with()

    def test_interrupt_during_the_read_skips_the_send(self):
        # the send could block, and would then need a second Ctrl+C
        def read_with_interrupt(n_frames, exception_on_overflow):
            if self.stream.read.call_count == 3:
                signal.raise_signal(signal.SIGINT)
            return self._read(n_frames, exception_on_overflow)
        self.stream.read.side_effect = read_with_interrupt
        self.tee.record()
        self._assert_recorded(3)
        self.assertEqual(self.client.send_packet_to_server.call_count, 2)

    def test_every_interrupt_reaches_a_blocked_cleanup(self):
        def blocked_close():
            # websocket-client can swallow the KeyboardInterrupt when it closes a connection
            with contextlib.suppress(KeyboardInterrupt):
                signal.raise_signal(signal.SIGINT)
                time.sleep(0.01)
            signal.raise_signal(signal.SIGINT)
            time.sleep(0.01)
            self.fail("Ctrl+C did not end the cleanup")
        self.client.send_packet_to_server.side_effect = lambda packet: signal.raise_signal(signal.SIGINT)
        self.client.close_websocket.side_effect = blocked_close
        with self.assertRaises(KeyboardInterrupt):
            self.tee.record()
        self._assert_recorded(1)

    def test_two_interrupts_at_once_end_the_recording(self):
        def handler(signum, frame):
            # the second Ctrl+C arrives while the handler of the first one runs
            if not handler.called:
                handler.called = True
                signal.raise_signal(signal.SIGINT)
            raise KeyboardInterrupt
        handler.called = False
        self.addCleanup(signal.signal, signal.SIGINT, signal.signal(signal.SIGINT, handler))
        for interrupted in (self.stream.read, self.client.send_packet_to_server):
            with self.subTest(interrupted=interrupted):
                handler.called = False
                self.stream.read.reset_mock()

                def interrupt(*args, **kwargs):
                    if self.stream.read.call_count == 3 and not handler.called:
                        signal.raise_signal(signal.SIGINT)
                    self.assertLess(self.stream.read.call_count, 5)
                    return self._read(self.tee.chunk, False)
                self.stream.read.side_effect = self._read
                self.client.send_packet_to_server.side_effect = None
                interrupted.side_effect = interrupt
                self.tee.record()
                self._assert_recorded(3)


class TestNetworkStreamAudio(unittest.TestCase):
    """RTSP and HLS audio reaches the server as 16 kHz mono float32."""

    DURATION_S = 2
    TONE_HZ = 440

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = directory.name
        patch("whisper_live.client.pyaudio.PyAudio").start()
        patch("whisper_live.client.time.sleep").start()
        self.addCleanup(patch.stopall)
        self.packets = []
        client = MagicMock(recording=True)
        client.send_packet_to_server.side_effect = self.packets.append
        self.tee = TranscriptionTeeClient([client])

    def _write_stream(self, codec, rate, layout):
        path = os.path.join(self.directory, f"{codec}.mkv")
        samples = np.sin(2 * np.pi * self.TONE_HZ * np.arange(self.DURATION_S * rate) / rate)
        samples = np.repeat((samples * 12000).astype(np.int16), 2 if layout == "stereo" else 1)
        frame = av.AudioFrame.from_ndarray(samples.reshape(1, -1), format="s16", layout=layout)
        frame.sample_rate = rate
        with av.open(path, mode="w") as container:
            stream = container.add_stream(codec, rate=rate)
            stream.layout = layout
            container.mux(stream.encode(frame))
            container.mux(stream.encode(None))
        return path

    def _sent_samples(self, path, save_file=None):
        self.tee.process_av_stream(av.open(path), stream_type="HLS", save_file=save_file)
        audio = b"".join(p for p in self.packets if p != Client.END_OF_AUDIO.encode("utf-8"))
        return np.frombuffer(audio, dtype=np.float32)

    def _assert_is_the_tone(self, samples):
        # AAC pads the stream with up to two 1024 sample frames
        self.assertAlmostEqual(len(samples), self.DURATION_S * 16000, delta=2048)
        one_second = samples[8000:24000]
        self.assertEqual(int(np.abs(np.fft.rfft(one_second)).argmax()), self.TONE_HZ)
        self.assertAlmostEqual(float(np.abs(one_second).max()), 12000 / 32768, delta=0.02)

    def test_stereo_48khz_aac_is_resampled(self):
        self._assert_is_the_tone(self._sent_samples(self._write_stream("aac", 48000, "stereo")))

    def test_16_bit_pcm_is_resampled(self):
        self._assert_is_the_tone(self._sent_samples(self._write_stream("pcm_s16le", 8000, "mono")))

    def test_16khz_mono_pcm_is_sent_whole(self):
        samples = self._sent_samples(self._write_stream("pcm_s16le", 16000, "mono"))
        self._assert_is_the_tone(samples)
        self.assertEqual(len(samples), self.DURATION_S * 16000)

    def test_save_file_holds_the_audio_that_was_sent(self):
        save_file = os.path.join(self.directory, "saved.wav")
        samples = self._sent_samples(self._write_stream("aac", 48000, "stereo"), save_file)
        self._assert_is_the_tone(samples)
        with wave.open(save_file, "rb") as saved:
            self.assertEqual((saved.getframerate(), saved.getnchannels()), (16000, 1))
            saved_samples = TranscriptionTeeClient.bytes_to_float_array(saved.readframes(saved.getnframes()))
        np.testing.assert_array_equal(saved_samples, samples)


class TestClientReconnect(unittest.TestCase):
    """Tests for reconnection logic."""

    @patch("whisper_live.client.websocket.WebSocketApp")
    @patch("whisper_live.client.pyaudio.PyAudio")
    def test_reconnect_on_close(self, mock_pyaudio, mock_websocket):
        mock_pyaudio.return_value.open.return_value = MagicMock()
        client = Client(host="localhost", port=9090, lang="en", max_retries=2, retry_delay=0)
        initial_socket = client.client_socket
        client.on_close(MagicMock(), 1006, "abnormal closure")
        self.assertEqual(client._retry_count, 1)
        # A new websocket should have been created
        self.assertIsNotNone(client.client_socket)
        client.close_websocket()

    @patch("whisper_live.client.websocket.WebSocketApp")
    @patch("whisper_live.client.pyaudio.PyAudio")
    def test_no_reconnect_on_server_error(self, mock_pyaudio, mock_websocket):
        mock_pyaudio.return_value.open.return_value = MagicMock()
        client = Client(host="localhost", port=9090, lang="en", max_retries=2, retry_delay=0)
        client.server_error = True
        client.on_close(MagicMock(), 1000, "normal")
        self.assertEqual(client._retry_count, 0)
        client.close_websocket()

    @patch("whisper_live.client.websocket.WebSocketApp")
    @patch("whisper_live.client.pyaudio.PyAudio")
    def test_no_reconnect_when_max_retries_zero(self, mock_pyaudio, mock_websocket):
        mock_pyaudio.return_value.open.return_value = MagicMock()
        client = Client(host="localhost", port=9090, lang="en", max_retries=0, retry_delay=0)
        client.on_close(MagicMock(), 1006, "abnormal closure")
        self.assertEqual(client._retry_count, 0)
        client.close_websocket()

    @patch("whisper_live.client.websocket.WebSocketApp")
    @patch("whisper_live.client.pyaudio.PyAudio")
    def test_stops_after_max_retries(self, mock_pyaudio, mock_websocket):
        mock_pyaudio.return_value.open.return_value = MagicMock()
        client = Client(host="localhost", port=9090, lang="en", max_retries=2, retry_delay=0)
        client.on_close(MagicMock(), 1006, "closed")
        client.on_close(MagicMock(), 1006, "closed")
        self.assertEqual(client._retry_count, 2)
        # third close should NOT retry
        client.on_close(MagicMock(), 1006, "closed")
        self.assertEqual(client._retry_count, 2)
        client.close_websocket()


class TestClientReconnectOnlyOnUnexpectedClose(unittest.TestCase):
    """Only closes the client did not ask for should trigger a reconnect."""

    def setUp(self):
        patch("whisper_live.client.websocket.WebSocketApp").start()
        mock_pyaudio = patch("whisper_live.client.pyaudio.PyAudio").start()
        self.addCleanup(patch.stopall)
        mock_pyaudio.return_value.open.return_value = MagicMock()
        self.client = Client(host="localhost", port=9090, lang="en", max_retries=2, retry_delay=0)

    def tearDown(self):
        self.client.close_websocket()

    def _disconnect_message(self):
        return json.dumps({"uid": self.client.uid, "message": "DISCONNECT"})

    def test_no_reconnect_after_close_websocket(self):
        self.client.close_websocket()
        self.client.on_close(MagicMock(), 1006, "abnormal closure")
        self.assertEqual(self.client._retry_count, 0)

    def test_no_reconnect_after_end_of_audio(self):
        self.client.send_packet_to_server(Client.END_OF_AUDIO.encode("utf-8"))
        self.client.on_close(MagicMock(), 1006, "server closed after final segment")
        self.assertEqual(self.client._retry_count, 0)

    def test_no_reconnect_on_normal_close_after_disconnect(self):
        self.client.on_message(MagicMock(), self._disconnect_message())
        self.client.on_close(MagicMock(), Client.NORMAL_CLOSURE, "normal")
        self.assertEqual(self.client._retry_count, 0)

    def test_reconnect_on_abnormal_close_after_disconnect(self):
        self.client.on_message(MagicMock(), self._disconnect_message())
        self.client.on_close(MagicMock(), 1006, "abnormal closure")
        self.assertEqual(self.client._retry_count, 1)

    def test_reconnect_on_normal_close_without_disconnect(self):
        self.client.on_close(MagicMock(), Client.NORMAL_CLOSURE, "normal")
        self.assertEqual(self.client._retry_count, 1)

    def test_audio_packets_do_not_mark_a_client_close(self):
        self.client.send_packet_to_server(b"\x00\x01\x02\x03")
        self.assertFalse(self.client._client_initiated_close)
        self.client.on_close(MagicMock(), 1006, "abnormal closure")
        self.assertEqual(self.client._retry_count, 1)


class TestClientKnownSpeakers(unittest.TestCase):
    """Known speaker references are sent in the handshake."""

    @patch("whisper_live.client.websocket.WebSocketApp")
    @patch("whisper_live.client.pyaudio.PyAudio")
    def _make_client(self, mock_pyaudio, mock_websocket, **kwargs):
        mock_pyaudio.return_value.open.return_value = MagicMock()
        return Client(host="localhost", port=9090, lang="en", **kwargs)

    def test_known_speakers_included_in_handshake(self):
        speakers = [{"name": "alice", "audio_base64": "UklGRmZha2U="}]
        client = self._make_client(known_speakers=speakers)
        ws = MagicMock()
        client.on_open(ws)
        sent = json.loads(ws.send.call_args[0][0])
        self.assertEqual(sent["known_speakers"], speakers)
        client.close_websocket()

    def test_handshake_defaults_to_no_known_speakers(self):
        client = self._make_client()
        ws = MagicMock()
        client.on_open(ws)
        sent = json.loads(ws.send.call_args[0][0])
        self.assertEqual(sent["known_speakers"], [])
        client.close_websocket()


class TestClientResetTranscript(unittest.TestCase):
    """Tests for the client side of the transcript reset."""

    @patch("whisper_live.client.websocket.WebSocketApp")
    @patch("whisper_live.client.pyaudio.PyAudio")
    def setUp(self, mock_pyaudio, mock_websocket):
        mock_pyaudio.return_value.open.return_value = MagicMock()
        self.client = Client(host="localhost", port=9090, lang="en")

    def tearDown(self):
        self.client.close_websocket()

    def test_reset_transcript_sends_text_control_frame(self):
        self.client.recording = True

        self.assertTrue(self.client.reset_transcript())

        sent = self.client.client_socket.send.call_args[0][0]
        self.assertEqual(json.loads(sent), {"reset_transcript": True})

    def test_reset_transcript_requires_ready_connection(self):
        self.client.recording = False

        self.assertFalse(self.client.reset_transcript())

        self.client.client_socket.send.assert_not_called()

    def test_transcript_reset_ack_clears_local_state(self):
        self.client.server_backend = "faster_whisper"
        self.client.recording = True
        self.client.transcript = [{"start": "0", "end": "1", "text": "old", "completed": True}]
        self.client.translated_transcript = [{"start": "0", "end": "1", "text": "ancien", "completed": True}]
        self.client.last_segment = {"text": "old"}
        self.client.last_received_segment = "old"

        self.client.on_message(MagicMock(), json.dumps({
            "uid": self.client.uid,
            "message": "TRANSCRIPT_RESET",
        }))

        self.assertEqual(self.client.transcript, [])
        self.assertEqual(self.client.translated_transcript, [])
        self.assertIsNone(self.client.last_segment)
        self.assertIsNone(self.client.last_received_segment)

    def test_tee_client_resets_every_client(self):
        tee = TranscriptionTeeClient.__new__(TranscriptionTeeClient)
        first, second = MagicMock(), MagicMock()
        tee.clients = [first, second]

        tee.reset_transcripts()

        first.reset_transcript.assert_called_once()
        second.reset_transcript.assert_called_once()

if __name__ == "__main__":
    unittest.main()

