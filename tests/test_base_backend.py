import json
import queue
import threading
import time
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
from websockets.exceptions import ConnectionClosed

from whisper_live.backend.base import ServeClientBase


class ConcreteServeClient(ServeClientBase):
    """Concrete subclass for testing the abstract base class."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.language = "en"

    def transcribe_audio(self, input_sample):
        return None

    def handle_transcription_output(self, result, duration):
        pass


class WaitTrackingEvent:
    """Threading event that records when wait() is entered."""

    def __init__(self):
        self._event = threading.Event()
        self.wait_started = threading.Event()

    def wait(self, timeout=None):
        self.wait_started.set()
        return self._event.wait(timeout)

    def set(self):
        self._event.set()

    def __getattr__(self, name):
        return getattr(self._event, name)


class TestServeClientBaseInit(unittest.TestCase):
    def test_default_values(self):
        ws = MagicMock()
        client = ConcreteServeClient(client_uid="test-uid", websocket=ws)
        self.assertEqual(client.client_uid, "test-uid")
        self.assertEqual(client.send_last_n_segments, 10)
        self.assertAlmostEqual(client.no_speech_thresh, 0.45)
        self.assertFalse(client.clip_audio)
        self.assertEqual(client.same_output_threshold, 10)
        self.assertIsNone(client.frames_np)
        self.assertAlmostEqual(client.timestamp_offset, 0.0)
        self.assertFalse(client.exit)
        self.assertEqual(client.transcript, [])

    def test_custom_values(self):
        ws = MagicMock()
        q = queue.Queue()
        client = ConcreteServeClient(
            client_uid="uid2",
            websocket=ws,
            send_last_n_segments=5,
            no_speech_thresh=0.6,
            clip_audio=True,
            same_output_threshold=20,
            translation_queue=q,
        )
        self.assertEqual(client.send_last_n_segments, 5)
        self.assertAlmostEqual(client.no_speech_thresh, 0.6)
        self.assertTrue(client.clip_audio)
        self.assertEqual(client.same_output_threshold, 20)
        self.assertIs(client.translation_queue, q)


class TestAddFrames(unittest.TestCase):
    def setUp(self):
        self.ws = MagicMock()
        self.client = ConcreteServeClient(client_uid="test", websocket=self.ws)

    def test_first_frame_initializes_buffer(self):
        frame = np.array([0.1, 0.2, 0.3], dtype=np.float32)
        self.client.add_frames(frame)
        np.testing.assert_array_equal(self.client.frames_np, frame)

    def test_subsequent_frames_concatenated(self):
        frame1 = np.array([0.1, 0.2], dtype=np.float32)
        frame2 = np.array([0.3, 0.4], dtype=np.float32)
        self.client.add_frames(frame1)
        self.client.add_frames(frame2)
        expected = np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float32)
        np.testing.assert_array_equal(self.client.frames_np, expected)

    def test_buffer_trimmed_at_45_seconds(self):
        # 45 seconds + 1 sample at 16kHz = 720001 samples
        self.client.frames_np = np.zeros(45 * 16000 + 1, dtype=np.float32)
        self.client.add_frames(np.array([1.0], dtype=np.float32))
        # after trimming 30s, buffer should be ~15s + 1 original + 1 new
        expected_len = (45 * 16000 + 1) - (30 * 16000) + 1
        self.assertEqual(self.client.frames_np.shape[0], expected_len)
        self.assertAlmostEqual(self.client.frames_offset, 30.0)

    def test_timestamp_offset_updated_on_trim(self):
        self.client.frames_np = np.zeros(45 * 16000 + 1, dtype=np.float32)
        self.client.timestamp_offset = 5.0  # behind frames_offset after trim
        self.client.add_frames(np.array([1.0], dtype=np.float32))
        # timestamp_offset should be bumped to at least frames_offset
        self.assertGreaterEqual(self.client.timestamp_offset, self.client.frames_offset)

class TestAddFramesThreadSafety(unittest.TestCase):
    def test_concurrent_add_frames(self):
        ws = MagicMock()
        client = ConcreteServeClient(client_uid="test", websocket=ws)
        errors = []

        def add_many():
            try:
                for _ in range(100):
                    client.add_frames(np.random.randn(160).astype(np.float32))
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=add_many) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual(errors, [])
        self.assertIsNotNone(client.frames_np)

    def test_exception_releases_lock_without_signaling_frames_ready(self):
        ws = MagicMock()
        client = ConcreteServeClient(client_uid="test", websocket=ws)
        client.frames_np = np.array([0.1], dtype=np.float32)

        with patch("whisper_live.backend.base.np.concatenate", side_effect=RuntimeError("boom")):
            with self.assertRaisesRegex(RuntimeError, "boom"):
                client.add_frames(np.array([0.2], dtype=np.float32))

        self.assertFalse(client.lock.locked())
        self.assertFalse(client.frames_ready.is_set())


class TestGetAudioChunkForProcessing(unittest.TestCase):
    def setUp(self):
        self.ws = MagicMock()
        self.client = ConcreteServeClient(client_uid="test", websocket=self.ws)

    def test_empty_buffer_returns_empty(self):
        self.client.frames_np = np.array([], dtype=np.float32)
        chunk, duration = self.client.get_audio_chunk_for_processing()
        self.assertEqual(duration, 0.0)
        self.assertEqual(chunk.shape[0], 0)

    def test_full_buffer_no_offset(self):
        audio = np.random.randn(16000).astype(np.float32)  # 1 second
        self.client.frames_np = audio
        chunk, duration = self.client.get_audio_chunk_for_processing()
        self.assertAlmostEqual(duration, 1.0)
        np.testing.assert_array_equal(chunk, audio)

    def test_with_offset(self):
        audio = np.random.randn(32000).astype(np.float32)  # 2 seconds
        self.client.frames_np = audio
        self.client.timestamp_offset = 1.0  # skip first second
        chunk, duration = self.client.get_audio_chunk_for_processing()
        self.assertAlmostEqual(duration, 1.0)
        self.assertEqual(chunk.shape[0], 16000)


class TestClipAudioIfNoValidSegment(unittest.TestCase):
    def setUp(self):
        self.ws = MagicMock()
        self.client = ConcreteServeClient(
            client_uid="test", websocket=self.ws, clip_audio=True
        )

    def test_clips_when_chunk_exceeds_25s(self):
        # 30 seconds of audio with no valid segments
        self.client.frames_np = np.zeros(30 * 16000, dtype=np.float32)
        self.client.timestamp_offset = 0.0
        self.client.frames_offset = 0.0
        self.client.clip_audio_if_no_valid_segment()
        # offset should have advanced to leave ~5s of remaining audio
        expected_offset = (30 * 16000 / 16000) - 5
        self.assertAlmostEqual(self.client.timestamp_offset, expected_offset, places=1)

    def test_no_clip_when_short(self):
        self.client.frames_np = np.zeros(10 * 16000, dtype=np.float32)
        self.client.timestamp_offset = 0.0
        self.client.frames_offset = 0.0
        self.client.clip_audio_if_no_valid_segment()
        self.assertAlmostEqual(self.client.timestamp_offset, 0.0)


class TestPrepareSegments(unittest.TestCase):
    def setUp(self):
        self.ws = MagicMock()
        self.client = ConcreteServeClient(
            client_uid="test", websocket=self.ws, send_last_n_segments=3
        )

    def test_empty_transcript_no_last(self):
        segments = self.client.prepare_segments()
        self.assertEqual(segments, [])

    def test_empty_transcript_with_last(self):
        last = {"start": "0.000", "end": "1.000", "text": "hello", "completed": False}
        segments = self.client.prepare_segments(last_segment=last)
        self.assertEqual(len(segments), 1)
        self.assertEqual(segments[0]["text"], "hello")

    def test_fewer_than_n_segments(self):
        self.client.transcript = [
            {"start": "0.000", "end": "1.000", "text": "a", "completed": True},
            {"start": "1.000", "end": "2.000", "text": "b", "completed": True},
        ]
        segments = self.client.prepare_segments()
        self.assertEqual(len(segments), 2)

    def test_more_than_n_segments_truncated(self):
        self.client.transcript = [
            {"start": f"{i}.000", "end": f"{i+1}.000", "text": f"seg{i}", "completed": True}
            for i in range(10)
        ]
        segments = self.client.prepare_segments()
        self.assertEqual(len(segments), 3)
        self.assertEqual(segments[0]["text"], "seg7")

    def test_last_segment_appended(self):
        self.client.transcript = [
            {"start": "0.000", "end": "1.000", "text": "a", "completed": True},
        ]
        last = {"start": "1.000", "end": "2.000", "text": "in progress", "completed": False}
        segments = self.client.prepare_segments(last_segment=last)
        self.assertEqual(len(segments), 2)
        self.assertEqual(segments[-1]["text"], "in progress")


class TestFormatSegment(unittest.TestCase):
    def setUp(self):
        self.ws = MagicMock()
        self.client = ConcreteServeClient(client_uid="test", websocket=self.ws)

    def test_format(self):
        seg = self.client.format_segment(1.234, 5.678, "hello world", completed=True)
        self.assertEqual(seg["start"], "1.234")
        self.assertEqual(seg["end"], "5.678")
        self.assertEqual(seg["text"], "hello world")
        self.assertTrue(seg["completed"])

    def test_format_not_completed(self):
        seg = self.client.format_segment(0.0, 1.0, "text")
        self.assertFalse(seg["completed"])


class TestSendTranscriptionToClient(unittest.TestCase):
    def setUp(self):
        self.ws = MagicMock()
        self.client = ConcreteServeClient(client_uid="test-uid", websocket=self.ws)

    def test_sends_json(self):
        segments = [{"start": "0.000", "end": "1.000", "text": "hi", "completed": True}]
        self.client.send_transcription_to_client(segments)
        self.ws.send.assert_called_once()
        sent = json.loads(self.ws.send.call_args[0][0])
        self.assertEqual(sent["uid"], "test-uid")
        self.assertEqual(len(sent["segments"]), 1)

    def test_send_failure_logged_not_raised(self):
        self.ws.send.side_effect = ConnectionError("broken pipe")
        # should not raise
        self.client.send_transcription_to_client([])


class TestDisconnect(unittest.TestCase):
    def test_sends_disconnect_message(self):
        ws = MagicMock()
        client = ConcreteServeClient(client_uid="uid1", websocket=ws)
        client.disconnect()
        sent = json.loads(ws.send.call_args[0][0])
        self.assertEqual(sent["uid"], "uid1")
        self.assertEqual(sent["message"], "DISCONNECT")


class TestCleanup(unittest.TestCase):
    def test_sets_exit_flag(self):
        ws = MagicMock()
        client = ConcreteServeClient(client_uid="uid1", websocket=ws)
        self.assertFalse(client.exit)
        client.cleanup()
        self.assertTrue(client.exit)


def _supports_thread_time():
    thread_time = getattr(time, "thread_time", None)
    if thread_time is None:
        return False
    try:
        thread_time()
    except NotImplementedError:
        return False
    return True

class TestSpeechToTextWaitingBehavior(unittest.TestCase):
    """Tests the first-frame wait behavior in speech_to_text()."""

    def setUp(self):
        self.ws = MagicMock()
        self.client = ConcreteServeClient(client_uid="test", websocket=self.ws)
        self.client.frames_ready = WaitTrackingEvent()
        self.transcribe_called = threading.Event()
        self.thread_started = threading.Event()
        self.cpu_used = None
        self.thread = None

    def tearDown(self):
        if self.thread is not None and self.thread.is_alive():
            self.client.exit = True
            # release wait() directly so a broken cleanup() cannot hang the test process
            self.client.frames_ready.set()
            self.thread.join(timeout=1.0)

    def _start_speech_thread(self, target=None):
        self.thread = threading.Thread(target=target or self.client.speech_to_text)
        self.thread.start()
        return self.thread

    def _join_speech_thread(self):
        self.thread.join(timeout=1.0)
        return not self.thread.is_alive()

    def _transcribe_once(self, input_sample):
        # mark the first processing step after wait and stop the loop
        self.transcribe_called.set()
        self.client.exit = True
        return []

    def _measure_waiting_cpu(self):
        # measure CPU consumed by speech_to_text loop while it waits for the first frame
        self.thread_started.set()
        start_cpu = time.thread_time()
        self.client.speech_to_text()
        self.cpu_used = time.thread_time() - start_cpu

    def test_waits_for_first_frame_before_transcribing(self):
        self.client.transcribe_audio = MagicMock(side_effect=self._transcribe_once)
        self._start_speech_thread()
        self.assertTrue(self.client.frames_ready.wait_started.wait(timeout=1.0))
        self.assertFalse(self.transcribe_called.is_set())

        self.client.add_frames(np.zeros(self.client.RATE, dtype=np.float32))

        self.assertTrue(self.transcribe_called.wait(timeout=1.0))
        self.assertTrue(self._join_speech_thread())

    def test_cleanup_unblocks_waiting_thread_without_audio(self):
        self.client.transcribe_audio = MagicMock()
        self._start_speech_thread()
        self.assertTrue(self.client.frames_ready.wait_started.wait(timeout=1.0))

        self.client.cleanup()

        self.assertTrue(self._join_speech_thread())
        self.assertTrue(self.client.exit)
        self.client.transcribe_audio.assert_not_called()

    def test_reset_while_waiting_for_first_frame_is_applied(self):
        self.client.transcribe_audio = MagicMock(side_effect=self._transcribe_once)
        self._start_speech_thread()
        self.assertTrue(self.client.frames_ready.wait_started.wait(timeout=1.0))

        # A reset requested while idle parks the next audio frame; the first
        # frame wait must re-check the reset flag, apply it, and transcribe the
        # parked audio instead of waiting forever.
        self.client.request_transcript_reset()
        self.client.add_frames(np.zeros(self.client.RATE, dtype=np.float32))

        self.assertTrue(self.transcribe_called.wait(timeout=1.0))
        self.assertTrue(self._join_speech_thread())

    def test_second_reset_while_idle_still_transcribes_next_audio(self):
        self.client.transcribe_audio = MagicMock(side_effect=self._transcribe_once)
        self._start_speech_thread()
        self.assertTrue(self.client.frames_ready.wait_started.wait(timeout=1.0))

        # Two resets in a row with no audio between them: each parks the
        # following audio, so the first-frame wait must keep re-checking the
        # reset flag, apply both, and transcribe the audio of the second.
        self.client.request_transcript_reset()
        self.client.request_transcript_reset()
        self.client.add_frames(np.zeros(self.client.RATE, dtype=np.float32))

        self.assertTrue(self.transcribe_called.wait(timeout=1.0))
        self.assertTrue(self._join_speech_thread())

    def test_exit_flag_unblocks_waiting_thread_without_signal(self):
        self.client.transcribe_audio = MagicMock()
        self._start_speech_thread()
        self.assertTrue(self.client.frames_ready.wait_started.wait(timeout=1.0))

        self.client.exit = True

        self.assertTrue(self._join_speech_thread())
        self.client.transcribe_audio.assert_not_called()

    @unittest.skipUnless(_supports_thread_time(), "time.thread_time() not supported")
    def test_waiting_for_first_frame_uses_negligible_thread_cpu(self):
        self._start_speech_thread(target=self._measure_waiting_cpu)
        self.assertTrue(self.thread_started.wait(timeout=1.0))

        time.sleep(0.25)
        self.client.cleanup()

        self.assertTrue(self._join_speech_thread())
        self.assertIsNotNone(self.cpu_used)
        self.assertLess(self.cpu_used, 0.1)


class TestTrimTranscript(unittest.TestCase):
    def setUp(self):
        self.ws = MagicMock()
        self.client = ConcreteServeClient(client_uid="test", websocket=self.ws)

    def test_transcript_trimmed_when_over_max(self):
        self.client.transcript = [
            {"start": f"{i}.000", "end": f"{i+1}.000", "text": f"seg{i}", "completed": True}
            for i in range(self.client.MAX_TRANSCRIPT_LENGTH + 100)
        ]
        self.client._trim_transcript()
        self.assertEqual(len(self.client.transcript), self.client.MAX_TRANSCRIPT_LENGTH)
        self.assertEqual(self.client.transcript[0]["text"], "seg100")

    def test_transcript_not_trimmed_when_under_max(self):
        self.client.transcript = [
            {"start": "0.000", "end": "1.000", "text": "a", "completed": True}
        ]
        self.client._trim_transcript()
        self.assertEqual(len(self.client.transcript), 1)

    def test_text_list_trimmed(self):
        self.client.text = ["word"] * (self.client.MAX_TRANSCRIPT_LENGTH + 50)
        self.client._trim_transcript()
        self.assertEqual(len(self.client.text), self.client.MAX_TRANSCRIPT_LENGTH)


class TestUpdateSegments(unittest.TestCase):
    """Tests for the core update_segments() logic."""

    def setUp(self):
        self.ws = MagicMock()
        self.client = ConcreteServeClient(
            client_uid="test",
            websocket=self.ws,
            no_speech_thresh=0.45,
            same_output_threshold=3,
        )
        self.client.frames_np = np.zeros(16000 * 5, dtype=np.float32)

    def _make_segment(self, start, end, text, no_speech_prob=0.0, avg_logprob=-0.2):
        seg = MagicMock()
        seg.start = start
        seg.end = end
        seg.text = text
        seg.no_speech_prob = no_speech_prob
        seg.avg_logprob = avg_logprob
        return seg

    def test_single_segment_becomes_last(self):
        segs = [self._make_segment(0.0, 1.0, " hello")]
        last = self.client.update_segments(segs, duration=2.0)
        self.assertIsNotNone(last)
        self.assertIn("hello", last["text"])
        self.assertFalse(last["completed"])
        self.assertEqual(len(self.client.transcript), 0)

    def test_multiple_segments_completes_all_but_last(self):
        segs = [
            self._make_segment(0.0, 1.0, " first"),
            self._make_segment(1.0, 2.0, " second"),
        ]
        last = self.client.update_segments(segs, duration=3.0)
        self.assertEqual(len(self.client.transcript), 1)
        self.assertTrue(self.client.transcript[0]["completed"])
        self.assertIn("first", self.client.transcript[0]["text"])
        self.assertIsNotNone(last)
        self.assertIn("second", last["text"])

    def test_completed_segment_is_post_processed_before_it_is_stored_and_translated(self):
        self.client.translation_queue = queue.Queue()
        self.client.segment_post_processor = lambda segment: {
            **segment, "text": segment["text"].replace("123-45-6789", "[SSN]")
        }
        segs = [
            self._make_segment(0.0, 1.0, " my number is 123-45-6789"),
            self._make_segment(1.0, 2.0, " thanks"),
        ]
        self.client.update_segments(segs, duration=3.0)
        self.assertEqual(self.client.transcript[0]["text"], " my number is [SSN]")
        self.assertEqual(self.client.translation_queue.get_nowait()["text"], " my number is [SSN]")

    def test_pending_segment_is_post_processed_once_when_it_completes(self):
        def add_exclamation(segment):
            segment["text"] += "!"
            return segment

        self.client.segment_post_processor = add_exclamation
        last = self.client.update_segments([self._make_segment(0.0, 1.0, " hello")], duration=2.0)
        self.client.send_transcription_to_client(self.client.prepare_segments(last))
        self.client.complete_pending_segment()
        self.assertEqual(self.client.transcript[0]["text"], " hello!")

    def test_completed_segment_is_dropped_when_post_processor_fails(self):
        def fail(segment):
            raise RuntimeError("plugin broke")

        self.client.translation_queue = queue.Queue()
        self.client.segment_post_processor = fail
        segs = [
            self._make_segment(0.0, 1.0, " my number is 123-45-6789"),
            self._make_segment(1.0, 2.0, " thanks"),
        ]
        with self.assertLogs(level="ERROR"):
            self.client.update_segments(segs, duration=3.0)
        self.assertEqual(self.client.transcript, [])
        self.assertTrue(self.client.translation_queue.empty())

    def test_high_no_speech_prob_skipped(self):
        segs = [
            self._make_segment(0.0, 1.0, " noise", no_speech_prob=0.9),
            self._make_segment(1.0, 2.0, " also noise", no_speech_prob=0.9),
        ]
        last = self.client.update_segments(segs, duration=3.0)
        self.assertEqual(len(self.client.transcript), 0)
        self.assertIsNone(last)

    def test_low_avg_logprob_kept_by_default(self):
        segs = [
            self._make_segment(0.0, 1.0, " Thanks for watching!", avg_logprob=-1.2),
            self._make_segment(1.0, 2.0, " Thank you.", avg_logprob=-1.2),
        ]
        last = self.client.update_segments(segs, duration=3.0)
        self.assertEqual(len(self.client.transcript), 1)
        self.assertIsNotNone(last)

    def test_low_avg_logprob_skipped_with_threshold(self):
        # large-v3-turbo gives no_speech_prob ~0 on noise, so only avg_logprob can catch it
        self.client.avg_logprob_thresh = -0.8
        segs = [
            self._make_segment(0.0, 1.0, " Thanks for watching!", avg_logprob=-0.95),
            self._make_segment(1.0, 2.0, " Thank you.", avg_logprob=-0.85),
        ]
        last = self.client.update_segments(segs, duration=3.0)
        self.assertEqual(len(self.client.transcript), 0)
        self.assertIsNone(last)

    def test_avg_logprob_threshold_keeps_confident_segments(self):
        self.client.avg_logprob_thresh = -0.8
        segs = [
            self._make_segment(0.0, 1.0, " Thank you.", avg_logprob=-0.95),
            self._make_segment(1.0, 2.0, " first words", avg_logprob=-0.3),
            self._make_segment(2.0, 3.0, " still talking", avg_logprob=-0.5),
        ]
        last = self.client.update_segments(segs, duration=4.0)
        self.assertEqual([s["text"] for s in self.client.transcript], [" first words"])
        self.assertEqual(last["text"], " still talking")

    def test_avg_logprob_threshold_ignores_segments_without_scores(self):
        # backends whose segments carry no avg_logprob are never filtered by it
        self.client.avg_logprob_thresh = -0.8
        seg = type("Segment", (), {"start": 0.0, "end": 1.0, "text": " hello"})()
        last = self.client.update_segments([seg], duration=2.0)
        self.assertIsNotNone(last)

    def test_segment_with_start_gte_end_skipped(self):
        segs = [
            self._make_segment(1.0, 0.5, " backwards"),
            self._make_segment(1.5, 2.0, " normal"),
        ]
        last = self.client.update_segments(segs, duration=3.0)
        self.assertEqual(len(self.client.transcript), 0)
        self.assertIsNotNone(last)

    def test_repeated_output_triggers_completion(self):
        seg = self._make_segment(0.0, 1.0, " repeated")
        for _ in range(self.client.same_output_threshold + 2):
            last = self.client.update_segments([seg], duration=2.0)
        # after enough repeats, should be added to transcript
        self.assertTrue(len(self.client.transcript) >= 1)

    def test_repeated_output_commits_with_a_post_processor_that_takes_the_lock(self):
        def take_lock(segment):
            with self.client.lock:
                return segment

        self.client.segment_post_processor = take_lock
        seg = self._make_segment(0.0, 1.0, " repeated")

        def repeat():
            for _ in range(self.client.same_output_threshold + 2):
                self.client.update_segments([seg], duration=2.0)

        worker = threading.Thread(target=repeat, daemon=True)
        worker.start()
        worker.join(timeout=5)
        self.assertFalse(worker.is_alive())
        self.assertEqual(self.client.transcript[0]["text"], " repeated")

    def _enable_diarization(self):
        # ramp audio, so the slice handed to the diarizer shows which stream times it covers
        self.client.frames_np = np.arange(16000 * 20, dtype=np.float32)
        self.client.frames_offset = 5.0
        self.client.timestamp_offset = 10.0
        self.client.diarization = MagicMock()
        self.client.diarization.identify_speaker.return_value = "SPEAKER_00"

    def _assert_diarized_between(self, start, end):
        audio = self.client.diarization.identify_speaker.call_args[0][0]
        frames_offset = self.client.frames_offset
        self.assertEqual(audio[0], (start - frames_offset) * 16000)
        self.assertEqual(len(audio), (end - start) * 16000)

    def test_repeated_output_keeps_the_segment_start(self):
        self.client.timestamp_offset = 10.0
        seg = self._make_segment(3.0, 5.0, " repeated")
        for _ in range(self.client.same_output_threshold + 2):
            self.client.update_segments([seg], duration=6.0)
        self.assertEqual(self.client.transcript[0]["start"], "13.000")
        self.assertEqual(self.client.transcript[0]["end"], "15.000")

    def test_repeated_output_gets_a_speaker(self):
        self._enable_diarization()
        seg = self._make_segment(3.0, 5.0, " repeated")
        for _ in range(self.client.same_output_threshold + 2):
            self.client.update_segments([seg], duration=6.0)
        self.assertEqual(self.client.transcript[0]["speaker"], "SPEAKER_00")
        self._assert_diarized_between(13.0, 15.0)

    def test_repeated_output_diarizes_the_completed_bounds(self):
        self._enable_diarization()
        # the end is taken from the first repeat, later repeats can reach further
        for end in [5.0] * 2 + [8.0] * self.client.same_output_threshold:
            self.client.update_segments([self._make_segment(3.0, end, " repeated")], duration=9.0)
        self.assertEqual(self.client.transcript[0]["start"], "13.000")
        self.assertEqual(self.client.transcript[0]["end"], "15.000")
        self._assert_diarized_between(13.0, 15.0)

    def test_repeats_restart_when_the_segment_moves_past_the_first_end(self):
        self.client.timestamp_offset = 10.0
        for _ in range(2):
            self.client.update_segments([self._make_segment(3.0, 5.0, " repeated")], duration=9.0)
        for _ in range(self.client.same_output_threshold + 2):
            self.client.update_segments([self._make_segment(6.0, 8.0, " repeated")], duration=9.0)
        self.assertEqual(len(self.client.transcript), 1)
        self.assertEqual(self.client.transcript[0]["start"], "16.000")
        self.assertEqual(self.client.transcript[0]["end"], "18.000")
        self.assertEqual(self.client.timestamp_offset, 18.0)

    def test_repeated_output_starting_after_the_audio_is_not_stored(self):
        self.client.timestamp_offset = 10.0
        for _ in range(self.client.same_output_threshold + 2):
            self.client.update_segments([self._make_segment(6.0, 8.0, " repeated")], duration=5.0)
        self.assertEqual(self.client.transcript, [])
        self.assertEqual(self.client.timestamp_offset, 15.0)

    def test_completed_pending_segment_gets_a_speaker(self):
        self._enable_diarization()
        self.client.update_segments([self._make_segment(3.0, 5.0, " pending")], duration=6.0)
        self.client.diarization.identify_speaker.assert_not_called()
        self.client.complete_pending_segment()
        self.assertEqual(self.client.transcript[0]["start"], "13.000")
        self.assertEqual(self.client.transcript[0]["speaker"], "SPEAKER_00")
        self._assert_diarized_between(13.0, 15.0)

    def test_completed_segment_diarizes_its_own_audio(self):
        self._enable_diarization()
        segs = [
            self._make_segment(3.0, 5.0, " first"),
            self._make_segment(5.0, 6.0, " second"),
        ]
        self.client.update_segments(segs, duration=6.0)
        self.assertEqual(self.client.transcript[0]["speaker"], "SPEAKER_00")
        self._assert_diarized_between(13.0, 15.0)

    def test_translation_queue_receives_completed(self):
        q = queue.Queue()
        self.client.translation_queue = q
        segs = [
            self._make_segment(0.0, 1.0, " first"),
            self._make_segment(1.0, 2.0, " second"),
        ]
        self.client.update_segments(segs, duration=3.0)
        self.assertFalse(q.empty())
        item = q.get_nowait()
        self.assertIn("first", item["text"])

    def test_timestamp_offset_advances(self):
        segs = [
            self._make_segment(0.0, 1.0, " first"),
            self._make_segment(1.0, 2.0, " second"),
        ]
        self.client.update_segments(segs, duration=3.0)
        self.assertGreater(self.client.timestamp_offset, 0.0)


class TestFinishStream(unittest.TestCase):
    class ScriptedServeClient(ConcreteServeClient):
        def __init__(self, results, **kwargs):
            super().__init__(**kwargs)
            self.results = results

        def transcribe_audio(self, input_sample):
            return self.results.pop(0) if len(self.results) > 1 else self.results[0]

        def handle_transcription_output(self, result, duration):
            last_segment = self.update_segments(result, duration)
            self.send_transcription_to_client(self.prepare_segments(last_segment))

    @staticmethod
    def _segment(start, end, text):
        return MagicMock(start=start, end=end, text=text, no_speech_prob=0.0)

    def test_pending_last_segment_is_completed_and_sent(self):
        results = [
            [self._segment(0.0, 1.0, " first"), self._segment(1.0, 2.0, " second")],
            [self._segment(0.0, 1.0, " second")],
        ]
        ws = MagicMock()
        client = self.ScriptedServeClient(
            results, client_uid="uid", websocket=ws, same_output_threshold=1000
        )
        client.add_frames(np.zeros(16000 * 3, dtype=np.float32))
        client.trans_thread = threading.Thread(target=client.speech_to_text, daemon=True)
        client.trans_thread.start()
        self.addCleanup(setattr, client, "exit", True)
        deadline = time.time() + 5
        while not client.transcript and time.time() < deadline:
            time.sleep(0.01)

        client.finish_stream()

        self.assertEqual([s["text"] for s in client.transcript], [" first", " second"])
        last_message = json.loads(ws.send.call_args[0][0])
        self.assertEqual(
            [(s["text"], s["completed"]) for s in last_message["segments"]],
            [(" first", True), (" second", True)],
        )

    def _finish_without_worker(self, client):
        client.trans_thread = threading.Thread(target=lambda: None)
        client.trans_thread.start()
        client.finish_stream()

    def test_final_audio_shorter_than_one_second_is_completed(self):
        client = self.ScriptedServeClient(
            [[self._segment(0.0, 0.5, " yes")]], client_uid="uid", websocket=MagicMock()
        )
        client.add_frames(np.zeros(8000, dtype=np.float32))

        self._finish_without_worker(client)

        self.assertEqual([s["text"] for s in client.transcript], [" yes"])

    def test_pending_reset_is_applied_before_final_pass(self):
        transcribed_lengths = []

        def transcribe(input_sample):
            transcribed_lengths.append(len(input_sample))
            return [self._segment(0.0, 1.0, " after reset")]

        ws = MagicMock()
        client = self.ScriptedServeClient([], client_uid="uid", websocket=ws)
        client.transcribe_audio = transcribe
        client.add_frames(np.zeros(16000 * 3, dtype=np.float32))
        client.request_transcript_reset()
        client.add_frames(np.zeros(16000, dtype=np.float32))

        self._finish_without_worker(client)

        self.assertEqual(transcribed_lengths, [16000])
        self.assertEqual([s["text"] for s in client.transcript], [" after reset"])
        sent_messages = [json.loads(c[0][0]).get("message") for c in ws.send.call_args_list]
        self.assertIn(client.TRANSCRIPT_RESET, sent_messages)

    def test_pending_segment_is_completed_when_vad_finds_no_speech(self):
        results = [
            [self._segment(0.0, 1.0, " first"), self._segment(1.0, 2.0, " second")],
            None,
        ]
        ws = MagicMock()
        client = self.ScriptedServeClient(results, client_uid="uid", websocket=ws)
        client.add_frames(np.zeros(16000 * 3, dtype=np.float32))
        client.trans_thread = threading.Thread(target=client.speech_to_text, daemon=True)
        client.trans_thread.start()
        self.addCleanup(setattr, client, "exit", True)
        deadline = time.time() + 5
        while len(client.transcript) < 2 and time.time() < deadline:
            time.sleep(0.01)
        client.exit = True
        client.frames_ready.set()
        client.trans_thread.join(timeout=5)

        self.assertEqual([s["text"] for s in client.transcript], [" first", " second"])
        last_message = json.loads(ws.send.call_args[0][0])
        self.assertEqual(
            [(s["text"], s["completed"]) for s in last_message["segments"]],
            [(" first", True), (" second", True)],
        )

    def test_pending_segment_is_completed_when_final_pass_finds_no_speech(self):
        ws = MagicMock()
        client = self.ScriptedServeClient([None], client_uid="uid", websocket=ws)
        client.add_frames(np.zeros(16000 * 3, dtype=np.float32))
        client.handle_transcription_output(
            [self._segment(0.0, 1.0, " first"), self._segment(1.0, 2.0, " second")], 3.0
        )

        self._finish_without_worker(client)

        self.assertEqual([s["text"] for s in client.transcript], [" first", " second"])
        last_message = json.loads(ws.send.call_args[0][0])
        self.assertEqual(
            [(s["text"], s["completed"]) for s in last_message["segments"]],
            [(" first", True), (" second", True)],
        )

    def test_pending_segment_is_completed_when_final_pass_is_above_no_speech_thresh(self):
        ws = MagicMock()
        silent_segment = MagicMock(start=0.0, end=1.0, text=" um", no_speech_prob=0.9)
        client = self.ScriptedServeClient([[silent_segment]], client_uid="uid", websocket=ws)
        client.add_frames(np.zeros(16000 * 3, dtype=np.float32))
        client.handle_transcription_output(
            [self._segment(0.0, 1.0, " first"), self._segment(1.0, 2.0, " second")], 3.0
        )

        self._finish_without_worker(client)

        self.assertEqual([s["text"] for s in client.transcript], [" first", " second"])
        last_message = json.loads(ws.send.call_args[0][0])
        self.assertEqual(
            [(s["text"], s["completed"]) for s in last_message["segments"]],
            [(" first", True), (" second", True)],
        )

    def test_pending_segment_is_completed_when_final_pass_times_out(self):
        ws = MagicMock()
        client = self.ScriptedServeClient([None], client_uid="uid", websocket=ws)
        client.add_frames(np.zeros(16000 * 3, dtype=np.float32))
        client.handle_transcription_output(
            [self._segment(0.0, 1.0, " first"), self._segment(1.0, 2.0, " second")], 3.0
        )
        client.transcribe_audio = MagicMock(side_effect=TimeoutError("batch inference gave no result"))

        with self.assertRaises(TimeoutError):
            self._finish_without_worker(client)

        self.assertEqual([s["text"] for s in client.transcript], [" first", " second"])
        last_message = json.loads(ws.send.call_args[0][0])
        self.assertEqual(
            [(s["text"], s["completed"]) for s in last_message["segments"]],
            [(" first", True), (" second", True)],
        )

    def test_pending_segment_past_end_of_audio_is_not_added(self):
        ws = MagicMock()
        translation_queue = queue.Queue()
        client = self.ScriptedServeClient(
            [None], client_uid="uid", websocket=ws, translation_queue=translation_queue
        )
        client.add_frames(np.zeros(16000 * 3, dtype=np.float32))
        client.handle_transcription_output(
            [self._segment(0.0, 1.0, " first"), self._segment(3.0, 3.5, " tail")], 3.0
        )

        self._finish_without_worker(client)

        self.assertEqual([s["text"] for s in client.transcript], [" first"])
        self.assertEqual(translation_queue.qsize(), 1)
        last_message = json.loads(ws.send.call_args[0][0])
        self.assertEqual(
            [(s["text"], s["completed"]) for s in last_message["segments"]],
            [(" first", True)],
        )

    def test_only_pending_segment_past_end_of_audio_sends_no_empty_message(self):
        ws = MagicMock()
        client = self.ScriptedServeClient([None], client_uid="uid", websocket=ws)
        client.add_frames(np.zeros(16000 * 3, dtype=np.float32))
        client.handle_transcription_output([self._segment(3.0, 3.5, " tail")], 3.0)

        self._finish_without_worker(client)

        self.assertEqual(client.transcript, [])
        sent_segments = [json.loads(call[0][0])["segments"] for call in ws.send.call_args_list]
        self.assertNotIn([], sent_segments)

    def test_stream_without_audio_sends_nothing(self):
        ws = MagicMock()
        client = self.ScriptedServeClient([[]], client_uid="uid", websocket=ws)
        client.trans_thread = threading.Thread(target=client.speech_to_text, daemon=True)
        client.trans_thread.start()
        self.addCleanup(setattr, client, "exit", True)

        client.finish_stream()

        self.assertFalse(client.trans_thread.is_alive())
        ws.send.assert_not_called()


class TestGetSegmentHelpers(unittest.TestCase):
    def setUp(self):
        self.ws = MagicMock()
        self.client = ConcreteServeClient(client_uid="test", websocket=self.ws)

    def test_get_segment_no_speech_prob_attr(self):
        seg = MagicMock()
        seg.no_speech_prob = 0.3
        self.assertAlmostEqual(self.client.get_segment_no_speech_prob(seg), 0.3)

    def test_get_segment_no_speech_prob_fallback(self):
        seg = MagicMock(spec=[])  # no attributes
        self.assertEqual(self.client.get_segment_no_speech_prob(seg), 0)

    def test_get_segment_start_uses_start(self):
        seg = MagicMock()
        seg.start = 1.5
        self.assertAlmostEqual(self.client.get_segment_start(seg), 1.5)

    def test_get_segment_end_uses_end(self):
        seg = MagicMock()
        seg.end = 3.0
        self.assertAlmostEqual(self.client.get_segment_end(seg), 3.0)

    def test_get_segment_start_fallback_to_start_ts(self):
        seg = MagicMock(spec=["start_ts"])
        seg.start_ts = 2.0
        self.assertAlmostEqual(self.client.get_segment_start(seg), 2.0)


class TestWordTimestamps(unittest.TestCase):
    """Tests for word-level timestamp extraction."""

    def _make_client(self, word_timestamps=False):
        ws = MagicMock()
        return ConcreteServeClient(
            client_uid="wt-uid", websocket=ws, word_timestamps=word_timestamps
        )

    def _make_word(self, word, start, end, prob):
        w = MagicMock()
        w.word = word
        w.start = start
        w.end = end
        w.probability = prob
        return w

    def _make_segment(self, text, start, end, no_speech_prob=0.0, words=None):
        seg = MagicMock()
        seg.text = text
        seg.start = start
        seg.end = end
        seg.no_speech_prob = no_speech_prob
        seg.words = words
        return seg

    def test_word_timestamps_disabled_by_default(self):
        client = self._make_client()
        self.assertFalse(client.word_timestamps)

    def test_word_timestamps_enabled(self):
        client = self._make_client(word_timestamps=True)
        self.assertTrue(client.word_timestamps)

    def test_extract_words_when_disabled(self):
        client = self._make_client(word_timestamps=False)
        seg = self._make_segment("hello", 0.0, 1.0, words=[self._make_word("hello", 0.0, 0.5, 0.99)])
        result = client._extract_words(seg, 0.0)
        self.assertIsNone(result)

    def test_extract_words_when_enabled(self):
        client = self._make_client(word_timestamps=True)
        words = [
            self._make_word("hello", 0.0, 0.3, 0.95),
            self._make_word("world", 0.4, 0.8, 0.88),
        ]
        seg = self._make_segment("hello world", 0.0, 1.0, words=words)
        result = client._extract_words(seg, 10.0)
        self.assertEqual(len(result), 2)
        self.assertEqual(result[0]["word"], "hello")
        self.assertEqual(result[0]["start"], "10.000")
        self.assertEqual(result[0]["end"], "10.300")
        self.assertEqual(result[0]["probability"], 0.95)
        self.assertEqual(result[1]["word"], "world")
        self.assertEqual(result[1]["start"], "10.400")

    def test_extract_words_no_words_on_segment(self):
        client = self._make_client(word_timestamps=True)
        seg = self._make_segment("hello", 0.0, 1.0, words=None)
        result = client._extract_words(seg, 0.0)
        self.assertIsNone(result)

    def test_format_segment_without_words(self):
        client = self._make_client()
        seg = client.format_segment(0.0, 1.0, "hello")
        self.assertNotIn("words", seg)

    def test_format_segment_with_words(self):
        client = self._make_client(word_timestamps=True)
        words = [{"word": "hello", "start": "0.000", "end": "0.500", "probability": 0.95}]
        seg = client.format_segment(0.0, 1.0, "hello", words=words)
        self.assertIn("words", seg)
        self.assertEqual(len(seg["words"]), 1)
        self.assertEqual(seg["words"][0]["word"], "hello")

    def test_update_segments_includes_words(self):
        client = self._make_client(word_timestamps=True)
        words1 = [self._make_word("hello", 0.0, 0.5, 0.9)]
        words2 = [self._make_word("world", 0.6, 1.0, 0.85)]
        segments = [
            self._make_segment(" hello", 0.0, 0.5, words=words1),
            self._make_segment(" world", 0.6, 1.0, words=words2),
        ]
        last = client.update_segments(segments, 2.0)
        # First segment should be completed (in transcript) with words
        self.assertTrue(len(client.transcript) > 0)
        self.assertIn("words", client.transcript[-1])
        # Last segment should be in-progress with words
        self.assertIsNotNone(last)
        self.assertIn("words", last)

    def test_update_segments_keeps_whole_last_segment_pending(self):
        client = self._make_client(word_timestamps=True)
        words = [
            self._make_word(" hello", 0.0, 0.5, 0.9),
            self._make_word(" world", 0.6, 1.0, 0.85),
        ]
        segment = self._make_segment(" hello world", 0.0, 1.0, words=words)

        last = client.update_segments([segment], 2.0)

        self.assertEqual(client.transcript, [])
        self.assertEqual(client.timestamp_offset, 0.0)
        self.assertEqual(last["text"], " hello world")
        self.assertEqual(len(last["words"]), 2)

    def test_repeated_output_completes_with_words(self):
        client = ConcreteServeClient(
            client_uid="wt-uid", websocket=MagicMock(), word_timestamps=True, same_output_threshold=1
        )
        words = [
            self._make_word(" hello", 0.0, 0.5, 0.9),
            self._make_word(" world", 0.6, 1.0, 0.85),
        ]
        segment = self._make_segment(" hello world", 0.0, 1.0, words=words)

        for _ in range(client.same_output_threshold + 2):
            client.update_segments([segment], 2.0)

        self.assertEqual(client.transcript[-1]["text"], " hello world")
        self.assertEqual([word["word"] for word in client.transcript[-1]["words"]], [" hello", " world"])

    def test_update_segments_no_words_when_disabled(self):
        client = self._make_client(word_timestamps=False)
        words1 = [self._make_word("hello", 0.0, 0.5, 0.9)]
        words2 = [self._make_word("world", 0.6, 1.0, 0.85)]
        segments = [
            self._make_segment(" hello", 0.0, 0.5, words=words1),
            self._make_segment(" world", 0.6, 1.0, words=words2),
        ]
        last = client.update_segments(segments, 2.0)
        self.assertTrue(len(client.transcript) > 0)
        self.assertNotIn("words", client.transcript[-1])
        self.assertNotIn("words", last)


class TestFinalize(unittest.TestCase):
    def _client(self):
        client = ConcreteServeClient(client_uid="uid", websocket=MagicMock())
        client.transcript = [{"start": 0.0, "end": 1.0, "text": "hi"}]
        return client

    def test_no_finalizer_sends_nothing(self):
        client = self._client()
        client.finalize()
        client.websocket.send.assert_not_called()

    def test_finalizer_payload_is_sent_with_uid(self):
        client = self._client()
        client.transcript_finalizer = lambda transcript: {"paragraphs": ["hi"]}
        client.finalize()
        client.websocket.send.assert_called_once()
        sent = json.loads(client.websocket.send.call_args[0][0])
        self.assertEqual(sent["uid"], "uid")
        self.assertEqual(sent["paragraphs"], ["hi"])

    def test_finalizer_receives_transcript(self):
        seen = {}
        client = self._client()

        def finalizer(transcript):
            seen["t"] = transcript
            return None

        client.transcript_finalizer = finalizer
        client.finalize()
        self.assertEqual(seen["t"], client.transcript)
        client.websocket.send.assert_not_called()  # None -> nothing sent

    def test_finalizer_exception_is_swallowed(self):
        client = self._client()

        def boom(transcript):
            raise RuntimeError("nope")

        client.transcript_finalizer = boom
        client.finalize()  # must not raise
        client.websocket.send.assert_not_called()


if __name__ == "__main__":
    unittest.main()


class TestSendTranscriptionToClientDisconnect(unittest.TestCase):
    """A client that hangs up mid-send is a normal disconnect, not an error."""

    def setUp(self):
        self.ws = MagicMock()
        self.client = ConcreteServeClient(client_uid="test", websocket=self.ws)
        self.segments = [{"start": "0.0", "end": "1.0", "text": "hello", "completed": True}]

    def test_segments_reach_the_client(self):
        self.client.send_transcription_to_client(self.segments)
        sent = json.loads(self.ws.send.call_args[0][0])
        self.assertEqual(sent["uid"], "test")
        self.assertEqual(sent["segments"], self.segments)

    def test_only_partial_segments_are_post_processed_on_send(self):
        self.client.segment_post_processor = lambda segment: {**segment, "text": segment["text"].upper()}
        partial = {"start": "1.0", "end": "2.0", "text": "world", "completed": False}
        self.client.send_transcription_to_client(self.segments + [partial])
        sent = json.loads(self.ws.send.call_args[0][0])
        self.assertEqual([segment["text"] for segment in sent["segments"]], ["hello", "WORLD"])

    def test_nothing_is_sent_when_post_processor_fails(self):
        def fail(segment):
            raise RuntimeError("plugin broke")

        self.client.segment_post_processor = fail
        partial = {"start": "1.0", "end": "2.0", "text": "123-45-6789", "completed": False}
        with self.assertLogs(level="ERROR"):
            self.client.send_transcription_to_client(self.segments + [partial])
        self.ws.send.assert_not_called()

    def test_a_client_that_hung_up_is_not_logged_as_an_error(self):
        self.ws.send.side_effect = ConnectionClosed(None, None)
        with self.assertLogs(level="INFO") as captured:
            self.client.send_transcription_to_client(self.segments)
        self.assertFalse(any(line.startswith("ERROR") for line in captured.output))

    def test_a_real_send_failure_is_still_an_error(self):
        self.ws.send.side_effect = RuntimeError("socket exploded")
        with self.assertLogs(level="ERROR") as captured:
            self.client.send_transcription_to_client(self.segments)
        self.assertTrue(any("socket exploded" in line for line in captured.output))

class TestTranscriptReset(unittest.TestCase):
    """Tests for the client-requested transcript reset."""

    def _make_client(self, translation_queue=None):
        ws = MagicMock()
        client = ConcreteServeClient(
            client_uid="reset-uid",
            websocket=ws,
            translation_queue=translation_queue,
        )
        return client, ws

    def test_request_transcript_reset_sets_flag_only(self):
        client, ws = self._make_client()
        client.transcript = [{"text": "old"}]

        client.request_transcript_reset()

        self.assertTrue(client.reset_requested.is_set())
        # The receive thread must not clear anything itself.
        self.assertEqual(client.transcript, [{"text": "old"}])
        ws.send.assert_not_called()

    def test_apply_pending_reset_clears_state_and_acknowledges(self):
        q = queue.Queue()
        q.put({"text": "old"})
        client, ws = self._make_client(translation_queue=q)
        client.transcript = [{"text": "old"}]
        client.text = ["old"]
        client.current_out = "old"
        client.prev_out = "old"
        client.same_output_count = 2
        client.end_time_for_same_output = 1.0
        client.frames = b"abc"
        client.frames_np = np.zeros(100, dtype=np.float32)
        client.frames_offset = 4.0
        client.timestamp_offset = 5.0
        client.translation_client = MagicMock()
        client.translation_client.translated_segments = [{"text": "old translation"}]

        client.request_transcript_reset()
        applied = client.apply_pending_reset()

        self.assertTrue(applied)
        self.assertFalse(client.reset_requested.is_set())
        self.assertEqual(client.transcript, [])
        self.assertEqual(client.text, [])
        self.assertEqual(client.current_out, "")
        self.assertEqual(client.prev_out, "")
        self.assertEqual(client.same_output_count, 0)
        self.assertIsNone(client.end_time_for_same_output)
        self.assertEqual(client.frames, b"")
        self.assertIsNone(client.frames_np)
        self.assertEqual(client.frames_offset, 0.0)
        self.assertEqual(client.timestamp_offset, 0.0)
        self.assertTrue(q.empty())
        self.assertEqual(client.translation_client.translated_segments, [])
        client.translation_client.reset_requested.set.assert_called_once()
        ack = json.loads(ws.send.call_args[0][0])
        self.assertEqual(ack["uid"], "reset-uid")
        self.assertEqual(ack["message"], ServeClientBase.TRANSCRIPT_RESET)

    def test_apply_pending_reset_noop_without_request(self):
        client, ws = self._make_client()
        client.transcript = [{"text": "keep"}]

        self.assertFalse(client.apply_pending_reset())

        self.assertEqual(client.transcript, [{"text": "keep"}])
        ws.send.assert_not_called()

    def test_reset_transcript_survives_send_failure(self):
        client, ws = self._make_client()
        ws.send.side_effect = RuntimeError("socket closed")
        client.transcript = [{"text": "old"}]

        client.reset_transcript()

        self.assertEqual(client.transcript, [])

    def test_audio_arriving_after_reset_request_is_kept_for_the_new_transcript(self):
        client, ws = self._make_client()
        client.frames_np = np.zeros(100, dtype=np.float32)
        client.frames_offset = 2.0
        client.timestamp_offset = 3.0

        client.request_transcript_reset()
        new_audio = np.ones(5, dtype=np.float32)
        client.add_frames(new_audio)

        # The frames must not be dropped together with the old buffer.
        self.assertTrue(client.frames_ready.is_set())
        self.assertTrue(client.apply_pending_reset())
        self.assertIsNotNone(client.frames_np)
        self.assertTrue(np.array_equal(client.frames_np, new_audio))
        self.assertEqual(client.frames_offset, 0.0)
        self.assertEqual(client.timestamp_offset, 0.0)
        # Audio already arrived, so the transcription loop must wake up for it.
        self.assertTrue(client.frames_ready.is_set())

    def test_frames_arriving_while_reset_pending_are_concatenated(self):
        client, ws = self._make_client()
        client.request_transcript_reset()
        client.add_frames(np.ones(3, dtype=np.float32))
        client.add_frames(np.ones(4, dtype=np.float32) * 2)

        client.apply_pending_reset()

        self.assertIsNotNone(client.frames_np)
        self.assertEqual(client.frames_np.shape[0], 7)
        self.assertTrue(np.array_equal(
            client.frames_np[-4:], np.ones(4, dtype=np.float32) * 2))

    def test_reset_without_new_audio_clears_the_wake_up(self):
        client, ws = self._make_client()
        client.frames_ready.set()
        client.request_transcript_reset()

        client.apply_pending_reset()

        self.assertIsNone(client.frames_np)
        self.assertFalse(client.frames_ready.is_set())
