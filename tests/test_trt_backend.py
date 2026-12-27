import sys
import threading
import unittest
from unittest import mock

import numpy as np

# Import the base before sys.modules is patched, so it is not loaded twice.
from whisper_live.backend import base  # noqa: F401

# transcriber_tensorrt needs tensorrt_llm, which requirements/server.txt does not install.
with mock.patch.dict(sys.modules, {"whisper_live.transcriber.transcriber_tensorrt": mock.MagicMock()}):
    from whisper_live.backend.trt_backend import ServeClientTensorRT


class TestSingleModelLock(unittest.TestCase):
    """Clients sharing one model take turns on SINGLE_MODEL_LOCK."""

    def setUp(self):
        self.lock = threading.Lock()
        self.lock_states = []
        self.transcriber = mock.MagicMock()
        self.transcriber.log_mel_spectrogram.side_effect = self._record_lock_state(("mel", 1.0))
        self.transcriber.transcribe.side_effect = self._record_lock_state("")
        # Class-level state; mock.patch restores it after each test.
        for name, value in (
            ("SINGLE_MODEL", self.transcriber),
            ("SINGLE_MODEL_LOCK", self.lock),
        ):
            patcher = mock.patch.object(ServeClientTensorRT, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def _record_lock_state(self, result):
        def call(*args, **kwargs):
            self.lock_states.append(self.lock.locked())
            return result
        return call

    def _transcribe(self):
        client = ServeClientTensorRT.__new__(ServeClientTensorRT)
        client.language = "en"
        client.task = "transcribe"
        client.transcriber = self.transcriber
        client.transcribe_audio(np.zeros(16000, dtype=np.float32))

    def test_lock_released_when_a_step_raises(self):
        for step in ("log_mel_spectrogram", "transcribe"):
            with self.subTest(step=step):
                with mock.patch.object(self.transcriber, step, side_effect=RuntimeError("inference failed")):
                    # A fresh lock per step, so one failure cannot block the next.
                    with mock.patch.object(ServeClientTensorRT, "SINGLE_MODEL_LOCK", threading.Lock()) as lock:
                        with self.assertRaisesRegex(RuntimeError, "inference failed"):
                            self._transcribe()
                        self.assertFalse(lock.locked())

    def test_lock_held_during_both_steps(self):
        self._transcribe()
        self.assertEqual(self.lock_states, [True, True])
        self.assertFalse(self.lock.locked())

    def test_lock_not_used_without_single_model(self):
        with mock.patch.object(ServeClientTensorRT, "SINGLE_MODEL", None):
            self._transcribe()
        self.assertEqual(self.lock_states, [False, False])


class TestErrorBackoff(unittest.TestCase):
    def test_waits_after_a_failed_transcription(self):
        client = ServeClientTensorRT.__new__(ServeClientTensorRT)
        client.exit = False
        client.frames_np = np.zeros(16000, dtype=np.float32)
        client.apply_pending_reset = lambda: False
        client.clip_audio_if_no_valid_segment = lambda: None
        client.get_audio_chunk_for_processing = lambda: (client.frames_np, 1.0)
        sleeps_at_call = []

        def fail(_):
            sleeps_at_call.append(sleep.call_count)
            client.exit = len(sleeps_at_call) == 2
            raise RuntimeError("inference failed")

        client.transcribe_audio = fail
        with mock.patch("time.sleep") as sleep:
            client.speech_to_text()
        self.assertEqual(sleeps_at_call, [0, 1])
        sleep.assert_called_with(client.ERROR_BACKOFF_S)


if __name__ == "__main__":
    unittest.main()
