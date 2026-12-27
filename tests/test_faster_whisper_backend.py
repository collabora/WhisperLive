import threading
import unittest
from unittest import mock

import numpy as np

from whisper_live.backend.faster_whisper_backend import ServeClientFasterWhisper


class TestSingleModelLock(unittest.TestCase):
    """Clients sharing one model take turns on SINGLE_MODEL_LOCK."""

    def setUp(self):
        self.transcriber = mock.MagicMock()
        self.transcriber.transcribe.return_value = (["segment"], None)
        self.lock = threading.Lock()
        # Class-level state; mock.patch restores it after each test.
        for name, value in (
            ("SINGLE_MODEL", self.transcriber),
            ("SINGLE_MODEL_LOCK", self.lock),
            ("BATCH_WORKER", None),
        ):
            patcher = mock.patch.object(ServeClientFasterWhisper, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.audio = np.zeros(16000, dtype=np.float32)

    def _make_client(self):
        client = ServeClientFasterWhisper.__new__(ServeClientFasterWhisper)
        client.language = "en"
        client.task = "transcribe"
        client.initial_prompt = None
        client.use_vad = False
        client.vad_parameters = None
        client.word_timestamps = False
        client.hotwords = None
        client.client_uid = "uid"
        client.transcriber = self.transcriber
        return client

    def _lock_state_during_transcribe(self):
        states = []

        def transcribe(*args, **kwargs):
            states.append(self.lock.locked())
            return ["segment"], None

        self.transcriber.transcribe.side_effect = transcribe
        self._make_client().transcribe_audio(self.audio)
        return states

    def test_lock_released_when_transcribe_raises(self):
        self.transcriber.transcribe.side_effect = ValueError("bad language")
        with self.assertRaisesRegex(ValueError, "bad language"):
            self._make_client().transcribe_audio(self.audio)
        # Checked before the next call, which would block on a held lock.
        self.assertFalse(self.lock.locked())

        self.transcriber.transcribe.side_effect = None
        self.assertEqual(self._make_client().transcribe_audio(self.audio), ["segment"])

    def test_lock_held_during_transcribe(self):
        self.assertEqual(self._lock_state_during_transcribe(), [True])
        self.assertFalse(self.lock.locked())

    def test_lock_not_used_without_single_model(self):
        with mock.patch.object(ServeClientFasterWhisper, "SINGLE_MODEL", None):
            self.assertEqual(self._lock_state_during_transcribe(), [False])


if __name__ == "__main__":
    unittest.main()
