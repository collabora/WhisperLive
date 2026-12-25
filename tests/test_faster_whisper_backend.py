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


class TestModelNameLanguage(unittest.TestCase):
    """Only an English-only model name overrides the client's language."""

    def _language(self, model):
        with mock.patch.object(ServeClientFasterWhisper, "create_model"), \
                mock.patch.object(ServeClientFasterWhisper, "speech_to_text"):
            client = ServeClientFasterWhisper(mock.MagicMock(), model=model, language="de")
        client.trans_thread.join()
        return client.language

    def test_name_that_only_ends_in_the_letters_en_keeps_client_language(self):
        for model in ("/models/whisper-small-children", "user/whisper-large-golden"):
            with self.subTest(model=model):
                self.assertEqual(self._language(model), "de")

    def test_english_only_names_force_english(self):
        for model in ("small.en", "Systran/faster-distil-whisper-medium.en", "user/whisper-tiny-en", "/models/base_en"):
            with self.subTest(model=model):
                self.assertEqual(self._language(model), "en")


if __name__ == "__main__":
    unittest.main()
