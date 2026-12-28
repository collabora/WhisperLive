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


class TestModelLanguage(unittest.TestCase):
    """The loaded model, not its name, decides whether the client's language is used."""

    def _client(self, name, multilingual, single_model=False):
        transcriber = mock.MagicMock()
        transcriber.model.is_multilingual = multilingual
        transcriber.transcribe.return_value = ([], None)

        def create_model(client, device):
            client.transcriber = transcriber

        shared = transcriber if single_model else None
        with mock.patch.object(ServeClientFasterWhisper, "create_model", create_model), \
                mock.patch.object(ServeClientFasterWhisper, "speech_to_text"), \
                mock.patch.object(ServeClientFasterWhisper, "SINGLE_MODEL", shared):
            client = ServeClientFasterWhisper(
                mock.MagicMock(), model=name, language="de", single_model=single_model)
        client.trans_thread.join()
        return client

    def _languages_used(self, client):
        """The language of a serial transcription and of a batched request."""
        audio = np.zeros(16000, dtype=np.float32)
        with mock.patch.object(ServeClientFasterWhisper, "BATCH_WORKER", None), \
                mock.patch.object(ServeClientFasterWhisper, "SINGLE_MODEL", None):
            client.transcribe_audio(audio)
        serial = client.transcriber.transcribe.call_args.kwargs["language"]

        worker = mock.MagicMock()
        worker.submit.side_effect = lambda request: (
            setattr(request, "result", []), request.future.set())
        client.word_timestamps = True  # skips feature extraction
        with mock.patch.object(ServeClientFasterWhisper, "BATCH_WORKER", worker):
            client.transcribe_audio(audio)
        return serial, worker.submit.call_args.args[0].language

    def test_multilingual_model_with_english_looking_name_keeps_language(self):
        for name in ("small.en", "/models/whisper-small-children", "user/whisper-tiny-en"):
            with self.subTest(name=name):
                self.assertEqual(self._languages_used(self._client(name, True)), ("de", "de"))

    def test_english_only_model_with_any_name_uses_english(self):
        for single_model in (False, True):
            with self.subTest(single_model=single_model):
                client = self._client("/models/baseen", False, single_model)
                self.assertEqual(self._languages_used(client), ("en", "en"))

    def test_null_model_is_still_refused(self):
        with self.assertRaises(ValueError):
            ServeClientFasterWhisper(mock.MagicMock(), model=None)


if __name__ == "__main__":
    unittest.main()
