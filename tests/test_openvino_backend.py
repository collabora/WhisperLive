"""Tests for the OpenVINO backend: initial_prompt/hotwords wiring and
diarization/translation support.

openvino/openvino_genai are listed in requirements/server.txt, but a
developer running this suite without the optional OpenVINO extras installed
should still be able to run it, so each missing package is stubbed via
sys.modules before the modules under test are imported. Packages that are
installed are left untouched.
"""
import importlib
import json
import queue
import sys
import threading
import types
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np


def _install_openvino_stubs():
    """Install minimal stand-ins for whichever of these packages is missing."""
    stubs = {
        "openvino": {"Core": MagicMock()},
        "openvino_genai": {"WhisperPipeline": MagicMock()},
        "huggingface_hub": {"snapshot_download": MagicMock()},
    }
    for name, attrs in stubs.items():
        try:
            importlib.import_module(name)
        except ImportError:
            module = types.ModuleType(name)
            for attr, value in attrs.items():
                setattr(module, attr, value)
            sys.modules[name] = module


_install_openvino_stubs()

from whisper_live.backend.openvino_backend import ServeClientOpenVINO  # noqa: E402
from whisper_live.transcriber.transcriber_openvino import WhisperOpenVINO  # noqa: E402


class TestWhisperOpenVINOInitialPromptHotwords(unittest.TestCase):
    """WhisperOpenVINO.transcribe must forward per-call initial_prompt/hotwords
    to generate()."""

    def _make_transcriber(self, **kwargs):
        # Patch the pipeline too: where openvino_genai is really installed (CI),
        # constructing a real WhisperPipeline from a fake path would fail.
        with patch("whisper_live.transcriber.transcriber_openvino.hf_hub"), \
             patch("whisper_live.transcriber.transcriber_openvino.ov_genai"), \
             patch("os.path.exists", return_value=True):
            return WhisperOpenVINO(**kwargs)

    def test_omit_unset_options_from_generate(self):
        transcriber = self._make_transcriber()
        transcriber.model = MagicMock()
        transcriber.model.generate.return_value.chunks = []

        for options in ({}, {"initial_prompt": "context"}, {"hotwords": "acme"}):
            with self.subTest(options=options):
                transcriber.transcribe([0.0, 0.0], **options)
                kwargs = transcriber.model.generate.call_args.kwargs
                self.assertEqual(
                    {key: kwargs[key] for key in ("initial_prompt", "hotwords") if key in kwargs},
                    options,
                )

    def test_initial_prompt_and_hotwords_reach_generate(self):
        transcriber = self._make_transcriber()
        transcriber.model = MagicMock()
        transcriber.model.generate.return_value.chunks = []

        transcriber.transcribe(
            [0.0, 0.0],
            initial_prompt="Jane Doe context",
            hotwords="WhisperLive,TensorRT",
        )

        _, kwargs = transcriber.model.generate.call_args
        self.assertEqual(kwargs["initial_prompt"], "Jane Doe context")
        self.assertEqual(kwargs["hotwords"], "WhisperLive,TensorRT")
        # Existing behavior (return_timestamps/language/task) must be unaffected.
        self.assertTrue(kwargs["return_timestamps"])

    def test_english_only_model_omits_language_and_task(self):
        transcriber = self._make_transcriber()
        transcriber.model = MagicMock()
        transcriber.model.generate.return_value.chunks = []
        transcriber.is_multilingual = False

        transcriber.transcribe([0.0, 0.0])

        kwargs = transcriber.model.generate.call_args.kwargs
        self.assertNotIn("language", kwargs)
        self.assertNotIn("task", kwargs)

    def test_multilingual_model_passes_language_and_task(self):
        transcriber = self._make_transcriber(language="<|fr|>", task="translate")
        transcriber.model = MagicMock()
        transcriber.model.generate.return_value.chunks = []
        transcriber.is_multilingual = True

        transcriber.transcribe([0.0, 0.0])

        kwargs = transcriber.model.generate.call_args.kwargs
        self.assertEqual(kwargs["language"], "<|fr|>")
        self.assertEqual(kwargs["task"], "translate")

    def test_is_multilingual_comes_from_generation_config(self):
        for multilingual in (True, False):
            with self.subTest(multilingual=multilingual), \
                 patch("whisper_live.transcriber.transcriber_openvino.hf_hub"), \
                 patch("whisper_live.transcriber.transcriber_openvino.ov_genai") as ov_genai, \
                 patch("os.path.exists", return_value=True):
                pipeline = ov_genai.WhisperPipeline.return_value
                pipeline.get_generation_config.return_value.is_multilingual = multilingual
                transcriber = WhisperOpenVINO()
                self.assertIs(transcriber.is_multilingual, multilingual)


class TestServeClientOpenVINOInitialPromptHotwords(unittest.TestCase):
    """ServeClientOpenVINO must store each client's initial_prompt/hotwords and
    pass them on every transcribe call."""

    def setUp(self):
        # SINGLE_MODEL is class-level state; keep tests independent.
        self._saved_single_model = ServeClientOpenVINO.SINGLE_MODEL
        ServeClientOpenVINO.SINGLE_MODEL = None
        self.addCleanup(self._restore_single_model)

    def _restore_single_model(self):
        ServeClientOpenVINO.SINGLE_MODEL = self._saved_single_model

    def _make_client(self, **kwargs):
        ws = MagicMock()
        with patch(
            "whisper_live.backend.openvino_backend.WhisperOpenVINO"
        ) as mock_whisper_openvino, patch(
            "whisper_live.backend.openvino_backend.threading.Thread"
        ):
            # Real transcription thread loops forever (speech_to_text) until
            # .exit is set; stub Thread so __init__ doesn't spawn one.
            mock_whisper_openvino.return_value = MagicMock()
            client = ServeClientOpenVINO(
                ws,
                client_uid="test-uid",
                model="OpenVINO/whisper-tiny-fp16-ov",
                **kwargs,
            )
            return client, mock_whisper_openvino

    def test_default_has_no_prompt_or_hotwords(self):
        client, _ = self._make_client()
        self.assertIsNone(client.initial_prompt)
        self.assertIsNone(client.hotwords)

        client.transcribe_audio([0.0, 0.0])

        _, kwargs = client.transcriber.transcribe.call_args
        self.assertIsNone(kwargs["initial_prompt"])
        self.assertIsNone(kwargs["hotwords"])

    def test_initial_prompt_and_hotwords_stored_and_passed_per_call(self):
        client, _ = self._make_client(
            initial_prompt="steer the model",
            hotwords="acme,foobar",
        )
        self.assertEqual(client.initial_prompt, "steer the model")
        self.assertEqual(client.hotwords, "acme,foobar")

        client.transcribe_audio([0.0, 0.0])

        _, kwargs = client.transcriber.transcribe.call_args
        self.assertEqual(kwargs["initial_prompt"], "steer the model")
        self.assertEqual(kwargs["hotwords"], "acme,foobar")

    def test_single_model_clients_keep_their_own_options(self):
        # With single_model=True the second client reuses the first client's
        # transcriber, so its own prompt/hotwords must still reach generate().
        first, _ = self._make_client(
            single_model=True, initial_prompt="first prompt", hotwords="first"
        )
        second, _ = self._make_client(
            single_model=True, initial_prompt="second prompt", hotwords="second"
        )
        self.assertIs(second.transcriber, first.transcriber)

        first.transcribe_audio([0.0, 0.0])
        _, kwargs = first.transcriber.transcribe.call_args
        self.assertEqual(kwargs["initial_prompt"], "first prompt")
        self.assertEqual(kwargs["hotwords"], "first")

        second.transcribe_audio([0.0, 0.0])
        _, kwargs = second.transcriber.transcribe.call_args
        self.assertEqual(kwargs["initial_prompt"], "second prompt")
        self.assertEqual(kwargs["hotwords"], "second")


class TestServeClientOpenVINOSingleModelLock(unittest.TestCase):
    """Clients sharing one model take turns on SINGLE_MODEL_LOCK."""

    def setUp(self):
        self.transcriber = MagicMock()
        self.transcriber.transcribe.return_value = ["segment"]
        self.lock = threading.Lock()
        # Class-level state; patch restores it after each test.
        for name, value in (
            ("SINGLE_MODEL", self.transcriber),
            ("SINGLE_MODEL_LOCK", self.lock),
        ):
            patcher = patch.object(ServeClientOpenVINO, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def _make_client(self):
        client = ServeClientOpenVINO.__new__(ServeClientOpenVINO)
        client.initial_prompt = None
        client.hotwords = None
        client.language = "en"
        client.task = "transcribe"
        client.transcriber = self.transcriber
        return client

    def _lock_state_during_transcribe(self):
        states = []

        def transcribe(*args, **kwargs):
            states.append(self.lock.locked())
            return ["segment"]

        self.transcriber.transcribe.side_effect = transcribe
        self._make_client().transcribe_audio([0.0, 0.0])
        return states

    def test_lock_released_when_transcribe_raises(self):
        self.transcriber.transcribe.side_effect = RuntimeError("inference failed")
        with self.assertRaisesRegex(RuntimeError, "inference failed"):
            self._make_client().transcribe_audio([0.0, 0.0])
        # Checked before the next call, which would block on a held lock.
        self.assertFalse(self.lock.locked())

        self.transcriber.transcribe.side_effect = None
        self.assertEqual(self._make_client().transcribe_audio([0.0, 0.0]), ["segment"])

    def test_lock_held_during_transcribe(self):
        self.assertEqual(self._lock_state_during_transcribe(), [True])
        self.assertFalse(self.lock.locked())

    def test_lock_not_used_without_single_model(self):
        with patch.object(ServeClientOpenVINO, "SINGLE_MODEL", None):
            self.assertEqual(self._lock_state_during_transcribe(), [False])


class TestServeClientOpenVINOSharedDecodeOptions(unittest.TestCase):
    def setUp(self):
        self._start_patch(patch.object(ServeClientOpenVINO, "SINGLE_MODEL", None))
        self._start_patch(patch("whisper_live.backend.openvino_backend.threading.Thread"))
        self._start_patch(patch(
            "whisper_live.backend.openvino_backend.Core",
            return_value=SimpleNamespace(available_devices=["CPU"]),
        ))
        self._start_patch(patch(
            "whisper_live.transcriber.transcriber_openvino.os.makedirs",
        ))
        self._start_patch(patch(
            "whisper_live.transcriber.transcriber_openvino.os.path.exists",
            return_value=True,
        ))
        ov_genai = self._start_patch(patch(
            "whisper_live.transcriber.transcriber_openvino.ov_genai",
        ))
        self.pipeline = ov_genai.WhisperPipeline.return_value
        self.config = self.pipeline.get_generation_config.return_value
        self.config.is_multilingual = True
        self.pipeline.generate.return_value.chunks = []

    def _start_patch(self, mock_patch):
        mock_obj = mock_patch.start()
        self.addCleanup(mock_patch.stop)
        return mock_obj

    def _client(self, **kwargs):
        return ServeClientOpenVINO(MagicMock(), client_uid="test-uid", **kwargs)

    def _transcribe(self, client, **expected):
        client.transcribe_audio(np.zeros(8, dtype=np.float32))
        self.assertEqual(
            self.pipeline.generate.call_args.kwargs,
            {"return_timestamps": True, **expected},
        )

    def test_shared_model_dispatches_options_for_each_client(self):
        first = self._client(
            single_model=True, language="fr", task="translate", initial_prompt="first",
        )
        second = self._client(
            single_model=True, language="<|de|>", task="transcribe", hotwords="second",
        )
        defaults = self._client(single_model=True, language=None, task=None)
        self.assertIs(second.transcriber, first.transcriber)
        self.assertIs(defaults.transcriber, first.transcriber)

        self._transcribe(first, language="<|fr|>", task="translate", initial_prompt="first")
        self._transcribe(second, language="<|de|>", task="transcribe", hotwords="second")
        self._transcribe(defaults, language="<|en|>", task="transcribe")
        self._transcribe(first, language="<|fr|>", task="translate", initial_prompt="first")
        self.assertEqual(first.transcriber.language, "<|fr|>")
        self.assertEqual(first.transcriber.task, "translate")

    def test_english_only_shared_model_omits_language_and_task(self):
        self.config.is_multilingual = False
        self._client(single_model=True, language="fr", task="translate")
        second = self._client(single_model=True, language="de", hotwords="second")
        self._transcribe(second, hotwords="second")

    def test_unshared_model_keeps_transcriber_defaults(self):
        self._client(single_model=True, language="fr", task="translate")
        unshared = self._client(single_model=False, language="de", task="transcribe")
        unshared.transcriber.language = "<|es|>"
        unshared.transcriber.task = "translate"
        self._transcribe(unshared, language="<|es|>", task="translate")


class TestServerForwardsInitialPromptHotwordsToOpenVINO(unittest.TestCase):
    """TranscriptionServer.initialize_client must forward the client's
    initial_prompt/hotwords options through to ServeClientOpenVINO."""

    def test_options_are_forwarded(self):
        from whisper_live.server import TranscriptionServer, BackendType, ClientManager

        server = TranscriptionServer()
        server.backend = BackendType.OPENVINO
        server.single_model = False
        server.client_manager = ClientManager(max_clients=2, max_connection_time=60)

        ws = MagicMock()
        options = {
            "uid": "abc",
            "language": "en",
            "task": "transcribe",
            "model": "OpenVINO/whisper-tiny-fp16-ov",
            "initial_prompt": "Jane Doe context",
            "hotwords": "WhisperLive,TensorRT",
        }

        with patch(
            "whisper_live.backend.openvino_backend.ServeClientOpenVINO"
        ) as mock_backend:
            server.initialize_client(ws, options, None, None, False)

        _, kwargs = mock_backend.call_args
        self.assertEqual(kwargs["initial_prompt"], "Jane Doe context")
        self.assertEqual(kwargs["hotwords"], "WhisperLive,TensorRT")


class TestServeClientOpenVINODiarizationTranslation(unittest.TestCase):
    """ServeClientOpenVINO must forward diarization/translation_queue to the
    shared ServeClientBase, which already implements both features."""

    def setUp(self):
        # SINGLE_MODEL is class-level state; keep tests independent.
        self._saved_single_model = ServeClientOpenVINO.SINGLE_MODEL
        ServeClientOpenVINO.SINGLE_MODEL = None
        self.addCleanup(self._restore_single_model)

    def _restore_single_model(self):
        ServeClientOpenVINO.SINGLE_MODEL = self._saved_single_model

    def _make_client(self, **kwargs):
        ws = MagicMock()
        with patch(
            "whisper_live.backend.openvino_backend.WhisperOpenVINO"
        ) as mock_whisper_openvino, patch(
            "whisper_live.backend.openvino_backend.threading.Thread"
        ):
            # Real transcription thread loops forever (speech_to_text) until
            # .exit is set; stub Thread so __init__ doesn't spawn one.
            mock_whisper_openvino.return_value = MagicMock()
            client = ServeClientOpenVINO(
                ws,
                client_uid="test-uid",
                model="OpenVINO/whisper-tiny-fp16-ov",
                **kwargs,
            )
            return client

    def test_diarization_and_translation_actually_fire_via_update_segments(self):
        """End-to-end proof: once diarization/translation_queue are wired in,
        the OpenVINO backend's own handle_transcription_output (which calls
        the shared update_segments()) already triggers both - no other code
        change needed, confirming this is a wiring gap, not a missing
        capability."""
        diarizer = MagicMock()
        diarizer.identify_speaker.return_value = "SPEAKER_00"
        tq = queue.Queue()
        client = self._make_client(diarization=diarizer, translation_queue=tq)

        # Simulate 45s of buffered audio so _identify_speaker's slice check passes.
        client.frames_np = np.zeros(client.RATE * 45, dtype=np.float32)
        client.frames_offset = 0.0
        client.timestamp_offset = 0.0

        # Two OpenVINO-shaped chunks (start_ts/end_ts, per WhisperDecodedResultChunk);
        # only the first is "completed" by update_segments (all but the last segment).
        segments = [
            SimpleNamespace(text="Hello there", start_ts=0.0, end_ts=2.0),
            SimpleNamespace(text=" incomplete tail", start_ts=2.0, end_ts=3.0),
        ]

        client.handle_transcription_output(segments, duration=3.0)

        diarizer.identify_speaker.assert_called_once()
        self.assertEqual(client.transcript[-1]["speaker"], "SPEAKER_00")

        queued_segment = tq.get_nowait()
        self.assertEqual(queued_segment["text"], "Hello there")
        self.assertEqual(queued_segment["speaker"], "SPEAKER_00")


class TestServerForwardsDiarizationTranslationToOpenVINO(unittest.TestCase):
    """TranscriptionServer.initialize_client must forward a diarizer and the
    translation queue through to ServeClientOpenVINO."""

    def test_diarization_and_translation_queue_are_forwarded(self):
        from whisper_live.server import TranscriptionServer, BackendType, ClientManager

        server = TranscriptionServer()
        server.backend = BackendType.OPENVINO
        server.single_model = False
        server.client_manager = ClientManager(max_clients=2, max_connection_time=60)

        ws = MagicMock()
        options = {
            "uid": "abc",
            "language": "en",
            "task": "transcribe",
            "model": "OpenVINO/whisper-tiny-fp16-ov",
            "enable_diarization": True,
        }

        fake_diarizer = MagicMock()
        with patch(
            "whisper_live.backend.openvino_backend.ServeClientOpenVINO"
        ) as mock_backend, patch.object(
            TranscriptionServer, "_create_diarizer", return_value=fake_diarizer
        ):
            server.initialize_client(ws, options, None, None, False)

        _, kwargs = mock_backend.call_args
        self.assertIs(kwargs["diarization"], fake_diarizer)
        # No enable_translation in options -> queue stays None, but the kwarg
        # must still be forwarded (proves the wiring exists, not just a default).
        self.assertIsNone(kwargs["translation_queue"])

    def test_translation_queue_is_forwarded_when_enabled(self):
        import whisper_live.backend.translation_backend  # noqa: F401 (registers submodule for patch())
        from whisper_live.server import TranscriptionServer, BackendType, ClientManager

        server = TranscriptionServer()
        server.backend = BackendType.OPENVINO
        server.single_model = False
        server.client_manager = ClientManager(max_clients=2, max_connection_time=60)

        ws = MagicMock()
        options = {
            "uid": "abc",
            "language": "en",
            "task": "transcribe",
            "model": "OpenVINO/whisper-tiny-fp16-ov",
            "enable_translation": True,
            "target_language": "fr",
        }

        with patch(
            "whisper_live.backend.openvino_backend.ServeClientOpenVINO"
        ) as mock_backend, patch(
            "whisper_live.backend.translation_backend.ServeClientTranslation"
        ), patch(
            "threading.Thread"
        ):
            server.initialize_client(ws, options, None, None, False)

        _, kwargs = mock_backend.call_args
        self.assertIsInstance(kwargs["translation_queue"], queue.Queue)


class TestServerCreatesDiarizerOnce(unittest.TestCase):
    """The diarizer is built once, before the backend is chosen, so a failure
    to build it is not mistaken for OpenVINO being unsupported (which would
    switch the whole server to faster_whisper)."""

    OPTIONS = {
        "uid": "abc",
        "language": "en",
        "task": "transcribe",
        "model": "OpenVINO/whisper-tiny-fp16-ov",
        "enable_diarization": True,
    }

    def _make_server(self, backend):
        from whisper_live.server import TranscriptionServer, ClientManager

        server = TranscriptionServer()
        server.backend = backend
        server.single_model = False
        server.cache_path = None
        server.client_manager = ClientManager(max_clients=2, max_connection_time=60)
        return server

    def test_diarizer_creation_failure_does_not_change_backend(self):
        from whisper_live.server import TranscriptionServer, BackendType

        server = self._make_server(BackendType.OPENVINO)
        ws = MagicMock()

        with patch(
            "whisper_live.backend.openvino_backend.ServeClientOpenVINO"
        ) as mock_backend, patch.object(
            TranscriptionServer, "_create_diarizer", side_effect=RuntimeError("no HF token")
        ):
            server.initialize_client(ws, dict(self.OPTIONS), None, None, False)

        self.assertEqual(server.backend, BackendType.OPENVINO)
        mock_backend.assert_not_called()
        ws.send.assert_called_once()
        self.assertEqual(json.loads(ws.send.call_args.args[0])["status"], "ERROR")
        ws.close.assert_called_once()

    def test_diarizer_creation_failure_stops_translation(self):
        import whisper_live.backend.translation_backend  # noqa: F401 (registers submodule for patch())
        from whisper_live.server import TranscriptionServer, BackendType

        server = self._make_server(BackendType.OPENVINO)
        options = dict(self.OPTIONS, enable_translation=True)

        with patch(
            "whisper_live.backend.translation_backend.ServeClientTranslation"
        ) as mock_translation, patch(
            "whisper_live.server.threading.Thread"
        ), patch.object(
            TranscriptionServer, "_create_diarizer", side_effect=RuntimeError("no HF token")
        ):
            server.initialize_client(MagicMock(), options, None, None, False)

        mock_translation.return_value.cleanup.assert_called_once()

    def test_diarizer_is_created_once_and_passed_to_openvino(self):
        from whisper_live.server import TranscriptionServer, BackendType

        server = self._make_server(BackendType.OPENVINO)
        fake_diarizer = MagicMock()

        with patch(
            "whisper_live.backend.openvino_backend.ServeClientOpenVINO"
        ) as mock_backend, patch.object(
            TranscriptionServer, "_create_diarizer", return_value=fake_diarizer
        ) as mock_create:
            server.initialize_client(MagicMock(), dict(self.OPTIONS), None, None, False)

        mock_create.assert_called_once()
        self.assertIs(mock_backend.call_args.kwargs["diarization"], fake_diarizer)
        self.assertEqual(server.backend, BackendType.OPENVINO)

    def test_diarizer_is_reused_when_openvino_falls_back_to_faster_whisper(self):
        from whisper_live.server import TranscriptionServer, BackendType

        server = self._make_server(BackendType.OPENVINO)
        fake_diarizer = MagicMock()

        with patch(
            "whisper_live.backend.openvino_backend.ServeClientOpenVINO",
            side_effect=RuntimeError("openvino unavailable"),
        ), patch(
            "whisper_live.backend.faster_whisper_backend.ServeClientFasterWhisper"
        ) as mock_fw, patch.object(
            TranscriptionServer, "_create_diarizer", return_value=fake_diarizer
        ) as mock_create:
            server.initialize_client(MagicMock(), dict(self.OPTIONS), None, None, False)

        mock_create.assert_called_once()
        self.assertIs(mock_fw.call_args.kwargs["diarization"], fake_diarizer)
        self.assertEqual(server.backend, BackendType.FASTER_WHISPER)


if __name__ == "__main__":
    unittest.main()
