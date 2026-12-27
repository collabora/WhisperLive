import runpy
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from whisper_live.client import Client, TranscriptionClient


class TestRunClient(unittest.TestCase):
    @patch.dict(Client.INSTANCES)
    @patch("whisper_live.client.pyaudio.PyAudio")
    @patch("whisper_live.client.websocket.WebSocketApp.run_forever")
    def test_each_file_gets_a_fresh_connection(self, run_forever, pyaudio):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        files = [str(Path(directory.name) / name) for name in ("first.wav", "second.wav")]
        for path in files:
            Path(path).touch()
        connections = []

        def stream(client, audio):
            connections.append((audio, client.client.get_client_socket()))
            client.close_all_clients()

        with patch.object(sys, "argv", ["run_client.py", "--files", *files]):
            with patch.object(TranscriptionClient, "__call__", stream):
                runpy.run_path("run_client.py", run_name="__main__")

        self.assertEqual([audio for audio, _ in connections], files)
        self.assertIsNot(connections[0][1], connections[1][1])

    @patch.dict(Client.INSTANCES, clear=True)
    @patch("whisper_live.client.pyaudio.PyAudio")
    @patch("whisper_live.client.websocket.WebSocketApp.run_forever")
    def test_batch_keeps_both_subtitles_and_releases_clients(self, run_forever, pyaudio):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        files = [root / "first.wav", root / "second.wav"]
        for path in files:
            path.touch()

        def stream(client, audio):
            inner = client.client
            inner.server_backend = "faster_whisper"
            inner.transcript = [{"start": 0, "end": 1, "text": Path(audio).stem}]
            inner.translated_transcript = [{"start": 0, "end": 1, "text": "fr " + Path(audio).stem}]
            inner.srt_file_path = str(root / inner.srt_file_path)
            inner.translation_srt_file_path = str(root / inner.translation_srt_file_path)
            client.write_all_clients_srt()
            client.close_all_clients()

        args = ["run_client.py", "--enable_translation", "--files", *map(str, files)]
        with patch.object(sys, "argv", args), patch.object(TranscriptionClient, "__call__", stream):
            runpy.run_path("run_client.py", run_name="__main__")

        with self.subTest("registry"):
            self.assertEqual(len(Client.INSTANCES), 0)
        for suffix, text in [("", "first"), ("_2", "second")]:
            for kind, prefix in [("", ""), ("_translated", "fr ")]:
                name = f"output{kind}{suffix}.srt"
                with self.subTest(name=name):
                    self.assertTrue((root / name).exists())
                    self.assertIn(prefix + text, (root / name).read_text(encoding="utf-8"))
