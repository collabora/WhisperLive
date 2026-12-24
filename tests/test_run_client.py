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
