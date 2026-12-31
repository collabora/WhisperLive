"""Exercise both command entry points without a model, microphone or network."""

import io
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
from unittest.mock import Mock, patch

from whisper_live import cli_client, cli_server


class TestCLI(unittest.TestCase):
    def test_help_and_invalid_arguments_without_runtime(self):
        with patch.dict(sys.modules, {"whisper_live.client": None, "whisper_live.server": None}):
            for command in (cli_client.main, cli_server.main):
                with self.subTest(command=command), redirect_stdout(io.StringIO()) as output:
                    with self.assertRaises(SystemExit) as help_exit:
                        command(["--help"])
                    self.assertEqual(help_exit.exception.code, 0)
                    self.assertIn("--port", output.getvalue())
                    with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as bad:
                        command(["--port", "invalid"])
                    self.assertEqual(bad.exception.code, 2)

    def test_client_file(self):
        client = Mock()
        with tempfile.TemporaryDirectory() as directory, patch.dict(sys.modules, {"whisper_live.client": client}):
            audio = Path(directory) / "speech sample.wav"
            audio.touch()
            with redirect_stdout(io.StringIO()):
                cli_client.main(["--files", str(audio), "-s", "localhost", "-p", "9001", "--lang", "fr"])
            self.assertEqual(client.TranscriptionClient.call_args.args, ("localhost", 9001))
            self.assertEqual(client.TranscriptionClient.call_args.kwargs["lang"], "fr")
            client.TranscriptionClient.return_value.assert_called_once_with(str(audio))

    def test_server_options(self):
        server = Mock()
        with patch.dict(sys.modules, {"whisper_live.server": server}), patch.dict(os.environ):
            cli_server.main(["--port", "9021", "--enable_rest", "--max_clients", "3"])
        run = server.TranscriptionServer.return_value.run
        run.assert_called_once()
        self.assertEqual(run.call_args.kwargs["port"], 9021)
        self.assertTrue(run.call_args.kwargs["enable_rest"])
        self.assertEqual(run.call_args.kwargs["max_clients"], 3)
