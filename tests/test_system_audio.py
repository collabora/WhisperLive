import json
import subprocess
import unittest
from unittest.mock import patch

from whisper_live import system_audio


class TestSystemAudio(unittest.TestCase):
    def setUp(self):
        stderr = patch("sys.stderr")
        stderr.start()
        self.addCleanup(stderr.stop)
        self.outputs = [
            {"name": "usb", "monitor_source": "capture.usb"},
            {"name": "speakers", "monitor_source": "virtual.monitor"},
        ]
        self.pactl = self.patch("subprocess.check_output")
        self.pactl.return_value = json.dumps(self.outputs)
        self.popen = self.patch("subprocess.Popen")
        self.proc = self.popen.return_value
        self.proc.wait.return_value = 0
        self.proc.poll.return_value = None
        self.streaming = self.patch("StreamingTranscriptionClient")
        self.client = self.streaming.return_value
        self.ready = self.patch("select.select")
        self.ready.return_value = ([self.proc.stdout], [], [])
        self.proc.stdout.read.side_effect = [b"abc", b"d", KeyboardInterrupt]

    def patch(self, name):
        patcher = patch("whisper_live.system_audio." + name)
        self.addCleanup(patcher.stop)
        return patcher.start()

    def test_list_does_not_connect_or_capture(self):
        with patch("builtins.print") as output:
            system_audio.main(["--list-sinks"])
        output.assert_any_call("speakers")
        self.streaming.assert_not_called()
        self.popen.assert_not_called()

    def test_only_a_named_output_with_a_monitor_can_be_selected(self):
        for value in ("mic", "", "virtual.monitor"):
            with self.subTest(value=value), self.assertRaisesRegex(SystemExit, "2"):
                system_audio.main(["--sink", value])
        self.pactl.return_value = '[{"name":"usb","monitor_source":null}]'
        with self.assertRaises(SystemExit):
            system_audio.main(["--sink", "usb"])
        self.streaming.assert_not_called()
        self.popen.assert_not_called()

    def test_monitor_pcm_and_keyboard_interrupt(self):
        system_audio.main(["--sink", "speakers", "--lang", "en", "--model", "tiny"])
        self.client.connect.assert_called_once_with()
        args = self.popen.call_args.args[0]
        self.assertEqual(args[0], "parec")
        for option in ("--device=virtual.monitor", "--raw", "--rate=16000",
                       "--format=s16ne", "--channels=1"):
            self.assertIn(option, args)
        self.assertEqual(self.streaming.call_args.kwargs["lang"], "en")
        self.assertEqual(self.streaming.call_args.kwargs["model"], "tiny")
        self.assertEqual([c.args[0] for c in self.client.send.call_args_list], [b"abc", b"d"])
        self.proc.terminate.assert_called_once()
        self.proc.wait.assert_called_once()
        self.client.close.assert_called_once()

    def test_failed_connection_never_starts_a_recorder(self):
        self.client.connect.side_effect = TimeoutError("no server")
        with self.assertRaises(SystemExit):
            system_audio.main(["--sink", "usb"])
        self.popen.assert_not_called()
        self.client.close.assert_called_once()

    def test_disconnect_while_silent_stops_process(self):
        def disconnect(*args):
            self.streaming.call_args.kwargs["on_close"]()
            return [], [], []

        self.ready.side_effect = disconnect
        with self.assertRaises(SystemExit):
            system_audio.main(["--sink", "usb"])
        self.proc.stdout.read.assert_not_called()
        self.proc.terminate.assert_called_once()
        self.client.close.assert_called_once()

    def test_early_eof_reports_failure_and_reaps_recorder(self):
        self.proc.stdout.read.side_effect = [b""]
        self.proc.poll.return_value = 1
        self.proc.wait.return_value = 1
        with self.assertRaises(SystemExit):
            system_audio.main(["--sink", "usb"])
        self.client.send.assert_not_called()
        self.proc.wait.assert_called_once()
        self.client.close.assert_called_once()

    def test_missing_utilities_and_invalid_output_do_not_record(self):
        for error in (FileNotFoundError("pactl"), subprocess.CalledProcessError(1, "pactl"),
                      subprocess.TimeoutExpired("pactl", 5)):
            self.pactl.side_effect = error
            with self.assertRaises(SystemExit):
                system_audio.main(["--sink", "usb"])
        self.pactl.side_effect = None
        self.pactl.return_value = "not json"
        with self.assertRaises(SystemExit):
            system_audio.main(["--sink", "usb"])
        self.popen.assert_not_called()
        self.streaming.assert_not_called()

    def test_disconnect_before_capture_never_starts_a_recorder(self):
        def disconnect():
            self.streaming.call_args.kwargs["on_error"](OSError("lost connection"))

        self.client.connect.side_effect = disconnect
        with self.assertRaises(SystemExit):
            system_audio.main(["--sink", "usb"])
        self.popen.assert_not_called()
        self.client.close.assert_called_once()

    def test_send_failure_reaps_a_recorder_that_ignores_termination(self):
        self.client.send.side_effect = OSError("connection lost")
        self.proc.wait.side_effect = [subprocess.TimeoutExpired("parec", 2), -9]
        with self.assertRaises(SystemExit):
            system_audio.main(["--sink", "usb"])
        self.proc.stdout.close.assert_called_once()
        self.proc.terminate.assert_called_once()
        self.proc.kill.assert_called_once()
        self.assertEqual(self.proc.wait.call_count, 2)
        self.client.close.assert_called_once()

    def test_missing_recorder_closes_the_ready_client(self):
        self.popen.side_effect = FileNotFoundError(2, "not found", "parec")
        with self.assertRaises(SystemExit):
            system_audio.main(["--sink", "usb"])
        self.client.send.assert_not_called()
        self.client.close.assert_called_once()
