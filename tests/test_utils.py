import os
import tempfile
import unittest
from io import StringIO
from unittest.mock import patch

from whisper_live.utils import format_time, create_srt_file, print_transcript, clear_screen, _wrap_transcript


class TestFormatTime(unittest.TestCase):
    def test_zero(self):
        self.assertEqual(format_time(0), "00:00:00,000")

    def test_seconds_only(self):
        self.assertEqual(format_time(5.0), "00:00:05,000")

    def test_fractional_seconds(self):
        self.assertEqual(format_time(1.5), "00:00:01,500")

    def test_minutes(self):
        self.assertEqual(format_time(65.0), "00:01:05,000")

    def test_hours(self):
        self.assertEqual(format_time(3661.123), "01:01:01,123")

    def test_millisecond_precision(self):
        self.assertEqual(format_time(0.001), "00:00:00,001")

    def test_large_value(self):
        # float precision: int((86399.999 - 86399) * 1000) may be 998 or 999
        result = format_time(86399.999)
        self.assertIn(result, ("23:59:59,998", "23:59:59,999"))

    def test_rounding_edge(self):
        result = format_time(0.9999)
        # 0.9999 -> int(s%60)=0, milliseconds=int(0.9999*1000)=999
        self.assertEqual(result, "00:00:00,999")


class TestCreateSrtFile(unittest.TestCase):
    def test_single_segment(self):
        segments = [{"start": "0.000", "end": "1.500", "text": "Hello world"}]
        with tempfile.NamedTemporaryFile(mode="w", suffix=".srt", delete=False) as f:
            path = f.name
        try:
            create_srt_file(segments, path)
            with open(path, "r", encoding="utf-8") as f:
                content = f.read()
            self.assertIn("1\n", content)
            self.assertIn("00:00:00,000 --> 00:00:01,500", content)
            self.assertIn("Hello world", content)
        finally:
            os.remove(path)

    def test_multiple_segments(self):
        segments = [
            {"start": "0.000", "end": "1.000", "text": "First"},
            {"start": "1.000", "end": "2.500", "text": "Second"},
            {"start": "2.500", "end": "4.000", "text": "Third"},
        ]
        with tempfile.NamedTemporaryFile(mode="w", suffix=".srt", delete=False) as f:
            path = f.name
        try:
            create_srt_file(segments, path)
            with open(path, "r", encoding="utf-8") as f:
                content = f.read()
            self.assertIn("1\n", content)
            self.assertIn("2\n", content)
            self.assertIn("3\n", content)
            self.assertIn("First", content)
            self.assertIn("Third", content)
        finally:
            os.remove(path)

    def test_empty_segments(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".srt", delete=False) as f:
            path = f.name
        try:
            create_srt_file([], path)
            with open(path, "r", encoding="utf-8") as f:
                content = f.read()
            self.assertEqual(content, "")
        finally:
            os.remove(path)

    def test_unicode_text(self):
        segments = [{"start": "0.000", "end": "1.000", "text": "日本語テスト"}]
        with tempfile.NamedTemporaryFile(mode="w", suffix=".srt", delete=False) as f:
            path = f.name
        try:
            create_srt_file(segments, path)
            with open(path, "r", encoding="utf-8") as f:
                content = f.read()
            self.assertIn("日本語テスト", content)
        finally:
            os.remove(path)


class TestPrintTranscript(unittest.TestCase):
    @patch.dict(os.environ, COLUMNS="20")
    def test_keep_quantity_together_after_wide_text(self):
        for space in ("\u00a0", "\u202f"):
            with self.subTest(space=space), patch("sys.stdout", new_callable=StringIO) as mock_stdout:
                quantity = f"10{space}kg"
                print_transcript([f"猫 weighs {quantity}"], max_lines=1)
                self.assertEqual(mock_stdout.getvalue(), quantity.center(20) + "\n")

    @patch.dict(os.environ, COLUMNS="20")
    @patch("sys.stdout", new_callable=StringIO)
    def test_narrow_timestamp_keeps_the_transcript_visible(self, mock_stdout):
        print_transcript([{"start": 0.0, "end": 1.0, "text": "Hello world!"}], timestamps=True, max_lines=1)
        self.assertEqual(mock_stdout.getvalue(), "Hello world!".center(20) + "\n")

    def test_preserve_fullwidth_space_at_exact_fit(self):
        self.assertEqual(_wrap_transcript("가\u3000나", 6), ["가\u3000나"])

    def test_wrap_before_word_after_fullwidth_space(self):
        self.assertEqual(_wrap_transcript("가\u3000나", 5), ["가", "나"])

    def test_count_fullwidth_space_when_wrapping_later_words(self):
        self.assertEqual(_wrap_transcript("가\u3000나 다", 8), ["가\u3000나", "다"])

    def test_split_overlong_word_on_current_line(self):
        self.assertEqual(_wrap_transcript("가 abcdefghijklmnop", 12), ["가 abcdefghi", "jklmnop"])

    def test_overlong_wide_word_needs_room_for_first_character(self):
        self.assertEqual(_wrap_transcript("abcde 가나다라", 7), ["abcde", "가나다", "라"])

    @patch.dict(os.environ, COLUMNS="20")
    @patch("sys.stdout", new_callable=StringIO)
    def test_wrap_and_center_wide_text(self, mock_stdout):
        print_transcript(["한글 자막 ABCD"], max_lines=1)
        self.assertEqual(mock_stdout.getvalue(), "        ABCD        \n")

    @patch.dict(os.environ, COLUMNS="20")
    @patch("sys.stdout", new_callable=StringIO)
    def test_wrap_unspaced_wide_text(self, mock_stdout):
        print_transcript(["가나다라마바사아"])
        self.assertEqual(mock_stdout.getvalue(), "    가나다라마바    \n        사아        \n")

    @patch("sys.stdout", new_callable=StringIO)
    def test_clear_screen_uses_ansi(self, mock_stdout):
        clear_screen()
        output = mock_stdout.getvalue()
        self.assertIn("\033[H\033[2J", output)

    @patch("sys.stdout", new_callable=StringIO)
    def test_print_plain_text(self, mock_stdout):
        text = ["Hello", " world"]
        print_transcript(text)
        output = mock_stdout.getvalue()
        self.assertIn("Hello world", output)

    @patch("sys.stdout", new_callable=StringIO)
    def test_print_with_timestamps(self, mock_stdout):
        text = [
            {"start": 0.0, "end": 1.0, "text": "Hello"},
            {"start": 1.0, "end": 2.0, "text": "world"},
        ]
        print_transcript(text, timestamps=True)
        output = mock_stdout.getvalue()
        self.assertIn("[0.0 -> 1.0]", output)
        self.assertIn("Hello", output)

    @patch("sys.stdout", new_callable=StringIO)
    def test_print_translated(self, mock_stdout):
        text = ["Bonjour", "le monde"]
        print_transcript(text, translated=True)
        output = mock_stdout.getvalue()
        self.assertIn("Bonjour le monde", output)

    @patch("sys.stdout", new_callable=StringIO)
    def test_print_empty(self, mock_stdout):
        print_transcript([])
        output = mock_stdout.getvalue()
        # empty text joined is empty string, should not crash
        self.assertEqual(output.strip(), "")


if __name__ == "__main__":
    unittest.main()
