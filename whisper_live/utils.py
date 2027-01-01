import os
import re
import shutil
import tempfile
import textwrap
import unicodedata
import numpy as np
import av
from itertools import chain
from pathlib import Path


def clear_screen():
    """Clears the console screen and its scrollback buffer."""
    print("\033[H\033[2J\033[3J", end="", flush=True)


def _is_wide(char):
    return unicodedata.east_asian_width(char) in ("W", "F")


def _wrap_transcript(text, width, indent=""):
    if text.isascii() or not any(map(_is_wide, text)):
        return textwrap.wrap(text, width=width, subsequent_indent=indent)

    # Leave room for at least one wide character after the timestamp.
    if len(indent) + 2 > width:
        indent = ""
    lines = []
    line = ""
    columns = 0
    # Treat no-break and narrow no-break spaces as part of the word.
    gap_and_word = r"([^\S\u00a0\u202f]*)([\S\u00a0\u202f]+)"
    for gap, word in re.findall(gap_and_word, text.expandtabs().rstrip()):
        if line:
            gap_width = len(gap) + sum(map(_is_wide, gap))
            word_width = len(word) + sum(map(_is_wide, word))
            # A word too long for a fresh line starts here and is split below.
            first = 2 if _is_wide(word[0]) else 1
            needed = word_width if len(indent) + word_width <= width else first
            if columns + gap_width + needed > width:
                lines.append(line)
                line, columns = indent, len(indent)
            else:
                line += re.sub(r"[\n\r\v\f]", " ", gap)
                columns += gap_width
        for char in word:
            cells = 2 if _is_wide(char) else 1
            if columns + cells > width:
                lines.append(line)
                line, columns = indent, len(indent)
            line += char
            columns += cells
    if line:
        lines.append(line)
    return lines


def print_transcript(text, translated=False, timestamps=False, max_lines=3):
    """Prints the last `max_lines` wrapped lines of transcript text in a subtitle-like block."""
    terminal_width = shutil.get_terminal_size((80, 20)).columns
    wrap_width = max(10, min(80, terminal_width - 8))

    if timestamps:
        lines = []
        for t in text:
            prefix = f'[{t["start"]} -> {t["end"]}] '
            lines.extend(_wrap_transcript(f'{prefix}{t["text"]}', wrap_width, " " * len(prefix)))
    else:
        transcript = " ".join(text) if translated else "".join(text)
        lines = _wrap_transcript(transcript, wrap_width)

    for line in lines[-max_lines:]:
        print(line.center(terminal_width - sum(map(_is_wide, line))))


def format_time(s):
    """Convert seconds (float) to SRT time format."""
    hours = int(s // 3600)
    minutes = int((s % 3600) // 60)
    seconds = int(s % 60)
    # 1.2 sits just under 200 ms in float, so a bare int() drops that millisecond.
    milliseconds = int((s - int(s)) * 1000 + 1e-6)
    if milliseconds >= 1000:
        milliseconds = 0
        seconds += 1
        if seconds >= 60:
            seconds = 0
            minutes += 1
            if minutes >= 60:
                minutes = 0
                hours += 1
    return f"{hours:02}:{minutes:02}:{seconds:02},{milliseconds:03}"


def create_srt_file(segments, resampled_file):
    with open(resampled_file, 'w', encoding='utf-8') as srt_file:
        segment_number = 1
        for segment in segments:
            start_time = format_time(float(segment['start']))
            end_time = format_time(float(segment['end']))
            text = segment['text']

            srt_file.write(f"{segment_number}\n")
            srt_file.write(f"{start_time} --> {end_time}\n")
            srt_file.write(f"{text}\n\n")

            segment_number += 1


def resample(file: str, sr: int = 16000):
    """
    Resample the audio file to 16kHz.

    Args:
        file (str): The audio file to open
        sr (int): The sample rate to resample the audio if necessary

    Returns:
        resampled_file (str): A temporary WAV file. The caller must remove it after use.
    """
    with tempfile.NamedTemporaryFile(prefix='whisperlive_', suffix='_resampled.wav', delete=False) as temp:
        resampled_file = temp.name

    try:
        with av.open(file) as container, av.open(resampled_file, mode='w') as output_container:
            resampler = av.AudioResampler(format='s16', layout='mono', rate=sr)
            output_stream = output_container.add_stream('pcm_s16le', rate=sr)
            output_stream.layout = 'mono'

            # Drain delayed samples from the resampler before flushing the encoder.
            for frame in chain(container.decode(audio=0), (None,)):
                if frame is not None:
                    frame.pts = None
                resampled_frames = resampler.resample(frame)
                if resampled_frames is not None:
                    for resampled_frame in resampled_frames:
                        for packet in output_stream.encode(resampled_frame):
                            output_container.mux(packet)

            for packet in output_stream.encode(None):
                output_container.mux(packet)

    except BaseException:
        Path(resampled_file).unlink(missing_ok=True)
        raise
    return resampled_file
