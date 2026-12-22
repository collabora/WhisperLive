import copy
import json
import logging
import queue
import threading
import time
from typing import Optional

import numpy as np
from websockets.exceptions import ConnectionClosed

from whisper_live import metrics as wl_metrics


def apply_segment_post_processor(post_processor, segment):
    if post_processor is None:
        return segment
    try:
        result = post_processor(segment)
    except Exception as error:
        # rest error responses and logs include the exception message, which can hold the unprocessed text
        raise RuntimeError(f"segment_post_processor raised {type(error).__name__}") from error
    return result if result is not None else segment


class ServeClientBase(object):
    RATE = 16000
    SERVER_READY = "SERVER_READY"
    DISCONNECT = "DISCONNECT"
    TRANSCRIPT_RESET = "TRANSCRIPT_RESET"

    MAX_BUFFER_DURATION_S = 45
    """Maximum audio buffer duration in seconds before trimming."""
    BUFFER_TRIM_DURATION_S = 30
    """Duration in seconds to trim from the buffer when it exceeds MAX_BUFFER_DURATION_S."""
    CLIP_THRESHOLD_DURATION_S = 25
    """Duration threshold in seconds for clipping audio with no valid segments."""
    CLIP_TAIL_DURATION_S = 5
    """Duration in seconds of audio to keep after clipping."""
    FIRST_FRAME_WAIT_TIMEOUT_S = 0.1
    AUDIO_WAIT_TIMEOUT_S = 0.1
    VOICE_WAIT_TIMEOUT_S = 0.25
    ERROR_BACKOFF_S = 1.0
    """Interval in seconds for re-checking exit while waiting for the first audio frame."""

    client_uid: str
    """A unique identifier for the client."""
    websocket: object
    """The WebSocket connection for the client."""
    send_last_n_segments: int
    """Number of most recent segments to send to the client."""
    no_speech_thresh: float
    """Segments with no speech probability above this threshold will be discarded."""
    avg_logprob_thresh: Optional[float]
    """Segments with an average log probability below this threshold will be discarded. None turns it off."""
    clip_audio: bool
    """Whether to clip audio with no valid segments."""
    same_output_threshold: int
    """Number of repeated outputs before considering it as a valid segment."""

    MAX_TRANSCRIPT_LENGTH = 500
    MAX_TRANSLATION_QUEUE_SIZE = 100

    def __init__(
        self,
        client_uid,
        websocket,
        send_last_n_segments=10,
        no_speech_thresh=0.45,
        clip_audio=False,
        same_output_threshold=10,
        translation_queue=None,
        diarization=None,
        word_timestamps=False,
        avg_logprob_thresh=None,
    ):
        self.client_uid = client_uid
        self.websocket = websocket
        self.send_last_n_segments = send_last_n_segments
        self.no_speech_thresh = no_speech_thresh
        self.avg_logprob_thresh = avg_logprob_thresh
        self.clip_audio = clip_audio
        self.same_output_threshold = same_output_threshold
        self.diarization = diarization
        self.word_timestamps = word_timestamps

        self.frames = b""
        self.timestamp_offset = 0.0
        self.frames_np = None
        self.frames_offset = 0.0
        self.text = []
        self.current_out = ""
        self.prev_out = ""
        self.pending_segment = None
        self.exit = False
        self.stream_ended = False
        self.same_output_count = 0
        self.transcript = []
        self.end_time_for_same_output = None
        self.translation_queue = translation_queue

        # Optional post-processing callable for segments.
        # If set, called with a segment dict and must return a segment dict.
        # Allows external projects to plug in custom post-processing
        # (e.g. PII redaction, formatting, diarization) without modifying
        # WhisperLive's core code.
        self.segment_post_processor = None

        # Optional end-of-stream callable. If set, called once when the audio
        # stream ends (while the socket is still open) with the accumulated
        # transcript (list of segment dicts). May return a JSON-serializable
        # dict, which is sent to the client as a final message. Lets external
        # projects emit cross-segment results (e.g. paragraph grouping).
        self.transcript_finalizer = None

        # Optional pre-processing callable for incoming audio.
        # If set, called with (frame_np, sample_rate) and must return a numpy
        # array of samples. Applied by the server before VAD and add_frames,
        # so external projects can run noise reduction on live audio.
        self.audio_preprocessor = None

        # threading
        self.lock = threading.Lock()
        self.frames_ready = threading.Event()
        # Set by the receive thread when the client asks for a fresh transcript;
        # applied by speech_to_text so an in-flight transcription cannot leak
        # old segments into the new transcript. Audio that arrives while the
        # reset is pending must not be dropped: add_frames parks it here and
        # reset_transcript swaps it in as the new frames_np.
        self.reset_requested = threading.Event()
        self.pending_reset_frames = None

    def speech_to_text(self):
        """
        Process an audio stream in an infinite loop, continuously transcribing the speech.

        This method continuously receives audio frames, performs real-time transcription, and sends
        transcribed segments to the client via a WebSocket connection. The loop blocks until the first
        audio frame arrives when a client is connected but still idle.

        If the client's language is not detected, it waits for 30 seconds of audio input to make a language prediction.
        It utilizes the Whisper ASR model to transcribe the audio, continuously processing and streaming results. Segments
        are sent to the client in real-time, and a history of segments is maintained to provide context.

        Raises:
            Exception: If there is an issue with audio processing or WebSocket communication.

        """
        while True:
            if self.exit:
                logging.info("Exiting speech to text thread")
                break

            if self.apply_pending_reset():
                continue

            if self.frames_np is None:
                # Wait for the first audio frame, but keep reapplying a pending
                # transcript reset while doing so: once a reset is requested,
                # add_frames parks new audio in pending_reset_frames instead of
                # frames_np, so only apply_pending_reset() above can make this
                # buffer non-None. Without the reset_requested check, a second
                # reset while idle parks every later frame and this loop waits
                # forever.
                while (
                    self.frames_np is None
                    and not self.reset_requested.is_set()
                    and not self.exit
                ):
                    self.frames_ready.wait(timeout=self.FIRST_FRAME_WAIT_TIMEOUT_S)
                continue

            if self.clip_audio:
                self.clip_audio_if_no_valid_segment()

            input_bytes, duration = self.get_audio_chunk_for_processing()
            if duration < 1.0:
                self.frames_ready.clear()
                self.frames_ready.wait(timeout=self.AUDIO_WAIT_TIMEOUT_S)
                continue
            try:
                input_sample = input_bytes.copy()
                t0 = time.time()
                result = self.transcribe_audio(input_sample)

                if result is None or self.language is None:
                    self.skip_audio(duration)
                    self.frames_ready.clear()
                    self.frames_ready.wait(timeout=self.VOICE_WAIT_TIMEOUT_S)
                    continue
                wl_metrics.track_transcription_latency(time.time() - t0)
                wl_metrics.track_audio_processed(duration)
                self.handle_transcription_output(result, duration)

            except TimeoutError as e:
                logging.error(f"[ERROR]: Dropping {duration:.1f}s of audio: {e}")
                wl_metrics.track_error("transcription")
                self.skip_audio(duration)
            except Exception as e:
                logging.error(f"[ERROR]: Failed to transcribe audio chunk: {e}")
                wl_metrics.track_error("transcription")
                time.sleep(self.ERROR_BACKOFF_S)

    def request_transcript_reset(self):
        """
        Ask for a transcript reset from another thread.

        The receive thread only sets the flag; :meth:`speech_to_text` applies
        the reset at the top of its loop.
        """
        self.reset_requested.set()

    def apply_pending_reset(self):
        """
        Apply a transcript reset requested with :meth:`request_transcript_reset`.

        Returns:
            bool: True when a pending reset was applied.
        """
        if not self.reset_requested.is_set():
            return False
        self.reset_transcript()
        return True

    def reset_transcript(self):
        """
        Clear the accumulated transcript and audio state, then acknowledge the reset.

        Must run on the transcription thread (see :meth:`apply_pending_reset`), never
        from the receive thread, so a transcription in progress cannot add old
        segments to the new transcript.
        """
        with self.lock:
            # Frames that arrived after the reset request were parked by
            # add_frames; they belong to the new transcript, so swap them in
            # while clearing the flag under the same lock.
            pending_frames = self.pending_reset_frames
            self.pending_reset_frames = None
            self.reset_requested.clear()
            self.transcript = []
            self.text = []
            self.frames = b""
            self.frames_np = pending_frames
            self.frames_offset = 0.0
            self.timestamp_offset = 0.0
            self.current_out = ""
            self.prev_out = ""
            self.pending_segment = None
            self.same_output_count = 0
            self.end_time_for_same_output = None
            if pending_frames is None:
                self.frames_ready.clear()
            else:
                # There is already audio to process: keep the wake-up that a
                # clear() would drop.
                self.frames_ready.set()

        if self.translation_queue is not None:
            while True:
                try:
                    self.translation_queue.get_nowait()
                except queue.Empty:
                    break
        translation_client = getattr(self, "translation_client", None)
        if translation_client is not None:
            translation_client.translated_segments.clear()
            # Let the translation thread drop a segment it may already be
            # holding before it reaches the client after the reset.
            translation_client.reset_requested.set()

        try:
            self.websocket.send(json.dumps({
                "uid": self.client_uid,
                "message": self.TRANSCRIPT_RESET,
            }))
        except Exception as e:
            logging.error(f"[ERROR]: Sending transcript reset ack to client: {e}")

    def transcribe_audio(self, input_sample):
        raise NotImplementedError

    def handle_transcription_output(self, result, duration):
        raise NotImplementedError
    
    def format_segment(self, start, end, text, completed=False, speaker=None, words=None):
        """
        Formats a transcription segment with precise start and end times alongside the transcribed text.

        Args:
            start (float): The start time of the transcription segment in seconds.
            end (float): The end time of the transcription segment in seconds.
            text (str): The transcribed text corresponding to the segment.
            speaker (str, optional): Speaker label from diarization.
            words (list, optional): Word-level timestamps and probabilities.

        Returns:
            dict: A dictionary representing the formatted transcription segment, including
                'start' and 'end' times as strings with three decimal places and the 'text'
                of the transcription.
        """
        seg = {
            'start': "{:.3f}".format(start),
            'end': "{:.3f}".format(end),
            'text': text,
            'completed': completed,
        }
        if speaker is not None:
            seg['speaker'] = speaker
        if words is not None:
            seg['words'] = words
        return seg

    def add_frames(self, frame_np):
        """
        Add audio frames to the ongoing audio stream buffer.

        This method is responsible for maintaining the audio stream buffer, allowing the continuous addition
        of audio frames as they are received. It also ensures that the buffer does not exceed a specified size
        to prevent excessive memory usage. When the first frame arrives, it also wakes the transcription
        thread so processing can begin.

        If the buffer size exceeds a threshold (45 seconds of audio data), it discards the oldest 30 seconds
        of audio data to maintain a reasonable buffer size. If the buffer is empty, it initializes it with the provided
        audio frame. The audio stream buffer is used for real-time processing of audio data for transcription.

        Args:
            frame_np (numpy.ndarray): The audio frame data as a NumPy array.

        """
        with self.lock:
            if self.reset_requested.is_set():
                # The transcript thread will clear frames_np when it reaches
                # apply_pending_reset; park this audio so it is not dropped
                # with the old buffer.
                if self.pending_reset_frames is None:
                    self.pending_reset_frames = frame_np.copy()
                else:
                    self.pending_reset_frames = np.concatenate(
                        (self.pending_reset_frames, frame_np), axis=0)
                self.frames_ready.set()
                return
            if self.frames_np is not None and self.frames_np.shape[0] > self.MAX_BUFFER_DURATION_S*self.RATE:
                self.frames_offset += float(self.BUFFER_TRIM_DURATION_S)
                self.frames_np = self.frames_np[int(self.BUFFER_TRIM_DURATION_S*self.RATE):]
                # check timestamp offset(should be >= self.frame_offset)
                # this basically means that there is no speech as timestamp offset hasn't updated
                # and is less than frame_offset
                if self.timestamp_offset < self.frames_offset:
                    self.timestamp_offset = self.frames_offset
            if self.frames_np is None:
                self.frames_np = frame_np.copy()
            else:
                self.frames_np = np.concatenate((self.frames_np, frame_np), axis=0)
        self.frames_ready.set()

    def clip_audio_if_no_valid_segment(self):
        """
        Update the timestamp offset based on audio buffer status.
        Clip audio if the current chunk exceeds 30 seconds, this basically implies that
        no valid segment for the last 30 seconds from whisper
        """
        with self.lock:
            if self.frames_np[int((self.timestamp_offset - self.frames_offset)*self.RATE):].shape[0] > self.CLIP_THRESHOLD_DURATION_S * self.RATE:
                duration = self.frames_np.shape[0] / self.RATE
                self.timestamp_offset = self.frames_offset + duration - self.CLIP_TAIL_DURATION_S

    def get_audio_chunk_for_processing(self):
        """
        Retrieves the next chunk of audio data for processing based on the current offsets.

        Calculates which part of the audio data should be processed next, based on
        the difference between the current timestamp offset and the frame's offset, scaled by
        the audio sample rate (RATE). It then returns this chunk of audio data along with its
        duration in seconds.

        Returns:
            tuple: A tuple containing:
                - input_bytes (np.ndarray): The next chunk of audio data to be processed.
                - duration (float): The duration of the audio chunk in seconds.
        """
        with self.lock:
            samples_take = max(0, (self.timestamp_offset - self.frames_offset) * self.RATE)
            input_bytes = self.frames_np[int(samples_take):].copy()
        duration = input_bytes.shape[0] / self.RATE
        return input_bytes, duration

    def prepare_segments(self, last_segment=None):
        """
        Prepares the segments of transcribed text to be sent to the client.

        This method compiles the recent segments of transcribed text, ensuring that only the
        specified number of the most recent segments are included. It also appends the most
        recent segment of text if provided (which is considered incomplete because of the possibility
        of the last word being truncated in the audio chunk).

        Args:
            last_segment (str, optional): The most recent segment of transcribed text to be added
                                          to the list of segments. Defaults to None.

        Returns:
            list: A list of transcribed text segments to be sent to the client.
        """
        segments = []
        if len(self.transcript) >= self.send_last_n_segments:
            segments = self.transcript[-self.send_last_n_segments:].copy()
        else:
            segments = self.transcript.copy()
        if last_segment is not None:
            segments = segments + [last_segment]
        return segments

    def get_audio_chunk_duration(self, input_bytes):
        """
        Calculates the duration of the provided audio chunk.

        Args:
            input_bytes (numpy.ndarray): The audio chunk for which to calculate the duration.

        Returns:
            float: The duration of the audio chunk in seconds.
        """
        return input_bytes.shape[0] / self.RATE

    def send_transcription_to_client(self, segments):
        """
        Sends the specified transcription segments to the client over the websocket connection.

        This method formats the transcription segments into a JSON object and attempts to send
        this object to the client. If an error occurs during the send operation, it logs the error.

        If a ``segment_post_processor`` callable is set, partial segments are passed through it
        before sending. Completed segments already went through it when they were committed.

        Returns:
            segments (list): A list of transcription segments to be sent to the client.
        """
        try:
            # post-processors can edit in place, and the partial is also pending_segment, which completes later
            segments = [
                seg if seg.get("completed")
                else apply_segment_post_processor(self.segment_post_processor, copy.deepcopy(seg))
                for seg in segments
            ]
        except Exception as e:
            # post-processors can redact text, so an unprocessed partial is not sent
            logging.error(f"[ERROR]: segment_post_processor failed, partial segment not sent: {e}")
            return

        try:
            self.websocket.send(
                json.dumps({
                    "uid": self.client_uid,
                    "segments": segments,
                })
            )
            for seg in segments:
                wl_metrics.track_segment_emitted(completed=seg.get("completed", False))
        except ConnectionClosed:
            # the client hung up while this batch was on its way out, which is
            # what a normal disconnect looks like from here
            logging.info("Client gone before the last segments were sent")
        except Exception as e:
            logging.error(f"[ERROR]: Sending data to client: {e}")

    def skip_audio(self, duration):
        if self.pending_segment is not None:
            self.complete_pending_segment()
        self.timestamp_offset += duration

    def commit_completed_segment(self, completed_segment):
        try:
            completed_segment = apply_segment_post_processor(self.segment_post_processor, completed_segment)
        except Exception as e:
            # post-processors can redact text, so an unprocessed segment is not stored, sent or translated
            logging.error(f"[ERROR]: segment_post_processor failed, completed segment dropped: {e}")
            return
        self.transcript.append(completed_segment)
        if self.translation_queue:
            try:
                self.translation_queue.put(completed_segment.copy(), timeout=0.1)
            except queue.Full:
                logging.warning("Translation queue is full, skipping segment")

    def complete_pending_segment(self):
        completed_segment = {**self.pending_segment, "completed": True}
        if "speaker" not in completed_segment:
            speaker = self._identify_speaker_between(
                float(completed_segment["start"]), float(completed_segment["end"])
            )
            if speaker is not None:
                completed_segment["speaker"] = speaker
        self.pending_segment = None
        self.text.append(completed_segment["text"])
        if float(completed_segment["start"]) < float(completed_segment["end"]):
            self.commit_completed_segment(completed_segment)
        self.current_out = ""
        self.prev_out = ""
        self.same_output_count = 0
        self.end_time_for_same_output = None
        segments = self.prepare_segments()
        if segments:
            self.send_transcription_to_client(segments)

    def finish_stream(self):
        self.exit = True
        self.frames_ready.set()
        self.trans_thread.join()
        self.apply_pending_reset()
        self.stream_ended = True
        if self.frames_np is None:
            return
        input_bytes, duration = self.get_audio_chunk_for_processing()
        try:
            if duration > 0:
                result = self.transcribe_audio(input_bytes)
                if result is not None and self.language is not None:
                    self.handle_transcription_output(result, duration)
        finally:
            if self.pending_segment is not None:
                self.complete_pending_segment()

    def finalize(self):
        """
        Run the optional end-of-stream finalizer and send its result, if any.

        Called once when the audio stream ends and the socket is still open. If
        ``transcript_finalizer`` is set, it receives the accumulated transcript and
        may return a dict that is sent to the client (merged with the client uid).
        """
        if self.transcript_finalizer is None:
            return
        try:
            payload = self.transcript_finalizer(self.transcript)
        except Exception as e:
            logging.error(f"[ERROR]: transcript_finalizer failed: {e}")
            return
        if not payload:
            return
        try:
            self.websocket.send(json.dumps({"uid": self.client_uid, **payload}))
        except Exception as e:
            logging.error(f"[ERROR]: Sending finalizer result to client: {e}")

    def disconnect(self):
        """
        Notify the client of disconnection and send a disconnect message.

        This method sends a disconnect message to the client via the WebSocket connection to notify them
        that the transcription service is disconnecting gracefully.

        """
        self.websocket.send(json.dumps({
            "uid": self.client_uid,
            "message": self.DISCONNECT
        }))

    def cleanup(self):
        """
        Perform cleanup tasks before exiting the transcription service.

        This method performs necessary cleanup tasks, including stopping the transcription thread, marking
        the exit flag to indicate the transcription thread should exit gracefully, and destroying resources
        associated with the transcription process.

        """
        logging.info("Cleaning up.")
        self.exit = True
        self.frames_ready.set()
    
    def get_segment_no_speech_prob(self, segment):
        return getattr(segment, "no_speech_prob", 0)

    def get_segment_avg_logprob(self, segment):
        return getattr(segment, "avg_logprob", 0)

    def should_discard_segment(self, segment):
        """
        Whether whisper's own scores say a segment is not speech.

        A high no speech probability is the usual sign. Some models never give one: large-v3-turbo
        reports about 0 on any audio, so for those the average log probability is the only signal
        that catches phrases like "Thank you." made up from noise.
        """
        if self.get_segment_no_speech_prob(segment) > self.no_speech_thresh:
            return True
        return (
            self.avg_logprob_thresh is not None
            and self.get_segment_avg_logprob(segment) < self.avg_logprob_thresh
        )

    def get_segment_start(self, segment):
        return getattr(segment, "start", getattr(segment, "start_ts", 0))

    def get_segment_end(self, segment):
        return getattr(segment, "end", getattr(segment, "end_ts", 0))

    def _identify_speaker(self, segment):
        """Run diarization on a segment's audio slice if diarization is enabled.

        Returns:
            str or None: Speaker label, or None if diarization is disabled or audio unavailable.
        """
        return self._identify_speaker_between(
            self.timestamp_offset + self.get_segment_start(segment),
            self.timestamp_offset + self.get_segment_end(segment),
        )

    def _identify_speaker_between(self, start, end):
        """Run diarization on the audio between two stream times, in seconds."""
        if self.diarization is None or self.frames_np is None:
            return None
        try:
            start_sample = max(0, int((start - self.frames_offset) * self.RATE))
            end_sample = max(0, int((end - self.frames_offset) * self.RATE))
            audio_slice = self.frames_np[start_sample:end_sample]
            if len(audio_slice) < self.RATE * 0.3:
                return None
            return self.diarization.identify_speaker(audio_slice, self.RATE)
        except Exception as e:
            logging.error(f"Diarization error: {e}")
            return None

    def _extract_words(self, segment, time_offset):
        """Extracts word-level timestamps from a segment if word_timestamps is enabled."""
        if not self.word_timestamps:
            return None
        words = getattr(segment, "words", None)
        if not words:
            return None
        return [
            {
                "word": w.word,
                "start": "{:.3f}".format(time_offset + w.start),
                "end": "{:.3f}".format(time_offset + w.end),
                "probability": round(w.probability, 4),
            }
            for w in words
        ]

    def update_segments(self, segments, duration):
        """
        Processes the segments from Whisper and updates the transcript.
        Uses helper methods to account for differences between backends.
        
        Args:
            segments (list): List of segments returned by the transcriber.
            duration (float): Duration of the current audio chunk.
        
        Returns:
            dict or None: The last processed segment (if any).
        """
        offset = None
        self.current_out = ''
        last_segment = None

        # whisper may still revise the last segment while audio keeps arriving
        if self.stream_ended:
            completed_segments = segments
        elif len(segments) > 1 and not self.should_discard_segment(segments[-1]):
            completed_segments = segments[:-1]
        else:
            completed_segments = []
        for s in completed_segments:
            text_ = s.text
            self.text.append(text_)
            with self.lock:
                start = self.timestamp_offset + self.get_segment_start(s)
                end = self.timestamp_offset + min(duration, self.get_segment_end(s))
            if start >= end:
                continue
            if self.should_discard_segment(s):
                continue
            speaker = self._identify_speaker(s)
            words = self._extract_words(s, self.timestamp_offset)
            completed_segment = self.format_segment(start, end, text_, completed=True, speaker=speaker, words=words)
            self.commit_completed_segment(completed_segment)
            offset = min(duration, self.get_segment_end(s))

        # Process the last segment if it is not discarded.
        if not self.stream_ended and not self.should_discard_segment(segments[-1]):
            self.current_out += segments[-1].text
            words = self._extract_words(segments[-1], self.timestamp_offset)
            with self.lock:
                last_segment = self.format_segment(
                    self.timestamp_offset + self.get_segment_start(segments[-1]),
                    self.timestamp_offset + min(duration, self.get_segment_end(segments[-1])),
                    self.current_out,
                    completed=False,
                    words=words
                )

        # same text, but whisper now places it after the end saved at the first repeat: count again from here
        if self.end_time_for_same_output is not None and (
            self.end_time_for_same_output
            <= self.get_segment_start(segments[-1])
            < self.get_segment_end(segments[-1])
        ):
            self.prev_out = ''

        # Handle repeated output logic.
        if self.current_out.strip() == self.prev_out.strip() and self.current_out != '':
            self.same_output_count += 1

            # if we remove the audio because of same output on the nth repetition we might remove the
            # audio that's not yet transcribed so, capturing the time when it was repeated for the first time
            if self.end_time_for_same_output is None:
                self.end_time_for_same_output = self.get_segment_end(segments[-1])
            time.sleep(0.1)  # wait briefly for any new voice activity
        else:
            self.same_output_count = 0
            self.end_time_for_same_output = None

        # If the same incomplete segment is repeated too many times,
        # append it to the transcript and update the offset.
        if self.same_output_count > self.same_output_threshold:
            if not self.text or self.text[-1].strip().lower() != self.current_out.strip().lower():
                self.text.append(self.current_out)
                with self.lock:
                    start = self.timestamp_offset + self.get_segment_start(segments[-1])
                    end = self.timestamp_offset + min(duration, self.end_time_for_same_output)
                if start < end:
                    completed_segment = self.format_segment(
                        start,
                        end,
                        self.current_out,
                        completed=True,
                        speaker=self._identify_speaker_between(start, end),
                        words=last_segment.get("words"),
                    )
                    # post-processors can call methods that take self.lock, which is not reentrant
                    self.commit_completed_segment(completed_segment)

            self.current_out = ''
            offset = min(duration, self.end_time_for_same_output)
            self.same_output_count = 0
            last_segment = None
            self.end_time_for_same_output = None
        else:
            self.prev_out = self.current_out

        if offset is not None:
            with self.lock:
                self.timestamp_offset += offset

        if last_segment is not None or offset is not None:
            self.pending_segment = last_segment
        self._trim_transcript()
        return last_segment

    def _trim_transcript(self):
        """Trims transcript and text lists to prevent unbounded memory growth."""
        if len(self.transcript) > self.MAX_TRANSCRIPT_LENGTH:
            self.transcript = self.transcript[-self.MAX_TRANSCRIPT_LENGTH:]
        if len(self.text) > self.MAX_TRANSCRIPT_LENGTH:
            self.text = self.text[-self.MAX_TRANSCRIPT_LENGTH:]
