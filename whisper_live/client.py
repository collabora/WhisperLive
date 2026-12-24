import os
import shutil
import signal
import wave

import logging
import numpy as np
import pyaudio
import threading
import json
import websocket
import uuid
import time
import av
from typing import Callable, Literal, Optional
import whisper_live.utils as utils


class Client:
    """
    Handles communication with a server using WebSocket.
    """
    INSTANCES = {}
    END_OF_AUDIO = "END_OF_AUDIO"
    NORMAL_CLOSURE = 1000
    TIMESTAMPED_BACKENDS = ("faster_whisper", "openvino")

    def __init__(
        self,
        host=None,
        port=None,
        lang=None,
        translate=False,
        model="small",
        srt_file_path="output.srt",
        use_vad=True,
        use_wss=False,
        log_transcription=True,
        send_last_n_segments=10,
        no_speech_thresh=0.45,
        clip_audio=False,
        same_output_threshold=10,
        transcription_callback=None,
        enable_translation=False,
        target_language="fr",
        translation_callback=None,
        translation_srt_file_path="output_translated.srt",
        enable_timestamps=False,
        display_segments=4,
        hotwords=None,
        enable_diarization=False,
        max_speakers=10,
        known_speakers=None,
        word_timestamps=False,
        max_retries=0,
        retry_delay=5,
        initial_prompt=None,
        vad_parameters=None,
        avg_logprob_thresh=None,
    ):
        """
        Initializes a Client instance for audio recording and streaming to a server.

        If host and port are not provided, the WebSocket connection will not be established.
        When translate is True, the task will be set to "translate" instead of "transcribe".
        he audio recording starts immediately upon initialization.

        Args:
            host (str): The hostname or IP address of the server.
            port (int): The port number for the WebSocket server.
            lang (str, optional): The selected language for transcription. Default is None.
            translate (bool, optional): Specifies if the task is translation. Default is False.
            model (str, optional): The whisper model to use (e.g., "small", "medium", "large"). Default is "small".
            srt_file_path (str, optional): The file path to save the output SRT file. Default is "output.srt".
            use_vad (bool, optional): Whether to enable voice activity detection. Default is True.
            log_transcription (bool, optional): Whether to log transcription output to the console. Default is True.
            send_last_n_segments (int, optional): Number of most recent segments to send to the client. Defaults to 10.
            no_speech_thresh (float, optional): Segments with no speech probability above this threshold will be discarded. Defaults to 0.45.
            avg_logprob_thresh (float, optional): Segments with an average log probability below this threshold will be
                discarded (faster_whisper backend). Useful with large-v3-turbo, whose no speech probability is always
                about 0. Defaults to None (off).
            clip_audio (bool, optional): Whether to clip audio with no valid segments. Defaults to False.
            same_output_threshold (int, optional): Number of repeated outputs before considering it as a valid segment. Defaults to 10.
            transcription_callback (callable, optional): A callback function to handle transcription results. Default is None.
            enable_translation (float, optional): Whether to enable translation from any to any language. Defaults to False.
            target_language (str, optional): Target language for translation. Defaults to 'fr'.
            translation_callback (callable, optional): A callback function to handle translation results. Default is None.
            translation_srt_file_path (str, optional): The file path to save the translated output SRT file. Default is "output_translated.srt".
            display_segments (int, optional): Number of recent transcript segments to display, and the maximum lines printed. Defaults to 4.
            initial_prompt (str, optional): Optional text to provide context to the model (e.g. domain vocabulary or names). Default is None.
            vad_parameters (dict, optional): Optional voice-activity-detection parameters passed to the server backend. Default is None.
            known_speakers (list, optional): Reference clips to enroll in the server's diarizer at connection
                time, as dicts of ``{"name": str, "audio_base64": str}`` where the audio is base64-encoded WAV
                bytes. Default is None.
            max_retries (int, optional): Number of reconnect attempts after an unexpected close. A close this
                client asked for, a normal close after the server sent DISCONNECT, and a server error are not
                retried. Default is 0.
            retry_delay (int, optional): Seconds to wait before each reconnect attempt. Default is 5.
        """
        self.recording = False
        self.task = "transcribe"
        self.uid = str(uuid.uuid4())
        self.waiting = False
        self.last_response_received = None
        self.disconnect_if_no_response_for = 15
        self.language = lang
        self.model = model
        self.server_error = False
        self.srt_file_path = srt_file_path
        self.use_vad = use_vad
        self.use_wss = use_wss
        self.last_segment = None
        self.last_received_segment = None
        self.log_transcription = log_transcription
        self.send_last_n_segments = send_last_n_segments
        self.no_speech_thresh = no_speech_thresh
        self.avg_logprob_thresh = avg_logprob_thresh
        self.clip_audio = clip_audio
        self.same_output_threshold = same_output_threshold
        self.transcription_callback = transcription_callback

        # Translation-specific attributes
        self.enable_translation = enable_translation
        self.target_language = target_language
        self.translation_callback = translation_callback
        self.translation_srt_file_path = translation_srt_file_path
        self.last_translated_segment = None

        self.initial_prompt = initial_prompt
        self.vad_parameters = vad_parameters

        if translate:
            self.task = "translate"
        self.enable_timestamps = enable_timestamps
        self.display_segments = display_segments
        self.hotwords = hotwords
        self.enable_diarization = enable_diarization
        self.max_speakers = max_speakers
        self.known_speakers = known_speakers or []
        self.word_timestamps = word_timestamps
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self._retry_count = 0
        self._client_initiated_close = False
        self._server_disconnect = False
        self.audio_bytes = None

        if host is not None and port is not None:
            self.host = host
            self.port = port
            socket_protocol = 'wss' if self.use_wss else "ws"
            self.socket_url = f"{socket_protocol}://{host}:{port}"
            self._create_websocket()
        else:
            print("[ERROR]: No host or port specified.")
            return

        Client.INSTANCES[self.uid] = self

        # start websocket client in a thread
        self.ws_thread = threading.Thread(target=self.client_socket.run_forever)
        self.ws_thread.daemon = True
        self.ws_thread.start()

        self.transcript = []
        self.translated_transcript = []
        print("[INFO]: * recording")

    def _create_websocket(self):
        """Creates a new WebSocketApp instance."""
        self._server_disconnect = False
        self.client_socket = websocket.WebSocketApp(
            self.socket_url,
            on_open=lambda ws: self.on_open(ws),
            on_message=lambda ws, message: self.on_message(ws, message),
            on_error=lambda ws, error: self.on_error(ws, error),
            on_close=lambda ws, close_status_code, close_msg: self.on_close(
                ws, close_status_code, close_msg
            ),
        )

    def handle_status_messages(self, message_data):
        """Handles server status messages."""
        status = message_data["status"]
        if status == "WAIT":
            self.waiting = True
            print(f"[INFO]: Server is full. Estimated wait time {round(message_data['message'])} minutes.")
        elif status == "ERROR":
            print(f"Message from Server: {message_data['message']}")
            self.server_error = True
        elif status == "WARNING":
            print(f"Message from Server: {message_data['message']}")

    def process_segments(self, segments, translated=False):
        """Processes transcript segments."""
        text = []
        for i, seg in enumerate(segments):
            if not text or text[-1] != seg["text"]:
                text.append(seg["text"].strip())
                if i == len(segments) - 1 and not seg.get("completed", False):
                    self.last_segment = seg
                elif self.server_backend in self.TIMESTAMPED_BACKENDS and seg.get("completed", False):
                    if translated:
                        if (not self.translated_transcript or float(seg['start']) >= float(self.translated_transcript[-1]['end'])):
                            self.translated_transcript.append(seg)
                    else:
                        if (not self.transcript or float(seg['start']) >= float(self.transcript[-1]['end'])):
                            self.transcript.append(seg)
        # update last received segment and last valid response time
        if not translated:
            # no trailing partial means the old one was completed or dropped
            if segments[-1].get("completed", False):
                self.last_segment = None
            if self.last_received_segment is None or self.last_received_segment != segments[-1]["text"]:
                self.last_response_received = time.time()
                self.last_received_segment = segments[-1]["text"]

        # call the transcription callback if provided
        if translated:
            if self.translation_callback and callable(self.translation_callback):
                try:
                    self.translation_callback(" ".join(text), segments) # string, list
                except Exception as e:
                    print(f"[WARN] translation_callback raised: {e}")
                return
        else:
            if self.transcription_callback and callable(self.transcription_callback):
                try:
                    self.transcription_callback(" ".join(text), segments) # string, list
                except Exception as e:
                    print(f"[WARN] transcription_callback raised: {e}")
                return

        if self.log_transcription:
            if self.enable_timestamps:
                original_text_with_timestamps = [
                    {"start": seg["start"], "end": seg["end"], "text": seg["text"]}
                    for seg in self.transcript[-self.display_segments:]]
                if self.last_segment is not None and not any(
                    data.get("text") == self.last_segment["text"]
                    for data in original_text_with_timestamps):
                    original_text_with_timestamps.append({
                        "start": self.last_segment["start"],
                        "end": self.last_segment["end"],
                        "text": self.last_segment["text"]
                    })
                utils.clear_screen()
                utils.print_transcript(original_text_with_timestamps, timestamps=True, max_lines=self.display_segments)

                if self.enable_translation:
                    print(f"\n\nTRANSLATION to {self.target_language}:")
                    utils.print_transcript([
                        {"start": seg["start"], "end": seg["end"], "text": seg["text"]}
                        for seg in self.translated_transcript[-self.display_segments:]
                    ], timestamps=True, max_lines=self.display_segments)

            else:
                original_text = [seg["text"] for seg in self.transcript[-self.display_segments:]]
                if self.last_segment is not None and self.last_segment["text"] not in original_text:
                    original_text.append(self.last_segment["text"])
                utils.clear_screen()
                utils.print_transcript(original_text, max_lines=self.display_segments)

                if self.enable_translation:
                    print(f"\n\nTRANSLATION to {self.target_language}:")
                    utils.print_transcript(
                        [seg["text"] for seg in self.translated_transcript[-self.display_segments:]],
                        translated=True, max_lines=self.display_segments)


    def on_message(self, ws, message):
        """
        Callback function called when a message is received from the server.

        It updates various attributes of the client based on the received message, including
        recording status, language detection, and server messages. If a disconnect message
        is received, it sets the recording status to False.

        Args:
            ws (websocket.WebSocketApp): The WebSocket client instance.
            message (str): The received message from the server.

        """
        message = json.loads(message)

        if self.uid != message.get("uid"):
            print("[ERROR]: invalid client uid")
            return

        if "status" in message.keys():
            self.handle_status_messages(message)
            return

        if "message" in message.keys() and message["message"] == "DISCONNECT":
            print("[INFO]: Server disconnected due to overtime.")
            self.recording = False
            self._server_disconnect = True

        if "message" in message.keys() and message["message"] == "SERVER_READY":
            self.last_response_received = time.time()
            self.recording = True
            self.server_backend = message["backend"]
            print(f"[INFO]: Server Running with backend {self.server_backend}")
            return

        if "message" in message.keys() and message["message"] == "TRANSCRIPT_RESET":
            self.transcript = []
            self.translated_transcript = []
            self.last_segment = None
            self.last_received_segment = None
            self.last_translated_segment = None
            print("[INFO]: Transcript reset")
            return

        if "language" in message.keys():
            self.language = message.get("language")
            lang_prob = message.get("language_prob")
            print(
                f"[INFO]: Server detected language {self.language} with probability {lang_prob}"
            )
            return

        if "segments" in message.keys():
            self.process_segments(message["segments"])
        
        if "translated_segments" in message.keys():
            self.process_segments(message["translated_segments"], translated=True)

    def on_error(self, ws, error):
        print(f"[ERROR] WebSocket Error: {error}")
        self.server_error = True
        self.error_message = error

    def _should_reconnect(self, close_status_code):
        """Decide whether an ``on_close`` should be followed by a reconnect.

        Only unexpected closes are retried. A close this client asked for, a
        normal close after the server said ``DISCONNECT``, and a close following
        a server error are all treated as final.

        Args:
            close_status_code (int or None): The websocket close code.

        Returns:
            bool: True if a reconnect attempt should be made.
        """
        if self.max_retries <= 0 or self._retry_count >= self.max_retries:
            return False
        if self.server_error or self._client_initiated_close:
            return False
        if self._server_disconnect and close_status_code == self.NORMAL_CLOSURE:
            return False
        return True

    def on_close(self, ws, close_status_code, close_msg):
        print(f"[INFO]: Websocket connection closed: {close_status_code}: {close_msg}")
        self.recording = False
        self.waiting = False

        if self._should_reconnect(close_status_code):
            self._retry_count += 1
            print(f"[INFO]: Reconnecting ({self._retry_count}/{self.max_retries}) in {self.retry_delay}s...")
            time.sleep(self.retry_delay)
            self._create_websocket()
            self.ws_thread = threading.Thread(target=self.client_socket.run_forever)
            self.ws_thread.daemon = True
            self.ws_thread.start()

    def on_open(self, ws):
        """
        Callback function called when the WebSocket connection is successfully opened.

        Sends an initial configuration message to the server, including client UID,
        language selection, and task type.

        Args:
            ws (websocket.WebSocketApp): The WebSocket client instance.

        """
        print("[INFO]: Opened connection")
        ws.send(
            json.dumps(
                {
                    "uid": self.uid,
                    "language": self.language,
                    "task": self.task,
                    "model": self.model,
                    "use_vad": self.use_vad,
                    "send_last_n_segments": self.send_last_n_segments,
                    "no_speech_thresh": self.no_speech_thresh,
                    "avg_logprob_thresh": self.avg_logprob_thresh,
                    "clip_audio": self.clip_audio,
                    "same_output_threshold": self.same_output_threshold,
                    "enable_translation": self.enable_translation,
                    "target_language": self.target_language,
                    "hotwords": self.hotwords,
                    "enable_diarization": self.enable_diarization,
                    "max_speakers": self.max_speakers,
                    "known_speakers": self.known_speakers,
                    "word_timestamps": self.word_timestamps,
                    "initial_prompt": self.initial_prompt,
                    "vad_parameters": self.vad_parameters,
                }
            )
        )

    def reset_transcript(self):
        """
        Ask the server to start a fresh transcript on the current connection.

        Audio is always sent as binary frames, so the request goes as a text
        control frame. The local transcript is cleared when the server
        acknowledges with ``TRANSCRIPT_RESET``.

        Returns:
            bool: True when the request was sent.
        """
        if not self.recording:
            return False
        self.client_socket.send(json.dumps({"reset_transcript": True}))
        return True

    def send_packet_to_server(self, message):
        """
        Send an audio packet to the server using WebSocket.

        Args:
            message (bytes): The audio data packet in bytes to be sent to the server.

        Raises:
            Exception: If the WebSocket fails to send the packet.

        """
        if message == Client.END_OF_AUDIO.encode("utf-8"):
            self._client_initiated_close = True
        self.client_socket.send(message, websocket.ABNF.OPCODE_BINARY)

    def close_websocket(self):
        """
        Close the WebSocket connection and join the WebSocket thread.

        First attempts to close the WebSocket connection using `self.client_socket.close()`. After
        closing the connection, it joins the WebSocket thread to ensure proper termination.

        """
        self._client_initiated_close = True
        try:
            self.client_socket.close()
        except Exception as e:
            print("[ERROR]: Error closing WebSocket:", e)

        try:
            self.ws_thread.join()
        except Exception as e:
            print("[ERROR:] Error joining WebSocket thread:", e)

    def get_client_socket(self):
        """
        Get the WebSocket client socket instance.

        Returns:
            WebSocketApp: The WebSocket client socket instance currently in use by the client.
        """
        return self.client_socket

    def write_srt_file(self, output_path="output.srt"):
        """
        Writes out the transcript in .srt format.

        Args:
            message (output_path, optional): The path to the target file.  Default is "output.srt".

        """
        if self.server_backend in self.TIMESTAMPED_BACKENDS:
            if not self.transcript and self.last_segment is not None:
                self.transcript.append(self.last_segment)
            elif self.last_segment and self.transcript[-1]["text"] != self.last_segment["text"]:
                self.transcript.append(self.last_segment)
            utils.create_srt_file(self.transcript, output_path)

        if self.enable_translation:
            utils.create_srt_file(self.translated_transcript, self.translation_srt_file_path)

    def wait_before_disconnect(self):
        """Waits a bit before disconnecting in order to process pending responses."""
        assert self.last_response_received
        while time.time() - self.last_response_received < self.disconnect_if_no_response_for:
            continue


class CtrlCFlag:
    """
    Context manager that turns Ctrl+C into a flag, so that a KeyboardInterrupt cannot cut short the saving of a
    recording. It is only raised inside `interruptible()`, to get out of a call that blocks.

    Attributes:
        received (bool): Whether Ctrl+C was pressed.
        can_raise (bool): Whether the next Ctrl+C also raises KeyboardInterrupt.
    """
    def __init__(self):
        self.received = False
        self.can_raise = False
        self.previous_handler = None

    def __enter__(self):
        handler = signal.getsignal(signal.SIGINT)
        # only the main thread gets KeyboardInterrupt, and only it may set a signal handler
        if callable(handler) and threading.current_thread() is threading.main_thread():
            self.previous_handler = handler
            signal.signal(signal.SIGINT, self.handle)
        return self

    def __exit__(self, *exc_info):
        self.restore()

    def restore(self):
        """Give Ctrl+C its previous effect again."""
        # the application's handler may have installed another one
        if self.previous_handler is not None and signal.getsignal(signal.SIGINT) == self.handle:
            signal.signal(signal.SIGINT, self.previous_handler)

    def handle(self, signum, frame):
        # cleared first, so that a second Ctrl+C cannot raise while the first one is being handled
        can_raise, self.can_raise = self.can_raise, False
        try:
            self.previous_handler(signum, frame)
        except KeyboardInterrupt:
            self.received = True
            if can_raise:
                raise
        else:
            self.can_raise = can_raise

    def interruptible(self, function, *args):
        """Call a function that Ctrl+C can interrupt, unless Ctrl+C was already pressed."""
        try:
            self.can_raise = True
            if not self.received:
                function(*args)
        finally:
            self.can_raise = False


class TranscriptionTeeClient:
    """
    Client for handling audio recording, streaming, and transcription tasks via one or more
    WebSocket connections.

    Acts as a high-level client for audio transcription tasks using a WebSocket connection. It can be used
    to send audio data for transcription to one or more servers, and receive transcribed text segments.
    Args:
        clients (list): one or more previously initialized Client instances

    Attributes:
        clients (list): the underlying Client instances responsible for handling WebSocket connections.
    """
    def __init__(self, clients, save_output_recording=False, output_recording_filename="./output_recording.wav", mute_audio_playback=False):
        self.clients = clients
        if not self.clients:
            raise Exception("At least one client is required.")
        self.chunk = 4096
        self.format = pyaudio.paInt16
        self.channels = 1
        self.rate = 16000
        self.record_seconds = 60000
        self.save_output_recording = save_output_recording
        self.output_recording_filename = output_recording_filename
        self.mute_audio_playback = mute_audio_playback
        self.frames = b""
        self.chunk_threads = []
        self.p = pyaudio.PyAudio()
        self.stream = None

    def __call__(self, audio=None, rtsp_url=None, hls_url=None, save_file=None):
        """
        Start the transcription process.

        Initiates the transcription process by connecting to the server via a WebSocket. It waits for the server
        to be ready to receive audio data and then sends audio for transcription. If an audio file is provided, it
        will be played and streamed to the server; otherwise, it will perform live recording.

        Args:
            audio (str, optional): Path to an audio file for transcription. Default is None, which triggers live recording.

        """
        assert sum(
            source is not None for source in [audio, rtsp_url, hls_url]
        ) <= 1, 'You must provide only one selected source'

        print("[INFO]: Waiting for server ready ...")
        for client in self.clients:
            while not client.recording:
                if client.waiting or client.server_error:
                    self.close_all_clients()
                    return

        print("[INFO]: Server Ready!")
        if hls_url is not None:
            self.process_hls_stream(hls_url, save_file)
        elif audio is not None:
            resampled_file = utils.resample(audio)
            try:
                self.play_file(resampled_file)
            finally:
                os.remove(resampled_file)
        elif rtsp_url is not None:
            self.process_rtsp_stream(rtsp_url)
        else:
            self.record()

    def close_all_clients(self):
        """Closes all client websockets."""
        for client in self.clients:
            client.close_websocket()

    def write_all_clients_srt(self):
        """Writes out .srt files for all clients."""
        for client in self.clients:
            client.write_srt_file(client.srt_file_path)

    def reset_transcripts(self):
        """Ask every client to start a fresh transcript on its current connection."""
        for client in self.clients:
            client.reset_transcript()

    def multicast_packet(self, packet, unconditional=False):
        """
        Sends an identical packet via all clients.

        Args:
            packet (bytes): The audio data packet in bytes to be sent.
            unconditional (bool, optional): If true, send regardless of whether clients are recording.  Default is False.
        """
        for client in self.clients:
            if (unconditional or client.recording):
                client.send_packet_to_server(packet)

    def play_file(self, filename):
        """
        Play an audio file and send it to the server for processing.

        Reads an audio file, plays it through the audio output, and simultaneously sends
        the audio data to the server for processing. It uses PyAudio to create an audio
        stream for playback. The audio data is read from the file in chunks, converted to
        floating-point format, and sent to the server using WebSocket communication.
        This method is typically used when you want to process pre-recorded audio and send it
        to the server in real-time.

        Args:
            filename (str): The path to the audio file to be played and sent to the server.
        """

        # read audio and create pyaudio stream
        with wave.open(filename, "rb") as wavfile:
            if self.mute_audio_playback:
                self.stream = None
            else:
                self.stream = self.p.open(
                    format=self.p.get_format_from_width(wavfile.getsampwidth()),
                    channels=wavfile.getnchannels(),
                    rate=wavfile.getframerate(),
                    input=True,
                    output=True,
                    frames_per_buffer=self.chunk,
                )

            chunk_duration = self.chunk / float(wavfile.getframerate())
            try:
                while any(client.recording for client in self.clients):
                    data = wavfile.readframes(self.chunk)
                    if data == b"":
                        break

                    audio_array = self.bytes_to_float_array(data)
                    self.multicast_packet(audio_array.tobytes())
                    if self.mute_audio_playback:
                        time.sleep(chunk_duration)
                    else:
                        self.stream.write(data)
    
                wavfile.close()

                for client in self.clients:
                    client.wait_before_disconnect()
                self.multicast_packet(Client.END_OF_AUDIO.encode('utf-8'), True)
                self.write_all_clients_srt()
                if self.stream:
                    self.stream.close()
                self.close_all_clients()

            except KeyboardInterrupt:
                wavfile.close()
                self.stream.stop_stream()
                self.stream.close()
                self.p.terminate()
                self.close_all_clients()
                self.write_all_clients_srt()
                print("[INFO]: Keyboard interrupt.")

    def process_rtsp_stream(self, rtsp_url):
        """
        Connect to an RTSP source, process the audio stream, and send it for transcription.

        Args:
            rtsp_url (str): The URL of the RTSP stream source.
        """
        print("[INFO]: Connecting to RTSP stream...")
        try:
            container = av.open(rtsp_url, format="rtsp", options={"rtsp_transport": "tcp"})
            self.process_av_stream(container, stream_type="RTSP")
        except Exception as e:
            print(f"[ERROR]: Failed to process RTSP stream: {e}")
        finally:
            for client in self.clients:
                client.wait_before_disconnect()
            self.multicast_packet(Client.END_OF_AUDIO.encode('utf-8'), True)
            self.close_all_clients()
            self.write_all_clients_srt()
        print("[INFO]: RTSP stream processing finished.")

    def process_hls_stream(self, hls_url, save_file=None):
        """
        Connect to an HLS source, process the audio stream, and send it for transcription.

        Args:
            hls_url (str): The URL of the HLS stream source.
            save_file (str, optional): Local path to save the network stream.
        """
        print("[INFO]: Connecting to HLS stream...")
        try:
            container = av.open(hls_url, format="hls")
            self.process_av_stream(container, stream_type="HLS", save_file=save_file)
        except Exception as e:
            print(f"[ERROR]: Failed to process HLS stream: {e}")
        finally:
            for client in self.clients:
                client.wait_before_disconnect()
            self.multicast_packet(Client.END_OF_AUDIO.encode('utf-8'), True)
            self.close_all_clients()
            self.write_all_clients_srt()
        print("[INFO]: HLS stream processing finished.")

    def process_av_stream(self, container, stream_type, save_file=None):
        """
        Process an AV container stream and send audio packets to the server.

        Args:
            container (av.container.InputContainer): The input container to process.
            stream_type (str): The type of stream being processed ("RTSP" or "HLS").
            save_file (str, optional): Local path to save the stream. Default is None.
        """
        audio_stream = next((s for s in container.streams if s.type == "audio"), None)
        if not audio_stream:
            print(f"[ERROR]: No audio stream found in {stream_type} source.")
            return

        output_container = None
        if save_file:
            output_container = av.open(save_file, mode="w")
            output_audio_stream = output_container.add_stream(codec_name="pcm_s16le", rate=self.rate)
            output_audio_stream.layout = "mono"

        try:
            for frame in self.resample_av_stream(container, audio_stream):
                audio_array = self.bytes_to_float_array(frame.to_ndarray().tobytes())
                self.multicast_packet(audio_array.tobytes())

                if output_container:
                    output_container.mux(output_audio_stream.encode(frame))
            if output_container:
                output_container.mux(output_audio_stream.encode(None))
        except Exception as e:
            print(f"[ERROR]: Error during {stream_type} stream processing: {e}")
        finally:
            # Wait for server to send any leftover transcription.
            time.sleep(5)
            self.multicast_packet(Client.END_OF_AUDIO.encode('utf-8'), True)
            if output_container:
                output_container.close()
            container.close()

    def resample_av_stream(self, container, audio_stream):
        """
        Decode an audio stream into the 16 kHz mono 16-bit frames the server expects.

        Args:
            container (av.container.InputContainer): The input container to read from.
            audio_stream (av.audio.stream.AudioStream): The stream of the container to decode.

        Yields:
            av.AudioFrame: The resampled audio frames.
        """
        resampler = av.AudioResampler(format="s16", layout="mono", rate=self.rate)
        for packet in container.demux(audio_stream):
            for frame in packet.decode():
                frame.pts = None
                yield from resampler.resample(frame)
        yield from resampler.resample(None)

    def save_chunk(self, n_audio_file):
        """
        Saves the current audio frames to a WAV file in a separate thread.

        Args:
        n_audio_file (int): The index of the audio file which determines the filename.
                            This helps in maintaining the order and uniqueness of each chunk.
        """
        t = threading.Thread(
            target=self.write_audio_frames_to_file,
            args=(self.frames[:], f"chunks/{n_audio_file}.wav",),
        )
        t.start()
        self.chunk_threads.append(t)

    def save_recording(self, n_audio_file):
        """
        Saves the audio frames not yet written to a chunk and combines all chunks
        into the output recording, if `save_output_recording` is set and there is any audio.

        Args:
        n_audio_file (int): The index of the next chunk file, used for the remaining audio frames.
        """
        if not self.save_output_recording:
            return
        if len(self.frames):
            self.write_audio_frames_to_file(
                self.frames[:], f"chunks/{n_audio_file}.wav"
            )
            n_audio_file += 1
        for t in self.chunk_threads:
            t.join()
        if n_audio_file:
            self.write_output_recording(n_audio_file)
        else:
            # no audio: do not replace the output of an earlier recording with an empty one
            shutil.rmtree("chunks")

    def finalize_recording(self):
        """
        Finalizes the recording process after Ctrl+C by closing the audio stream and the
        clients, and writing the transcripts. `record()` saves the recording itself before.
        """
        self.stream.stop_stream()
        self.stream.close()
        self.p.terminate()
        self.close_all_clients()
        self.write_all_clients_srt()

    def record(self):
        """
        Record audio data from the input stream and save it to a WAV file.

        Continuously records audio data from the input stream, sends it to the server via a WebSocket
        connection, and simultaneously saves it to multiple WAV files in chunks. It stops recording when
        the `RECORD_SECONDS` duration is reached or when the `RECORDING` flag is set to `False`.

        Audio data is saved in chunks to the "chunks" directory. Each chunk is saved as a separate WAV file.
        The recording will continue until the specified duration is reached or until the `RECORDING` flag is set to `False`.
        The recording process can be interrupted by sending a KeyboardInterrupt (e.g., pressing Ctrl+C). After recording,
        the method combines all the saved audio chunks into the specified `out_file`.
        """
        self.stream, microphone_rate = self.open_microphone()
        # one resampler for the whole recording, so chunk boundaries don't click
        resampler = av.AudioResampler(format="s16", layout="mono", rate=self.rate)
        n_audio_file = 0
        self.frames = b""
        self.chunk_threads = []
        if self.save_output_recording:
            if os.path.exists("chunks"):
                shutil.rmtree("chunks")
            os.makedirs("chunks")
        with CtrlCFlag() as ctrl_c:
            try:
                for _ in range(0, int(microphone_rate / self.chunk * self.record_seconds)):
                    if ctrl_c.received or not any(client.recording for client in self.clients):
                        break
                    data = self.stream.read(self.chunk, exception_on_overflow=False)
                    data = self.resample_microphone_chunk(resampler, data, microphone_rate)
                    self.frames += data

                    audio_array = self.bytes_to_float_array(data)

                    # sending blocks for as long as the server does not read
                    ctrl_c.interruptible(self.multicast_packet, audio_array.tobytes())

                    # save frames if more than a minute
                    if len(self.frames) > 60 * self.rate:
                        if self.save_output_recording:
                            self.save_chunk(n_audio_file)
                            n_audio_file += 1
                        self.frames = b""
            except KeyboardInterrupt:
                ctrl_c.received = True
            finally:
                # save first, as closing the stream and the clients can fail or hang
                try:
                    self.save_recording(n_audio_file)
                finally:
                    if not ctrl_c.received:
                        self.stream.close()
                        self.write_all_clients_srt()
                    if ctrl_c.received:
                        # the audio is safe now, and closing a client can hang
                        ctrl_c.restore()
                        self.finalize_recording()

    def open_microphone(self):
        stream_options = dict(format=self.format, channels=self.channels, input=True, frames_per_buffer=self.chunk)
        try:
            return self.p.open(rate=self.rate, **stream_options), self.rate
        except OSError as error:
            if error.errno != pyaudio.paInvalidSampleRate:
                raise
        device_rate = int(self.p.get_default_input_device_info()["defaultSampleRate"])
        print(f"[WARN]: Microphone does not support {self.rate} Hz, recording at {device_rate} Hz and resampling.")
        return self.p.open(rate=device_rate, **stream_options), device_rate

    @staticmethod
    def resample_microphone_chunk(resampler, data, microphone_rate):
        samples = np.frombuffer(data, dtype=np.int16).reshape(1, -1)
        frame = av.AudioFrame.from_ndarray(samples, format="s16", layout="mono")
        frame.sample_rate = microphone_rate
        return b"".join(resampled.to_ndarray().tobytes() for resampled in resampler.resample(frame))

    def write_audio_frames_to_file(self, frames, file_name):
        """
        Write audio frames to a WAV file.

        The WAV file is created or overwritten with the specified name. The audio frames should be
        in the correct format and match the specified channel, sample width, and sample rate.

        Args:
            frames (bytes): The audio frames to be written to the file.
            file_name (str): The name of the WAV file to which the frames will be written.

        """
        with wave.open(file_name, "wb") as wavfile:
            wavfile: wave.Wave_write
            wavfile.setnchannels(self.channels)
            wavfile.setsampwidth(2)
            wavfile.setframerate(self.rate)
            wavfile.writeframes(frames)

    def write_output_recording(self, n_audio_file):
        """
        Combine and save recorded audio chunks into a single WAV file.

        The individual audio chunk files are expected to be located in the "chunks" directory. Reads each chunk
        file, appends its audio data to the final recording, and then deletes the chunk file. After combining
        and saving, the final recording is stored in the specified `out_file`.


        Args:
            n_audio_file (int): The number of audio chunk files to combine.
            out_file (str): The name of the output WAV file to save the final recording.

        """
        input_files = [
            f"chunks/{i}.wav"
            for i in range(n_audio_file)
            if os.path.exists(f"chunks/{i}.wav")
        ]
        with wave.open(self.output_recording_filename, "wb") as wavfile:
            wavfile: wave.Wave_write
            wavfile.setnchannels(self.channels)
            wavfile.setsampwidth(2)
            wavfile.setframerate(self.rate)
            for in_file in input_files:
                with wave.open(in_file, "rb") as wav_in:
                    while True:
                        data = wav_in.readframes(self.chunk)
                        if data == b"":
                            break
                        wavfile.writeframes(data)
                # remove this file
                os.remove(in_file)
        wavfile.close()
        # clean up temporary directory to store chunks
        if os.path.exists("chunks"):
            shutil.rmtree("chunks")

    @staticmethod
    def bytes_to_float_array(audio_bytes):
        """
        Convert audio data from bytes to a NumPy float array.

        It assumes that the audio data is in 16-bit PCM format. The audio data is normalized to
        have values between -1 and 1.

        Args:
            audio_bytes (bytes): Audio data in bytes.

        Returns:
            np.ndarray: A NumPy array containing the audio data as float values normalized between -1 and 1.
        """
        raw_data = np.frombuffer(buffer=audio_bytes, dtype=np.int16)
        return raw_data.astype(np.float32) / 32768.0


class TranscriptionClient(TranscriptionTeeClient):
    """
    Client for handling audio transcription tasks via a single WebSocket connection.

    Acts as a high-level client for audio transcription tasksoutput_transcription_path using a WebSocket connection. It can be used
    to send audio data for transcription to a server and receive transcribed text segments.

    Args:
        host (str): The hostname or IP address of the server.
        port (int): The port number to connect to on the server.
        lang (str, optional): The primary language for transcription. Default is None, which defaults to English ('en').
        translate (bool, optional): If True, the task will be translation instead of transcription. Default is False.
        model (str, optional): The whisper model to use (e.g., "small", "base"). Default is "small".
        use_vad (bool, optional): Whether to enable voice activity detection. Default is True.
        save_output_recording (bool, optional): Whether to save the microphone recording. Default is False.
        output_recording_filename (str, optional): Path to save the output recording WAV file. Default is "./output_recording.wav".
        output_transcription_path (str, optional): File path to save the output transcription (SRT file). Default is "./output.srt".
        log_transcription (bool, optional): Whether to log transcription output to the console. Default is True.
        mute_audio_playback (bool, optional): If True, mutes audio playback during file playback. Default is False.
        send_last_n_segments (int, optional): Number of most recent segments to send to the client. Defaults to 10.
        no_speech_thresh (float, optional): Segments with no speech probability above this threshold will be discarded. Defaults to 0.45.
        avg_logprob_thresh (float, optional): Segments with an average log probability below this threshold will be
            discarded (faster_whisper backend). Useful with large-v3-turbo, whose no speech probability is always
            about 0. Defaults to None (off).
        clip_audio (bool, optional): Whether to clip audio with no valid segments. Defaults to False.
        same_output_threshold (int, optional): Number of repeated outputs before considering it as a valid segment. Defaults to 10.
        transcription_callback (callable, optional): A callback function to handle transcription results. Default is None.
        enable_translation (float, optional): Whether to enable translation from any to any language. Defaults to False.
        target_language (str, optional): Target language for translation. Defaults to 'fr'.
        translation_callback (callable, optional): A callback function to handle translation results. Default is None.
        translation_srt_file_path (str, optional): The file path to save the translated output SRT file. Default is "output_translated.srt".
        display_segments (int, optional): Number of recent transcript segments to display, and the maximum lines printed. Defaults to 4.

    Attributes:
        client (Client): An instance of the underlying Client class responsible for handling the WebSocket connection.

    Example:
        To create a TranscriptionClient and start transcription on microphone audio:
        ```python
        transcription_client = TranscriptionClient(host="localhost", port=9090)
        transcript = transcription_client()
        ```
    """
    def __init__(
        self,
        host,
        port,
        lang=None,
        translate=False,
        model="small",
        use_vad=True,
        use_wss=False,
        save_output_recording=False,
        output_recording_filename="./output_recording.wav",
        output_transcription_path="./output.srt",
        log_transcription=True,
        mute_audio_playback=False,
        send_last_n_segments=10,
        no_speech_thresh=0.45,
        clip_audio=False,
        same_output_threshold=10,
        transcription_callback=None,
        enable_translation=False,
        target_language="fr",
        translation_callback=None,
        translation_srt_file_path="./output_translated.srt",
        enable_timestamps=False,
        display_segments=4,
        hotwords=None,
        enable_diarization=False,
        max_speakers=10,
        word_timestamps=False,
        initial_prompt=None,
        vad_parameters=None,
        avg_logprob_thresh=None,
    ):

        self.client = Client(
            host,
            port,
            lang,
            translate,
            model,
            srt_file_path=output_transcription_path,
            use_vad=use_vad,
            use_wss=use_wss,
            log_transcription=log_transcription,
            send_last_n_segments=send_last_n_segments,
            no_speech_thresh=no_speech_thresh,
            clip_audio=clip_audio,
            same_output_threshold=same_output_threshold,
            transcription_callback=transcription_callback,
            enable_translation=enable_translation,
            target_language=target_language,
            translation_callback=translation_callback,
            translation_srt_file_path=translation_srt_file_path,
            enable_timestamps=enable_timestamps,
            display_segments=display_segments,
            hotwords=hotwords,
            enable_diarization=enable_diarization,
            max_speakers=max_speakers,
            word_timestamps=word_timestamps,
            initial_prompt=initial_prompt,
            vad_parameters=vad_parameters,
            avg_logprob_thresh=avg_logprob_thresh,
        )

        if save_output_recording and not output_recording_filename.endswith(".wav"):
            raise ValueError(f"Please provide a valid `output_recording_filename`: {output_recording_filename}")
        if not output_transcription_path.endswith(".srt"):
            raise ValueError(f"Please provide a valid `output_transcription_path`: {output_transcription_path}. The file extension should be `.srt`.")
        if not translation_srt_file_path.endswith(".srt"):
            raise ValueError(f"Please provide a valid `translation_srt_file_path`: {translation_srt_file_path}. The file extension should be `.srt`.")
        TranscriptionTeeClient.__init__(
            self,
            [self.client],
            save_output_recording=save_output_recording,
            output_recording_filename=output_recording_filename,
            mute_audio_playback=mute_audio_playback
        )

    def __call__(self, audio=None, rtsp_url=None, hls_url=None, save_file=None):
        """Run transcription and return the completed transcript as text."""
        super().__call__(audio=audio, rtsp_url=rtsp_url, hls_url=hls_url, save_file=save_file)
        return " ".join(segment["text"].strip() for segment in self.client.transcript)


PcmFormat = Literal["float32", "int16"]
PCM_SAMPLE_BYTES = {"float32": 4, "int16": 2}


class _HookedClient(Client):
    """Client subclass that exposes lifecycle callbacks not available on the base class."""

    def __init__(self, *args, on_session_started=None, on_error_hook=None, on_close_hook=None, **kwargs):
        self._on_session_started = on_session_started
        self._on_error_hook = on_error_hook
        self._on_close_hook = on_close_hook
        super().__init__(*args, **kwargs)

    def on_message(self, ws, message):
        was_recording = self.recording
        super().on_message(ws, message)
        if not was_recording and self.recording and self._on_session_started:
            self._on_session_started()

    def on_error(self, ws, error):
        # websocket-client surfaces the server's CLOSE control frame (opcode 8)
        # through on_error during shutdown; a normal close is not an error.
        if getattr(error, "opcode", None) == 8:
            return
        if self._on_error_hook:
            self._on_error_hook(error)
        super().on_error(ws, error)

    def on_close(self, ws, close_status_code, close_msg):
        if self._on_close_hook:
            self._on_close_hook()
        super().on_close(ws, close_status_code, close_msg)


class StreamingTranscriptionClient:
    """Feed raw PCM audio in chunks; receive partial and committed transcripts via callbacks.

    Args:
        host: WhisperLive server hostname.
        port: WhisperLive server port.
        lang: Language code (e.g. ``"en"``). ``None`` enables auto-detection.
        model: Whisper model size (``"tiny"``, ``"base"``, ``"small"``, ``"medium"``, ``"large"``).
        use_vad: Enable server-side voice activity detection.
        use_wss: Use ``wss://`` instead of ``ws://``.
        send_last_n_segments: How many recent segments the server echoes per update.
        no_speech_thresh: Segments with no-speech probability above this are discarded.
        avg_logprob_thresh: Segments with average log probability below this are discarded
            (faster_whisper backend; ``None`` turns it off). Useful with large-v3-turbo, whose
            no-speech probability is always about 0.
        clip_audio: Drop audio with no valid segments.
        same_output_threshold: Repeated identical outputs before a segment is committed.
        enable_translation: Enable post-transcription translation.
        target_language: Target language for translation (e.g. ``"fr"``).
        ready_timeout: Seconds to wait for ``SERVER_READY`` before raising ``TimeoutError``.
        on_session_started: Called once when the server is ready to receive audio.
        on_partial_transcript: Called on each in-progress segment update with ``(text, segments)``.
        on_committed_transcript: Called for each finalized segment with ``(text, segments)``.
        on_translation: Called for each translated segment with ``(text, segments)``.
        on_error: Called on WebSocket errors with the exception.
        on_close: Called when the connection closes.

    Example::

        client = StreamingTranscriptionClient(
            "localhost", 9090,
            lang="en",
            on_partial_transcript=lambda text, _: print(f"… {text}", end="\\r"),
            on_committed_transcript=lambda text, _: print(f"✓ {text}"),
        )
        with client:
            for chunk in my_audio_source:
                client.send(chunk, pcm_format="int16")
    """

    def __init__(
        self,
        host: str,
        port: int,
        *,
        lang: Optional[str] = None,
        model: str = "small",
        use_vad: bool = True,
        use_wss: bool = False,
        send_last_n_segments: int = 10,
        no_speech_thresh: float = 0.45,
        avg_logprob_thresh: Optional[float] = None,
        clip_audio: bool = False,
        same_output_threshold: int = 10,
        enable_translation: bool = False,
        target_language: str = "fr",
        ready_timeout: float = 30.0,
        on_session_started: Optional[Callable[[], None]] = None,
        on_partial_transcript: Optional[Callable[[str, list], None]] = None,
        on_committed_transcript: Optional[Callable[[str, list], None]] = None,
        on_translation: Optional[Callable[[str, list], None]] = None,
        on_error: Optional[Callable[[Exception], None]] = None,
        on_close: Optional[Callable[[], None]] = None,
    ):
        self._on_partial_transcript = on_partial_transcript
        self._on_committed_transcript = on_committed_transcript
        self._ready_timeout = ready_timeout
        self._closed = False
        self._transcript = []
        self._committed_keys = set()
        self._partial_samples = {}

        self._client = _HookedClient(
            host=host,
            port=port,
            lang=lang,
            model=model,
            use_vad=use_vad,
            use_wss=use_wss,
            log_transcription=False,
            send_last_n_segments=send_last_n_segments,
            no_speech_thresh=no_speech_thresh,
            avg_logprob_thresh=avg_logprob_thresh,
            clip_audio=clip_audio,
            same_output_threshold=same_output_threshold,
            enable_translation=enable_translation,
            target_language=target_language,
            transcription_callback=self._dispatch_transcript,
            translation_callback=on_translation,
            on_session_started=on_session_started,
            on_error_hook=on_error,
            on_close_hook=on_close,
        )

    def _dispatch_transcript(self, text: str, segments: list) -> None:
        for seg in segments:
            if not seg.get("completed", False):
                continue
            key = (seg.get("start"), seg.get("end"), seg.get("text"))
            if key in self._committed_keys:
                continue
            self._committed_keys.add(key)
            self._transcript.append(seg)
            if self._on_committed_transcript:
                self._on_committed_transcript(seg["text"].strip(), [seg])

        last = segments[-1] if segments else None
        if last and not last.get("completed", False) and self._on_partial_transcript:
            self._on_partial_transcript(last["text"].strip(), [last])

    def connect(self) -> "StreamingTranscriptionClient":
        """Block until the server is ready. Returns self for use as a context manager."""
        deadline = time.time() + self._ready_timeout
        while not self._client.recording:
            if self._client.server_error:
                raise RuntimeError(getattr(self._client, "error_message", "Server reported an error."))
            if self._client.waiting:
                raise RuntimeError("Server is full.")
            if time.time() > deadline:
                raise TimeoutError("Timed out waiting for server ready.")
            time.sleep(0.05)
        return self

    def send(self, audio_bytes: bytes, pcm_format: PcmFormat = "int16") -> None:
        """Send one PCM chunk. Any chunk size is fine; must be mono 16 kHz.

        A chunk may end in the middle of a sample; those bytes are kept and sent with the next chunk.

        Args:
            audio_bytes: Raw PCM payload.
            pcm_format: ``"int16"`` is normalized to float32; ``"float32"`` passes through.
        """
        if self._closed:
            raise RuntimeError("Client is already closed.")
        if not audio_bytes:
            return
        if pcm_format not in PCM_SAMPLE_BYTES:
            raise ValueError(f"Unsupported pcm_format: {pcm_format!r}")
        audio_bytes = self._partial_samples.pop(pcm_format, b"") + audio_bytes
        whole_samples = len(audio_bytes) - len(audio_bytes) % PCM_SAMPLE_BYTES[pcm_format]
        self._partial_samples[pcm_format] = audio_bytes[whole_samples:]
        payload = audio_bytes[:whole_samples]
        if not payload:
            return
        if pcm_format == "int16":
            samples = np.frombuffer(payload, dtype=np.int16).astype(np.float32) / 32768.0
            payload = samples.tobytes()
        self._client.send_packet_to_server(payload)

    def send_array(self, samples: np.ndarray) -> None:
        """Send a numpy array (any numeric dtype, mono, 16 kHz).

        Args:
            samples: 1-D numpy array of audio samples.
        """
        if samples.ndim != 1:
            raise ValueError("Expected mono (1-D) array.")
        if samples.dtype == np.uint8:
            samples = (samples.astype(np.float32) - 128.0) / 128.0
        elif np.issubdtype(samples.dtype, np.integer):
            info = np.iinfo(samples.dtype)
            samples = np.divide(
                samples.astype(np.float32), max(abs(info.min), info.max), dtype=np.float32
            )
        elif samples.dtype != np.float32:
            samples = samples.astype(np.float32)
        self._client.send_packet_to_server(samples.tobytes())

    @property
    def transcript(self) -> list:
        """All committed segments received so far."""
        return self._transcript

    @property
    def last_partial(self) -> Optional[dict]:
        """The most recent in-progress segment, or ``None`` if none pending."""
        return self._client.last_segment

    # Alias for ``last_partial``; kept for readability at call sites.
    last_segment = last_partial

    def close(self, timeout: float = 15.0) -> None:
        """Signal end-of-stream, wait for the server to finish, then close.

        After ``END_OF_AUDIO`` the server transcribes any buffered audio, sends
        the final committed segment, and closes the connection. Waiting for that
        server-initiated close keeps the last segment from being dropped.

        Args:
            timeout: Maximum seconds to wait for the server to close before
                forcing the connection shut.
        """
        if self._closed:
            return
        self._closed = True
        try:
            self._client.send_packet_to_server(Client.END_OF_AUDIO.encode("utf-8"))
            deadline = time.time() + timeout
            while self._client.recording and time.time() < deadline:
                time.sleep(0.05)
        finally:
            self._client.close_websocket()

    def __enter__(self) -> "StreamingTranscriptionClient":
        return self.connect()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
