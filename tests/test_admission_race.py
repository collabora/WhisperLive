"""max_clients must hold while clients are still being initialized.

``handle_new_connection`` used to check capacity (``is_server_full``) and only
register the client (``add_client``) after the backend was built, which can take
seconds (model load, diarizer enrolment). Every handshake arriving in that
window saw free slots, so a burst admitted more than ``max_clients`` streams.
"""
import json
import threading
import unittest
from unittest.mock import MagicMock

from whisper_live.server import BackendType, ClientManager, TranscriptionServer


def _handshake(uid):
    return json.dumps({"uid": uid, "language": "en", "task": "transcribe", "model": "tiny.en"})


def _make_server(max_clients):
    server = TranscriptionServer()
    server.client_manager = ClientManager(max_clients=max_clients, max_connection_time=600)
    server.backend = BackendType.FASTER_WHISPER
    return server


def _ws(uid):
    ws = MagicMock(name=f"ws-{uid}")
    ws.recv.return_value = _handshake(uid)
    return ws


class TestAdmissionRace(unittest.TestCase):
    def test_burst_during_slow_initialization_respects_max_clients(self):
        server = _make_server(max_clients=1)
        n = 4
        release = threading.Event()
        entered = []
        lock = threading.Lock()

        def slow_init(websocket, options, *args, **kwargs):
            with lock:
                entered.append(options["uid"])
            release.wait(2)
            server.client_manager.add_client(websocket, MagicMock())

        server.initialize_client = slow_init
        results = {}
        sockets = [_ws(f"c{i}") for i in range(n)]

        def run(ws):
            results[ws] = server.handle_new_connection(ws, None, None, False)

        threads = [threading.Thread(target=run, args=(ws,)) for ws in sockets]
        for t in threads:
            t.start()
        try:
            # Refused handshakes return at once; the admitted one blocks in init.
            for t in threads:
                t.join(timeout=0.5)
        finally:
            release.set()
            for t in threads:
                t.join()

        self.assertEqual(len(entered), 1, f"admitted past max_clients=1: {entered}")
        self.assertEqual(sum(1 for ok in results.values() if ok), 1)
        self.assertEqual(len(server.client_manager.clients), 1)

    def test_refused_client_gets_wait_while_slot_is_being_initialized(self):
        server = _make_server(max_clients=1)
        started = threading.Event()
        release = threading.Event()

        def slow_init(websocket, options, *args, **kwargs):
            started.set()
            release.wait(5)
            server.client_manager.add_client(websocket, MagicMock())

        server.initialize_client = slow_init
        first = _ws("first")
        t = threading.Thread(target=server.handle_new_connection, args=(first, None, None, False))
        t.start()
        self.assertTrue(started.wait(2))
        second = _ws("second")
        try:
            self.assertFalse(server.handle_new_connection(second, None, None, False))
        finally:
            release.set()
            t.join()
        sent = json.loads(second.send.call_args[0][0])
        self.assertEqual(sent["status"], "WAIT")

    def test_slot_is_released_when_initialization_raises(self):
        server = _make_server(max_clients=1)

        def failing_init(websocket, options, *args, **kwargs):
            raise RuntimeError("model failed to load")

        server.initialize_client = failing_init
        self.assertFalse(server.handle_new_connection(_ws("a"), None, None, False))

        server.initialize_client = lambda ws, *a, **k: server.client_manager.add_client(ws, MagicMock())
        self.assertTrue(server.handle_new_connection(_ws("b"), None, None, False))

    def test_slot_is_released_when_initialization_aborts_without_client(self):
        # initialize_client returns without add_client on _abort_client_setup.
        server = _make_server(max_clients=1)
        server.initialize_client = lambda *a, **k: None
        self.assertFalse(server.handle_new_connection(_ws("a"), None, None, False))
        server.initialize_client = lambda ws, *a, **k: server.client_manager.add_client(ws, MagicMock())
        self.assertTrue(server.handle_new_connection(_ws("b"), None, None, False))

    def test_slot_is_released_on_bad_audio_format(self):
        server = _make_server(max_clients=1)
        bad = _ws("bad")
        bad.recv.return_value = json.dumps({"uid": "bad", "audio_format": "mp3"})
        self.assertFalse(server.handle_new_connection(bad, None, None, False))
        server.initialize_client = lambda ws, *a, **k: server.client_manager.add_client(ws, MagicMock())
        self.assertTrue(server.handle_new_connection(_ws("ok"), None, None, False))

    def test_wait_message_is_sent_outside_the_manager_lock(self):
        cm = ClientManager(max_clients=1, max_connection_time=60)
        cm.add_client(MagicMock(), MagicMock())
        held = []
        ws = MagicMock()
        ws.send.side_effect = lambda _msg: held.append(cm.lock.locked())
        self.assertTrue(cm.is_server_full(ws, {"uid": "x"}))
        self.assertEqual(held, [False])

    def test_stats_reads_do_not_block_behind_a_stalled_wait_send(self):
        cm = ClientManager(max_clients=1, max_connection_time=60)
        cm.add_client(MagicMock(), MagicMock())
        stalled = threading.Event()
        release = threading.Event()
        ws = MagicMock()

        def slow_send(_msg):
            stalled.set()
            release.wait(5)

        ws.send.side_effect = slow_send
        t = threading.Thread(target=cm.is_server_full, args=(ws, {"uid": "slow"}))
        t.start()
        self.assertTrue(stalled.wait(2))
        done = threading.Event()
        threading.Thread(target=lambda: (cm.get_wait_time(), done.set()), daemon=True).start()
        try:
            self.assertTrue(done.wait(1), "get_wait_time blocked behind a slow WAIT send")
        finally:
            release.set()
            t.join()


if __name__ == "__main__":
    unittest.main()
