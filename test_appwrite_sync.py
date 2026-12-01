import threading
import time
import unittest

from appwrite_sync import AsyncSlotUpdateSender


class FakeResponse:
    def raise_for_status(self):
        return None

    def json(self):
        return {"updated_slots": 1}


class BlockingSession:
    def __init__(self):
        self.called = threading.Event()
        self.release = threading.Event()
        self.requests = []

    def post(self, url, **kwargs):
        self.requests.append((url, kwargs))
        self.called.set()
        self.release.wait(timeout=2.0)
        return FakeResponse()


class AsyncSlotUpdateSenderTests(unittest.TestCase):
    def test_submit_does_not_wait_for_the_network(self):
        session = BlockingSession()
        sender = AsyncSlotUpdateSender(
            "https://example.test/api/v1",
            "secret",
            6,
            session=session,
        )

        started = time.perf_counter()
        sender.submit(
            [{"slot_number": "A1", "is_occupied": True, "confidence": 0.9}]
        )
        submit_elapsed = time.perf_counter() - started

        self.assertLess(submit_elapsed, 0.1)
        self.assertTrue(session.called.wait(timeout=1.0))
        session.release.set()
        sender.close()

        url, request = session.requests[0]
        self.assertEqual(url, "https://example.test/api/v1/ingest/slot-status")
        self.assertEqual(request["json"]["facility_id"], 6)
        self.assertEqual(request["json"]["slots"][0]["slot_number"], "A1")
        self.assertEqual(request["timeout"], (3.05, 10.0))


if __name__ == "__main__":
    unittest.main()
