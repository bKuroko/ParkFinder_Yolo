"""Non-blocking delivery of parking-slot changes to the ParkFinder API."""

import threading

import requests


class AsyncSlotUpdateSender:
    """Send the newest state for each slot without blocking video processing."""

    def __init__(
        self,
        api_base,
        api_key,
        facility_id,
        retry_delay=1.0,
        request_timeout=(3.05, 10.0),
        session=None,
    ):
        self.api_url = f"{api_base.rstrip('/')}/ingest/slot-status"
        self.api_key = api_key
        self.facility_id = facility_id
        self.retry_delay = retry_delay
        self.request_timeout = request_timeout
        self._session = session or requests.Session()
        self._owns_session = session is None
        self._condition = threading.Condition()
        self._pending = {}
        self._stopping = False
        self._thread = threading.Thread(
            target=self._run,
            name="parkfinder-appwrite-sender",
            daemon=True,
        )
        self._thread.start()

    def submit(self, slots):
        """Queue slot changes, replacing stale queued values for each slot."""
        if not slots:
            return

        with self._condition:
            if self._stopping:
                return

            for slot in slots:
                self._pending[str(slot["slot_number"])] = dict(slot)
            self._condition.notify()

    def close(self, timeout=12.0):
        """Flush queued changes and stop the worker."""
        with self._condition:
            self._stopping = True
            self._condition.notify()

        self._thread.join(timeout=timeout)
        if self._owns_session and not self._thread.is_alive():
            self._session.close()

    def _run(self):
        while True:
            with self._condition:
                while not self._pending and not self._stopping:
                    self._condition.wait()

                if not self._pending and self._stopping:
                    return

                batch_by_slot = self._pending
                self._pending = {}

            try:
                response = self._session.post(
                    self.api_url,
                    headers={"X-API-Key": self.api_key},
                    json={
                        "facility_id": self.facility_id,
                        "camera_status": "online",
                        "slots": list(batch_by_slot.values()),
                    },
                    timeout=self.request_timeout,
                )
                response.raise_for_status()
                result = response.json()
                print(
                    "Appwrite updated "
                    f"{result.get('updated_slots', 0)} slot(s)."
                )
            except requests.RequestException as exc:
                with self._condition:
                    if self._stopping:
                        print(
                            "Appwrite update failed during shutdown: "
                            f"{type(exc).__name__}."
                        )
                        return

                    print(
                        "Appwrite update failed: "
                        f"{type(exc).__name__}; retrying."
                    )

                    # A state queued while this request was running is newer
                    # and must take precedence over the failed batch.
                    retry_batch = batch_by_slot
                    retry_batch.update(self._pending)
                    self._pending = retry_batch
                    self._condition.wait(timeout=self.retry_delay)

