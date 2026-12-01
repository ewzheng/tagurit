"""Tests that a connection attempt which fails is retried, whatever kind of failure it was."""

from __future__ import annotations

import asyncio
import uuid

import pytest

from tagurit.client import gabriel_transport
from tagurit.client.frame_scheduler import FrameScheduler
from tagurit.client.gabriel_transport import GabrielTransport


@pytest.mark.parametrize(
    "failure",
    [
        asyncio.TimeoutError("timed out during opening handshake"),  # not an OSError before 3.11
        ConnectionRefusedError("refused"),
    ],
)
def test_a_handshake_that_fails_is_retried_instead_of_ending_the_client(
    monkeypatch: pytest.MonkeyPatch, failure: Exception
) -> None:
    attempts: list[int] = []
    events: list[str] = []

    class DeadEndClient:
        def __init__(self, **_: object) -> None:
            attempts.append(len(attempts) + 1)

        async def launch_async(self) -> None:
            raise failure

    monkeypatch.setattr(gabriel_transport, "WebsocketClient", DeadEndClient)
    monkeypatch.setattr(gabriel_transport, "RECONNECT_INTERVAL_SECONDS", 0.01)

    async def scenario() -> None:
        transport = GabrielTransport(
            FrameScheduler(),
            str(uuid.uuid4()),
            lambda event, detail: events.append(event),
            codec="jpeg",
        )
        running = asyncio.create_task(transport.run())
        for _ in range(300):
            if len(attempts) >= 3:
                break
            await asyncio.sleep(0.01)
        assert not running.done(), running.exception()
        running.cancel()
        await asyncio.gather(running, return_exceptions=True)

    asyncio.run(scenario())
    assert len(attempts) >= 3 and "RETRY" in events


def test_an_encoder_that_fails_ends_the_client_with_the_reason_instead_of_reconnecting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tagurit.client.gabriel_transport import FrameEncodingError
    from tagurit.protocol import ImageFrame

    attempts: list[int] = []

    class SwallowingClient:
        """Like Gabriel's client: what the producer raises ends the connection quietly."""

        def __init__(self, input_producers: list, **_: object) -> None:
            attempts.append(len(attempts) + 1)
            self._producer = input_producers[0]

        async def launch_async(self) -> None:
            try:
                await self._producer.produce()
            except Exception:
                return

    class BrokenEncoder:
        codec = "h264"

        def encode(self, image_bytes: bytes) -> tuple[bytes, int, int]:
            raise RuntimeError("pipeline stopped")

    class Producer:
        def __init__(self, producer, **_: object) -> None:
            self.produce = producer

    monkeypatch.setattr(gabriel_transport, "WebsocketClient", SwallowingClient)
    monkeypatch.setattr(gabriel_transport, "InputProducer", Producer)
    monkeypatch.setattr(gabriel_transport, "RECONNECT_INTERVAL_SECONDS", 0.01)

    async def scenario() -> None:
        scheduler = FrameScheduler()
        transport = GabrielTransport(
            scheduler,
            str(uuid.uuid4()),
            lambda event, detail: None,
            codec="h264",
            video_encoder=BrokenEncoder(),
        )
        scheduler.add_frame(ImageFrame(1, 0.0, b"image", 0.5))
        await asyncio.wait_for(transport.run(), 5.0)

    with pytest.raises(FrameEncodingError, match="pipeline stopped"):
        asyncio.run(scenario())
    assert attempts == [1]  # no second connection was tried


def slow_link(monkeypatch: pytest.MonkeyPatch, frames: int):
    """A transport with ``frames`` submitted a second apart on one connection, and its clock."""
    from types import SimpleNamespace

    import cv2
    import numpy as np

    from tagurit.cloudlet.image_receiver import ImageReceiver
    from tagurit.protocol import ImageFrame

    clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr(gabriel_transport, "time", SimpleNamespace(monotonic=lambda: clock.now))
    _, image = cv2.imencode(".jpg", np.zeros((16, 16, 3), dtype=np.uint8))
    scheduler = FrameScheduler(window_size=frames)
    transport = GabrielTransport(
        scheduler, str(uuid.uuid4()), lambda *_: None, codec="jpeg", send_interval=0
    )
    transport._active_attempt = 1
    transport._ready = True
    transport._update_scheduler_connection()
    for frame_id in range(1, frames + 1):
        scheduler.add_frame(ImageFrame(frame_id, 0, image.tobytes(), 0.5))
    receiver = ImageReceiver()

    async def submit() -> list:
        sent = []
        for second in range(frames):
            clock.now = float(second)
            sent.append(await transport._produce(1))
        return sent

    def receipt(payload, at: float) -> None:
        clock.now = at
        answer = receiver.handle(payload, None)
        transport._receive_result(SimpleNamespace(string_result=answer.payload), 1)

    async def watched(at: float) -> BaseException | None:
        """What the connection watcher raises at that time, or None when it keeps watching."""
        clock.now = at
        connection = asyncio.create_task(asyncio.Event().wait())
        watcher = asyncio.create_task(transport._watch_connection(connection, 0.0))
        await asyncio.sleep(0.05)
        outcome = watcher.exception() if watcher.done() else None
        for task in (watcher, connection):
            task.cancel()
        await asyncio.gather(watcher, connection, return_exceptions=True)
        return outcome

    return submit, receipt, watched


def test_a_slow_link_that_keeps_returning_receipts_is_not_taken_for_a_lost_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    submit, receipt, watched = slow_link(monkeypatch, frames=3)

    async def scenario() -> list[BaseException | None]:
        first, second, _ = await submit()  # at 0, 1 and 2 s
        receipt(first, 7.0)
        outcomes = [await watched(14.0)]  # frame 2 is 13 s old, but 7 s after the last receipt
        receipt(second, 14.0)
        outcomes.append(await watched(21.0))  # frame 3 likewise
        outcomes.append(await watched(24.5))  # and now nothing has arrived for over 10 s
        return outcomes

    quiet, still_quiet, lost = asyncio.run(scenario())
    assert quiet is None and still_quiet is None
    assert isinstance(lost, TimeoutError) and "frame 3" in str(lost)


def test_a_link_that_returns_nothing_is_still_lost_after_the_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    submit, _, watched = slow_link(monkeypatch, frames=2)

    async def scenario() -> list[BaseException | None]:
        await submit()
        return [await watched(9.5), await watched(10.5)]

    quiet, lost = asyncio.run(scenario())
    assert quiet is None
    assert isinstance(lost, TimeoutError) and "frame 1" in str(lost)


def test_a_receipt_for_a_later_frame_does_not_excuse_one_it_overtook(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    submit, receipt, watched = slow_link(monkeypatch, frames=2)

    async def scenario() -> BaseException | None:
        _, second = await submit()  # at 0 and 1 s
        receipt(second, 8.0)
        return await watched(11.0)  # frame 1 has waited 11 s and nothing ahead of it arrived

    lost = asyncio.run(scenario())
    assert isinstance(lost, TimeoutError) and "frame 1" in str(lost)


def test_frames_held_over_from_a_lost_connection_go_again_highest_priority_first() -> None:
    import cv2
    import numpy as np

    from tagurit.protocol import ImageFrame
    from tagurit.shared.image_protocol import decode_image

    _, image = cv2.imencode(".jpg", np.zeros((16, 16, 3), dtype=np.uint8))
    scheduler = FrameScheduler(window_size=4)
    transport = GabrielTransport(
        scheduler, str(uuid.uuid4()), lambda *_: None, codec="jpeg", send_interval=0
    )
    transport._active_attempt = 1
    transport._ready = True
    transport._update_scheduler_connection()
    for frame_id, priority in ((1, 0.2), (2, 0.9), (3, 0.5), (4, 0.9)):
        scheduler.add_frame(ImageFrame(frame_id, float(frame_id), image.tobytes(), priority))

    async def scenario() -> tuple[list[int], list[int]]:
        first = [decode_image((await transport._produce(1)).byte_payload).frame_id for _ in "1234"]
        # The connection is lost: every frame is held, and a new attempt begins.
        for pending in transport._pending.values():
            pending.submitted_at, pending.attempt = None, None
        transport._active_attempt = 2
        again = [decode_image((await transport._produce(2)).byte_payload).frame_id for _ in "1234"]
        return first, again

    first, again = asyncio.run(scenario())
    assert first == [1, 2, 3, 4]  # no threshold here, so the live queue went out in order
    assert again == [2, 4, 3, 1]  # the two best first, in their original order, then the rest
