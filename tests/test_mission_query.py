"""Tests for the query channel: delivery, resending through an outage, and resets."""

from __future__ import annotations

import asyncio

import pytest

from tagurit.mission.link import LinkRelay, LinkState
from tagurit.mission.query import QueryOperator, QueryScout, QueryService, QueryStatus


class Channel:
    """A service, a scout reaching it through a relay, and an operator reaching it directly."""

    async def __aenter__(self) -> Channel:
        self.service = QueryService("127.0.0.1", resend=0.05)
        await self.service.start()
        self.relay = LinkRelay("127.0.0.1", self.service.port)
        await self.relay.start()
        self.statuses: list[QueryStatus] = []
        self.scout = QueryScout("127.0.0.1", self.relay.port)
        self.operator = QueryOperator("127.0.0.1", self.service.port, self.statuses.append)
        self.tasks = [
            asyncio.create_task(self.scout.run()),
            asyncio.create_task(self.operator.run()),
        ]
        for _ in range(100):
            if self.scout.connected and self.operator.connected:
                break
            await asyncio.sleep(0.01)
        return self

    async def __aexit__(self, *_: object) -> None:
        for task in self.tasks:
            task.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)
        await self.relay.close()
        await self.service.close()

    async def next_change(self, timeout: float = 1.0) -> tuple[str, ...]:
        changes = self.scout.changes()
        try:
            return await asyncio.wait_for(changes.__anext__(), timeout)
        finally:
            await changes.aclose()


def test_a_query_reaches_the_scout_once_and_is_reported_delivered() -> None:
    async def scenario() -> None:
        async with Channel() as channel:
            channel.operator.request(["a car"], "q1")
            assert await channel.next_change() == ("a car",)
            await asyncio.sleep(0.15)
            assert channel.statuses[-1].delivered and channel.statuses[-1].id == "q1"
            assert channel.statuses[-1].attempts == 1
            with pytest.raises(asyncio.TimeoutError):
                await channel.next_change(0.15)  # delivered once, not once per resend

    asyncio.run(scenario())


def test_an_outage_delays_delivery_and_attempts_keep_counting() -> None:
    async def scenario() -> None:
        async with Channel() as channel:
            channel.relay.set_state(LinkState(up=False))
            channel.operator.request(["a bicycle", "a cyclist"], "q1")
            with pytest.raises(asyncio.TimeoutError):
                await channel.next_change(0.3)
            assert not channel.statuses[-1].delivered
            waited = channel.statuses[-1].attempts
            assert waited >= 3

            channel.relay.set_state(LinkState())
            assert await channel.next_change() == ("a bicycle", "a cyclist")
            await asyncio.sleep(0.1)
            assert channel.statuses[-1].delivered
            assert channel.statuses[-1].attempts >= waited

    asyncio.run(scenario())


def test_a_newer_request_replaces_an_undelivered_one() -> None:
    async def scenario() -> None:
        async with Channel() as channel:
            channel.relay.set_state(LinkState(up=False))
            channel.operator.request(["a car"], "old")
            await asyncio.sleep(0.1)
            channel.operator.request(["a person"], "new")
            await asyncio.sleep(0.1)
            channel.relay.set_state(LinkState())
            # Copies of the old query were already in the link, so it arrives first; the
            # scout ends on the newest, and only the newest is ever reported delivered.
            seen = []
            changes = channel.scout.changes()
            try:
                while not seen or seen[-1] != ("a person",):
                    seen.append(await asyncio.wait_for(changes.__anext__(), 1.0))
            finally:
                await changes.aclose()
            await asyncio.sleep(0.1)
            delivered = [status.id for status in channel.statuses if status.delivered]
            assert delivered == ["new"]

    asyncio.run(scenario())


def test_a_reset_makes_the_scout_refuse_queries_from_before_it() -> None:
    async def scenario() -> None:
        async with Channel() as channel:
            channel.relay.set_state(LinkState(up=False))
            channel.operator.request(["a car"], "stale")
            await asyncio.sleep(0.15)
            floor = await channel.operator.reset()
            channel.scout.begin(floor)
            channel.relay.set_state(LinkState())
            with pytest.raises(asyncio.TimeoutError):
                await channel.next_change(0.3)  # the copies held by the outage are refused
            channel.operator.request(["a person"], "fresh")
            assert await channel.next_change() == ("a person",)

    asyncio.run(scenario())


def test_a_request_without_the_service_raises() -> None:
    operator = QueryOperator("127.0.0.1", 1)
    with pytest.raises(ConnectionError):
        operator.request(["a car"], "q1")
    with pytest.raises(ValueError):
        QueryOperator("127.0.0.1", 1).request([], "q1")


def test_a_scout_that_outlives_the_service_still_takes_the_new_ones_queries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tagurit.mission import query

    monkeypatch.setattr(query, "RECONNECT_SECONDS", 0.02)

    async def connected(scout: QueryScout, operator: QueryOperator) -> None:
        for _ in range(200):
            if scout.connected and operator.connected:
                return
            await asyncio.sleep(0.01)
        raise AssertionError("the channel never connected")

    async def next_change(scout: QueryScout) -> tuple[str, ...]:
        changes = scout.changes()
        try:
            return await asyncio.wait_for(changes.__anext__(), 1.0)
        finally:
            await changes.aclose()

    async def scenario() -> None:
        first = QueryService("127.0.0.1", resend=0.05)
        await first.start()
        port = first.port
        scout = QueryScout("127.0.0.1", port)
        operator = QueryOperator("127.0.0.1", port)
        tasks = [asyncio.create_task(scout.run()), asyncio.create_task(operator.run())]
        try:
            await connected(scout, operator)
            for phrase in ("a car", "a bicycle", "a bird"):
                operator.request([phrase], phrase)
                assert await next_change(scout) == (phrase,)
            await first.close()
            await asyncio.sleep(0.05)

            second = QueryService("127.0.0.1", port, resend=0.05)  # the cloudlet side restarted
            await second.start()
            try:
                await connected(scout, operator)
                scout.begin(await operator.reset())
                operator.request(["a person"], "after")
                assert await next_change(scout) == ("a person",)
            finally:
                await second.close()
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    asyncio.run(scenario())


def test_nonsense_on_the_channel_does_not_end_the_scouts_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tagurit.mission import query

    monkeypatch.setattr(query, "RECONNECT_SECONDS", 0.02)
    lines = [b"[]\n", b'{"version": null, "phrases": ["a car"]}\n', b'{"version": 3}\n']
    good = b'{"version": 4, "phrases": ["a person"]}\n'

    async def serve(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        await reader.readline()
        writer.write(lines.pop(0) if lines else good)
        await writer.drain()
        await reader.readline()  # the acknowledgement, or the scout hanging up
        writer.close()

    async def scenario() -> None:
        server = await asyncio.start_server(serve, "127.0.0.1", 0)
        scout = QueryScout("127.0.0.1", server.sockets[0].getsockname()[1])
        task = asyncio.create_task(scout.run())
        changes = scout.changes()
        try:
            assert await asyncio.wait_for(changes.__anext__(), 2.0) == ("a person",)
            assert not task.done() and not lines
        finally:
            await changes.aclose()
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            server.close()
            await server.wait_closed()

    asyncio.run(scenario())
