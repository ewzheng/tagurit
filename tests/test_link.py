"""Tests for the emulated link: forwarding, blackhole outages, held connections and rate caps."""

from __future__ import annotations

import asyncio
import time

import pytest

from tagurit.mission.link import LinkRelay, LinkState


class Echo:
    """A loopback server that echoes what it receives and counts its connections."""

    def __init__(self) -> None:
        self.connections = 0
        self.received = bytearray()
        self._server: asyncio.Server | None = None

    async def start(self) -> int:
        self._server = await asyncio.start_server(self._serve, "127.0.0.1", 0)
        return self._server.sockets[0].getsockname()[1]

    async def _serve(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        self.connections += 1
        try:
            while data := await reader.read(4096):
                self.received += data
                writer.write(data)
                await writer.drain()
        finally:
            writer.close()

    async def close(self) -> None:
        assert self._server is not None
        self._server.close()
        await self._server.wait_closed()


async def linked() -> tuple[Echo, LinkRelay]:
    echo = Echo()
    relay = LinkRelay("127.0.0.1", await echo.start())
    await relay.start()
    return echo, relay


def test_a_rate_must_be_positive() -> None:
    with pytest.raises(ValueError):
        LinkState(rate_kbps=0)


def test_bytes_pass_both_ways_while_the_link_is_up() -> None:
    async def scenario() -> None:
        echo, relay = await linked()
        reader, writer = await asyncio.open_connection("127.0.0.1", relay.port)
        writer.write(b"hello scout")
        await writer.drain()
        assert await asyncio.wait_for(reader.readexactly(11), 1) == b"hello scout"
        assert relay.bytes_up == 11 and relay.bytes_down == 11
        writer.close()
        await relay.close()
        await echo.close()

    asyncio.run(scenario())


def test_an_outage_holds_bytes_and_restoring_the_link_delivers_them() -> None:
    async def scenario() -> None:
        echo, relay = await linked()
        reader, writer = await asyncio.open_connection("127.0.0.1", relay.port)
        writer.write(b"a")
        await writer.drain()
        assert await asyncio.wait_for(reader.readexactly(1), 1) == b"a"

        relay.set_state(LinkState(up=False))
        writer.write(b"during the outage")
        await writer.drain()
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(reader.readexactly(1), 0.2)
        assert bytes(echo.received) == b"a"  # nothing crossed, and nobody was told

        relay.set_state(LinkState())
        assert await asyncio.wait_for(reader.readexactly(17), 1) == b"during the outage"
        assert [state.up for _, state in relay.history] == [True, False, True]
        writer.close()
        await relay.close()
        await echo.close()

    asyncio.run(scenario())


def test_a_caller_who_gives_up_during_an_outage_never_reaches_the_cloudlet() -> None:
    async def scenario() -> None:
        echo, relay = await linked()
        relay.set_state(LinkState(up=False))
        _, writer = await asyncio.open_connection("127.0.0.1", relay.port)
        writer.write(b"handshake")
        await writer.drain()
        writer.close()
        await writer.wait_closed()
        await asyncio.sleep(0.1)
        relay.set_state(LinkState())
        await asyncio.sleep(0.1)
        assert echo.connections == 0 and not echo.received
        await relay.close()
        await echo.close()

    asyncio.run(scenario())


def test_a_connection_held_through_an_outage_goes_through_afterwards() -> None:
    async def scenario() -> None:
        echo, relay = await linked()
        relay.set_state(LinkState(up=False))
        reader, writer = await asyncio.open_connection("127.0.0.1", relay.port)
        writer.write(b"patient")
        await writer.drain()
        await asyncio.sleep(0.1)
        assert echo.connections == 0
        relay.set_state(LinkState())
        assert await asyncio.wait_for(reader.readexactly(7), 1) == b"patient"
        writer.close()
        await relay.close()
        await echo.close()

    asyncio.run(scenario())


def test_a_rate_cap_paces_delivery() -> None:
    async def scenario() -> None:
        echo, relay = await linked()
        relay.set_state(LinkState(rate_kbps=400))  # 50 kB a second each way
        reader, writer = await asyncio.open_connection("127.0.0.1", relay.port)
        payload = bytes(10_000)
        started = time.monotonic()
        writer.write(payload)
        await writer.drain()
        assert await asyncio.wait_for(reader.readexactly(len(payload)), 3) == payload
        elapsed = time.monotonic() - started
        # 0.2 s up and 0.2 s back, overlapping as the echo streams, less the 0.05 s an idle
        # line may send at once; well clear of instant.
        assert 0.14 <= elapsed < 1.5
        writer.close()
        await relay.close()
        await echo.close()

    asyncio.run(scenario())
