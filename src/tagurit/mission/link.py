"""
Emulate the scout's radio link with a TCP relay between the client and the cloudlet.

The client connects to the relay instead of the cloudlet, and the relay
forwards bytes both ways while the link is up. Taking the link down is a
blackhole, as a radio out of range is: nothing is forwarded and nothing is
refused, so neither end is told. Bytes already accepted wait in the relay
and go through when the link returns, the way TCP retransmits them, and a
connection attempted during an outage is held, and dropped unanswered if
the caller gives up first. A rate cap paces each direction as a serial
link of that speed would. The relay never reads what it carries.

It runs in the same event loop as the pipeline, needs no privileges, and
behaves the same on a laptop and on the Jetson. Kernel shaping (``tc``)
would act on real packets; this acts on the byte stream, which is what the
client's receipts and timeouts observe.
"""

from __future__ import annotations

import asyncio
import socket
import time
from collections.abc import Callable
from dataclasses import dataclass

CHUNK = 2048  # bytes forwarded at a time; small, so a rate cap is smooth
SLACK = 0.05  # seconds a capped line may run behind its schedule and still catch up
HELD_LIMIT = 65536  # most bytes read from a caller whose connection is held by an outage
# Bytes the relay lets a sender park with it. Kept small: whatever is parked when a sender
# abandons a connection still crosses the link afterwards, ahead of the reconnection.
RECEIVE_BUFFER = 16384
DIRECTIONS = ("up", "down")  # scout to cloudlet, cloudlet to scout


@dataclass(frozen=True)
class LinkState:
    """
    What the link allows at one moment.

    A rate that is not positive RAISES ValueError.

    Parameters:
        - up (bool): whether anything gets through
        - rate_kbps (float | None): cap on each direction in kilobits a second; None is uncapped
    """

    up: bool = True
    rate_kbps: float | None = None

    def __post_init__(self) -> None:
        if self.rate_kbps is not None and not self.rate_kbps > 0:
            raise ValueError(f"rate must be positive, got {self.rate_kbps}")


class LinkRelay:
    """
    Forward TCP connections to the cloudlet under a link state that can change at any time.

    ``start`` begins listening and ``port`` is then the port to point the
    client at. ``set_state`` applies to every connection at once, existing
    and future. ``history`` records each state with the clock time it took
    effect, and ``bytes_up`` and ``bytes_down`` count what was forwarded.
    All calls MUST come from the event loop the relay runs on.

    Parameters:
        - upstream_host (str): the cloudlet's host
        - upstream_port (int): the cloudlet's port
        - listen_host (str): interface to listen on
        - listen_port (int): port to listen on; 0 picks a free one
        - clock (Callable[[], float]): monotonic clock, in seconds
    """

    def __init__(
        self,
        upstream_host: str,
        upstream_port: int,
        listen_host: str = "127.0.0.1",
        listen_port: int = 0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._upstream = (upstream_host, upstream_port)
        self._listen = (listen_host, listen_port)
        self._clock = clock
        self._state = LinkState()
        self._up = asyncio.Event()
        self._up.set()
        self._free_at = dict.fromkeys(
            DIRECTIONS, 0.0
        )  # when each direction finishes its last bytes
        self._server: asyncio.Server | None = None
        self._connections: set[asyncio.Task[None]] = set()
        self.history: list[tuple[float, LinkState]] = [(clock(), self._state)]
        self.bytes_up = 0
        self.bytes_down = 0

    @property
    def state(self) -> LinkState:
        """
        The link state in force.

        Return: the state
        """
        return self._state

    @property
    def port(self) -> int:
        """
        The port the relay listens on. Before ``start`` this RAISES RuntimeError.

        Return: the port number
        """
        if self._server is None:
            raise RuntimeError("the relay has not been started")
        return self._server.sockets[0].getsockname()[1]

    async def start(self) -> None:
        """
        Start listening for the client.

        Return: void
        """
        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, RECEIVE_BUFFER)
        listener.bind(self._listen)
        self._server = await asyncio.start_server(self._accept, sock=listener, limit=RECEIVE_BUFFER)

    async def close(self) -> None:
        """
        Stop listening and drop every connection.

        Return: void
        """
        if self._server is not None:
            self._server.close()
        for task in list(self._connections):
            task.cancel()
        await asyncio.gather(*self._connections, return_exceptions=True)
        if self._server is not None:
            await self._server.wait_closed()
            self._server = None

    def set_state(self, state: LinkState) -> None:
        """
        Change what the link allows, for every connection, from now on.

        A state equal to the one in force is ignored and not recorded.

        Parameters:
            - state (LinkState): the new state

        Return: void
        """
        if state == self._state:
            return
        self._state = state
        self.history.append((self._clock(), state))
        if state.up:
            self._up.set()
        else:
            self._up.clear()

    async def _accept(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        task = asyncio.current_task()
        assert task is not None
        self._connections.add(task)
        upstream: asyncio.StreamWriter | None = None
        try:
            held = await self._hold(reader)
            if held is None:
                return  # the caller gave up during the outage; the cloudlet never hears of it
            upstream_reader, upstream = await asyncio.open_connection(*self._upstream)
            if held:
                await self._forward(held, upstream, "up")
            pumps = [
                asyncio.create_task(self._pump(reader, upstream, "up")),
                asyncio.create_task(self._pump(upstream_reader, writer, "down")),
            ]
            try:
                await asyncio.wait(pumps, return_when=asyncio.FIRST_COMPLETED)
            finally:
                for pump in pumps:
                    pump.cancel()
                await asyncio.gather(*pumps, return_exceptions=True)
        except (OSError, asyncio.IncompleteReadError):
            pass  # either end vanished; closing both is all there is to do
        finally:
            self._connections.discard(task)
            for end in (writer, upstream):
                if end is not None:
                    end.close()

    async def _hold(self, reader: asyncio.StreamReader) -> bytes | None:
        """
        Wait out an outage on a new connection, keeping what the caller sends meanwhile.

        Parameters:
            - reader (asyncio.StreamReader): the caller's side

        Return: bytes to forward first, or None when the caller closed before the link returned
        """
        held = bytearray()
        while not self._up.is_set():
            up = asyncio.create_task(self._up.wait())
            if len(held) >= HELD_LIMIT:
                await up
                break
            read = asyncio.create_task(reader.read(CHUNK))
            try:
                await asyncio.wait({read, up}, return_when=asyncio.FIRST_COMPLETED)
            finally:
                up.cancel()
                if not read.done():
                    read.cancel()
                await asyncio.gather(up, read, return_exceptions=True)
            if read.done() and not read.cancelled():
                data = read.result()
                if not data:
                    return None
                held += data
        return bytes(held)

    async def _pump(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter, direction: str
    ) -> None:
        """
        Carry one direction of one connection until its source closes.

        Nothing is read while the link is down, so the sender's own buffers
        fill and it stalls, as it would against a dead radio.

        Parameters:
            - reader (asyncio.StreamReader): the source
            - writer (asyncio.StreamWriter): the destination
            - direction (str): "up" or "down"

        Return: void
        """
        while True:
            await self._up.wait()
            data = await reader.read(CHUNK)
            if not data:
                return
            await self._forward(data, writer, direction)

    async def _forward(self, data: bytes, writer: asyncio.StreamWriter, direction: str) -> None:
        """
        Deliver bytes once the link is up and the rate cap has let them through.

        Under a cap the bytes arrive when their last bit would have: each
        direction is one serial line shared by every connection. The line
        keeps to a schedule, not to a pause after every chunk, so the time
        the relay itself takes does not come off the rate; a line that sat
        idle may send at most ``SLACK`` seconds' worth at once.

        Parameters:
            - data (bytes): what to deliver
            - writer (asyncio.StreamWriter): the destination
            - direction (str): "up" or "down"

        Return: void
        """
        while True:
            await self._up.wait()
            rate = self._state.rate_kbps
            if rate is None:
                break
            now = self._clock()
            free = max(now - SLACK, self._free_at[direction])
            done = free + len(data) * 8 / (rate * 1000)
            self._free_at[direction] = done
            await asyncio.sleep(max(0.0, done - now))
            if self._up.is_set():
                break
            self._free_at[direction] = 0.0  # the link dropped mid-send; send these bytes again
        writer.write(data)
        await writer.drain()
        if direction == "up":
            self.bytes_up += len(data)
        else:
            self.bytes_down += len(data)


class Link:
    """
    One radio carrying several TCP services: relays that go up, down and slow together.

    The image stream and the query channel reach the cloudlet on different
    ports, so each has its own relay, but there is one link. ``set_state``
    applies to all of them at once, and the counters are their sums. The
    rate cap applies to each relay separately, which is harmless while the
    others carry a few hundred bytes. No relays RAISES ValueError.

    Parameters:
        - relays (LinkRelay): the relays this link is made of
    """

    def __init__(self, *relays: LinkRelay) -> None:
        if not relays:
            raise ValueError("a link needs at least one relay")
        self.relays = relays

    @property
    def state(self) -> LinkState:
        """
        The link state in force.

        Return: the state
        """
        return self.relays[0].state

    @property
    def history(self) -> list[tuple[float, LinkState]]:
        """
        Every state the link has had, with the clock time it took effect.

        Return: the first relay's history, which all share
        """
        return self.relays[0].history

    @property
    def bytes_up(self) -> int:
        """
        Bytes forwarded from the scout to the cloudlet, over every relay.

        Return: the count
        """
        return sum(relay.bytes_up for relay in self.relays)

    @property
    def bytes_down(self) -> int:
        """
        Bytes forwarded from the cloudlet to the scout, over every relay.

        Return: the count
        """
        return sum(relay.bytes_down for relay in self.relays)

    async def start(self) -> None:
        """
        Start every relay listening.

        Return: void
        """
        for relay in self.relays:
            await relay.start()

    async def close(self) -> None:
        """
        Stop every relay and drop its connections.

        Return: void
        """
        for relay in self.relays:
            await relay.close()

    def set_state(self, state: LinkState) -> None:
        """
        Change what the link allows on every relay, from now on.

        Parameters:
            - state (LinkState): the new state

        Return: void
        """
        for relay in self.relays:
            relay.set_state(state)
