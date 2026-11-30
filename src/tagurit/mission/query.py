"""
Carry a query change from the cloudlet to the scout over the link, resending until it arrives.

A new query is typed by an operator who sits at the cloudlet, so it has to
cross the same link the images do, in the other direction, and an outage
delays it. Three parts, all plain asyncio over TCP with one JSON object per
line:

- ``QueryService`` runs at the cloudlet. It holds at most one undelivered
  query, sends it to the scout, and sends it again every
  ``RESEND_SECONDS`` until the scout acknowledges that version, counting
  the attempts.
- ``QueryScout`` runs on the scout and connects THROUGH the emulated link.
  It acknowledges every version it receives and hands each new one on once.
- ``QueryOperator`` connects to the service directly, as the operator's
  console would: it submits requests and is told the attempts and the
  delivery.

Messages:

    scout    -> service   {"role": "scout"}, then {"ack": version}
    service  -> scout     {"version": n, "phrases": [...]}
    operator -> service   {"role": "operator"}, then {"request": [...], "id": "..."}
                          or {"reset": true}
    service  -> operator  {"id", "version", "phrases", "attempts", "delivered"}
                          or {"version": n} after a reset or on connecting with nothing pending

Versions only grow, across restarts of the service too: it starts counting
from the wall clock in milliseconds, so a scout that outlives the service
does not take the new one's queries for old ones. A reset drops the pending
query and answers with the current version, so the scout side can refuse
anything at or below it: copies of an old query that were held in the link
by an outage may still arrive after a new mission has started.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator, Callable, Sequence
from dataclasses import dataclass, replace
from typing import Any

RESEND_SECONDS = 2.0
RECONNECT_SECONDS = 1.0


@dataclass(frozen=True)
class QueryStatus:
    """
    Where one requested query stands.

    Parameters:
        - id (str): the operator's own name for the request
        - version (int): the service's number for it
        - phrases (tuple[str, ...]): the query phrases
        - attempts (int): times it has been sent to the scout so far
        - delivered (bool): whether the scout has acknowledged it
    """

    id: str
    version: int
    phrases: tuple[str, ...]
    attempts: int
    delivered: bool

    def message(self) -> dict[str, Any]:
        """
        The status as the service sends it to an operator.

        Return: a JSON-ready mapping
        """
        return {
            "id": self.id,
            "version": self.version,
            "phrases": list(self.phrases),
            "attempts": self.attempts,
            "delivered": self.delivered,
        }


def _encode(message: dict[str, Any]) -> bytes:
    return json.dumps(message, separators=(",", ":")).encode() + b"\n"


def _decode(line: bytes) -> dict[str, Any]:
    """
    Read one line as a JSON object.

    Anything that is not one RAISES ValueError.

    Parameters:
        - line (bytes): one line from a peer

    Return: the object
    """
    message = json.loads(line)
    if not isinstance(message, dict):
        raise ValueError("a message must be a JSON object")
    return message


def _version(message: dict[str, Any]) -> int:
    """
    The version a message carries.

    A missing version, or one that is not a whole number, RAISES ValueError.

    Parameters:
        - message (dict[str, Any]): a message from the service

    Return: the version
    """
    version = message.get("version")
    if not isinstance(version, int) or isinstance(version, bool):
        raise ValueError("a message needs a whole-number version")
    return version


def _phrases(value: Any) -> tuple[str, ...]:
    """
    Check that a value is a non-empty list of non-blank strings.

    Anything else RAISES ValueError.

    Parameters:
        - value (Any): what a peer sent as query phrases

    Return: the phrases, stripped
    """
    if not isinstance(value, list) or not value:
        raise ValueError("a query needs at least one phrase")
    if not all(isinstance(phrase, str) and phrase.strip() for phrase in value):
        raise ValueError("query phrases must be non-blank text")
    return tuple(phrase.strip() for phrase in value)


class QueryService:
    """
    The cloudlet's end: hold the newest undelivered query and resend it until acknowledged.

    A newer request replaces an undelivered older one, which is then never
    delivered. Attempts count every send, whether or not a scout is
    connected to receive it. Calls MUST come from one event loop.

    Parameters:
        - host (str): interface to listen on
        - port (int): port to listen on; 0 picks a free one
        - resend (float): seconds between sends of an undelivered query
    """

    def __init__(
        self, host: str = "0.0.0.0", port: int = 0, resend: float = RESEND_SECONDS
    ) -> None:
        self._listen = (host, port)
        self._resend = resend
        self._server: asyncio.Server | None = None
        self._scouts: set[asyncio.StreamWriter] = set()
        self._operators: set[asyncio.StreamWriter] = set()
        self._version = int(time.time() * 1000)  # above anything an earlier service gave out
        self._pending: QueryStatus | None = None
        self._sender: asyncio.Task[None] | None = None

    @property
    def port(self) -> int:
        """
        The port the service listens on. Before ``start`` this RAISES RuntimeError.

        Return: the port number
        """
        if self._server is None:
            raise RuntimeError("the query service has not been started")
        return self._server.sockets[0].getsockname()[1]

    async def start(self) -> None:
        """
        Start listening for the scout and for operators.

        Return: void
        """
        self._server = await asyncio.start_server(self._serve, *self._listen)

    async def close(self) -> None:
        """
        Stop listening, stop resending and drop every connection.

        Return: void
        """
        if self._sender is not None:
            self._sender.cancel()
            await asyncio.gather(self._sender, return_exceptions=True)
        for writer in [*self._scouts, *self._operators]:
            writer.close()
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None

    async def _serve(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        group: set[asyncio.StreamWriter] | None = None
        try:
            hello = _decode(await reader.readline() or b"{}")
            role = hello.get("role")
            if role == "scout":
                group = self._scouts
                group.add(writer)
                if self._pending is not None:
                    self._send_to(writer, self._scout_message(self._pending))
            elif role == "operator":
                group = self._operators
                group.add(writer)
                self._send_to(writer, self._operator_message())
            else:
                return
            while line := await reader.readline():
                message = _decode(line)
                if role == "scout":
                    self._acknowledged(message.get("ack"))
                elif "reset" in message:
                    self._set_pending(None)
                else:
                    phrases = _phrases(message.get("request"))  # refused before it is numbered
                    self._version += 1
                    self._set_pending(
                        QueryStatus(
                            id=str(message.get("id", self._version)),
                            version=self._version,
                            phrases=phrases,
                            attempts=0,
                            delivered=False,
                        )
                    )
        except (OSError, ValueError):
            pass  # a peer that vanishes or sends nonsense is dropped; it can reconnect
        finally:
            if group is not None:
                group.discard(writer)
            writer.close()

    def _set_pending(self, status: QueryStatus | None) -> None:
        if self._sender is not None:
            self._sender.cancel()
            self._sender = None
        self._pending = status
        if status is None:
            self._tell_operators()
        else:
            self._sender = asyncio.create_task(self._send_until_acknowledged())

    async def _send_until_acknowledged(self) -> None:
        while self._pending is not None:
            self._pending = replace(self._pending, attempts=self._pending.attempts + 1)
            for scout in list(self._scouts):
                self._send_to(scout, self._scout_message(self._pending))
            self._tell_operators()
            await asyncio.sleep(self._resend)

    def _acknowledged(self, version: Any) -> None:
        if self._pending is None or version != self._pending.version:
            return
        delivered = replace(self._pending, delivered=True)
        if self._sender is not None:
            self._sender.cancel()
            self._sender = None
        self._pending = None
        for operator in list(self._operators):
            self._send_to(operator, delivered.message())

    @staticmethod
    def _scout_message(status: QueryStatus) -> dict[str, Any]:
        return {"version": status.version, "phrases": list(status.phrases)}

    def _operator_message(self) -> dict[str, Any]:
        if self._pending is not None:
            return self._pending.message()
        return {"version": self._version}

    def _tell_operators(self) -> None:
        for operator in list(self._operators):
            self._send_to(operator, self._operator_message())

    def _send_to(self, writer: asyncio.StreamWriter, message: dict[str, Any]) -> None:
        # Writes are not awaited: a scout behind a dead link must not stall the resend timer.
        if writer.is_closing():
            self._scouts.discard(writer)
            self._operators.discard(writer)
            return
        writer.write(_encode(message))


class QueryScout:
    """
    The scout's end: receive query changes over the link and hand each new one on once.

    ``run`` keeps a connection to the service, through the link, for as
    long as it is awaited. ``begin`` starts a mission: it refuses every
    version up to a floor and empties what was waiting. ``changes`` is the
    stream of new queries that ``tagurit.orchestrator.run`` takes as its
    ``missions``. Calls MUST come from one event loop.

    Parameters:
        - host (str): the service's host, as reached through the link
        - port (int): the service's port, as reached through the link
    """

    def __init__(self, host: str, port: int) -> None:
        self._address = (host, port)
        self._have = 0
        self._queue: asyncio.Queue[tuple[str, ...]] = asyncio.Queue()
        self.connected = False

    def begin(self, floor: int = 0) -> None:
        """
        Start a mission: forget waiting queries and refuse versions at or below ``floor``.

        Parameters:
            - floor (int): the service's version when the mission was set up

        Return: void
        """
        self._have = max(self._have, floor)
        self._queue = asyncio.Queue()

    async def changes(self) -> AsyncIterator[tuple[str, ...]]:
        """
        Each new query's phrases, as it arrives, for the mission begun last.

        Return: asynchronous iterator of phrase tuples that never ends by itself
        """
        queue = self._queue
        while True:
            yield await queue.get()

    async def run(self) -> None:
        """
        Stay connected to the service, reconnecting after any failure, until cancelled.

        Return: void
        """
        while True:
            writer = None
            try:
                reader, writer = await asyncio.open_connection(*self._address)
                writer.write(_encode({"role": "scout"}))
                await writer.drain()
                self.connected = True
                while line := await reader.readline():
                    message = _decode(line)
                    version = _version(message)
                    writer.write(_encode({"ack": version}))
                    await writer.drain()
                    if version > self._have:
                        self._have = version
                        self._queue.put_nowait(_phrases(message.get("phrases")))
            except (OSError, ValueError):
                pass
            finally:
                self.connected = False
                if writer is not None:
                    writer.close()
            await asyncio.sleep(RECONNECT_SECONDS)


class QueryOperator:
    """
    The operator's end: submit query changes to the service and follow what becomes of them.

    ``run`` keeps a direct connection to the service for as long as it is
    awaited. ``on_status`` is called with every status the service sends.
    ``version`` is the service's latest version, which a mission passes to
    ``QueryScout.begin`` after a ``reset``. Calls MUST come from one event
    loop.

    Parameters:
        - host (str): the service's host
        - port (int): the service's port
        - on_status (Callable[[QueryStatus], None] | None): told of every status
    """

    def __init__(
        self, host: str, port: int, on_status: Callable[[QueryStatus], None] | None = None
    ) -> None:
        self._address = (host, port)
        self.on_status = on_status
        self._writer: asyncio.StreamWriter | None = None
        self._heard = asyncio.Event()
        self.version = 0

    @property
    def connected(self) -> bool:
        """
        Whether the service can be reached right now.

        Return: True while connected
        """
        return self._writer is not None

    def request(self, phrases: Sequence[str], request_id: str) -> None:
        """
        Ask the service to deliver a new query to the scout.

        Not being connected RAISES ConnectionError; bad phrases RAISE ValueError.

        Parameters:
            - phrases (Sequence[str]): the query phrases
            - request_id (str): the caller's name for the request, echoed in its statuses

        Return: void
        """
        self._send({"request": list(_phrases(list(phrases))), "id": request_id})

    async def reset(self, timeout: float = 3.0) -> int:
        """
        Drop the undelivered query, if any, and learn the service's current version.

        Not being connected, or no answer in time, RAISES ConnectionError.

        Parameters:
            - timeout (float): seconds to wait for the service's answer

        Return: the version the scout should refuse up to
        """
        self._heard.clear()
        self._send({"reset": True})
        try:
            await asyncio.wait_for(self._heard.wait(), timeout)
        except asyncio.TimeoutError:
            raise ConnectionError("the query service did not answer the reset") from None
        return self.version

    def _send(self, message: dict[str, Any]) -> None:
        if self._writer is None:
            raise ConnectionError("the cloudlet's query service is not reachable")
        self._writer.write(_encode(message))

    async def run(self) -> None:
        """
        Stay connected to the service, reconnecting after any failure, until cancelled.

        Return: void
        """
        while True:
            writer = None
            try:
                reader, writer = await asyncio.open_connection(*self._address)
                writer.write(_encode({"role": "operator"}))
                await writer.drain()
                self._writer = writer
                while line := await reader.readline():
                    message = _decode(line)
                    self.version = max(self.version, _version(message))
                    if "id" in message:
                        status = QueryStatus(
                            id=str(message["id"]),
                            version=_version(message),
                            phrases=_phrases(message.get("phrases")),
                            attempts=int(message["attempts"]),
                            delivered=bool(message["delivered"]),
                        )
                        if self.on_status is not None:
                            self.on_status(status)
                    else:
                        self._heard.set()
            except (OSError, ValueError, KeyError, TypeError):
                pass
            finally:
                self._writer = None
                if writer is not None:
                    writer.close()
            await asyncio.sleep(RECONNECT_SECONDS)
