"""
The laptop's side of the demo: the image receiver and the query service, started together.

Usage:
    uv run python -m tagurit.mission.cloudlet
    uv run python -m tagurit.mission.cloudlet --port 9199 --query-port 9198 --tokens 8

The image receiver is ``tagurit.cloudlet.image_receiver``, run unchanged
as a child process. Gabriel's server listens on this machine's loopback
only, so the receiver is given a local port and a plain forwarder on the
public port carries the scout's connections to it; without that the scout
on another machine is refused. Beside it runs ``mission.query.QueryService``,
which holds the operator's query changes and resends them to the scout until
they are acknowledged. The scout reaches both through its emulated link;
the mission server also talks to the query service directly, as the
operator's console. Stop with Ctrl+C. This module needs nothing beyond the
project's core dependencies.
"""

from __future__ import annotations

import argparse
import asyncio
import signal
import subprocess
import sys

from tagurit.mission.link import LinkRelay
from tagurit.mission.query import QueryService

IMAGE_PORT = 9199
QUERY_PORT = 9198
LOCAL_PORT = 9197  # where the receiver itself listens, on the loopback
# The adaptive client probes windows up to 8, and the server's allowance bounds the window.
TOKENS = 8


async def serve(port: int, query_port: int, tokens: int, local_port: int = LOCAL_PORT) -> int:
    """
    Run the receiver and the query service until the receiver exits or the task is cancelled.

    Parameters:
        - port (int): port the scout sends images to, on every interface
        - query_port (int): port the query service listens on
        - tokens (int): frames the receiver lets a client keep in flight
        - local_port (int): loopback port the receiver itself listens on

    Return: the receiver's exit code
    """
    service = QueryService("0.0.0.0", query_port)
    await service.start()
    # An uncapped relay that is never taken down is a plain TCP forwarder.
    door = LinkRelay("127.0.0.1", local_port, "0.0.0.0", port)
    await door.start()
    receiver = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "tagurit.cloudlet.image_receiver",
            "--port",
            str(local_port),
            "--tokens",
            str(tokens),
        ]
    )
    print(
        f"Query service on port {query_port}; image receiver on port {port} "
        f"(forwarded to local port {local_port})",
        flush=True,
    )
    # A plain kill must not leave the receiver running on its own.
    asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, asyncio.current_task().cancel)
    try:
        return await asyncio.to_thread(receiver.wait)
    finally:
        receiver.terminate()
        await door.close()
        await service.close()


def main(argv: list[str] | None = None) -> None:
    """
    Parse arguments and run the cloudlet side until interrupted.

    Parameters:
        - argv (list[str] | None): arguments without the program name; None means sys.argv

    Return: void
    """
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--port", type=int, default=IMAGE_PORT, help="image receiver port")
    parser.add_argument("--query-port", type=int, default=QUERY_PORT, help="query service port")
    parser.add_argument("--tokens", type=int, default=TOKENS, help="frames in flight allowed")
    parser.add_argument(
        "--local-port", type=int, default=LOCAL_PORT, help="loopback port of the receiver itself"
    )
    args = parser.parse_args(argv)
    if args.tokens < 1:
        parser.error("--tokens must be positive")
    try:
        asyncio.run(serve(args.port, args.query_port, args.tokens, args.local_port))
    except (KeyboardInterrupt, asyncio.CancelledError):
        print("\nCloudlet stopped")


if __name__ == "__main__":
    main()
