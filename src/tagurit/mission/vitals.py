"""
What flying a mission costs the scout: its power draw, memory and GPU load.

On a Jetson ``tegrastats`` prints one line of these a second. ``Vitals``
keeps one such process for as long as mission control runs and remembers
the recent samples, so a run reads its own stretch of them and no process
is started or stopped per run. On any other machine there is no
``tegrastats``, nothing is started, and every summary is None.

The sampler is instrumentation and NEVER fails a mission: a missing
program, an unreadable line or a process that dies only ends the samples.
"""

from __future__ import annotations

import asyncio
import contextlib
import re
import shutil
import time
from collections import deque
from dataclasses import dataclass
from typing import Any

PROGRAM = "tegrastats"
INTERVAL_MS = 1000
KEPT_SECONDS = 3600.0  # the longest mission is a quarter of this
STOP_SECONDS = 2.0

_RAM = re.compile(r"\bRAM (\d+)/(\d+)MB")
_GPU = re.compile(r"\bGR3D_FREQ (\d+)%")
_POWER = re.compile(r"\bVDD_IN (\d+)mW")


@dataclass(frozen=True)
class Sample:
    """
    One reading of the scout.

    Parameters:
        - at (float): ``time.monotonic()`` when the line was read
        - ram_mb (float | None): memory in use, megabytes
        - ram_total_mb (float | None): memory the board has, megabytes
        - gpu_percent (float | None): GPU load
        - power_w (float | None): power drawn at the board's input, watts
    """

    at: float
    ram_mb: float | None
    ram_total_mb: float | None
    gpu_percent: float | None
    power_w: float | None


def parse(line: str, at: float) -> Sample | None:
    """
    Read one line of ``tegrastats``.

    Fields a board does not report are None, so a release that names
    something differently loses that number and keeps the rest.

    Parameters:
        - line (str): the line
        - at (float): ``time.monotonic()`` when it was read

    Return: the sample, or None when the line holds none of the fields
    """
    ram, gpu, power = _RAM.search(line), _GPU.search(line), _POWER.search(line)
    if ram is None and gpu is None and power is None:
        return None
    return Sample(
        at=at,
        ram_mb=float(ram.group(1)) if ram else None,
        ram_total_mb=float(ram.group(2)) if ram else None,
        gpu_percent=float(gpu.group(1)) if gpu else None,
        power_w=float(power.group(1)) / 1000 if power else None,
    )


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def summarise(samples: list[Sample]) -> dict[str, Any] | None:
    """
    Reduce a run's samples to the numbers the debrief shows.

    Parameters:
        - samples (list[Sample]): the samples taken during the run

    Return: mean and peak power in watts, peak and total memory in megabytes, mean GPU load
        in percent and the sample count, each None where no sample had it; None for no
        samples
    """
    if not samples:
        return None
    power = [s.power_w for s in samples if s.power_w is not None]
    ram = [s.ram_mb for s in samples if s.ram_mb is not None]
    total = [s.ram_total_mb for s in samples if s.ram_total_mb is not None]
    gpu = [s.gpu_percent for s in samples if s.gpu_percent is not None]
    return {
        "samples": len(samples),
        "power_w_mean": _mean(power),
        "power_w_peak": max(power, default=None),
        "ram_mb_peak": max(ram, default=None),
        "ram_mb_total": max(total, default=None),
        "gpu_percent_mean": _mean(gpu),
    }


class Vitals:
    """
    Samples the scout once a second for as long as mission control runs.

    ``start`` is a no-op where the program is missing. Samples older than
    ``KEPT_SECONDS`` are forgotten.

    Parameters:
        - program (str): the sampler to run, which must print ``tegrastats`` lines
    """

    def __init__(self, program: str = PROGRAM) -> None:
        self._program = program
        self._process: asyncio.subprocess.Process | None = None
        self._reader: asyncio.Task[None] | None = None
        self._samples: deque[Sample] = deque()

    async def start(self) -> None:
        """
        Start sampling, if this machine has the sampler.

        Return: void
        """
        path = shutil.which(self._program)
        if path is None or self._process is not None:
            return
        try:
            self._process = await asyncio.create_subprocess_exec(
                path,
                "--interval",
                str(INTERVAL_MS),
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
            )
        except OSError:
            return
        self._reader = asyncio.create_task(self._read(self._process))

    async def _read(self, process: asyncio.subprocess.Process) -> None:
        assert process.stdout is not None
        with contextlib.suppress(Exception):  # instrumentation: stop sampling, never raise
            while True:
                line = await process.stdout.readline()
                if not line:
                    return
                now = time.monotonic()
                sample = parse(line.decode("utf-8", "replace"), now)
                if sample is not None:
                    self._samples.append(sample)
                while self._samples and self._samples[0].at < now - KEPT_SECONDS:
                    self._samples.popleft()

    def since(self, start: float, end: float | None = None) -> list[Sample]:
        """
        The samples taken in a span of ``time.monotonic()``.

        Parameters:
            - start (float): when the span begins
            - end (float | None): when it ends; None is now

        Return: the samples, oldest first
        """
        return [s for s in self._samples if s.at >= start and (end is None or s.at <= end)]

    async def close(self) -> None:
        """
        Stop sampling and end the sampler.

        Return: void
        """
        process, self._process = self._process, None
        reader, self._reader = self._reader, None
        if process is not None and process.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                process.terminate()
            try:
                await asyncio.wait_for(process.wait(), STOP_SECONDS)
            except asyncio.TimeoutError:
                with contextlib.suppress(ProcessLookupError):
                    process.kill()
                await process.wait()
        if reader is not None:
            reader.cancel()
            await asyncio.gather(reader, return_exceptions=True)
