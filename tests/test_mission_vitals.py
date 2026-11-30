"""Tests for the scout's power, memory and GPU load sampler, against a stand-in program."""

from __future__ import annotations

import asyncio
import stat
from pathlib import Path

import pytest

from tagurit.mission import vitals
from tagurit.mission.vitals import Sample, Vitals

ORIN = (
    "11-30-2026 12:00:00 RAM 5123/7620MB (lfb 4x4MB) SWAP 0/3810MB (cached 0MB) "
    "CPU [41%@1510,37%@1510,off,off,22%@1510,18%@1510] GR3D_FREQ 63% cpu@52.1C "
    "soc2@50.5C gpu@53.2C tj@53.2C VDD_IN 14250mW/13900mW VDD_CPU_GPU_CV 6100mW/5900mW "
    "VDD_SOC 2900mW/2880mW"
)


def test_a_line_gives_memory_gpu_load_and_input_power() -> None:
    assert vitals.parse(ORIN, 7.0) == Sample(7.0, 5123.0, 7620.0, 63.0, 14.25)


def test_a_field_the_board_does_not_report_is_none_and_the_rest_is_kept() -> None:
    sample = vitals.parse("RAM 900/7620MB (lfb 1x4MB) CPU [1%@729]", 1.0)
    assert sample == Sample(1.0, 900.0, 7620.0, None, None)
    assert vitals.parse("tegrastats: nothing to see", 1.0) is None
    assert vitals.parse("", 1.0) is None


def test_a_summary_takes_means_and_peaks_and_skips_what_is_missing() -> None:
    samples = [
        Sample(1.0, 5000.0, 7620.0, 40.0, 12.0),
        Sample(2.0, 5200.0, 7620.0, 80.0, 16.0),
        Sample(3.0, 5100.0, 7620.0, None, None),
    ]
    assert vitals.summarise(samples) == {
        "samples": 3,
        "power_w_mean": 14.0,
        "power_w_peak": 16.0,
        "ram_mb_peak": 5200.0,
        "ram_mb_total": 7620.0,
        "gpu_percent_mean": 60.0,
    }
    assert vitals.summarise([]) is None


def stand_in(folder: Path, body: str) -> str:
    """An executable script that plays the sampler."""
    path = folder / "fake-tegrastats"
    path.write_text(f"#!/bin/sh\n{body}\n", encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return str(path)


async def collected(sampler: Vitals, wanted: int) -> list[Sample]:
    for _ in range(200):
        if len(sampler.since(0.0)) >= wanted:
            break
        await asyncio.sleep(0.01)
    return sampler.since(0.0)


def test_the_sampler_reads_lines_until_it_is_closed(tmp_path: Path) -> None:
    program = stand_in(tmp_path, f"while true; do echo '{ORIN}'; echo garbage; sleep 0.02; done")

    async def scenario() -> tuple[list[Sample], list[Sample], int | None]:
        sampler = Vitals(program)
        await sampler.start()
        process = sampler._process
        try:
            samples = await collected(sampler, 3)
            later = sampler.since(samples[1].at, samples[2].at)
        finally:
            await sampler.close()
        return samples, later, process.returncode

    samples, later, returncode = asyncio.run(scenario())
    assert len(samples) >= 3 and samples[0].power_w == 14.25
    assert [sample.at for sample in later] == [samples[1].at, samples[2].at]
    assert returncode is not None  # the process is gone


def test_a_sampler_that_ignores_being_asked_to_stop_is_killed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(vitals, "STOP_SECONDS", 0.2)
    program = stand_in(tmp_path, f"trap '' TERM; while true; do echo '{ORIN}'; sleep 0.02; done")

    async def scenario() -> int | None:
        sampler = Vitals(program)
        await sampler.start()
        process = sampler._process
        await collected(sampler, 1)
        await sampler.close()
        return process.returncode

    assert asyncio.run(scenario()) is not None


def test_a_sampler_that_exits_only_ends_the_samples(tmp_path: Path) -> None:
    program = stand_in(tmp_path, f"echo '{ORIN}'; exit 3")

    async def scenario() -> list[Sample]:
        sampler = Vitals(program)
        await sampler.start()
        samples = await collected(sampler, 1)
        await asyncio.sleep(0.05)
        await sampler.close()
        await sampler.close()  # closing twice is harmless
        return samples

    assert len(asyncio.run(scenario())) == 1


def test_a_machine_without_the_sampler_starts_nothing() -> None:
    async def scenario() -> tuple[object, list[Sample]]:
        sampler = Vitals("no-such-sampler-anywhere")
        await sampler.start()
        samples = sampler.since(0.0)
        await sampler.close()
        return sampler._process, samples

    assert asyncio.run(scenario()) == (None, [])
