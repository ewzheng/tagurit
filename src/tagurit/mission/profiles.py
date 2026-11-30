"""
Link profiles: when the emulated link is up, down or slow during a mission.

A profile is asked for the link's state at a mission time and told when the
scout tags a detection. Scheduled profiles (steady, random, Weibull, low
bandwidth) ignore detections and follow a list of changes drawn once from a
seed, so a seed repeats the same mission. The malicious profile reacts: it
cuts the link when a detection is tagged and gives back a short window
before cutting again, and its outage and window lengths come from the seed,
so it repeats too when the detections do. The manual profile is whatever
the operator last set. Nothing here reads a clock or touches the relay;
the mission runner polls ``state_at`` and applies the answer.
"""

from __future__ import annotations

import bisect
import random
from collections.abc import Sequence
from dataclasses import dataclass

from tagurit.mission.link import LinkState

UP = LinkState()
DOWN = LinkState(up=False)

# Mean seconds the random profile stays up, and stays down or capped.
RANDOM_UP_MEAN = 50.0
RANDOM_IMPAIRED_MEAN = 22.0
RANDOM_CAP_SHARE = 0.3  # of impairments that are a rate cap rather than an outage
RANDOM_CAPS_KBPS = (2000.0, 4000.0)
# Weibull shape below 1 is heavy-tailed: many short spells and a few long ones.
WEIBULL_UP = (55.0, 0.8)  # scale in seconds, shape
WEIBULL_DOWN = (18.0, 0.6)
SHORTEST_SPELL = 2.0  # seconds; shorter draws are lengthened to this
# The client needs about ten seconds to notice an outage and as long again to reconnect, so
# a window much shorter than this delivers nothing at all.
MALICIOUS_OUTAGE = (20.0, 40.0)  # seconds down after a detection, drawn uniformly
MALICIOUS_WINDOW = (25.0, 35.0)  # seconds given back before the next cut
# Below roughly window x frame bits / receipt timeout the client times out mid-frame and
# starts the frame again, so nothing arrives. See ``architecture.md`` for the measurement.
LOW_BANDWIDTH_KBPS = 1000.0


@dataclass(frozen=True)
class ProfileInfo:
    """
    A profile as the setup screen lists it.

    Parameters:
        - id (str): the name ``make`` takes
        - name (str): what the page shows
        - description (str): two or three words on what it does, or nothing
        - manual (bool): whether the operator drives the link by hand
    """

    id: str
    name: str
    description: str
    manual: bool = False


CATALOGUE = (
    ProfileInfo("steady", "Steady", ""),
    ProfileInfo("random", "Random", "exponential outages"),
    ProfileInfo("weibull", "Weibull", "heavy-tailed outages"),
    ProfileInfo("malicious", "Malicious", "cuts on detection"),
    ProfileInfo("low", "Low bandwidth", f"{LOW_BANDWIDTH_KBPS / 1000:g} Mbps cap"),
    ProfileInfo("manual", "Manual", "", manual=True),
)


class Scheduled:
    """
    A link that follows a fixed list of changes and ignores what the scout sees.

    The link is up and uncapped before the first change. Change times that
    do not strictly increase, or a negative one, RAISE ValueError.

    Parameters:
        - changes (Sequence[tuple[float, LinkState]]): mission time of each change and the
          state from then on
    """

    def __init__(self, changes: Sequence[tuple[float, LinkState]] = ()) -> None:
        times = [time for time, _ in changes]
        if any(time < 0 for time in times) or any(
            b <= a for a, b in zip(times, times[1:], strict=False)
        ):
            raise ValueError("change times must be non-negative and strictly increasing")
        self.changes = tuple(changes)
        self._times = times

    def state_at(self, now: float) -> LinkState:
        """
        The link's state at a mission time.

        Parameters:
            - now (float): seconds since the mission started

        Return: the state in force
        """
        index = bisect.bisect_right(self._times, now)
        return self.changes[index - 1][1] if index else UP

    def detection(self, now: float) -> None:
        """
        Told that the scout tagged a detection; a scheduled link does not care.

        Parameters:
            - now (float): seconds since the mission started

        Return: void
        """


class Malicious:
    """
    An adversary that watches the scout: it cuts the link whenever a detection is tagged.

    The link starts up. A detection while it is up cuts it for an outage
    drawn from ``MALICIOUS_OUTAGE``; it then returns for a window drawn
    from ``MALICIOUS_WINDOW``. A detection tagged during the outage or the
    window cuts it again the moment the window closes, so a target that
    stays in view leaves only the windows. Calls MUST come in time order.

    Parameters:
        - seed (int): seed of the outage and window lengths
    """

    def __init__(self, seed: int) -> None:
        self._rng = random.Random(seed)
        self._down_until: float | None = None  # end of the outage in force, if any
        self._window_until: float | None = None  # end of the window after it
        self._owed = False  # a detection arrived that has not been answered with a cut

    def _cut(self, now: float) -> None:
        self._down_until = now + self._rng.uniform(*MALICIOUS_OUTAGE)
        self._window_until = self._down_until + self._rng.uniform(*MALICIOUS_WINDOW)
        self._owed = False

    def detection(self, now: float) -> None:
        """
        Told that the scout tagged a detection at ``now``.

        Parameters:
            - now (float): seconds since the mission started

        Return: void
        """
        self.state_at(now)
        if self._window_until is None:
            self._cut(now)
        else:
            self._owed = True

    def state_at(self, now: float) -> LinkState:
        """
        The link's state at a mission time.

        Parameters:
            - now (float): seconds since the mission started

        Return: the state in force
        """
        while self._window_until is not None and now >= self._window_until:
            closed = self._window_until
            self._down_until = self._window_until = None
            if self._owed:
                self._cut(closed)
        if self._down_until is not None and now < self._down_until:
            return DOWN
        return UP


class Manual:
    """
    A link the operator sets by hand; it stays as set until set again.
    """

    def __init__(self) -> None:
        self.state = UP

    def state_at(self, now: float) -> LinkState:
        """
        The state the operator last set.

        Parameters:
            - now (float): seconds since the mission started, unused

        Return: the state in force
        """
        return self.state

    def detection(self, now: float) -> None:
        """
        Told that the scout tagged a detection; a manual link does not care.

        Parameters:
            - now (float): seconds since the mission started

        Return: void
        """

    def set(self, mode: str, kbps: float | None = None) -> None:
        """
        Apply one operator action.

        "up" and "down" restore and cut the link and keep its cap; "rate"
        sets the cap, None removing it, and leaves the link up or down as
        it was. Any other mode RAISES ValueError.

        Parameters:
            - mode (str): "up", "down" or "rate"
            - kbps (float | None): the cap for "rate", in kilobits a second

        Return: void
        """
        if mode == "up":
            self.state = LinkState(True, self.state.rate_kbps)
        elif mode == "down":
            self.state = LinkState(False, self.state.rate_kbps)
        elif mode == "rate":
            self.state = LinkState(self.state.up, None if kbps is None else float(kbps))
        else:
            raise ValueError(f"unknown link mode {mode!r}")


def _spells(rng: random.Random, horizon: float, weibull: bool) -> list[tuple[float, LinkState]]:
    """
    Alternate up spells with impaired ones until ``horizon``.

    Parameters:
        - rng (random.Random): the seeded generator, MUTATED
        - horizon (float): seconds to plan for
        - weibull (bool): draw Weibull spells that are all outages; otherwise exponential
          spells, some of them rate caps

    Return: the changes, in time order
    """
    changes: list[tuple[float, LinkState]] = []
    now = 0.0
    while now < horizon:
        if weibull:
            up = rng.weibullvariate(*WEIBULL_UP)
            impaired = rng.weibullvariate(*WEIBULL_DOWN)
            state = DOWN
        else:
            up = rng.expovariate(1 / RANDOM_UP_MEAN)
            impaired = rng.expovariate(1 / RANDOM_IMPAIRED_MEAN)
            capped = rng.random() < RANDOM_CAP_SHARE
            state = LinkState(rate_kbps=rng.choice(RANDOM_CAPS_KBPS)) if capped else DOWN
        now += max(SHORTEST_SPELL, up)
        changes.append((now, state))
        now += max(SHORTEST_SPELL, impaired)
        changes.append((now, UP))
    return changes


def make(profile: str, seed: int, horizon: float) -> Scheduled | Malicious | Manual:
    """
    Build the profile with the given id.

    An unknown id RAISES ValueError.

    Parameters:
        - profile (str): an id from ``CATALOGUE``
        - seed (int): seed for the profiles that draw their timing
        - horizon (float): seconds a scheduled profile must cover; the link stays up after

    Return: an object with ``state_at`` and ``detection``
    """
    if profile == "steady":
        return Scheduled()
    if profile == "low":
        return Scheduled([(0.0, LinkState(rate_kbps=LOW_BANDWIDTH_KBPS))])
    if profile in ("random", "weibull"):
        return Scheduled(_spells(random.Random(seed), horizon, weibull=profile == "weibull"))
    if profile == "malicious":
        return Malicious(seed)
    if profile == "manual":
        return Manual()
    raise ValueError(f"unknown link profile {profile!r}; known: {[p.id for p in CATALOGUE]}")
