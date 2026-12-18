from __future__ import annotations

from collections.abc import Callable
from datetime import date, datetime, timedelta
from pathlib import Path

import pytest

from nankan_keiba.config import odds_url, race_list_url
from nankan_keiba.odds import OddsTarget, OddsWatcher, find_targets
from nankan_keiba.parsers import ParseError, parse_odds, parse_post_times
from nankan_keiba.storage import RaceStore
from nankan_keiba.webapp import JST

FIXTURES = Path(__file__).parent / "fixtures"


def load(name: str) -> str:
    return (FIXTURES / name).read_text(encoding="utf-8")


class StubClient:
    def __init__(self, pages: dict[str, str]) -> None:
        self.pages = pages
        self.requested: list[tuple[str, bool]] = []
        self.invalidated: list[str] = []
        self.on_get: Callable[[], None] = lambda: None

    def get(self, url: str, *, use_cache: bool = True) -> str:
        self.requested.append((url, use_cache))
        self.on_get()
        return self.pages.get(url, "<html></html>")

    def invalidate(self, url: str) -> None:
        self.invalidated.append(url)


class FakeClock:
    def __init__(self, start: datetime) -> None:
        self.now = start
        self.slept = 0.0

    def __call__(self) -> datetime:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.slept += seconds
        self.now += timedelta(seconds=seconds)


def test_parse_post_times_filters_places_and_pads_hour() -> None:
    assert parse_post_times(load("race_list_times.html"), "20261218") == {
        "202645121801": "14:45",
        "202645121802": "09:05",
    }


def test_parse_odds_real_win_and_place() -> None:
    rows = parse_odds(load("odds_real.html"), "202645121601", fetched_at="t", post_time="14:45", minutes_before=30.0)
    assert [(r.horse_number, r.win_odds, r.popularity) for r in rows] == [
        (1, 13.0, 3),
        (2, 2.1, 1),
        (3, None, None),
        (4, 6.4, 2),
    ]
    assert [(r.place_odds_min, r.place_odds_max) for r in rows] == [(2.8, 5.1), (1.1, 1.3), (None, None), (1.7, 3.0)]
    assert {r.odds_status for r in rows} == {"real"}
    assert rows[0].minutes_before == 30.0


def test_parse_odds_yoso() -> None:
    rows = parse_odds(load("odds_yoso.html"), "202645121801", fetched_at="t")
    assert [(r.horse_number, r.win_odds, r.popularity, r.odds_status) for r in rows] == [
        (6, 5.5, 1, "yoso"),
        (7, 5.6, 2, "yoso"),
    ]
    assert rows[0].place_odds_min is None


def test_parse_odds_without_table() -> None:
    with pytest.raises(ParseError):
        parse_odds("<html></html>", "202645121801", fetched_at="t")


def test_find_targets_uses_jst_post_times() -> None:
    client = StubClient({race_list_url("20261218"): load("race_list_times.html")})
    targets = find_targets(client, date(2026, 12, 18))  # type: ignore[arg-type]
    assert [(t.race_id, t.post_at) for t in targets] == [
        ("202645121802", datetime(2026, 12, 18, 9, 5, tzinfo=JST)),
        ("202645121801", datetime(2026, 12, 18, 14, 45, tzinfo=JST)),
    ]
    assert client.requested == [(race_list_url("20261218"), False)]
    assert client.invalidated == [race_list_url("20261218")]


def test_watcher_waits_until_minutes_before_and_skips_started_races(tmp_path: Path) -> None:
    early = OddsTarget("202645121601", "14:00", datetime(2026, 12, 16, 14, 0, tzinfo=JST))
    late = OddsTarget("202645121602", "15:00", datetime(2026, 12, 16, 15, 0, tzinfo=JST))
    clock = FakeClock(datetime(2026, 12, 16, 14, 5, tzinfo=JST))
    client = StubClient({odds_url(late.race_id): load("odds_real.html")})
    store = RaceStore(tmp_path / "db.sqlite")
    watcher = OddsWatcher(client, store, minutes_before=30, now=clock, sleep=clock.sleep)  # type: ignore[arg-type]

    stats = watcher.run([late, early])

    assert stats.skipped_races == [early.race_id]
    assert stats.saved_races == [late.race_id]
    assert clock.now == datetime(2026, 12, 16, 14, 30, tzinfo=JST)
    assert client.requested == [(odds_url(late.race_id), False)]
    rows = store.conn.execute(
        "SELECT horse_number, fetched_at, post_time, minutes_before, odds_status, win_odds FROM odds_snapshots"
        " ORDER BY horse_number"
    ).fetchall()
    assert rows[0] == (1, "2026-12-16T14:30:00+09:00", "15:00", 30.0, "real", 13.0)
    assert len(rows) == 4
    assert store.odds_race_ids(25) == {late.race_id}
    assert store.odds_race_ids(31) == set()


def test_watcher_records_failed_parse(tmp_path: Path) -> None:
    target = OddsTarget("202645121601", "15:00", datetime(2026, 12, 16, 15, 0, tzinfo=JST))
    clock = FakeClock(datetime(2026, 12, 16, 14, 40, tzinfo=JST))
    watcher = OddsWatcher(
        StubClient({}),  # type: ignore[arg-type]
        RaceStore(tmp_path / "db.sqlite"),
        now=clock,
        sleep=clock.sleep,
    )
    stats = watcher.run([target])
    assert stats.failed_races == [target.race_id]
    assert clock.slept == 0


def test_watcher_fetches_one_minute_before(tmp_path: Path) -> None:
    target = OddsTarget("202645121601", "15:00", datetime(2026, 12, 16, 15, 0, tzinfo=JST))
    clock = FakeClock(datetime(2026, 12, 16, 14, 0, tzinfo=JST))
    client = StubClient({odds_url(target.race_id): load("odds_real.html")})
    client.on_get = lambda: clock.sleep(5)
    watcher = OddsWatcher(
        client,  # type: ignore[arg-type]
        RaceStore(tmp_path / "db.sqlite"),
        minutes_before=1,
        now=clock,
        sleep=clock.sleep,
    )
    assert watcher.run([target]).saved_races == [target.race_id]


def test_watcher_does_not_save_odds_fetched_after_post_time(tmp_path: Path) -> None:
    target = OddsTarget("202645121601", "15:00", datetime(2026, 12, 16, 15, 0, tzinfo=JST))
    clock = FakeClock(datetime(2026, 12, 16, 14, 59, 50, tzinfo=JST))
    client = StubClient({odds_url(target.race_id): load("odds_real.html")})
    client.on_get = lambda: clock.sleep(30)
    store = RaceStore(tmp_path / "db.sqlite")
    watcher = OddsWatcher(client, store, now=clock, sleep=clock.sleep)  # type: ignore[arg-type]

    stats = watcher.run([target])

    assert stats.skipped_races == [target.race_id]
    assert store.count("odds_snapshots") == 0
