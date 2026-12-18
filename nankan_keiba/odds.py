"""発走 N 分前の単勝・複勝オッズを取得して保存する."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta

from .client import NotFoundError, PoliteHttpClient
from .config import NANKAN_PLACES, odds_url, race_list_url
from .models import OddsSnapshot
from .parsers import ParseError, parse_odds, parse_post_times
from .storage import RaceStore
from .webapp import JST

logger = logging.getLogger(__name__)

DEFAULT_MINUTES_BEFORE = 30.0
MAX_SLEEP_SEC = 60.0


@dataclass
class OddsTarget:
    race_id: str
    post_time: str
    post_at: datetime


@dataclass
class OddsWatchStats:
    saved_races: list[str] = field(default_factory=list)
    skipped_races: list[str] = field(default_factory=list)
    failed_races: list[str] = field(default_factory=list)


def find_targets(
    client: PoliteHttpClient, kaisai_date: date, place_codes: Iterable[str] = NANKAN_PLACES
) -> list[OddsTarget]:
    """指定日の対象レースと発走時刻（日本時間）. 発走時刻の変更に備えてキャッシュしない."""
    day = kaisai_date.strftime("%Y%m%d")
    url = race_list_url(day)
    html = client.get(url, use_cache=False)
    # 結果リンクの無い開催中の一覧がキャッシュに残ると、後日の結果取り込み（collect）がレースを取りこぼす
    client.invalidate(url)
    times = parse_post_times(html, day, place_codes)
    targets = []
    for race_id, hhmm in times.items():
        hour, minute = (int(v) for v in hhmm.split(":"))
        post_at = datetime(kaisai_date.year, kaisai_date.month, kaisai_date.day, hour, minute, tzinfo=JST)
        targets.append(OddsTarget(race_id, hhmm, post_at))
    return sorted(targets, key=lambda t: (t.post_at, t.race_id))


class OddsWatcher:
    """各レースの発走 ``minutes_before`` 分前まで待って、オッズを 1 回だけ取得・保存する."""

    def __init__(
        self,
        client: PoliteHttpClient,
        store: RaceStore,
        *,
        minutes_before: float = DEFAULT_MINUTES_BEFORE,
        now: Callable[[], datetime] = lambda: datetime.now(JST),
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.client = client
        self.store = store
        self.minutes_before = minutes_before
        self._now = now
        self._sleep = sleep

    def fetch(self, target: OddsTarget) -> list[OddsSnapshot]:
        """オッズを取得して保存する. 再試行などで取得が発走後になったら保存せず空のリストを返す."""
        url = odds_url(target.race_id)
        html = self.client.get(url, use_cache=False)
        self.client.invalidate(url)
        fetched = self._now()
        if fetched >= target.post_at:
            return []
        snapshots = parse_odds(
            html,
            target.race_id,
            fetched_at=fetched.isoformat(timespec="seconds"),
            post_time=target.post_time,
            minutes_before=round((target.post_at - fetched).total_seconds() / 60, 1),
        )
        self.store.save_odds(snapshots)
        return snapshots

    def run(self, targets: Iterable[OddsTarget]) -> OddsWatchStats:
        stats = OddsWatchStats()
        for target in sorted(targets, key=lambda t: t.post_at):
            due = target.post_at - timedelta(minutes=self.minutes_before)
            self._wait_until(due)
            snapshots: list[OddsSnapshot] = []
            if self._now() < target.post_at:
                try:
                    snapshots = self.fetch(target)
                except (ParseError, NotFoundError) as exc:
                    logger.warning("%s", exc)
                    stats.failed_races.append(target.race_id)
                    continue
            if not snapshots:
                logger.info("%s: 発走（%s）後のため保存しません", target.race_id, target.post_time)
                stats.skipped_races.append(target.race_id)
                continue
            status = snapshots[0].odds_status
            logger.info(
                "%s（発走 %s, %.1f 分前）: %d 頭のオッズを保存しました%s",
                target.race_id,
                target.post_time,
                snapshots[0].minutes_before or 0.0,
                len(snapshots),
                "（発売前の予想オッズ）" if status != "real" else "",
            )
            stats.saved_races.append(target.race_id)
        return stats

    def _wait_until(self, moment: datetime) -> None:
        while (left := (moment - self._now()).total_seconds()) > 0:
            self._sleep(min(left, MAX_SLEEP_SEC))
