"""オッズ起点モデルの勝率と単勝オッズから期待値を出し、人気より走りそうな馬だけを買う.

2025〜2026 年の月次ウォークフォワード検証（確定オッズ・実際の払戻）の回収率:

- 単勝: 単勝オッズ 20〜50 倍・期待値 0.9 以上の馬を全部（2025 年 104%・2026 年 100%）
- 馬連・ワイド: 単勝オッズ 10〜50 倍で期待値 0.9 以上の馬のうち期待値が最も高い 1 頭（妙味馬）と ◎ の 1 点
  （馬連 111%・ワイド 97%。半期ごとの馬連は 99〜123%）

人気馬や 50 倍以上の大穴は期待値が出ても回収率が上がらなかった。
"""

from __future__ import annotations

import pandas as pd

VALUE_MIN_ODDS = 20.0
VALUE_MAX_ODDS = 50.0
VALUE_MIN_EV = 0.9
VALUE_BET = "単勝（妙味）"
VALUE_LABEL = f"オッズ {VALUE_MIN_ODDS:g}〜{VALUE_MAX_ODDS:g} 倍・期待値 {VALUE_MIN_EV:g} 以上"
PAIR_AXIS_MIN_ODDS = 10.0
PAIR_BET_TYPES = ("馬連", "ワイド")
PAIR_LABEL = f"妙味馬（オッズ {PAIR_AXIS_MIN_ODDS:g}〜{VALUE_MAX_ODDS:g} 倍・期待値最大）-◎ 1 点"
VALUE_BETS: dict[str, str] = {VALUE_BET: VALUE_LABEL, **{f"{b}（妙味）": PAIR_LABEL for b in PAIR_BET_TYPES}}
VALUE_RULE_TEXT = (
    f"単勝オッズ {VALUE_MIN_ODDS:g}〜{VALUE_MAX_ODDS:g} 倍で、期待値（勝率×オッズ）が {VALUE_MIN_EV:g} 以上の馬だけを"
    f"単勝で買います。馬連・ワイドは、単勝オッズ {PAIR_AXIS_MIN_ODDS:g}〜{VALUE_MAX_ODDS:g} 倍で期待値が"
    f" {VALUE_MIN_EV:g} 以上の馬のうち期待値が最も高い 1 頭（妙味馬）と ◎ の組み合わせを 1 点ずつ買います。"
    "どれにも該当しないレースは見送りです。"
)
PAIR_COLUMNS = ["race_id", "axis_number", "axis_name", "axis_odds", "expected_value", "honmei_number", "honmei_name"]


def value_bets(
    pred: pd.DataFrame,
    *,
    min_odds: float = VALUE_MIN_ODDS,
    max_odds: float = VALUE_MAX_ODDS,
    min_ev: float = VALUE_MIN_EV,
) -> pd.DataFrame:
    """買う馬（``expected_value`` 列付き）. レースごとに期待値の高い順."""
    odds = pd.to_numeric(pred["win_odds"], errors="coerce")
    ev = pred["win_prob"] * odds
    mask = (odds >= min_odds) & (odds < max_odds) & (ev >= min_ev)
    bets = pred[mask].assign(expected_value=ev[mask])
    return bets.sort_values(["race_id", "expected_value"], ascending=[True, False]).reset_index(drop=True)


def pair_bets(
    pred: pd.DataFrame,
    *,
    min_odds: float = PAIR_AXIS_MIN_ODDS,
    max_odds: float = VALUE_MAX_ODDS,
    min_ev: float = VALUE_MIN_EV,
) -> pd.DataFrame:
    """レースごとの馬連・ワイドの買い目（妙味馬-◎ の 1 点）. 妙味馬がいないか、妙味馬が ◎ のレースは買わない."""
    if "horse_name" not in pred:
        pred = pred.assign(horse_name="")
    axis = value_bets(pred, min_odds=min_odds, max_odds=max_odds, min_ev=min_ev).drop_duplicates("race_id")
    honmei = pred.sort_values(["race_id", "pred_rank"]).drop_duplicates("race_id")
    out = axis.merge(
        honmei[["race_id", "horse_number", "horse_name"]].rename(
            columns={"horse_number": "honmei_number", "horse_name": "honmei_name"}
        ),
        on="race_id",
    ).rename(columns={"horse_number": "axis_number", "horse_name": "axis_name", "win_odds": "axis_odds"})
    out = out[out["axis_number"] != out["honmei_number"]]
    return out[PAIR_COLUMNS].reset_index(drop=True)


def pair_combination(row: pd.Series) -> tuple[int, int]:
    a, b = int(row["axis_number"]), int(row["honmei_number"])
    return (a, b) if a < b else (b, a)


def value_text(race_bets: pd.DataFrame, race_pairs: pd.DataFrame | None = None) -> str:
    """1 レース分の買い目の説明（買う馬券がなければ「見送り」）."""
    parts = []
    if not race_bets.empty:
        horses = [
            f"{int(r.horse_number)}番 {r.horse_name}（{r.win_odds:.1f}倍・期待値 {r.expected_value:.2f}）"
            for r in race_bets.itertuples(index=False)
        ]
        parts.append("単勝 " + "、".join(horses))
    if race_pairs is not None:
        for _, r in race_pairs.iterrows():
            a, b = pair_combination(r)
            parts.append(
                f"馬連・ワイド {a}-{b}（妙味馬 {int(r['axis_number'])}番 {r['axis_name']}"
                f"（{r['axis_odds']:.1f}倍）× ◎ {int(r['honmei_number'])}番 {r['honmei_name']}）"
            )
    return "買い：" + " ／ ".join(parts) if parts else "見送り"
