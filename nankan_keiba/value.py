"""オッズ起点モデルの勝率と単勝オッズから期待値を出し、人気より走りそうな馬だけを単勝で買う.

2025〜2026 年の月次ウォークフォワード検証（確定オッズ）で、単勝オッズ 20〜50 倍・期待値 0.9 以上の馬は
回収率が約 113%（同じオッズ帯の全馬は約 78%）。人気馬や 50 倍以上の大穴は期待値が出ても回収率が上がらなかった。
"""

from __future__ import annotations

import pandas as pd

VALUE_MIN_ODDS = 20.0
VALUE_MAX_ODDS = 50.0
VALUE_MIN_EV = 0.9
VALUE_BET = "単勝（妙味）"
VALUE_LABEL = f"オッズ {VALUE_MIN_ODDS:g}〜{VALUE_MAX_ODDS:g} 倍・期待値 {VALUE_MIN_EV:g} 以上"
VALUE_RULE_TEXT = (
    f"単勝オッズ {VALUE_MIN_ODDS:g}〜{VALUE_MAX_ODDS:g} 倍で、期待値（勝率×オッズ）が {VALUE_MIN_EV:g} 以上の馬だけを"
    "単勝で買います。該当する馬がいないレースは見送りです。"
)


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


def value_text(race_bets: pd.DataFrame) -> str:
    """1 レース分の買い目の説明（買う馬がいなければ「見送り」）."""
    if race_bets.empty:
        return "見送り"
    horses = [
        f"{int(r.horse_number)}番 {r.horse_name}（{r.win_odds:.1f}倍・期待値 {r.expected_value:.2f}）"
        for r in race_bets.itertuples(index=False)
    ]
    return "買い：単勝 " + "、".join(horses)
