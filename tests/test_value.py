import pandas as pd

from nankan_keiba.value import pair_bets, value_bets, value_text


def _pred() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "race_id": ["r1"] * 4 + ["r2"] * 2,
            "horse_number": [1, 2, 3, 4, 1, 2],
            "horse_name": ["A", "B", "C", "D", "E", "F"],
            "win_prob": [0.5, 0.04, 0.05, 0.01, 0.9, 0.1],
            "win_odds": [1.5, 25.0, 30.0, 100.0, 1.1, 8.0],
            "pred_rank": [1, 3, 2, 4, 1, 2],
        }
    )


def test_value_bets_picks_mid_odds_with_expected_value() -> None:
    bets = value_bets(_pred())
    # 1.5 倍の本命（期待値 0.75）、100 倍の大穴（範囲外）、r2 の馬（期待値不足・範囲外）は買わない
    assert list(bets["horse_number"]) == [3, 2]
    assert list(bets["expected_value"]) == [1.5, 1.0]


def test_value_text() -> None:
    bets = value_bets(_pred())
    assert value_text(bets) == "買い：単勝 3番 C（30.0倍・期待値 1.50）、2番 B（25.0倍・期待値 1.00）"
    assert value_text(bets[bets["race_id"] == "r2"]) == "見送り"


def test_pair_bets_pair_best_value_horse_with_honmei() -> None:
    pairs = pair_bets(_pred())
    # r1: 期待値最大の 3 番（30 倍）と ◎ の 1 番。r2 は妙味馬がいない
    assert pairs[["race_id", "axis_number", "honmei_number"]].values.tolist() == [["r1", 3, 1]]
    text = value_text(value_bets(_pred())[0:0], pairs)
    assert text == "買い：馬連・ワイド 1-3（妙味馬 3番 C（30.0倍）× ◎ 1番 A）"
    assert value_text(value_bets(_pred())[0:0], pairs[0:0]) == "見送り"


def test_pair_bets_skip_when_value_horse_is_honmei() -> None:
    pred = _pred().assign(pred_rank=[4, 3, 1, 2, 1, 2])
    assert pair_bets(pred).empty
