import pandas as pd

from nankan_keiba.value import value_bets, value_text


def _pred() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "race_id": ["r1"] * 4 + ["r2"] * 2,
            "horse_number": [1, 2, 3, 4, 1, 2],
            "horse_name": ["A", "B", "C", "D", "E", "F"],
            "win_prob": [0.5, 0.04, 0.05, 0.01, 0.9, 0.1],
            "win_odds": [1.5, 25.0, 30.0, 100.0, 1.1, 8.0],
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
