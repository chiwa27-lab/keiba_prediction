from __future__ import annotations

from io import BytesIO

import pandas as pd
from openpyxl import load_workbook

from nankan_keiba.excel import MARKS, deviation_scores, place_labels, prediction_workbook
from nankan_keiba.predict import OUTPUT_COLUMNS


def _pred() -> pd.DataFrame:
    rows = []
    for race_id, odds in [("202645121601", [2.0, 4.0, 6.0, 30.0, 40.0, 60.0]), ("202645121602", [1.5, 3.0, 8.0])]:
        n = len(odds)
        for rank, o in enumerate(odds, start=1):
            win = {30.0: 0.05, 40.0: 0.01}.get(o, (n - rank + 1) / (n * (n + 1) / 2))
            head = [race_id, "2026-12-16", "川崎", int(race_id[10:]), "R", 1400]
            rows.append([*head, rank, rank, f"馬{rank}", "J", win, 0.3, o, rank])
    return pd.DataFrame(rows, columns=OUTPUT_COLUMNS)


def _load(pred: pd.DataFrame, value: bool):  # type: ignore[no-untyped-def]
    return load_workbook(BytesIO(prediction_workbook(pred, value=value)))


def test_deviation_scores_are_standardized_within_each_race() -> None:
    pred = _pred()
    score = deviation_scores(pred)
    for _, s in score.groupby(pred["race_id"]):
        assert abs(s.mean() - 50) < 1e-9
        assert abs(s.std(ddof=0) - 10) < 1e-9


def test_prediction_sheet_layout_and_style() -> None:
    wb = _load(_pred(), value=False)
    assert wb.sheetnames == ["予想結果"]
    ws = wb["予想結果"]
    assert [c.value for c in ws[1]] == ["競馬場", "レース", "印", "馬番", "馬名", "予想偏差値"]
    assert ws["A1"].font.name == "メイリオ" and ws["A1"].font.b and ws["A1"].fill.fgColor.rgb == "FFCCEEFF"
    assert [ws.cell(row=r, column=3).value for r in range(2, 7)] == MARKS
    assert ws["E2"].value == "馬1" and ws["E2"].alignment.horizontal == "left"
    assert ws["F2"].number_format == "0.0"
    assert ws["A2"].border.left.style == "thick" and ws["A2"].border.top.style == "thick"
    assert ws["F6"].border.right.style == "thick" and ws["F6"].border.bottom.style == "thick"
    # 3 頭立ての 2R は 3 頭だけ印を付け、残りの行は空ける
    assert [ws.cell(row=r, column=3).value for r in range(7, 12)] == ["◎", "〇", "▲", None, None]
    assert ws["B11"].value == 2 and ws.column_dimensions["E"].width == 20


def test_value_sheets_list_bets_and_skipped_races() -> None:
    wb = _load(_pred(), value=True)
    assert wb.sheetnames == ["予想結果", "買い目", "期待値"]
    bets = [[c.value for c in row] for row in wb["買い目"].iter_rows(min_row=2, max_col=9) if row[1].value]
    assert bets[0][:5] == ["川崎", 1, "買い", "単勝", 4]
    assert [b[3:5] for b in bets[1:3]] == [["馬連", "1-4"], ["ワイド", "1-4"]]
    assert bets[-1][:4] == ["川崎", 2, "見送り", None] and bets[-1][8] == "1番 馬1"
    ev = wb["期待値"]
    tagged = {ev.cell(row=r, column=4).value: ev.cell(row=r, column=10).value for r in range(2, 8)}
    assert tagged[4] == "単勝・妙味馬" and tagged[1] is None
    assert abs(ev["I5"].value - 0.05 * 30.0) < 1e-9


def test_races_from_different_days_are_kept_apart() -> None:
    first = _pred()
    second = first.assign(race_id=first["race_id"].str.replace("1216", "1217"), race_date="2026-12-17")
    pred = pd.concat([first, second], ignore_index=True)
    assert set(place_labels(pred)) == {"12/16 川崎", "12/17 川崎"}
    ws = _load(pred, value=True)["予想結果"]
    assert ws["A2"].value == "12/16 川崎" and ws["G2"].value == "12/17 川崎"
    assert ws["E2"].value == "馬1" and ws["K2"].value == "馬1"
    assert place_labels(first).tolist() == ["川崎"] * len(first)
