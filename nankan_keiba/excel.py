"""予想結果を Excel（YOSOU 形式）で書き出す."""

from __future__ import annotations

from io import BytesIO

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.worksheet.worksheet import Worksheet

from .value import VALUE_RULE_TEXT, pair_bets, pair_combination, value_bets

MARKS = ["◎", "〇", "▲", "△", "☆"]
FONT = Font(name="メイリオ", size=10)
HEADER_FONT = Font(name="メイリオ", size=10, bold=True)
HEADER_FILL = PatternFill("solid", fgColor="FFCCEEFF")
BUY_FILL = PatternFill("solid", fgColor="FFFFF2CC")
CENTER = Alignment(horizontal="center", vertical="center")
LEFT = Alignment(horizontal="left", vertical="center")
THIN = Side(style="thin", color="FF000000")
THICK = Side(style="thick", color="FF000000")
ROW_HEIGHT = 16.0

PREDICTION_HEADER = ["競馬場", "レース", "印", "馬番", "馬名", "予想偏差値"]
PREDICTION_WIDTHS = {0: 6.0, 4: 20.0, 5: 10.0}
BET_HEADER = ["競馬場", "レース", "判定", "券種", "買い目", "妙味馬", "単勝オッズ", "期待値", "◎"]
BET_WIDTHS = [8.0, 6.0, 8.0, 8.0, 8.0, 24.0, 10.0, 8.0, 24.0]
EV_HEADER = ["競馬場", "レース", "印", "馬番", "馬名", "勝率", "単勝オッズ", "人気", "期待値", "妙味"]
EV_WIDTHS = [8.0, 6.0, 6.0, 6.0, 20.0, 8.0, 10.0, 6.0, 8.0, 12.0]


def deviation_scores(pred: pd.DataFrame) -> pd.Series:
    """レース内での勝率の偏差値（平均 50・標準偏差 10）."""
    grouped = pred.groupby("race_id")["win_prob"]
    std = grouped.transform(lambda s: s.std(ddof=0))
    score = 50 + 10 * (pred["win_prob"] - grouped.transform("mean")) / std
    return score.where(std > 0, 50.0)


def place_labels(pred: pd.DataFrame) -> pd.Series:
    """競馬場の表示名. 複数の開催日が混ざるときは「12/16 川崎」のように日付を付ける."""
    if pred["race_date"].nunique() <= 1:
        return pred["place_name"]
    day = pd.to_datetime(pred["race_date"])
    return day.dt.month.astype(str) + "/" + day.dt.day.astype(str) + " " + pred["place_name"]


def prediction_workbook(pred: pd.DataFrame, *, value: bool = False) -> bytes:
    """予想結果シート（各レース上位 5 頭）. ``value=True`` なら買い目・期待値のシートも付ける."""
    pred = pred.assign(place_label=place_labels(pred))
    wb = Workbook()
    ws = wb.active
    assert ws is not None
    ws.title = "予想結果"
    _write_predictions(ws, pred)
    if value:
        _write_bets(wb.create_sheet("買い目"), pred)
        _write_expected_values(wb.create_sheet("期待値"), pred)
    buf = BytesIO()
    wb.save(buf)
    return buf.getvalue()


def _race_number(race_id: str) -> int:
    return int(str(race_id)[10:12])


def _set(
    ws: Worksheet, row: int, col: int, value: object, *, number_format: str = "General", left: bool = False
) -> None:
    cell = ws.cell(row=row, column=col, value=None if pd.isna(value) else value)
    cell.font = FONT
    cell.alignment = LEFT if left else CENTER
    cell.number_format = number_format


def _header(ws: Worksheet, labels: list[str], first_col: int = 1) -> None:
    for i, label in enumerate(labels):
        cell = ws.cell(row=1, column=first_col + i, value=label)
        cell.font = HEADER_FONT
        cell.fill = HEADER_FILL
        cell.alignment = CENTER
        cell.border = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)


def _outline(ws: Worksheet, first_row: int, last_row: int, first_col: int, last_col: int) -> None:
    """1 レース分を細線で囲み、外枠を太線にする."""
    for r in range(first_row, last_row + 1):
        ws.row_dimensions[r].height = ROW_HEIGHT
        for c in range(first_col, last_col + 1):
            ws.cell(row=r, column=c).border = Border(
                left=THICK if c == first_col else THIN,
                right=THICK if c == last_col else THIN,
                top=THICK if r == first_row else THIN,
                bottom=THICK if r == last_row else THIN,
            )


def _write_predictions(ws: Worksheet, pred: pd.DataFrame) -> None:
    pred = pred.assign(deviation=deviation_scores(pred)).sort_values(["race_id", "pred_rank"])
    places = list(dict.fromkeys(pred.sort_values("race_id")["place_label"]))
    race_numbers = sorted({_race_number(r) for r in pred["race_id"]})
    width = len(PREDICTION_HEADER)
    ws.row_dimensions[1].height = ROW_HEIGHT
    for block, place in enumerate(places):
        col = 1 + block * width
        _header(ws, PREDICTION_HEADER, col)
        for offset, w in PREDICTION_WIDTHS.items():
            ws.column_dimensions[ws.cell(row=1, column=col + offset).column_letter].width = w
        at_place = pred[pred["place_label"] == place]
        for i, number in enumerate(race_numbers):
            top = 2 + i * len(MARKS)
            race = at_place[at_place["race_id"].map(_race_number) == number].head(len(MARKS))
            for j, mark in enumerate(MARKS):
                row = top + j
                _set(ws, row, col, place)
                _set(ws, row, col + 1, number)
                if j < len(race):
                    horse = race.iloc[j]
                    _set(ws, row, col + 2, mark)
                    _set(ws, row, col + 3, int(horse["horse_number"]))
                    _set(ws, row, col + 4, horse["horse_name"], left=True)
                    _set(ws, row, col + 5, round(float(horse["deviation"]), 1), number_format="0.0")
            _outline(ws, top, top + len(MARKS) - 1, col, col + width - 1)


def _write_bets(ws: Worksheet, pred: pd.DataFrame) -> None:
    """レースごとの買い目（単勝の妙味馬と、妙味馬-◎ の馬連・ワイド）. 買わないレースは「見送り」."""
    _header(ws, BET_HEADER)
    for i, w in enumerate(BET_WIDTHS):
        ws.column_dimensions[ws.cell(row=1, column=i + 1).column_letter].width = w
    ws.row_dimensions[1].height = ROW_HEIGHT
    bets, pairs = value_bets(pred), pair_bets(pred)
    honmei = pred.sort_values(["race_id", "pred_rank"]).drop_duplicates("race_id").set_index("race_id")
    row = 2
    for race_id, race in pred.sort_values("race_id").groupby("race_id", sort=True):
        place, number = race["place_label"].iloc[0], _race_number(str(race_id))
        top_horse = honmei.loc[race_id]
        honmei_text = f"{int(top_horse['horse_number'])}番 {top_horse['horse_name']}"
        lines: list[list[object]] = []
        for b in bets[bets["race_id"] == race_id].itertuples(index=False):
            lines.append(
                ["単勝", int(b.horse_number), f"{int(b.horse_number)}番 {b.horse_name}", b.win_odds, b.expected_value]
            )
        for _, p in pairs[pairs["race_id"] == race_id].iterrows():
            a, c = pair_combination(p)
            axis = f"{int(p['axis_number'])}番 {p['axis_name']}"
            for kind in ("馬連", "ワイド"):
                lines.append([kind, f"{a}-{c}", axis, p["axis_odds"], p["expected_value"]])
        first = row
        for line in lines or [[None] * 5]:
            _set(ws, row, 1, place)
            _set(ws, row, 2, number)
            _set(ws, row, 3, "買い" if lines else "見送り")
            for k, v in enumerate(line):
                fmt = {3: "0.0", 4: "0.00"}.get(k, "General")
                _set(ws, row, 4 + k, v, number_format=fmt, left=k == 2)
            _set(ws, row, 9, honmei_text, left=True)
            if lines:
                for c in range(1, len(BET_HEADER) + 1):
                    ws.cell(row=row, column=c).fill = BUY_FILL
            row += 1
        _outline(ws, first, row - 1, 1, len(BET_HEADER))
    note = ws.cell(row=row + 1, column=1, value=VALUE_RULE_TEXT)
    note.font = FONT
    note.alignment = Alignment(vertical="top", wrap_text=True)
    ws.merge_cells(start_row=row + 1, start_column=1, end_row=row + 1, end_column=len(BET_HEADER))
    ws.row_dimensions[row + 1].height = ROW_HEIGHT * 3


def _write_expected_values(ws: Worksheet, pred: pd.DataFrame) -> None:
    """全馬の勝率・単勝オッズ・期待値（勝率×オッズ）. 買う馬・妙味馬の行は色付き."""
    _header(ws, EV_HEADER)
    for i, w in enumerate(EV_WIDTHS):
        ws.column_dimensions[ws.cell(row=1, column=i + 1).column_letter].width = w
    ws.row_dimensions[1].height = ROW_HEIGHT
    bets, pairs = value_bets(pred), pair_bets(pred)
    win_keys = set(zip(bets["race_id"], bets["horse_number"], strict=False))
    axis_keys = set(zip(pairs["race_id"], pairs["axis_number"], strict=False))
    row = 2
    for race_id, race in pred.groupby("race_id", sort=True):
        race = race.sort_values("pred_rank")
        first = row
        for j, horse in enumerate(race.itertuples(index=False)):
            odds = pd.to_numeric(horse.win_odds, errors="coerce")
            ev = horse.win_prob * odds
            key = (race_id, horse.horse_number)
            tags = [t for t, keys in (("単勝", win_keys), ("妙味馬", axis_keys)) if key in keys]
            values: list[object] = [
                horse.place_label,
                _race_number(str(race_id)),
                MARKS[j] if j < len(MARKS) else None,
                int(horse.horse_number),
                horse.horse_name,
                horse.win_prob,
                odds,
                horse.popularity,
                ev,
                "・".join(tags) if tags else None,
            ]
            formats = {5: "0.0%", 6: "0.0", 8: "0.00"}
            for k, v in enumerate(values):
                _set(ws, row, k + 1, v, number_format=formats.get(k, "General"), left=k == 4)
            if tags:
                for c in range(1, len(EV_HEADER) + 1):
                    ws.cell(row=row, column=c).fill = BUY_FILL
            row += 1
        _outline(ws, first, row - 1, 1, len(EV_HEADER))
    ws.freeze_panes = "A2"
