import sys
from pathlib import Path
import math

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.note_identity_numbers import ages, pew_q22d, row, smith_table3


def test_row():
    s = pd.Series({"JP": 50.0, "A": 80.0, "B": 10.0, "C": 30.0})
    r = row("x", s, "JP")
    assert r["項目"] == "x"
    assert r["日本"] == 50.0 and r["順位"] == 2 and r["国の数"] == 4
    assert math.isclose(r["中央値"], 40.0)
    assert r["他国の最大"] == "A" and r["他国の最大の値"] == 80.0
    assert r["他国の最小"] == "B" and r["他国の最小の値"] == 10.0
    assert row("x", pd.Series({"JP": 1.0, "A": 0.5}), "JP")["他国の最大"] == "A"


def test_ages():
    a = ages(pd.Series(["15 years", "89 years and older", "No answer"]))
    assert a[0] == 15 and a[1] == 89 and math.isnan(a[2])


def test_pew_q22d():
    lines = ["United States       Spring, 2007--      18           37           24          16            6         100",
             "                   Summer, 2002         23           37           23          13            3         100",
             "Header text that is not a row",
             "Japan           Spring, 2007--      18           51           26           2            4         100",
             "                Spring, 2006        23           60           16           1            0         100",
             "South Korea     Spring, 2007--      27           59           12           1            2         100",
             "Header text that is not a row"]
    p = pew_q22d(lines)
    assert list(p.index) == ["United States", "Japan", "South Korea"]
    assert p.loc["Japan", "賛成"] == 69 and p.loc["Japan", "完全に賛成"] == 18
    assert p.loc["United States", "賛成"] == 55


def test_smith_table3():
    lines = ["Japan 4.6 2.5 3.3 4.3 2.7 16.4", "Slovenia 4,3 3.6 3.5 3.2 3.5 16.0",
             "Germany (West) 3.9 2.5 2.9 3.3 2.5 13.7", "Country", "38"]
    s = smith_table3(lines)
    assert s["Japan"] == 4.3 and s["Slovenia"] == 3.2 and s["Germany (West)"] == 3.3
    assert len(s) == 3
