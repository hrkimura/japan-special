import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def run(script, args, cwd):
    (cwd / "results").mkdir(exist_ok=True)
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / script), *args], cwd=cwd,
                       capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr
    return r.stdout


def test_wdi_pipeline(tmp_path):
    rng = np.random.default_rng(1)
    codes = ["JPN"] + [f"C{i:03d}" for i in range(119)]
    pd.DataFrame({"Country Code": codes + ["WLD"], "Region": ["X"] * 120 + [None]}).to_csv(tmp_path / "WDICountry.csv", index=False)
    inds = [("SP.POP.TOTL", "Population, total"), ("A.PCT", "Share A (%)"), ("B.USD", "GDP (current US$)"),
            ("C.PCT", "Share C (%)")]
    rows = []
    for code, name in inds:
        for c in codes + ["WLD"]:
            v = {"SP.POP.TOTL": 5e6, "A.PCT": rng.uniform(0, 10), "B.USD": rng.uniform(1, 2), "C.PCT": rng.uniform(0, 10)}[code]
            if c == "JPN" and code == "A.PCT":
                v = 99.0
            rows.append({"Country Name": c, "Country Code": c, "Indicator Name": name, "Indicator Code": code, "2020": v})
    pd.DataFrame(rows).reindex(columns=["Country Name", "Country Code", "Indicator Name", "Indicator Code"]
                               + [str(y) for y in range(2015, 2025)]).assign(**{"2020": [r["2020"] for r in rows]}).to_csv(tmp_path / "WDICSV.csv", index=False)
    out = run("wdi_analysis.py", [str(tmp_path)], tmp_path)
    t = pd.read_csv(tmp_path / "results" / "wdi_japan_indicators_pop1M_scalefree.csv")
    assert set(t.code) == {"A.PCT", "C.PCT"}
    assert t.set_index("code").loc["A.PCT", "rank_from_top"] == 1
    assert "国数=120" in out


def test_wvs_pipeline(tmp_path):
    rng = np.random.default_rng(2)
    cs = ["JPN"] + [f"K{i:02d}" for i in range(44)]
    n = 30
    d = pd.DataFrame({"B_COUNTRY_ALPHA": np.repeat(cs, n), "W_WEIGHT": 1.0})
    d["Q1"] = rng.integers(1, 5, len(d))
    d["Q2"] = rng.integers(1, 11, len(d))
    d.loc[d.B_COUNTRY_ALPHA == "JPN", "Q1"] = 4
    d.loc[d.index[:3], "Q2"] = -1
    d["Q300"] = 1
    d.to_csv(tmp_path / "wvs.csv", index=False)
    out = run("wvs_analysis.py", [str(tmp_path / "wvs.csv")], tmp_path)
    t = pd.read_csv(tmp_path / "results" / "wvs_japan_indicators.csv").set_index("indicator")
    assert "Q1=4" in t.index and t.loc["Q1=4", "rank_top"] == 1
    assert "Q2:mean" in t.index
    assert not any(i.startswith("Q300") for i in t.index)
    assert "C4" in out and "C5" in out


def test_wvs_ts_confirm_pipeline(tmp_path):
    rng = np.random.default_rng(3)
    rows = []
    for w in [5, 6, 7]:
        for c in ["JPN"] + [f"K{i:02d}" for i in range(34)]:
            n = 20
            jp = c == "JPN"
            d = pd.DataFrame({"S002VS": w, "COUNTRY_ALPHA": c, "S017": 1.0,
                              "E018": 3 if jp else rng.integers(1, 4, n),
                              "E012": 2 if jp else rng.integers(1, 3, n),
                              "E069_01": 4 if jp else rng.integers(1, 5, n),
                              "A001": rng.integers(1, 5, n), "A002": rng.integers(1, 11, n)})
            if jp:
                d.loc[:9, "A001"] = -1
            rows.append(d)
    pd.concat(rows).to_csv(tmp_path / "ts.csv", index=False)
    out = run("wvs_ts_confirm.py", [str(tmp_path / "ts.csv")], tmp_path)
    for h in ["H1", "H2", "H3", "H4"]:
        assert f"  {h}: 確認  " in out
