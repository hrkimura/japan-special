"""実データでスクリプトを丸ごと動かす結合テスト。results/は上書きせず、一時ディレクトリで実行する。"""
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
INPUTS = ["wvs_country_indicators.csv", "small_datasets_japan.csv", "gps_japan.csv", "within_*_factors.csv",
          "within_*_loadings.csv", "cross_prob_seed*.npy", "integrated_*_blockscores.csv", "wvs_codebook.json",
          "integrated_A_scores.csv", "integrated_B_scores.csv"]


@pytest.fixture(scope="module")
def work(tmp_path_factory):
    if not (ROOT / "data").exists():
        pytest.skip("実データなし")
    d = tmp_path_factory.mktemp("real")
    for x in ["data", "papers"]:
        (d / x).symlink_to(ROOT / x)
    (d / "results").mkdir()
    for pat in INPUTS:
        for f in (ROOT / "results").glob(pat):
            shutil.copy(f, d / "results" / f.name)
    return d


def run(script, cwd):
    env = dict(os.environ, PYTHONPATH=str(ROOT / "scripts"))
    r = subprocess.run(["nice", "-n", "19", sys.executable, str(ROOT / "scripts" / script)], cwd=cwd, env=env,
                       capture_output=True, text=True, timeout=1800)
    assert r.returncode == 0, r.stderr[-2000:]
    return r.stdout


def check_table(path, target_col):
    t = pd.read_csv(path)
    assert len(t) > 0
    assert t.p.between(0, 1).all()
    assert t[target_col].notna().all()
    return t


def test_vdem_fao(work):
    out = run("vdem_fao.py", work)
    assert re.search(r"日本の順位=93 p=0\.52", out)
    check_table(work / "results/vdem_japan_indicators.csv", "p")
    check_table(work / "results/fao_japan_items.csv", "p")


def test_small_datasets(work):
    run("small_datasets.py", work)
    t = check_table(work / "results/small_datasets_japan.csv", "JPN")
    assert len(t) == 43
    assert (t.q_BY >= t.p - 1e-12).all()
    old = pd.read_csv(ROOT / "results/small_datasets_japan.csv")
    pd.testing.assert_series_equal(t.p, old.p)


def test_lingam(work):
    out = run("lingam_analysis.py", work)
    assert "3/61、p=0.049" in out and "2/61、p=0.033" in out


def test_ethno_grambank(work):
    out = run("ethno_grambank.py", work)
    assert "[EA] score: 単位の数=939, 日本の順位=48, p=0.051" in out
    assert "[Grambank] score: 単位の数=1475, 日本の順位=484" in out
    assert "Missing data" not in out


def test_gps(work):
    out = run("gps_analysis.py", work)
    assert "日本の順位=21, p=0.276" in out
    t = check_table(work / "results/gps_japan.csv", "JPN")
    assert len(t) == 6 and (t.q_BY49 >= t.p - 1e-12).all()


def test_issp(work):
    out = run("issp_analysis.py", work)
    assert "日本の順位=2/30, p=0.067" in out and "日本の順位=10/32, p=0.312" in out
    t = pd.read_csv(work / "results/issp_japan_indicators.csv")
    assert set(t.module) == {"ISSP 2021 健康と医療", "ISSP 2022 家族と性役割"}
    assert (t.rank_top >= 1).all() and (t.rank_top <= t.N).all()


def test_body_skills(work):
    run("body_skills.py", work)
    t = check_table(work / "results/body_skills_japan.csv", "JPN")
    assert len(t) == 9
    r = t.set_index("indicator")
    assert r.loc["literacy", "JPN"] == 289 and r.loc["肥満の割合 Women", "rank_bottom"] == 2


def test_integrated(work):
    env = dict(os.environ, PYTHONPATH=str(ROOT / "scripts"))
    r = subprocess.run(["nice", "-n", "19", "taskset", "-c", "0-6", sys.executable, str(ROOT / "scripts/integrated.py")],
                       cwd=work, env=env, capture_output=True, text=True, timeout=3600)
    assert r.returncode == 0, r.stderr[-2000:]
    out = r.stdout
    assert "国=155, 指標=1011" in out and "国=60, 指標=1860" in out
    assert "M5 LiNGAM: 日本の順位=4/155, p=0.026" in out
    assert "A M5 LiNGAM: p=0.026  Holm=0.258" in out
    ps = [float(x) for x in re.findall(r"Holm=([0-9.]+)", out)]
    assert len(ps) == 10 and min(ps) >= 0.05


def run_venv(args, cwd, timeout=3600):
    env = dict(os.environ, PYTHONPATH=str(ROOT / "scripts"))
    r = subprocess.run(["nice", "-n", "19", "taskset", "-c", "0-6", sys.executable, *args], cwd=cwd, env=env,
                       capture_output=True, text=True, timeout=timeout)
    assert r.returncode == 0, r.stderr[-2000:]
    return r.stdout


def test_within_lingam_body(work):
    out = run_venv([str(ROOT / "scripts/within_lingam.py"), "体格"], work)
    assert "==== 体格: 国 158、指標 4" in out and "確かな辺: 1本" in out
    e = pd.read_csv(work / "results/within_body_edges.csv")
    top = e.iloc[0]
    assert (top.cause, top.effect) == ("under_Women", "obese_Women") and top.p_min >= 0.8


def test_cross_lingam_and_summary(work):
    out = run_venv([str(ROOT / "scripts/cross_lingam.py"), "full"], work)
    assert "国 143 変数 21" in out  # 体格は1因子(分析Oの計算し直し)
    B = pd.read_csv(work / "results/cross_full_B.csv", index_col=0)
    geo = [c for c in B.index if c.startswith("geo:")]
    other = [c for c in B.columns if not c.startswith("geo:")]
    assert (B.loc[geo, other].values == 0).all()
    out2 = run_venv([str(ROOT / "scripts/cross_summary.py")], work)
    assert "確かな辺 14本" in out2 and "うちカテゴリをまたぐ確かな辺 12本" in out2


def test_geo_spatial_both(work):
    for args, name in [([], "geo_spatial.csv"), (["kmeans"], "geo_spatial_kmeans.csv")]:
        run_venv([str(ROOT / "scripts/geo_spatial.py"), *args], work)
        a = pd.read_csv(work / "results" / name)
        b = pd.read_csv(ROOT / "results" / name)
        pd.testing.assert_frame_equal(a, b)


def test_block_pc_interp(work):
    out = run_venv([str(ROOT / "scripts/block_pc_interp.py")], work)
    assert "-- WDI: 第1主成分の寄与率 0.35、1人あたりGDP(対数)との相関 -0.95" in out
    assert "-- WVS: 第1主成分の寄与率 0.21" in out


def test_integrated_combined(work):
    out = run_venv([str(ROOT / "scripts/integrated_combined.py")], work)
    # 各方法の日本の順位が、分析Mの結果(summary.md の表)と一致すること
    assert "SD 10, OD 92, LOF 25, KPCA 81, LiNGAM 4" in out
    assert "SD 7, OD 21, LOF 4, KPCA 18, LiNGAM 4" in out
    assert "mean: 日本の値 0.274、順位 28/155" in out and "mean: 日本の値 0.180、順位 8/60" in out


def test_integrated_combined_multi(work):
    out = run_venv([str(ROOT / "scripts/integrated_combined.py"), "multi"], work)
    assert "==== 層A: 国 143" in out and "LiNGAMの変数 24" in out
    assert "==== 層B: 国 56" in out and "LiNGAMの変数 30" in out
    S = pd.read_csv(work / "results/integrated_A_allscores_multi.csv", index_col=0)
    # 24変数版のLiNGAMのスコアは分析Pの結果と一致する(国が同じ143か国なので)
    P = pd.read_csv(ROOT / "results/cross_outlier_scores.csv", index_col=0).score
    assert len(S) == 143 and abs(S.LiNGAM - P.reindex(S.index)).max() < 1e-9


def test_fill_rest(work):
    run_venv([str(ROOT / "scripts/fill_rest.py")], work)
    t = pd.read_csv(work / "results/fill_rest.csv").set_index(["データ", "方法"])
    assert len(t) == 17
    assert t.loc[("統合A", "マハラノビス距離"), "順位"] == 4 and t.loc[("GPS", "1位・最下位の割合"), "p"] == 1.0
    assert t.loc[("ISSP 2021", "LiNGAM 外生的な誤差"), "順位"] == 3 and t.loc[("WDI", "マハラノビス距離"), "順位"] == 18
