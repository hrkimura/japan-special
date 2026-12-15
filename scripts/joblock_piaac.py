"""PIAAC 2023 で日本の仕事の不満の多さを分解する(joblock_plan.md §12)。"""
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.joblock import OUT, country_table, rank_desc, resample_within
from scripts.joblock_cause import oaxaca

ROOT = Path(__file__).resolve().parents[1]
DIR = ROOT / "data/piaac/cy2"
OECD = ["AUT", "BEL", "CAN", "CHE", "CHL", "CZE", "DEU", "DNK", "ESP", "EST", "FIN", "FRA", "GBR", "HUN", "IRL",
        "ISR", "ITA", "KOR", "LTU", "LVA", "NZL", "POL", "PRT", "SVK", "USA", "NOR", "SWE"]
PV = [f"PVLIT{i}" for i in range(1, 11)] + [f"PVNUM{i}" for i in range(1, 11)]
# 変数名 → 有効な値の範囲
RANGES = {
    "H2_Q08a": (1, 5), "H2_Q08b": (1, 5), "H2_Q08c": (1, 5), "H2_Q08d": (1, 5), "H2_Q04a": (1, 5), "H2_Q04b": (1, 5),
    "H2_Q14a": (1, 5), "H2_Q14b": (1, 5), "H2_Q09a": (1, 5), "H2_Q09b": (1, 5), "H2_Q09c": (1, 5), "H2_Q10": (1, 5),
    "H2_Q03a": (1, 5), "H2_Q13b": (1, 3), "H2_Q13c": (1, 3), "H2_Q01": (1, 5), "H2_Q12": (1, 5), "H2_Q07a": (1, 5),
    "D2_Q11_C": (0, 60), "D2_Q07a": (1, 6), "EDCAT7_TC1": (1, 7), "I2_Q05": (0, 10), "I2_Q03": (1, 5),
    "READWORKC2_T1": (-20, 20), "WRITWORKC2": (-20, 20), "NUMWORKC2": (-20, 20), "ICTWORKC2": (-20, 20),
    "INFLUENCEC2_T1": (-20, 20),
}
RAW = list(RANGES) + ["CNTRYID", "C2_D05", "D2_Q04", "D2_Q13", "SPFWT0", "GENDER_R", "AGEG10LFS", "H2_Q17", "H2_Q19a",
                      "D2_Q10_C", "D2_Q09a", "D2_Q06a", "D2_Q06b", "D2_Q06c"] + PV
BLOCKS = {
    "裁量": ["H2_Q08a", "H2_Q08b", "H2_Q08c", "H2_Q08d", "H2_Q04a", "H2_Q04b", "H2_Q14a", "H2_Q14b"],
    "学び": ["H2_Q09a", "H2_Q09b", "H2_Q09c", "H2_Q10", "H2_Q03a"],
    "支え・協働": ["H2_Q13b", "H2_Q13c", "H2_Q01"],
    "負担": ["H2_Q12", "H2_Q07a", "repetitive", "D2_Q11_C"],
    "技能": ["over_skilled", "under_skilled", "READWORKC2_T1", "WRITWORKC2", "NUMWORKC2", "ICTWORKC2",
             "INFLUENCEC2_T1", "skill"],
    "処遇": ["fixed_term", "D2_Q07a", "manager"],
    "属性": ["female", "age25", "age35", "age45", "age55", "EDCAT7_TC1"],
}
CHANGE = ["pos_up", "pos_down", "task_changed", "moved_unit"]


def num(s, lo, hi):
    s = pd.to_numeric(s, errors="coerce")
    return s.where((s >= lo) & (s <= hi))


def yes(s):
    s = pd.to_numeric(s, errors="coerce")
    return (s == 1).astype(float).where(s.isin([1, 2]))


def recode(raw, country):
    """raw: 1か国の PIAAC(数値コード、CSV由来の文字の欠測を含んでよい)。被雇用者だけを返す。"""
    r = raw.copy()
    emp_status, emp_type = pd.to_numeric(r.C2_D05, errors="coerce"), pd.to_numeric(r.D2_Q04, errors="coerce")
    r = r[(emp_status == 1) & (emp_type == 1)]
    o = pd.DataFrame(index=r.index)
    o["country"] = country
    o["w"] = pd.to_numeric(r.SPFWT0, errors="coerce")
    q13 = num(r.D2_Q13, 1, 5)
    o["dissat"] = (q13 >= 4).astype(float).where(q13.notna())
    o["satisfied"] = (q13 <= 2).astype(float).where(q13.notna())
    for c, (lo, hi) in RANGES.items():
        o[c] = num(r[c], lo, hi)
    o["repetitive"] = yes(r.H2_Q17)
    q19 = num(r.H2_Q19a, 1, 3)
    o["over_skilled"] = (q19 == 1).astype(float).where(q19.notna())
    o["under_skilled"] = (q19 == 3).astype(float).where(q19.notna())
    o["skill"] = r[PV].apply(pd.to_numeric, errors="coerce").mean(axis=1)
    q10 = num(r.D2_Q10_C, 1, 3)
    o["fixed_term"] = (q10 == 2).astype(float).where(q10.notna())
    o["manager"] = yes(r.D2_Q09a)
    sex = num(r.GENDER_R, 1, 2)
    o["female"] = (sex == 2).astype(float).where(sex.notna())
    age = num(r.AGEG10LFS, 1, 5)
    for k, lab in zip([2, 3, 4, 5], ["age25", "age35", "age45", "age55"]):
        o[lab] = (age == k).astype(float).where(age.notna())
    q6a = num(r.D2_Q06a, 1, 3)
    o["pos_up"] = (q6a == 1).astype(float).where(q6a.notna())
    o["pos_down"] = (q6a == 2).astype(float).where(q6a.notna())
    o["task_changed"] = yes(r.D2_Q06b)
    o["moved_unit"] = yes(r.D2_Q06c)
    return o


def missing_share(d, cols):
    """国ごとの、各変数の欠測の割合(重み付けしない)。"""
    return d.groupby("country")[cols].apply(lambda g: g.isna().mean())


def usable_vars(d, cols, jp, others, limit=0.2):
    """日本で limit 超、または比較群の4分の1を超える国で limit 超が欠測の変数を除く。"""
    m = missing_share(d[d.country.isin(others + [jp])], cols)
    bad_jp = m.loc[jp] > limit
    bad_oth = (m.loc[m.index != jp] > limit).sum() > len(others) / 4
    return [c for c in cols if not (bad_jp[c] or bad_oth[c])]


def usable_countries(d, cols, limit=0.2):
    m = missing_share(d, cols)
    return sorted(m.index[(m <= limit).all(axis=1)])


def load():
    parts = []
    for f in sorted((DIR / "sav").glob("PRG*P2.sav")):
        import pyreadstat
        raw, _ = pyreadstat.read_sav(f, usecols=RAW)
        parts.append(recode(raw, f.name[3:6]))
    for f in sorted((DIR / "csv").glob("prg*p2.csv")):
        raw = pd.read_csv(f, sep=";", usecols=RAW, dtype=str)
        parts.append(recode(raw, f.name[3:6].upper()))
    return pd.concat(parts, ignore_index=True)


def run_models(d, models, reps):
    """models: 名前 → (変数, ブロック)。(結果の表, 記録の行) を返す。"""
    lines = []
    rows = []
    present = [c for c in OECD if c in set(d.country)]
    for name, (cols, blocks) in models.items():
        kept = usable_vars(d, cols, "JPN", present)
        lines.append(f"## {name}: 除いた変数 {[c for c in cols if c not in kept]}")
        cols = kept
        blocks = {k: [c for c in v if c in kept] for k, v in blocks.items()}
        blocks = {k: v for k, v in blocks.items() if v}
        ok = usable_countries(d[d.country.isin(OECD)], cols)
        others = [c for c in OECD if c in ok]
        lines.append(f"## {name}(比較群 {len(others)}か国、除いた国 {sorted(set(OECD) - set(others))})")
        est = oaxaca(d, "dissat", cols, blocks, jp="JPN", others=others)
        rng = np.random.default_rng(0)
        keep = d[d.country.isin(others + ["JPN"])]
        b = pd.DataFrame([oaxaca(resample_within(keep, rng), "dissat", cols, blocks, jp="JPN", others=others)
                          for _ in range(reps)])
        q = b.quantile([0.025, 0.975])
        rows.append(pd.DataFrame({"est": est, "lo": q.loc[0.025], "hi": q.loc[0.975]}).assign(model=name))
        lines.append(f"  日本 n={est['n_jp']}、比較群 n={est['n_oth']}、差 {est['gap']:.3f}")
        for k in ["share"] + list(blocks):
            lines.append(f"  {k}: 参照1 {est[k + '1']:.3f} [{q.loc[0.025, k + '1']:.3f}, {q.loc[0.975, k + '1']:.3f}]、"
                         f"参照2 {est[k + '2']:.3f} [{q.loc[0.025, k + '2']:.3f}, {q.loc[0.975, k + '2']:.3f}]")
    return pd.concat(rows), lines


def main(reps=300):
    d = load()
    a_cols = sum(BLOCKS.values(), [])
    t = country_table(d, ["dissat", "satisfied", "task_changed", "moved_unit"])
    t = t[t.dissat.notna()]
    t.to_csv(OUT / "piaac_country_table.csv")
    lines = ["# PIAAC 2023(§12)", "", f"国の数 {len(t)}(満足度のある国)"]
    for c in ["dissat", "satisfied", "task_changed", "moved_unit"]:
        s = t[c].dropna()
        lines.append(f"{c}: 日本 {t.loc['JPN', c]:.3f}、大きい方から {rank_desc(s, 'JPN'):.0f}/{len(s)}位、"
                     f"OECD他国平均 {s[s.index.isin(OECD)].mean():.3f}")
    miss_jp = missing_share(d[d.country == "JPN"], a_cols + ["I2_Q05"] + CHANGE).iloc[0]
    lines.append(f"日本で20%超が欠測の変数: {list(miss_jp[miss_jp > 0.2].index)}")
    models = {"P-A": (a_cols, BLOCKS), "P-L": (a_cols + ["I2_Q05"], BLOCKS | {"生活満足度": ["I2_Q05"]}),
              "P-M": (a_cols + CHANGE, BLOCKS | {"勤め先での変化": CHANGE, "仕事内容の変更": ["task_changed"]})}
    out, more = run_models(d, models, reps)
    lines += more
    out.to_csv(OUT / "piaac_oaxaca.csv")
    from scripts.joblock_cause import std_diff
    jp_cols = [c for c in a_cols + ["I2_Q05"] + CHANGE if d.loc[d.country == "JPN", c].notna().any()]
    sd = std_diff(d[d.country.isin(OECD + ["JPN"])], jp_cols, jp="JPN",
                  others=[c for c in OECD if c in set(d.country)])
    sd.to_csv(OUT / "piaac_std_diff.csv")
    lines += ["", "## 日本と OECD 他国の差(比較群の標準偏差の単位)", sd.round(3).to_string()]
    (OUT / "piaac.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def work_group(d):
    """大企業・無期 / 中小企業・無期 / 有期。"""
    g = pd.Series(np.nan, index=d.index, dtype=object)
    perm = d.fixed_term == 0
    g[perm & (d.D2_Q07a >= 4)] = "大企業・無期"
    g[perm & (d.D2_Q07a <= 3)] = "中小企業・無期"
    g[d.fixed_term == 1] = "有期"
    return g


def excess_by_group(d, group, jp, others, y="dissat"):
    """群ごとの (日本の割合, 比較群の割合, 差)。比較群は群の中で国を等しく重み付け。"""
    from scripts.joblock_cause import country_weights
    rows = {}
    for g in sorted(d[group].dropna().unique()):
        s = d[(d[group] == g) & d[y].notna() & d.w.notna()]
        j, o = s[s.country == jp], s[s.country.isin(others)]
        pj = float(np.average(j[y], weights=j.w))
        wo = country_weights(o)
        po = float((o[y] * wo).sum() / wo.sum())
        rows[g] = {"jp": pj, "others": po, "diff": pj - po}
    return pd.DataFrame(rows).T


def main_groups(reps=300):
    """§16: 不満の超過が働き方の群に集中しているか。"""
    d = load()
    d["group"] = work_group(d)
    d["ageband"] = np.select([d.age25 == 1, d.age35 == 1, d.age45 == 1, d.age55 == 1],
                             ["25-34", "35-44", "45-54", "55-65"], "16-24")
    d.loc[d.age25.isna(), "ageband"] = np.nan
    others = [c for c in OECD if c in set(d.country)]
    keep = d[d.country.isin(others + ["JPN"])]
    lines = ["# PIAAC 2023 働き方の群ごとの不満の超過(§16)"]
    for col in ["group", "ageband"]:
        est = excess_by_group(keep, col, "JPN", others)
        rng = np.random.default_rng(0)
        b = pd.concat([excess_by_group(resample_within(keep, rng), col, "JPN", others)["diff"].rename(i)
                       for i in range(reps)], axis=1)
        est["lo"], est["hi"] = b.quantile(0.025, axis=1), b.quantile(0.975, axis=1)
        est["n_jp"] = keep[keep.country == "JPN"].groupby(col).size()
        lines += ["", f"## {col}", est.round(3).to_string()]
        est.to_csv(OUT / f"piaac_groups_{col}.csv")
    (OUT / "piaac_groups.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main_health(reps=300):
    """§14: 健康の評価で「評価の厳しさ」を確かめる。"""
    d = load()
    d["poor_health"] = (d.I2_Q03 >= 4).astype(float).where(d.I2_Q03.notna())
    t = country_table(d, ["poor_health", "I2_Q05"])
    lines = ["# PIAAC 2023 健康の評価(§14)", ""]
    for c in ["poor_health", "I2_Q05"]:
        s = t[c].dropna()
        lines.append(f"{c}: 日本 {t.loc['JPN', c]:.3f}、大きい方から {rank_desc(s, 'JPN'):.0f}/{len(s)}位、"
                     f"OECD他国平均 {s[s.index.isin(OECD)].mean():.3f}")
    a_cols = sum(BLOCKS.values(), [])
    models = {"P-H": (a_cols + ["I2_Q03"], BLOCKS | {"健康の評価": ["I2_Q03"]}),
              "P-LH": (a_cols + ["I2_Q05", "I2_Q03"], BLOCKS | {"生活満足度": ["I2_Q05"], "健康の評価": ["I2_Q03"]})}
    out, more = run_models(d, models, reps)
    out.to_csv(OUT / "piaac_health_oaxaca.csv")
    lines += more
    (OUT / "piaac_health.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    import sys
    if "health" in sys.argv:
        main_health()
    elif "groups" in sys.argv:
        main_groups()
    else:
        main()
