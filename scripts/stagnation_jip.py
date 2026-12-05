"""産業別のTFP(JIP 2026、stagnation_plan.md §21、探索的)。"""
import warnings

import numpy as np
import pandas as pd

from scripts.stagnation_scm import OUT, ROOT

PATH = ROOT / "data/jip2026/jip2026_4.xlsx"
PERIODS = {"1995-2007": (1995, 2007), "2008-2019": (2008, 2019), "2020-2022": (2020, 2022)}


def _year_table(raw):
    """JIP のシート(1行目に年、0列目に部門番号、1列目に部門名)を、行=部門番号・列=年の表にする。"""
    years = pd.to_numeric(raw.iloc[1, 2:], errors="coerce")
    body = raw.iloc[2:, :]
    body = body[pd.to_numeric(body.iloc[:, 0], errors="coerce").notna()]
    t = body.iloc[:, 2:].apply(pd.to_numeric, errors="coerce")
    t.columns = years.values
    t = t.loc[:, t.columns.notna()]
    t.columns = t.columns.astype(int)
    # 右側に期間平均などの別の表が並び、同じ年の列が再び現れるシートがあるので、最初の表だけを使う
    t = t.loc[:, ~t.columns.duplicated()]
    t.index = body.iloc[:, 0].astype(int).values
    names = pd.Series(body.iloc[:, 1].values, index=t.index)
    return t, names


def load_jip(path=PATH):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        x = pd.read_excel(path, sheet_name=["TFPva", "NV", "DS"], header=None)
    tfp, names = _year_table(x["TFPva"])
    nv, _ = _year_table(x["NV"])
    ds = x["DS"]
    codes = pd.to_numeric(ds.iloc[0, 2:], errors="coerce").astype("Int64").values
    mem = ds.iloc[2:, :]
    mem = mem[pd.to_numeric(mem.iloc[:, 0], errors="coerce").notna()]
    member = mem.iloc[:, 2:].apply(pd.to_numeric, errors="coerce")
    member.columns = codes
    member.index = mem.iloc[:, 0].astype(int).values
    return tfp, nv, member, names


def contributions(tfp, nv, members):
    """各年の寄与 s̄_it × TFP_it。s̄ は集計に入る産業の中での名目付加価値シェアの前年と当年の平均。"""
    ind = [i for i in members if i in tfp.index]
    v = nv.loc[ind]
    share = v / v.sum()
    years = [y for y in tfp.columns if y - 1 in share.columns and y in share.columns and tfp.loc[ind, y].notna().any()]
    sbar = (share[years].to_numpy() + share[[y - 1 for y in years]].to_numpy()) / 2
    return pd.DataFrame(sbar * tfp.loc[ind, years].to_numpy(), index=ind, columns=years)


def period_mean(c, periods=PERIODS):
    return pd.DataFrame({k: c.loc[:, a:b].mean(axis=1) for k, (a, b) in periods.items()})


def main():
    tfp, nv, member, names = load_jip()
    macro_members = member.index[member[201] == 1].tolist()
    c = contributions(tfp, nv, macro_members)
    agg = c.sum()
    jip_macro = tfp.loc[201, agg.index]
    diff = agg - jip_macro
    print(f"足し上げとJIPのマクロ(201)の差: 平均の絶対値 {diff.abs().mean():.4f}、最大 {diff.abs().max():.4f}、"
          f"相関 {np.corrcoef(agg, jip_macro)[0, 1]:.3f}")
    pm = period_mean(c)
    macro_p = period_mean(pd.DataFrame([agg, jip_macro], index=["足し上げ", "JIPマクロ"]))
    print(macro_p.round(4).to_string())
    for code, label in ((204, "製造業"), (205, "非製造業")):
        mem = [i for i in member.index[member[code] == 1] if i in pm.index]
        print(label, pm.loc[mem].sum().round(4).to_dict())
    pm["名前"] = names.reindex(pm.index)
    for a, b in (("1995-2007", "2008-2019"),):
        ch = (pm[b] - pm[a]).rename("変化")
        tab = pm.join(ch).sort_values("変化")
        print(f"--- {a} → {b} で寄与が下がった上位10")
        print(tab.head(10)[["名前", a, b, "変化"]].round(4).to_string())
        print(f"--- 上がった上位10")
        print(tab.tail(10)[["名前", a, b, "変化"]].round(4).to_string())
    print("--- 1995-2022 の寄与の上位・下位10")
    tot = c.mean(axis=1).rename("1995-2022")
    t2 = pd.DataFrame({"名前": names.reindex(tot.index), "寄与": tot}).sort_values("寄与")
    print(t2.head(10).round(4).to_string())
    print(t2.tail(10).round(4).to_string())
    pm.join(tot).to_csv(OUT / "jip_contrib.csv")
    pd.DataFrame({"sum": agg, "jip_macro": jip_macro}).to_csv(OUT / "jip_macro_check.csv")


if __name__ == "__main__":
    main()
