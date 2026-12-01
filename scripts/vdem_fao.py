import re
import pandas as pd
from statsmodels.stats.multitest import multipletests

from core import country_level_test, two_sided_rank_p


def report(label, W, out, names, target):
    for k, (r, n, p, s) in out.items():
        print(f"[{label}] {k}: 指標数={len(W)} 国数={n} 日本の順位={r} p={p:.3f} 上位: "
              + ", ".join(f"{c}:{v:.3f}" for c, v in s.head(6).items()))
    rows = []
    for ind, s in W.iterrows():
        s = s.dropna()
        rows.append((ind, names.get(ind, ind), len(s), int(s.rank(ascending=False, method="max")[target]),
                     int(s.rank(method="max")[target]), s[target], s.median(), two_sided_rank_p(s, target)))
    t = pd.DataFrame(rows, columns=["ind", "name", "N", "rank_top", "rank_bottom", "JPN", "median", "p"])
    t["q_BY"] = multipletests(t.p, method="fdr_by")[1]
    print(f"  指標ごと: BYでq<0.05は{(t.q_BY < 0.05).sum()}件")
    return t, out["record"][2]


v = pd.read_csv("data/vdem/vdem_latest.csv", low_memory=False)
cb = pd.read_csv("data/vdem/codebook.csv").set_index("tag")["name"].to_dict()
SUF = re.compile(r"_(codelow|codehigh|sd|osp|ord|mean|nr)(_|$)")
cols = [c for c in v.columns if re.match(r"v[23]", c) and not SUF.search(c) and pd.api.types.is_numeric_dtype(v[c])]
W = v.set_index("country_text_id")[cols].T
W, out = country_level_test(W, "JPN")
from analysis_utils import save_unit_scores
save_unit_scores("V-Dem", "1位・最下位の割合", out["record"][3])
save_unit_scores("V-Dem", "上下の数%に入る割合", out["tail"][3])
tv, pv = report("V-Dem", W, out, cb, "JPN")
tv.sort_values("p").to_csv("results/vdem_japan_indicators.csv", index=False)

f = pd.read_csv("data/fao/FoodBalanceSheets_E_All_Data_(Normalized).csv", encoding="latin-1", low_memory=False)
f = f[(f.Element == "Food supply quantity (kg/capita/yr)") & (f["Area Code"] < 5000)]
y = f.Year.max()
f = f[f.Year == y]
print("FAOの年", y)
Wf = f.pivot_table(index="Item", columns="Area", values="Value", aggfunc="first")
Wf, outf = country_level_test(Wf, "Japan")
save_unit_scores("FAO", "1位・最下位の割合", outf["record"][3])
save_unit_scores("FAO", "上下の数%に入る割合", outf["tail"][3])
tf, pf = report("FAO", Wf, outf, {}, "Japan")
tf.sort_values("p").to_csv("results/fao_japan_items.csv", index=False)
print("データ間のHolm補正(V-Dem, FAO):", multipletests([pv, pf], method="holm")[1].round(3))
