import re
import warnings

import lingam
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA, FactorAnalysis, KernelPCA
from statsmodels.stats.multitest import multipletests

from core import is_scale_free
from analysis_utils import block_scores, lof_scores

warnings.filterwarnings("ignore", message="X does not have valid feature names")

T = "JPN"
K = 5

# ---------- ブロックの読み込み(行=国のISO3、列=指標)
wc = pd.read_csv("data/wdi/WDICountry.csv")
wc = wc[wc.Region.notna()]
ISO = set(wc["Country Code"])
wdi = pd.read_csv("data/wdi/WDICSV.csv")
wdi = wdi[wdi["Country Code"].isin(ISO)]
latest = wdi[[str(y) for y in range(2015, 2025)]].ffill(axis=1).iloc[:, -1]
wdi = wdi.assign(v=latest).dropna(subset=["v"])
names = wdi.drop_duplicates("Indicator Code").set_index("Indicator Code")["Indicator Name"]
Wd = wdi.pivot(index="Country Code", columns="Indicator Code", values="v")
pop = Wd["SP.POP.TOTL"]
COUNTRIES = pop.index[pop >= 1e6]
Wd = Wd[[c for c in Wd.columns if is_scale_free(names[c])]]

v = pd.read_csv("data/vdem/vdem_latest.csv", low_memory=False)
SUF = re.compile(r"_(codelow|codehigh|sd|osp|ord|mean|nr)(_|$)")
vc = [c for c in v.columns if re.match(r"v[23]", c) and not SUF.search(c) and pd.api.types.is_numeric_dtype(v[c])]
Wv = v.set_index("country_text_id")[vc]

r = pd.read_csv("data/geo/rugged_data.csv", encoding="latin-1")
m49 = dict(zip(r.isonum.astype(int), r.isocode))
f = pd.read_csv("data/fao/FoodBalanceSheets_E_All_Data_(Normalized).csv", encoding="latin-1", low_memory=False)
f = f[(f.Element == "Food supply quantity (kg/capita/yr)") & (f["Area Code"] < 5000)]
f = f[f.Year == f.Year.max()]
f["iso"] = f["Area Code (M49)"].astype(str).str.extract(r"(\d+)")[0].astype(int).map(m49)
Wf = f.dropna(subset=["iso"]).pivot_table(index="iso", columns="Item", values="Value", aggfunc="first")

b = pd.read_csv("data/ncdrisc/NCD_RisC_Nature_2026_BMI_age_standardised_country.csv")
b = b[b.Year == b.Year.max()]
n2i = dict(zip(b["Country/Region/World"], b.ISO))
body = {}
for sex, g in b.groupby("Sex"):
    g = g.set_index("ISO")
    body[f"obese_{sex}"] = g["Prevalence of BMI>=30 kg/m² (obesity)"]
    body[f"under_{sex}"] = g["Prevalence of BMI<18.5 kg/m² (underweight)"]
h = pd.read_csv("data/ncdrisc/NCD_RisC_Lancet_2020_height_child_adolescent_country.csv")
h = h[(h["Age group"] == 19) & (h.Year == h.Year.max())]
for sex, g in h.groupby("Sex"):
    body[f"height_{sex}"] = g.assign(iso=g.Country.map(n2i)).dropna(subset=["iso"]).set_index("iso")["Mean height"]
Wb = pd.DataFrame(body)

r = r.set_index("isocode")
r["abs_lat"] = r.lat.abs()
Wg = r[["rugged", "rugged_popw", "rugged_slope", "rugged_lsd", "rugged_pc", "soil", "desert", "tropical",
        "dist_coast", "near_coast", "abs_lat"]]

Ww = pd.read_csv("results/wvs_country_indicators.csv", index_col=0).T

BLOCKS = {"WDI": Wd, "V-Dem": Wv, "FAO": Wf, "体格": Wb, "地形": Wg, "WVS": Ww}


def build(blocks, countries, fill=None):
    X, owner = [], []
    for name in blocks:
        B = BLOCKS[name].reindex(countries)
        B = B.loc[:, B.notna().mean() >= 0.9]
        B.columns = [f"{name}:{c}" for c in B.columns]
        X.append(B)
        owner += [name] * B.shape[1]
    X = pd.concat(X, axis=1)
    keep = (X.notna().mean(axis=1) >= 0.8) | (X.index == T)
    X = X[keep]
    X = X.loc[:, X.notna().mean() >= 0.9]
    owner = pd.Series(owner, index=pd.concat([BLOCKS[n].reindex(countries).loc[:, BLOCKS[n].reindex(countries).notna().mean() >= 0.9].rename(columns=lambda c, n=n: f"{n}:{c}") for n in blocks], axis=1).columns)[X.columns]
    print("  日本の欠損:", int(X.loc[T].isna().sum()), "/", X.shape[1])
    X = fill(X) if fill else X.fillna(X.median())
    X = X.loc[:, X.std() > 0]
    owner = owner[X.columns]
    Z = (X - X.mean()) / X.std()
    for name in blocks:
        cols = owner.index[owner == name]
        if len(cols):
            Z[cols] = Z[cols] / np.linalg.svd(Z[cols].values, compute_uv=False)[0]
    return Z, owner


def rank_p(s, name, res):
    k = int((s >= s[T]).sum())
    res[name] = k / len(s)
    top = ", ".join(s.sort_values(ascending=False).index[:6])
    print(f"  {name}: 日本の順位={k}/{len(s)}, p={k / len(s):.3f}  上位: {top}")


def loo_pca(Z):
    sd, od, kp, contrib = {}, {}, {}, None
    for c in Z.index:
        tr = Z.drop(c)
        mu = tr.mean()
        p = PCA(n_components=K, svd_solver="full").fit(tr - mu)
        x = (Z.loc[c] - mu).values
        t = p.transform(x[None])[0]
        sd[c] = np.sqrt((t ** 2 / p.explained_variance_).sum())
        res = x - p.inverse_transform(t[None])[0]
        od[c] = np.linalg.norm(res)
        if c == T:
            contrib = pd.Series(res ** 2, index=Z.columns)
        D = ((tr.values[:, None] - tr.values[None]) ** 2).sum(-1)
        g = 1 / np.median(D[np.triu_indices(len(tr), 1)])
        kpca = KernelPCA(n_components=K, kernel="rbf", gamma=g, fit_inverse_transform=True, random_state=0).fit(tr.values)
        rec = kpca.inverse_transform(kpca.transform(Z.loc[[c]].values))[0]
        kp[c] = np.linalg.norm(Z.loc[c].values - rec)
    return pd.Series(sd), pd.Series(od), pd.Series(kp), contrib


def lingam_scores(Z, owner, blocks, tier):
    F = block_scores(Z, owner, blocks)
    F.to_csv(f"results/integrated_{tier}_blockscores.csv")
    m = lingam.DirectLiNGAM(random_state=0).fit(F.values)
    print("  LiNGAM 順序:", " → ".join(F.columns[i] for i in m.causal_order_))
    B = pd.DataFrame(m.adjacency_matrix_, index=F.columns, columns=F.columns)
    for a in F.columns:
        for c in F.columns:
            if abs(B.loc[a, c]) > 0.1:
                print(f"    {c} → {a}: {B.loc[a, c]:+.2f}")
    np.random.seed(0)
    bs = lingam.DirectLiNGAM(random_state=0).bootstrap(F.values, n_sampling=200)
    pr = bs.get_probabilities(min_causal_effect=0.1)
    print("  ブートストラップで出現確率0.5以上の辺:",
          ", ".join(f"{F.columns[j]}→{F.columns[i]}({pr[i, j]:.2f})" for i in range(len(F.columns))
                    for j in range(len(F.columns)) if pr[i, j] >= 0.5))
    sc = {}
    for c in F.index:
        tr = F.drop(c)
        mu = tr.mean()
        mm = lingam.DirectLiNGAM(random_state=0).fit(tr.values - mu.values)
        I = np.eye(len(F.columns)) - mm.adjacency_matrix_
        e_tr = (tr.values - mu.values) @ I.T
        e = I @ (F.loc[c].values - mu.values)
        z = e / e_tr.std(axis=0)
        sc[c] = np.sqrt((z ** 2).mean())
        if c == T:
            print("  日本の外生的な誤差(z):", dict(zip(F.columns, z.round(2))))
    print("  日本のブロック得点(第1主成分、符号は任意):", F.loc[T].round(2).to_dict())
    gdp = np.log(BLOCKS["WDI"]["NY.GDP.PCAP.PP.KD"]).reindex(F.index)
    print("  各ブロック得点と1人あたりGDP(対数)の相関:", F.corrwith(gdp).round(2).to_dict())
    return pd.Series(sc)


def run_tier(label, blocks, countries):
    print(f"==== {label}")
    Z, owner = build(blocks, countries)
    print(f"  国={len(Z)}, 指標={Z.shape[1]}, ブロック別: {owner.value_counts().to_dict()}")
    res = {}
    sd, od, kp, contrib = loo_pca(Z)
    rank_p(sd, "M1 PCA SD", res)
    rank_p(od, "M2 PCA OD", res)
    lof = lof_scores(Z, 5)
    rank_p(lof, "M3 LOF", res)
    rank_p(kp, "M4 カーネルPCA 再構成誤差", res)
    rank_p(lingam_scores(Z, owner, blocks, label[1]), "M5 LiNGAM", res)
    bc = contrib.groupby(owner).sum()
    print("  日本のOD²のブロック別の割合:", (bc / bc.sum()).round(3).to_dict())
    print("  日本のOD²への寄与が大きい指標:", ", ".join(contrib.sort_values(ascending=False).index[:8]))
    pd.DataFrame(PCA(n_components=2, svd_solver="full").fit_transform(Z.values), index=Z.index, columns=["PC1", "PC2"]).assign(
        SD=sd, OD=od, LOF=lof, KPCA=kp).to_csv(f"results/integrated_{label[1]}_scores.csv")
    fa = FactorAnalysis(n_components=K, rotation="varimax", random_state=0).fit(Z.values)
    S = pd.DataFrame(fa.transform(Z.values), index=Z.index)
    S.to_csv(f"results/integrated_{label[1]}_factors.csv")
    for j in range(K):
        # ブロックの重み付けで列ごとに尺度が違うので、列のSDで割って相関の単位にしてから並べる
        ld = pd.Series(fa.components_[j], index=Z.columns) / Z.std()
        top = ld.abs().sort_values(ascending=False).index[:5]
        s = S[j]
        rk = int((s >= s[T]).sum())
        print(f"  因子{j + 1}: 日本の順位(上から)={rk}/{len(s)}  負荷量上位: " + "; ".join(f"{c[:45]}({ld[c]:+.2f})" for c in top))
    return res


WVS_C = [c for c in COUNTRIES if c in Ww.index]
TIERS = {"A": ["WDI", "V-Dem", "FAO", "体格", "地形"], "B": ["WDI", "V-Dem", "FAO", "体格", "地形", "WVS"]}

if __name__ == "__main__":
    res = {}
    for k, v in run_tier("層A: WDI・V-Dem・FAO・体格・地形", ["WDI", "V-Dem", "FAO", "体格", "地形"], COUNTRIES).items():
        res["A " + k] = v
    wvs_c = [c for c in COUNTRIES if c in Ww.index]
    for k, v in run_tier("層B: +WVS第7波", ["WDI", "V-Dem", "FAO", "体格", "地形", "WVS"], wvs_c).items():
        res["B " + k] = v
    adj = multipletests(list(res.values()), method="holm")[1]
    print("Holm補正(10検定):")
    for (k, p), q in zip(res.items(), adj):
        print(f"  {k}: p={p:.3f}  Holm={q:.3f}")
