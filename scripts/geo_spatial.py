import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests

from analysis_utils import knn_weights, moran as _moran, within_group_perm

rng = np.random.default_rng(0)
NPERM = 10000
ks = ["wdi", "vdem", "fao", "body", "geo"]
F = pd.concat([pd.read_csv(f"results/within_{k}_factors.csv", index_col=0).add_prefix(k + "_") for k in ks], axis=1, join="inner")
F = (F - F.mean()) / F.std()
wc = pd.read_csv("data/wdi/WDICountry.csv").set_index("Country Code")
F["region"] = wc.Region.reindex(F.index)
r = pd.read_csv("data/geo/rugged_data.csv", encoding="latin-1").set_index("isocode")
lat_deg, lon_deg = r.lat.reindex(F.index).values, r.lon.reindex(F.index).values
assert not np.isnan(lat_deg).any()
lat, lon = np.radians(lat_deg), np.radians(lon_deg)
W = knn_weights(lat_deg, lon_deg, 5)

import sys
from sklearn.cluster import KMeans
if len(sys.argv) > 1 and sys.argv[1] == "kmeans":
    xyz = np.column_stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])
    F["region"] = KMeans(n_clusters=20, n_init=10, random_state=0).fit_predict(xyz).astype(str)
    print("空間的なまとまり20個の国の数:", sorted(F.region.value_counts().tolist()))
R = pd.get_dummies(F.region, drop_first=True).astype(float).values
G = F[["geo_F1", "geo_F2", "geo_F3"]].values
groups = [np.where(F.region.values == g)[0] for g in F.region.unique()]


def coef(y, Gm):
    X = np.column_stack([np.ones(len(y)), Gm, R])
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    return b, y - X @ b


def moran(e):
    return _moran(e, W)


pairs = [("geo_F2", "fao_F1", "高緯度→野菜"), ("geo_F2", "fao_F3", "高緯度→動物性脂肪・乳・酒の少なさ"), ("geo_F2", "fao_F4", "高緯度→果物"),
         ("geo_F2", "vdem_F5", "高緯度→議院内閣制"), ("geo_F2", "vdem_F2", "高緯度→汚職・不平等"), ("geo_F3", "vdem_F1", "内陸→自由民主主義"),
         ("geo_F3", "fao_F2", "内陸→魚介"), ("geo_F3", "fao_F6", "内陸→オリーブ油の少なさ")]
rows = []
for g, yname, lab in pairs:
    gi = ["geo_F1", "geo_F2", "geo_F3"].index(g) + 1
    y = F[yname].values
    b, e = coef(y, G)
    obs = abs(b[gi])
    cnt = 0
    for _ in range(NPERM):
        perm = within_group_perm(groups, len(y), rng)
        cnt += abs(coef(y, G[perm])[0][gi]) >= obs
    p_perm = (cnt + 1) / (NPERM + 1)
    I = moran(e)
    Inull = np.array([moran(rng.permutation(e)) for _ in range(NPERM)])
    p_moran = ((Inull >= I).sum() + 1) / (NPERM + 1)
    rows.append((lab, b[gi], p_perm, I, p_moran))
t = pd.DataFrame(rows, columns=["関係", "係数(地域固定)", "p_並べ替え", "Moran_I", "p_Moran"])
t["Holm_並べ替え"] = multipletests(t.p_並べ替え, method="holm")[1]
pd.set_option("display.width", 200)
print(t.round(4).to_string(index=False))
t.to_csv("results/geo_spatial" + ("_kmeans" if len(sys.argv) > 1 else "") + ".csv", index=False)
