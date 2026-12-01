import json
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from core import exemplar_set, script_of, two_sided_rank_p

D = Path("data")
wdi_c = pd.read_csv(D / "wdi/WDICountry.csv")
wdi_c = wdi_c[wdi_c.Region.notna()]
ISO = set(wdi_c["Country Code"])
rows = []


def add(dataset, indicator, s, target):
    s = pd.Series(s, dtype=float).dropna()
    if target not in s.index:
        print("日本なし:", dataset, indicator)
        return
    rows.append(dict(dataset=dataset, indicator=indicator, N=len(s), JPN=s[target], median=s.median(),
                     rank_top=int(s.rank(ascending=False, method="max")[target]),
                     rank_bottom=int(s.rank(method="max")[target]),
                     top=s.idxmax(), p=two_sided_rank_p(s, target)))


for subj in ["mathematics", "reading", "science"]:
    p = pd.read_csv(D / f"pisa/{subj}.csv")
    p = p[(p.Year == 2022) & p.Code.isin(ISO)]
    add("PISA 2022", subj, p.set_index("Code").iloc[:, -1], "JPN")

h = pd.read_csv(D / "hofstede/6d.csv", sep=";", na_values="#NULL!")
h = h[h.ctr.isin(ISO)].set_index("ctr")
for c in ["pdi", "idv", "mas", "uai", "ltowvs", "ivr"]:
    add("Hofstede", c, h[c], "JPN")

tu = pd.read_csv(D / "timeuse/oecd.csv")
tu = tu[tu.SEX == "_T"]
for m, g in tu.groupby("Measure"):
    add("OECD生活時間(分/日)", m, g.set_index("REF_AREA").OBS_VALUE, "JPN")

w = pd.read_csv(D / "cow/Inter-StateWarData_v4.0.csv", encoding="latin-1")
st = pd.read_csv(D / "cow/states2016.csv")
years = (st.endyear - st.styear + 1).groupby(st.ccode).sum()
nwar = w.groupby("ccode").WarNum.nunique().reindex(years.index, fill_value=0)
add("CoW 国家間戦争 1816-2007", "参加した戦争の数", nwar, 740)
add("CoW 国家間戦争 1816-2007", "国家として存在した100年あたりの参加数", nwar / years * 100, 740)

c = pd.read_csv("papers/dl_coupe/supp/aaw2594_Data_file_S1.csv", sep="\t")
c["SR"] = c.NS / c.Duration
sp = c.groupby(["Language", "Speaker"]).agg(SR=("SR", "mean"), ID=("ID", "first")).reset_index()
lang = sp.groupby("Language").agg(SR=("SR", "mean"), ID=("ID", "first"))
lang["IR"] = lang.SR * lang.ID
for k, lab in [("SR", "発話速度(音節/秒)"), ("ID", "情報密度(bit/音節)"), ("IR", "情報伝達率(bit/秒)")]:
    add("Coupé et al. 2019 (17言語)", lab, lang[k], "JPN")

ph = pd.read_csv(D / "phoible/phoible.csv", low_memory=False)
inv = ph.groupby(["ISO6393", "InventoryID"]).size().groupby("ISO6393").median()
add("PHOIBLE", "音素の数", inv, "jpn")


nchar, nscript = {}, {}
for p in sorted((D / "cldr/x/package/main").iterdir()):
    if "-" in p.name or p.name == "und":
        continue
    d = json.load(open(p / "characters.json"))
    ex = d["main"][p.name]["characters"].get("exemplarCharacters")
    if not ex:
        continue
    e = exemplar_set(ex)
    nchar[p.name] = len(e)
    nscript[p.name] = len({script_of(x) for x in e} - {None})
add("Unicode CLDR 49", "主要な文字集合の文字数", nchar, "ja")
add("Unicode CLDR 49", "文字集合に含まれる文字体系の数", nscript, "ja")

KEY = {"EXT": [1, -1, 1, -1, 1, -1, 1, -1, 1, -1], "EST": [1, -1, 1, -1, 1, 1, 1, 1, 1, 1],
       "AGR": [-1, 1, -1, 1, -1, 1, -1, 1, 1, 1], "CSN": [1, -1, 1, -1, 1, -1, 1, -1, 1, 1],
       "OPN": [1, -1, 1, -1, 1, -1, 1, 1, 1, 1]}
items = [f"{t}{i}" for t in KEY for i in range(1, 11)]
b = pd.read_csv(D / "bigfive/IPIP-FFM-data-8Nov2018/data-final.csv", sep="\t", usecols=items + ["IPC", "country"])
b = b[(b.IPC == 1) & b.country.notna() & (b.country != "NONE")]
b[items] = b[items].apply(pd.to_numeric, errors="coerce").where(lambda x: (x >= 1) & (x <= 5))
b = b.dropna(subset=items)
cnt = b.country.value_counts()
b = b[b.country.isin(cnt.index[cnt >= 300])]
print("Big Five: 国数", b.country.nunique(), " 日本の回答者", cnt.get("JP", 0))
for t, k in KEY.items():
    sc = sum((b[f"{t}{i + 1}"] - 3) * k[i] for i in range(10))
    add("Big Five (IPIP, オンライン)", t, sc.groupby(b.country).mean(), "JP")

r = pd.read_csv(D / "geo/rugged_data.csv", encoding="latin-1").set_index("isocode")
r["abs_lat"] = r.lat.abs()
for c in ["rugged", "rugged_popw", "rugged_slope", "rugged_lsd", "rugged_pc", "soil", "desert", "tropical",
          "dist_coast", "near_coast", "abs_lat"]:
    add("地形 (Nunn & Puga)", c, r[c], "JPN")

wdi = pd.read_csv(D / "wdi/WDICSV.csv", usecols=["Country Code", "Indicator Code"] + [str(y) for y in range(2015, 2025)])
area = wdi[wdi["Indicator Code"] == "AG.LND.TOTL.K2"].set_index("Country Code").iloc[:, 1:].ffill(axis=1).iloc[:, -1]
area = area[area.index.isin(ISO)]
name2iso = {n.lower(): c for c, n in zip(wdi_c["Country Code"], wdi_c["Table Name"])}
name2iso.update({"united states": "USA", "russia": "RUS", "iran": "IRN", "south korea": "KOR", "north korea": "PRK",
                 "dr congo": "COD", "democratic republic of the congo": "COD", "congo": "COG", "taiwan": "TWN",
                 "turkey": "TUR", "türkiye": "TUR", "vietnam": "VNM", "syria": "SYR", "egypt": "EGY",
                 "yemen": "YEM", "venezuela": "VEN", "cape verde": "CPV", "laos": "LAO", "sao tome and principe": "STP",
                 "saint vincent and the grenadines": "VCT", "saint kitts and nevis": "KNA", "saint lucia": "LCA",
                 "micronesia": "FSM", "slovakia": "SVK", "kyrgyzstan": "KGZ", "gambia": "GMB", "bahamas": "BHS",
                 "east timor": "TLS", "timor-leste": "TLS", "turkiye": "TUR",
                 "burma (myanmar)": "MMR", "union of the comoros": "COM"})
v = pd.read_csv(D / "geo/volcanoes.csv")
vc, miss = {}, set()
for ctry in v.Country.dropna():
    for part in re.split(r"\s*-\s*", ctry):
        iso = name2iso.get(part.strip().lower())
        if iso:
            vc[iso] = vc.get(iso, 0) + 1
        else:
            miss.add(part)
print("火山: 国に割り当てられなかった名前", sorted(miss))
vd = pd.Series(vc).reindex(area.index, fill_value=0) / area * 1e4
add("火山 (Smithsonian)", "陸地1万km²あたりの火山の数", vd, "JPN")

from shapely import STRtree
from shapely.geometry import Point, shape

ne = json.load(open(D / "geo/ne_50m_admin_0_countries.geojson"))
geoms, isos = [], []
for f in ne["features"]:
    pr = f["properties"]
    iso = pr["ISO_A3"] if pr["ISO_A3"] in ISO else pr["ADM0_A3"]
    if iso in ISO:
        geoms.append(shape(f["geometry"]))
        isos.append(iso)
tree = STRtree(geoms)
eq = pd.concat([pd.read_csv(p) for p in sorted((D / "geo").glob("eq_*.csv"))])
eq = eq[(eq.type == "earthquake") & (eq.time < "2025")]
pts = [Point(x, y) for x, y in zip(eq.longitude, eq.latitude)]
idx = tree.query_nearest(pts, max_distance=1.0, all_matches=False)
ec = pd.Series([isos[j] for j in idx[1]]).value_counts()
print(f"地震: {len(eq)}件のうち国に割り当て {idx.shape[1]}件")
ed = ec.reindex(area.index, fill_value=0) / area * 1e4
add("地震 (USGS, M6以上, 1975-2024)", "陸地1万km²あたりの地震の数", ed, "JPN")

tc = pd.read_csv(D / "geo/ibtracs.csv", skiprows=[1], usecols=["SID", "SEASON", "LAT", "LON", "WMO_WIND", "USA_WIND"],
                 low_memory=False)
tc = tc[tc.SEASON.between(1980, 2024)]
wind = pd.concat([pd.to_numeric(tc.WMO_WIND, errors="coerce"), pd.to_numeric(tc.USA_WIND, errors="coerce")], axis=1).max(axis=1)
tc = tc[wind >= 34]
lon = ((tc.LON + 180) % 360) - 180
ti = tree.query_nearest([Point(x, y) for x, y in zip(lon, tc.LAT)], max_distance=1.0, all_matches=False)
hit = pd.DataFrame({"SID": tc.SID.values[ti[0]], "iso": [isos[j] for j in ti[1]]}).drop_duplicates()
print(f"熱帯低気圧: 嵐 {tc.SID.nunique()}個のうち国の近くを通った組 {len(hit)}")
tcd = hit.iso.value_counts().reindex(area.index, fill_value=0) / area * 1e4
add("熱帯低気圧 (IBTrACS, 1980-2024)", "陸地1万km²あたりの嵐の数", tcd, "JPN")
for code, lab in [("AG.LND.PRCP.MM", "降水量(mm/年)"), ("AG.LND.FRST.ZS", "森林の割合(%)")]:
    x = wdi[wdi["Indicator Code"] == code].set_index("Country Code").iloc[:, 1:].ffill(axis=1).iloc[:, -1]
    if x.dropna().empty:
        x = pd.read_csv(D / "wdi/WDICSV.csv", usecols=lambda c: c in ["Country Code", "Indicator Code"] or c.isdigit())
        x = x[x["Indicator Code"] == code].set_index("Country Code").drop(columns="Indicator Code").ffill(axis=1).iloc[:, -1]
    add("自然環境 (WDI)", lab, x[x.index.isin(ISO)], "JPN")

t = pd.DataFrame(rows)
t["q_BY"] = multipletests(t.p, method="fdr_by")[1]
t.to_csv("results/small_datasets_japan.csv", index=False)
pd.set_option("display.width", 250)
print(t[["dataset", "indicator", "N", "JPN", "median", "rank_top", "rank_bottom", "top", "p", "q_BY"]]
      .round(3).to_string(index=False))
print("BYでq<0.05:", (t.q_BY < 0.05).sum(), "/", len(t))
