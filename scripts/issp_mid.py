import re

import pandas as pd

for f, lab in [("ZA8000_v2-0-0", "2021"), ("ZA10000_v2-0-0", "2022")]:
    d = pd.read_stata(f"data/issp/{f}.dta", convert_categoricals=False)
    w = d.WEIGHT_COM.fillna(1.0)
    mids = []
    for q in [c for c in d.columns if re.fullmatch(r"v\d+[a-z]?", c)]:
        x = pd.to_numeric(d[q], errors="coerce")
        ok = x >= 0
        if sorted(x[ok].unique()) != [1, 2, 3, 4, 5]:
            continue
        m = ((x[ok] == 3) * w[ok]).groupby(d.c_alphan[ok]).sum() / w[ok].groupby(d.c_alphan[ok]).sum()
        mids.append(m.rename(q))
    M = pd.concat(mids, axis=1)
    s = M.mean(axis=1).sort_values(ascending=False)
    print(f"{lab}: 5段階の質問={M.shape[1]}, 真ん中の割合の平均 日本={s['JP']:.3f} 順位={list(s.index).index('JP') + 1}/{len(s)}, 中央値={s.median():.3f}, 上位5: "
          + ", ".join(f"{c}:{v:.3f}" for c, v in s.head(5).items()))
    r = M.rank(axis=0, ascending=False)
    print(f"   日本が真ん中の割合で1位の質問: {(r.loc['JP'] == 1).sum()}/{M.shape[1]}")
