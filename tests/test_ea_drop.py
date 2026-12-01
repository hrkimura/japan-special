import pandas as pd

from scripts import ea_drop as E


def _dat():
    rows = []
    for s, vals in {"T": ["a", "b", "c", "x"], "U": ["a", "b", None, "x"], "W": [None, None, None, "x"],
                    "Z": ["a", "q", "c", None]}.items():
        for v, val in zip(["v1", "v2", "v3", "v4"], vals):
            if val is not None:
                rows.append({"Soc_ID": s, "Var_ID": v, "Code_ID": f"{v}-{val}", "Value": val})
    rows.append({"Soc_ID": "U", "Var_ID": "v3", "Code_ID": "v3-NA", "Value": "NA"})
    rows.append({"Soc_ID": "U", "Var_ID": "v1", "Code_ID": "v1-z", "Value": "z"})
    return pd.DataFrame(rows)


VT = pd.Series({"v1": "Categorical", "v2": "Categorical", "v3": "Categorical", "v4": "Continuous"})


def test_filter_long_drop_and_thresholds():
    L = E.filter_long(_dat(), VT, "T", 0.7, 1, False)
    assert set(L.Var_ID) == {"v1", "v2", "v3", "v4"} and set(L.Soc_ID) == {"T", "U", "Z"}  # W: 1/4 < 0.7
    assert L[(L.Soc_ID == "U") & (L.Var_ID == "v1")].value.tolist() == ["v1-a"]  # 重複は最初の行
    assert "v3-NA" not in set(L.value)
    L2 = E.filter_long(_dat(), VT, "T", 0.7, 1, True)
    assert set(L2.Var_ID) == {"v1", "v2", "v3"}
    L3 = E.filter_long(_dat(), VT, "T", 0.7, 1, True, drop=["v3"])
    assert set(L3.Var_ID) == {"v1", "v2"} and set(L3.Soc_ID) == {"T", "U", "Z"}
    L4 = E.filter_long(_dat(), VT, "T", 0.7, 3, False)
    assert set(L4.Var_ID) == {"v1", "v2", "v4"}  # 3社会以上に値のある変数(v3 はUのNAを除くと2社会)
    L5 = E.filter_long(_dat(), VT, "T", 1.0, 1, True)
    assert set(L5.Soc_ID) == {"T", "Z"}


def test_filter_long_continuous_value_and_target_vars_only():
    d = _dat()
    extra = pd.DataFrame([{"Soc_ID": "T", "Var_ID": "v6", "Code_ID": None, "Value": 3.5},
                          {"Soc_ID": "U", "Var_ID": "v5", "Code_ID": "v5-a", "Value": "a"},
                          {"Soc_ID": "Z", "Var_ID": "v5", "Code_ID": "v5-a", "Value": "a"}])
    vt = pd.concat([VT, pd.Series({"v5": "Categorical", "v6": "Continuous"})])
    L = E.filter_long(pd.concat([d, extra], ignore_index=True), vt, "T", 0.5, 1, False)
    assert "v5" not in set(L.Var_ID)
    assert L[(L.Soc_ID == "T") & (L.Var_ID == "v6")].value.tolist() == ["3.5"]
