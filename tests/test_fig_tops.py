from scripts import fig_tops as F


def test_parse_units_keeps_parentheses_in_names():
    assert F.parse_units("Tiipay (Jamul) (tja)") == [("Tiipay (Jamul)", "tja")]
    assert F.parse_units("Qatar (QAT)、Japan (JPN)") == [("Qatar", "QAT"), ("Japan", "JPN")]


def test_label_japanese_name_and_ties():
    assert F.label([("Qatar", "QAT")]) == "カタール"
    assert F.label([("Kisi", "kis"), ("Japan", "JPN"), ("X", "x")]) == "Kisi ほか2"
    assert F.label([("Japanese", "Ed5")]) == "日本"


def test_col_covers_all_methods():
    assert sorted(set(F.COL.values())) == list(range(9))


def test_label_two_way_tie():
    assert F.label([("Qatar", "QAT"), ("Kisi", "kis")]) == "カタール ほか1"


def test_wrap_label_one_line_two_lines_and_floor():
    assert F.wrap_label("台湾") == ("台湾", 12.5)
    t, fs = F.wrap_label("シンガポール")  # 1行で10ポイント以上に収まる
    assert t == "シンガポール" and abs(fs - 64 / 6) < 1e-9
    t, fs = F.wrap_label("コンゴ民主共和国")
    assert t == "コンゴ民主\n共和国" and fs == 12.5  # 64/5 は上限を超えるので上限
    assert F.wrap_label("アラブ首長国連邦")[0] == "アラブ首長国\n連邦"
    assert F.wrap_label("アフガニスタン")[0] == "アフガニ\nスタン"
    t, fs = F.wrap_label("Northern Tosk Albanian")
    assert t == "Northern Tosk\nAlbanian" and abs(fs - 64 / (13 * 0.55)) < 1e-9
    assert F.wrap_label("Tuareg Ahaggar") == ("Tuareg\nAhaggar", 12.5)  # 1行だと10ポイント未満
    assert F.wrap_label("あ" * 30)[1] == 8.0
    assert F.text_width("aあ") == 1.55


def test_wrap_label_boundaries():
    assert F.wrap_label("ああああ", width=40) == ("ああああ", 10.0)  # ちょうど10ポイントなら1行
    assert F.wrap_label("aaaa bbbb c", width=30)[0] == "aaaa\nbbbb c"  # 真ん中に近い空白
    assert F.wrap_label("共和国", width=20)[0] == "共和\n国"  # 「共和国」だけなら真ん中
    assert F.wrap_label("ああああいいいい", width=40)[0] == "ああああ\nいいいい"


def test_unit_countries_and_label():
    import pandas as pd
    wals = pd.DataFrame({"ID": ["aaa", "bbb", "ccc"], "Glottocode": ["g1", "g2", None],
                         "Country_ID": ["SL GN", "US", "JP"], "Family": [None, "x", "y"]})
    gb = pd.DataFrame({"ID": ["g1", "g9"]})
    soc = pd.DataFrame({"ID": ["S1", "S2", "Cc9"], "Glottocode": ["g2", "g9", "g1"]})
    c = F.unit_countries(wals, gb, soc)
    assert c["aaa"] == ["SL", "GN"] and c["ccc"] == ["JP"]
    assert c["g1"] == ["SL", "GN"] and "g9" not in c
    assert c["S1"] == ["US"] and "S2" not in c
    assert c["Cc9"] == ["DZ"] and c["Na1"] == ["US"]
    assert F.country_label(["SL", "GN"]) == "シエラレオネなど"
    assert F.country_label(["US"]) == "米国"
    assert F.country_label([]) == "" and F.country_label(["XX", "US"]) == ""


def test_japan_rank_counts_ties():
    import pandas as pd
    g = pd.DataFrame({"単位": ["A", "JPN", "B", "C"], "総合点": [0.1, 0.2, 0.2 + 1e-12, 0.5]})
    assert F.japan_rank(g) == 3
    assert F.japan_rank(g[g["単位"] != "JPN"]) is None
