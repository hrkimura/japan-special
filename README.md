# 日本・日本語・日本人はどこまで特殊な国・言語・民族か?

公開データを使い、日本が他国と比べて定量的に特殊かどうかを、多重比較に配慮して調べた分析のコードと集計結果です。記事の本文は `note.md`、PDF版は `report.pdf` です。

## 構成

- `scripts/`: 分析のコード(集計、図)
- `tests/`: ユニットテストと結合テスト(結合テストは `data/` があるときだけ動く)
- `results/`: 集計結果と図(`results/figs/`)。全ての数値の一覧は `results/summary.md`
- `preregistration.md`: 計算の前に書き残した手順と判定の基準と、その結果・変更・訂正の記録(予定していた検定は、国が少ないデータでは補正すると有意になりえないため、順位の記述に置き換えた。経緯もここにある)

## 再現の手順

1. 下の「データ」の元データを各提供元から入手し、`data/` の下に置く(元データは利用条件のため、このリポジトリには含めていない)。
2. Python 3.12 の環境に、次の版のパッケージを入れる: numpy 1.26.4、scipy 1.13.1、pandas、scikit-learn 1.6、statsmodels、lingam 1.13、shapely、matplotlib。
3. プロジェクトの直下から各スクリプトを実行する(例: `python scripts/vdem_fao.py`)。WDIとWVSはデータの場所を引数で渡す(`python scripts/wdi_analysis.py data/wdi`、`python scripts/wvs_analysis.py data/wvs/WVS_Cross-National_Wave_7_csv_v6_0.csv`)。平均順位は `python scripts/ranking.py`、図1は `python scripts/fig_primary.py`、PDFは `python scripts/md2tex.py note.md report.tex` の後に `lualatex report.tex` で作る。
4. テストは `python -m pytest tests/` で実行する。

## データ

| 分野 | データ | `data/` の下の場所 |
|---|---|---|
| 経済・社会 | World Bank, World Development Indicators | `wdi/` |
| 政治制度 | V-Dem | `vdem/` |
| 食 | FAOSTAT, Food Balance Sheets | `fao/` |
| 価値観 | World Values Survey(第7波、時系列) | `wvs/`、`wvs_ts/`、`wvs_codebook/` |
| 価値観 | ISSP 2021・2022(GESIS ZA8000、ZA10000) | `issp/` |
| 経済的な選好 | Global Preferences Survey(国単位) | `gps/` |
| 文法 | WALS、Grambank | `wals/`、`grambank/` |
| 文字 | Unicode CLDR | `cldr/` |
| 民族誌 | D-PLACE(Ethnographic Atlas、SCCS) | `dplace/` |
| 体格 | NCD-RisC | `ncdrisc/` |
| 大人の能力・学力・生活時間 | PIAAC 2023、PISA、OECD 生活時間 | `piaac/`、`pisa/`、`timeuse/` |
| その他 | 地理・自然環境、PHOIBLE、ほか | `geo/`、`phoible/` など |

## ライセンス

- コードと本文・図の著作権は著者にあります。
- データの著作権は各提供元にあります。GPS のデータは CC BY-NC-SA 4.0 で、GPS から作った集計結果(`results/gps_*.csv` など)も同じ条件に従います(Falk et al. 2018, 2016)。

## AIの利用

分析(集計・計算・コード)、図、本文の下書きに Claude Code(Anthropic)を使いました。原稿の査読(問題点の洗い出し)には、Claude に加えて他社の生成AIも使いました。
