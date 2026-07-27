# japanese-typo-llm-analysis

日本語の入力誤り（typo）が大規模言語モデル（LLM）の内部表現と回答性能にどのような影響を与えるかを、トークナイズの変動から層別の隠れ状態まで一貫して分析する研究プロジェクトです。

単に「typoがあると正解率が下がるか」を測るのではなく、以下の処理連鎖を同一実験内で定量的に明らかにすることを目的としています。

```
日本語入力誤り → トークン境界・トークン数の変化 → 各層の内部表現の乖離・回復 → 正解候補スコアの変化 → 最終的な正答・誤答
```

修士研究として、再現可能なPython実験パイプライン（CLI駆動・config管理）を構築し、複数の日本語LLMで検証を行います。

---

## フォルダ構成

```
japanese-typo-llm-analysis/
│
├── src/jp_typo_llm/          # メインパッケージ（実験コードすべて）
│   ├── cli.py                #   CLIエントリポイント（jp-typo コマンド）
│   ├── config.py             #   設定読み込み・検証
│   ├── device.py             #   デバイス（MPS/CPU）選択
│   ├── datasets/             #   データセットの読み込み・正規化
│   ├── corruption/           #   日本語typo生成（削除・挿入・置換・転字・漢字誤変換）
│   ├── tokenization/         #   トークンオフセット・アライメント・変動指標
│   ├── models/               #   モデル読み込み・アーキテクチャアダプタ
│   ├── inference/            #   プロンプト構築・選択肢スコアリング
│   ├── representations/      #   隠れ状態抽出・類似度・Logit Lens・Probe
│   ├── evaluation/           #   正解率・頑健性指標の計算
│   ├── analysis/             #   統計分析・表・図の生成
│   ├── storage/              #   Parquet/Safetensors保存・run manifest管理
│   ├── schemas/              #   データレコードの型定義（Pydantic）
│   └── utils/                #   ハッシュ・シード・テキスト処理ユーティリティ
│
├── configs/                   # 実験設定ファイル（YAML）
│   ├── model/                #   モデルごとの設定
│   ├── dataset/              #   データセットごとの設定
│   └── experiment/           #   実験条件の設定
│
├── data/                      # データ格納
│   ├── raw/                  #   ダウンロードした原データ（変更不可）
│   ├── external/             #   外部リソース（JWTD等）
│   ├── interim/              #   変換途中のデータ
│   └── processed/            #   実験入力として確定したデータ
│
├── artifacts/                 # 実験成果物
│   └── runs/                 #   各runのprediction・metrics・manifest
│
├── reports/                   # 論文用の出力
│   ├── figures/              #   図（PNG/PDF/SVG）
│   └── tables/               #   表（CSV/Parquet）
│
├── tests/                     # テスト
│   ├── unit/                 #   ユニットテスト
│   ├── integration/          #   統合テスト（小型モデル使用）
│   └── fixtures/             #   テスト用固定データ
│
├── docs/                      # 設計・研究ドキュメント
│   ├── 01_RESEARCH_CONTEXT.md    # 研究背景・RQ・仮説の詳細
│   ├── 02_ENVIRONMENT_SETUP.md   # 環境構築手順・チェックリスト
│   └── 03_SYSTEM_DESIGN.md       # システム全体設計・パイプライン仕様
│
├── AGENTS.md                  # Coding Agent向けルール・制約
├── pyproject.toml             # パッケージ定義・依存関係
└── uv.lock                   # 依存バージョンのロックファイル
```

---

## 環境・前提条件

| 要素 | 内容 |
|---|---|
| OS | macOS / Apple Silicon |
| Python | 3.12 |
| パッケージ管理 | uv |
| 主デバイス | PyTorch MPS（Apple GPU） |
| 主要ライブラリ | PyTorch 2.13.0 / Transformers 5.14.1 / Datasets 5.0.0 |

## セットアップ

```bash
# uv がインストール済みであること
uv --version

# 依存関係のインストール
uv sync

# 環境確認
uv run jp-typo doctor
```

## 実行方法

```bash
# 環境診断（MPS・パッケージバージョン・ディスク容量等の確認）
uv run jp-typo doctor

# 設定ファイルの検証
uv run jp-typo config validate --config configs/experiment/smoke.yaml

# データセットの確認
uv run jp-typo data inspect --dataset jcommonsenseqa --limit 3

# モデルの確認
uv run jp-typo model inspect --model llm-jp/llm-jp-3.1-1.8b

# スモークテスト（1.8Bモデルで動作確認）
uv run jp-typo smoke --config configs/experiment/smoke.yaml

# typo variantの生成
uv run jp-typo variants generate --config configs/experiment/variants.yaml

# トークナイズ分析
uv run jp-typo tokenize run --config configs/experiment/tokenization.yaml

# ベースライン評価（clean入力）
uv run jp-typo evaluate baseline --config configs/experiment/baseline.yaml

# 頑健性評価（typo入力）
uv run jp-typo evaluate robustness --config configs/experiment/robustness.yaml

# 内部表現の抽出・分析
uv run jp-typo representations extract --config configs/experiment/representation.yaml
uv run jp-typo representations analyze --run-id <run_id>

# レポート生成
uv run jp-typo report build --run-id <run_id>
```

## テスト・品質チェック

```bash
uv run ruff format --check .
uv run ruff check .
uv run mypy src
uv run pytest
```

## 対象モデル

| 役割 | モデル | 用途 |
|---|---|---|
| 開発用 | `llm-jp/llm-jp-3.1-1.8b` | パイプライン実装・テスト用 |
| 主モデル | `llm-jp/llm-jp-4-8b-base` | 日本語中心モデルとしての主分析 |
| 比較モデル | `tokyotech-llm/Llama-3.1-Swallow-8B-v0.5` | Llama系tokenizerを持つ日本語適応モデルとの比較 |

## 対象データセット

| データセット | 用途 |
|---|---|
| JCommonsenseQA | 主実験（日本語5択常識QA） |
| JSQuAD | 文長・読解実験（日本語読解QA） |
| JWTD | 実在誤り分布の参照・合成誤りの妥当性検証 |
| JEMHopQA | 発展実験（マルチホップQA） |

---

## 研究概要

### 研究背景

LLMは入力文をモデル固有のtokenizerによりトークン列へ変換してから処理する。日本語はIME（入力メソッド）を介した入力が一般的であり、英語とは異なる特有の入力誤りが発生する。

- 1文字の脱落や挿入でトークン境界が大きく変化する
- 同音異義語への誤変換（例：「責任」→「席任」）が起こる
- 漢字・ひらがな・カタカナ・全角半角が混在する

こうした入力誤りがLLMの内部でどのように処理され、最終的な回答にどう影響するかは十分に解明されていない。特に、日本語固有の入力誤り・トークナイズ変動・層別内部表現・QA性能を一体的に扱う体系的研究は限定的である。

### リサーチクエスチョン

| # | 問い |
|---|---|
| RQ1 | 日本語入力誤りの種類・誤り率・文長・誤り位置は、LLMのQA正答率と正解候補スコアにどう影響するか |
| RQ2 | 入力誤りが引き起こすトークン数増加・境界変化・誤りspanの細分化は、誤りタイプとtokenizerによりどう異なるか |
| RQ3 | clean入力とtypo入力の内部表現はどの層で最も乖離し、その後どの程度回復するか |
| RQ4 | typoがあっても正答した事例と誤答に転じた事例では、層別表現の回復曲線が異なるか |
| RQ5 | Token Inflation Ratio・Boundary Change Rate等のトークナイズ指標を加えることで、正答率低下をより良く説明できるか |
| RQ6 | 誤り数を固定した場合、長い文脈は意味回復を助けるか。誤り率を固定した場合、長文化で性能が低下するか |
| RQ7 | 日本語独自tokenizerを持つモデルとLlama系tokenizerを持つモデルで、トークナイズ変動と表現回復の関係が異なるか |

### 実験方法

**誤り条件**: 文字削除・挿入・置換・転字・漢字誤変換の各タイプで、誤り率・誤り数を制御してtypo variantを生成する。対照条件として、意味保持・tokenization変化条件や意味変化・token数近似条件も設ける。

**評価パイプライン**:

1. 公開日本語QAデータセットを共通スキーマへ変換
2. clean入力でベースライン正答率を測定
3. 各誤り条件のtypo variantを生成
4. clean/typo双方のトークナイズ指標（Token Inflation Ratio, Boundary Change Rate, Typo-span Fragmentation等）を記録
5. 選択肢の条件付き対数尤度によりQA正答率・スコア変化を評価
6. 層化抽出した300〜500例で全層の隠れ状態を取得し、層別cosine類似度・Recovery Score・Logit Lens・Linear Probeで分析
7. 統計モデル（GEE / cluster-robust regression）およびブートストラップ信頼区間で結果を評価

**再現性の担保**: すべての実験はconfig駆動のCLIで実行され、モデル・データセットのrevision（commit SHA）、seed、パッケージバージョン、デバイス情報がrun manifestに記録される。
