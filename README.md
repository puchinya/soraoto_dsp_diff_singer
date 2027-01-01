# soraoto_dsp_diff_singer

[![Release](https://img.shields.io/github/v/release/puchinya/soraoto_dsp_diff_singer)](https://github.com/puchinya/soraoto_dsp_diff_singer/releases/latest)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

[soraotoDSL](https://github.com/puchinya/soraoto_dsl) 向けの歌声合成プラグインです。ブラウザの WebGPU 上で、OpenUtau 形式の DiffSinger 音源を歌わせます。

> [!NOTE]
> DiffSinger および OpenUtau の公式製品ではありません。歌声モデルとボコーダの重みファイルは同梱していません。各自で用意し、それぞれの利用規約に従って使用してください。

## 特長

- **ブラウザ内で合成:** ONNX Runtime Web の WebGPU 推論を使い、外部と通信せずに歌声を合成します。
- **OpenUtau 形式の音源に対応:** DiffSinger v2 形式の音源（`.zip` / `.ouvb`）と外部ボコーダ（`.zip` / `.oudep` / `.onnx`）を読み込めます。
- **多言語の歌詞:** 日本語のかな・ローマ字に加え、音源に含まれる多言語辞書を使って音素化します。
- **表情の調整:** 声質、発声の速さ、息成分、声の張り、声域のシフト、2 話者のブレンドなどを調整できます。
- **音素タイミングの編集:** 音素ごとに発音位置を調整できます。

## 動作環境

- WebGPU に対応したブラウザ（CPU 推論への切り替えはなく、WebGPU を利用できない場合はエラーになります）
- OpenUtau DiffSinger v2 形式の音源
- 音源にボコーダが同梱されていない場合は、対応する NSF-HiFiGAN などのボコーダ

## 使い方

1. プラグインの画面の「音源を追加」で音源を選びます。すでに音源があるときは「音源を選ぶ」を押します。
2. 音源にボコーダが同梱されていない場合は、「外部ボコーダ」の枠にボコーダを追加して選択します。
3. トラックに歌詞（`Vocal.lyrics { ... }`）を書いて再生します。

```soraoto
track Vocal {
  sound: DiffSinger {
    level: 1.0
    gender: 0.0
    steps: 20
  }
  performance: vocal { language: "ja-JP" }
}
```

すべてのパラメータと範囲は[製品仕様の「パラメータ」](docs/specs/diff-singer-spec.md#4-パラメータ)を参照してください。

ビルド済みの `diff-singer.soraotoplug` は [Releases](https://github.com/puchinya/soraoto_dsp_diff_singer/releases) で配布しています。

## 開発

### 必要なもの

- [Rust](https://rustup.rs/)（ツールチェーンは [`rust-toolchain.toml`](rust-toolchain.toml) で固定）
- TypeScript を直接実行できる [Node.js](https://nodejs.org/)（v26.7.0 で確認）と npm
- Python 3（ABI 検査に使用）
- 隣のディレクトリに置いた `soraoto_dsl`（Rust クレートと検査ツールを相対パスで参照）

### ビルド

```bash
git clone https://github.com/puchinya/soraoto_dsl.git
git clone https://github.com/puchinya/soraoto_dsp_diff_singer.git
cd soraoto_dsp_diff_singer
npm ci --prefix renderer
node scripts/build.ts
```

`dist/diff-singer.soraotoplug` が生成されます。

### テスト

```bash
# Rust の単体テスト
cargo test

# 合成器の型チェックと単体テスト
npm run typecheck --prefix renderer
npm test --prefix renderer

# Plugin ABI 1.0 の検査（ビルド後に実行。動的検査には wasmtime が必要）
pip install wasmtime
python3 ../soraoto_dsl/tools/soraoto-abi/soraoto_abi_check.py dist/diff-singer.soraotoplug

# WebGPU のブラウザ試験（ビルド後に実行。Playwright の Chromium が必要）
(cd renderer && npx playwright install chromium)
npm run test:screen --prefix renderer
npm run test:guide --prefix renderer
npm run test:webgpu --prefix renderer
```

### ディレクトリ構成

| パス | 内容 |
|---|---|
| [`src/`](src/) | プラグイン本体（Rust、`plugin.wasm`） |
| [`renderer/`](renderer/) | WebGPU で動く合成器（TypeScript） |
| [`archive/`](archive/) | プラグインに同梱する画面定義と使い方 |
| [`scripts/`](scripts/) | ビルドと音源検査のスクリプト |
| [`tests/`](tests/) | ブラウザ試験 |
| [`docs/`](docs/) | 仕様と設計 |

## ドキュメント

- [文書の案内](docs/README.md)
- [製品仕様](docs/specs/diff-singer-spec.md)
- [実装設計](docs/design/diff-singer-design.md)
- [OpenUtau との互換性](docs/design/openutau-compatibility.md)

## コントリビューション

不具合の報告や提案は [Issues](https://github.com/puchinya/soraoto_dsp_diff_singer/issues) へお寄せください。プルリクエストを送る前に、上記のテストを実行してください。音源やボコーダの重みファイルはコミットしないでください。

## ライセンス

本リポジトリのコードは [MIT License](LICENSE) で公開しています。同梱するサードパーティソフトウェア（ONNX Runtime Web など）のライセンスは [THIRD_PARTY_LICENSES.txt](THIRD_PARTY_LICENSES.txt) を参照してください。
