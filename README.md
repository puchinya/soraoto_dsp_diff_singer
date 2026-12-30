# soraoto_dsp_diff_singer

[soraotoDSL](https://github.com/puchinya/soraoto_dsl) 向けに、ブラウザの WebGPU 上で DiffSinger 音源を歌わせる歌声合成プラグイン（`.soraotoplug`）を提供するリポジトリ。

- DiffSinger および OpenUtau の公式製品ではない。
- 歌声モデルやボコーダの重みファイルは同梱しない。利用者が各自の音源（`.zip` / `.ouvb`）とボコーダを規約に従って登録して使用する。
- WebGPU 対応ブラウザを前提とする。WebGPU が利用できない環境ではエラーを返す。
- 関連する要件・統合課題は [puchinya/soraoto_dsl#225](https://github.com/puchinya/soraoto_dsl/issues/225) で管理する。

## 文書

- 案内: [`docs/README.md`](docs/README.md)
- 製品仕様: [`docs/specs/diff-singer-spec.md`](docs/specs/diff-singer-spec.md)
- 実装設計: [`docs/design/diff-singer-design.md`](docs/design/diff-singer-design.md)

## ライセンス

- 本リポジトリのコード: [MIT License](LICENSE)
- 同梱するサードパーティソフトウェア（ONNX Runtime Web ほか）: [THIRD_PARTY_LICENSES.txt](THIRD_PARTY_LICENSES.txt)（`plugin.wasm` の descriptor / `soraoto.archive` にも §24.3 に従い格納）
