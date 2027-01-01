# DiffSinger プラグイン設計

- 仕様: [`../specs/diff-singer-spec.md`](../specs/diff-singer-spec.md)
- 関連 Issue: [puchinya/soraoto_dsl#225](https://github.com/puchinya/soraoto_dsl/issues/225)
- 状態: 承認済み方針に基づく初版設計

この文書は、DiffSinger プラグインを実現するための内部構造・技術選定・処理手順（HOW）を記録する。

---

## 1. 全体構成とモジュール責務

```text
soraoto_dsp_diff_singer/
├── Cargo.toml                  plugin.wasm (no_std, cdylib, PIC, simd128, shared-memory)
├── rust-toolchain.toml         nightly-2026-12-20 (soraoto_dsl と同一固定)
├── build.rs                    soraoto-plugin-build で descriptor / archive を埋め込み
├── descriptor.json             PluginDescriptorV1
├── archive/
│   ├── ui/main.soraotoui       専用 GUI
│   └── docs/guide.md           人と AI 向けの使い方 (§70.12)
├── src/
│   ├── lib.rs                  Plugin 実装 (processor / editor)
│   ├── state.rs                song ステートの CBOR 読み書き・検査
│   ├── archive.rs              asset_read による ZIP の部分読み込みと展開
│   ├── yaml.rs                 音源の YAML から必要な値だけを読む
│   ├── voicebank.rs            音源とボコーダの検査（話者・色・ボコーダの有無）
│   └── screen.rs               状態の表示（canvas）と文言
├── renderer/
│   ├── package.json            onnxruntime-web / esbuild / vitest / @playwright/test
│   └── src/
│       ├── main.ts             §31.16 エントリ (create)
│       ├── renderer.ts         render・音源の切り替え・デバイスロストからの復帰
│       ├── webgpu.ts           WebGPU 検査 + ORT WebGPU EP 初期化・デバイスロストの検出
│       ├── zip.ts              Blob ベースのオンデマンド ZIP 展開
│       ├── voicebank.ts        dsconfig.yaml / character.yaml / 話者・辞書読み込み
│       ├── phonemizer/
│       │   ├── index.ts        言語判定・音素化エントリ
│       │   ├── dictionary.ts   dsdict-*.yaml / dictionary.txt パーサ
│       │   └── ja.ts           日本語かな・ローマ字・メリスマ・AP/SP 処理
│       ├── pipeline/
│       │   ├── sessions.ts     モデルの読み込みと保持・モデルの結果の再利用
│       │   ├── synth.ts        各モデルの推論・進捗・キャンセル
│       │   ├── timing.ts       音素の時間割り当て + phoneme_offsets 適用 + phonemes 生成
│       │   ├── curves.ts       ピッチとパラメータの曲線・音量
│       │   └── speakers.ts     話者埋め込み
│       ├── onnx-noise.ts       ONNX の乱数ノードを入力に置き換える
│       ├── rng.ts              決定的 PRNG
│       └── resample.ts         Windowed-Sinc リサンプラ
├── scripts/
│   └── build.ts                plugin.wasm + renderer/main.js + ort.wasm → dist/diff-singer.soraotoplug
└── tests/
    ├── e2e/                    Playwright WebGPU ブラウザ試験
    └── openutau/               OpenUtau との比較（手順と結果は openutau-compatibility.md）
```

---

## 2. `plugin.wasm`（Rust `no_std`）の設計

### 2.1 `processor` の軽量化
- 音声合成自体は Dedicated Worker 側の `/renderer/main.js` が担い、共有メモリ経由で `rendered` 入力バス（ID `3`）へ届く。
- `plugin.wasm` の `process()` は `rendered` 入力バスを読み、`level` パラメータ（線形補間）を乗算して `main` 出力バス（ID `2`）へ書くだけにする。
- オーディオ計算中は一切の確保・ファイルアクセス・待機を行わず、`can_sleep()` は常に `true` を返す。

### 2.2 `editor` による音源の検査（`archive.rs`、`yaml.rs`、`voicebank.rs`）
- 音源は数百 MiB あるため、全体を読まない。`host::Asset` の `read(offset, buf)` で、次の部分だけを読む。
  1. ファイル末尾から 4 KiB ずつさかのぼり、EOCD を探す（コメントの上限 65,535 バイトまで）。
  2. Central Directory を 4 KiB ずつ走査する。すべてのファイルが 1 つのフォルダにあれば、それを除いたパスで探す。
  3. 設定ファイル（`dsconfig.yaml`、`character.yaml`、`vocoder.yaml`）だけを 16 KiB の領域へ読む。Deflate は `miniz_oxide`（確保なし）で展開する。
- パスの探し方、話者の照合、ボコーダの有無は、合成器の `zip.ts` と `voicebank.ts` の規則に合わせる。片方を変えたら、もう片方も直す。一致は `tests/e2e/screen.ts` で、同じ音源を両方に読ませて確かめる。画面の警告は、合成のエラーを先に知らせるものだからである。
- 読めない、または 16 KiB を超える設定ファイルは「分からない」とし、警告にしない。1 MiB を超える Central Directory（約 1 万ファイル）も、探すたびに全体を読むため、調べない。UTF-8 でないバイトは、合成器と同じく U+FFFD として読む。
- `editor` のスタックは 128 KiB である。大きな領域は検査の関数に 1 つだけ置き、CD の走査と展開は 4 KiB ずつ行う。
- 検査は、`SET_STATE` が成功したときと、コマンドで選んだときに、曲が使うファイルだけに行う。`SET_FILE` は場所を覚えるだけとし、`SET_STATE` が失敗しても、表示と曲が食い違わないようにする。同じ内容は読み直さない。ただし「分からない」だったものは、一時的な失敗かもしれないので、次にもう一度調べる。`processor` では行わない。

### 2.3 動的な選択と状態の表示
- 画面の値の部品はパラメータだけを扱う（§69.9）。ステートの音源や話者の名前は、`canvas` の描画で示す。
- 選択は、コマンドと `show_menu` アクション（§70.8）で行う。Host から返る `menu` イベントで `song` ステートを更新し、`state_changed` を通知する。
- 表示の言語と色は、`canvas` の `open` と `resize` で受け取る。Host は、曲の側で値が変わったときにも `resize` を送るので、そこで描き直す。
- Plugin は文字の幅を測れない。長い名前は、幅を見積もって「…」で切る。切る前の全体は、読み上げ用の `regions` の `label` に書く。

---

## 3. WebGPU 推論ランタイム設計（`onnxruntime-web`）

### 3.1 選定理由
- OpenUtau DiffSinger 音源は、コミュニティ製を含め多様なニューラルネットワーク構成（WaveNet / ConvNeXt / LynxNet / Shallow Diffusion / Rectified Flow / NSF-HiFiGAN / PcNSF-HiFiGAN）の ONNX ファイルとして配布されている。
- `onnxruntime-web` の WebGPU Execution Provider（JSEP）を使うことで、既存 `.onnx` 音源を変換なしでそのまま実行できる。

### 3.2 §31.16 制約（単一 ES モジュール・通信禁止・Blob Worker）への適合
- `engine/host/renderer.worker.ts` は `/renderer/main.js` を Blob URL として `import()` する。
- 通常の `onnxruntime-web` は外部 `.mjs` の動的 `import()` と `.wasm` の `fetch()` を行うため、以下の構成で完全にパッケージ内完結させる：
  1. `esbuild` で `onnxruntime-web/webgpu` の JS 本体と JSEP JS グルーを `/renderer/main.js` へ単一バンドルする。
  2. `ort-wasm-simd-threaded.jsep.wasm` を `.soraotoplug` 内の `/renderer/ort-wasm-simd-threaded.jsep.wasm` に Deflate 圧縮で同梱する（圧縮後約 7–9 MiB）。
  3. 起動時に `host.read("renderer/ort-wasm-simd-threaded.jsep.wasm")` でバイト列を取得し、`ort.env.wasm.wasmBinary` へ直接渡す。
  4. `ort.env.wasm.numThreads = 1`、`ort.env.wasm.proxy = false` とし、Blob Worker 内部からの不要なサブ Worker 生成を抑止する。
  5. 実行プロバイダは `executionProviders: ["webgpu"]` を指定する。

### 3.3 WebGPU 必須チェック
- `create(host)` 起動時に `navigator.gpu` の存在と `await navigator.gpu.requestAdapter()` を検査する。
- いずれかが利用不可の場合は即座に例外を投げ、Web Player の合成エラー表示へ理由を伝える（CPU フォールバックは行わない）。

### 3.4 セッションキャッシュとメモリ管理
- `InferenceSession` は、最後に使った音源とボコーダの組の分だけを `SessionStore`（`pipeline/sessions.ts`）に持つ。モデルを 1 つ読むたびに加えるので、読み込み中に要求が取り消されても、次の要求は残りのモデルだけを読む。
- 音源が切り替わったときは、読み込みの途中だったものも含め、古いセッションをすべて `release()` してから新しいセッションを構築し、GPU VRAM の枯渇を防ぐ。
- デバイスが失われたら（`device.lost`）、次の要求ですべてのセッションを解放し、読み直す。ONNX Runtime は、セッションが 1 つでも残っている間は失われたデバイスを使い続け、すべて解放すると新しいデバイスを取る。デバイスを取る前に §3.3 の検査を行う。
- ONNX Runtime は、デバイスを取れなかった後と、セッションを作る途中で例外が起きた後（GPU プロセスの異常終了、メモリの不足など）は、二度とセッションを作れない（エラーを返し続けるか、Worker ごと止まる）。中からは直せないため、デバイスを取るときと、モデルを読めなかったときに、最小のモデルでセッションを作ってみて、それも失敗したら Worker を例外で終わらせる。ホストは Worker を 1 度だけ作り直し、同じフレーズをもう一度頼む（§31.16）。

### 3.5 モデルの結果の再利用
- モデルの出力を、`seed`、モデル、全入力（名前、型、形、値）の SHA-256 をキーにして `ResultCache` に持つ。入力が同じモデルは実行しない。`breathiness` だけを変えたときは、音素長、ピッチ、バリアンスの結果を使い、音響モデルから先だけを実行する。
- 出力の合計は 64 MiB（歌声で約 5 分）までとし、最後に使ってから最も長いものから捨てる。音源の切り替えとデバイスロストでは、すべて捨てる。
- 出力は CPU 側のメモリにある。使う側は書き換えてはならない。

---

## 4. DiffSinger 合成パイプラインの詳細

### 4.1 音源アーカイブ読み込み（`zip.ts` / `voicebank.ts`）
- `host.file("voicebanks", state.voicebank)` から `Blob` を受け取る。
- `Blob.slice()` で EOCD と Central Directory だけを読み込み、各エントリ（`.yaml`, `.txt`, `.json`, `.onnx`, `.emb`）は必要時にのみ `slice()` ＋ `DecompressionStream("deflate-raw")` で展開する。
- ルート直下に単一フォルダのみがある ZIP（例: `MySinger/dsconfig.yaml`）は自動的にプレフィックスを剥がして正規化する。
- 音素表と話者はモデルごとに持つ（`LoadedVoicebank.vocabs` / `speakers`）。音素列はトークン名のまま運び、各モデルへ渡す直前に `encodeTokens` でそのモデルの ID へ変換する。話者埋め込みは `pipeline/speakers.ts` で、モデルごとに選ぶ。

### 4.2 日本語音素化（`phonemizer/ja.ts`）
1. 歌詞の読み文字列を Unicode NFC 正規化し、カタカナ→ひらがな統一および小書き文字（`きゃ`、`しゅ`、`ふぁ` 等）の結合を行う。
2. 音源の日本語の辞書（なければ言語名の付かない辞書）を参照し、最長一致で音素列へ変換する。
3. 辞書にない場合は、直接入力した音素か、標準的な日本語 CV/VCV 音素分解（ローマ字変換経由）へフォールバックし、音源の `phonemes.json` / `phonemes.txt` に存在するトークンへマッピングする。読めない部分があれば `null` を返し、その音符を無音にする。
4. 音符間の休符には `SP`、ブレス指定やフレーズ先頭・末尾の吸気には `AP`（音源辞書に存在する場合）を挿入する。
5. 単語の音符への割り当て（`+`、`+~`、`+*`、`ー`、メリスマ）は、言語によらず `phonemizer/index.ts` の `phonemizeNotes` で行う（製品仕様 §6.2）。伸ばすだけの音符は音素の一覧が空になり、`resolveTiming` は前の音符の最後の音素をその終わりまで伸ばす。

### 4.3 推論ステージとフレーム座標
- `dsconfig.yaml` の `sample_rate`（通常 44,100 Hz）と `hop_size`（通常 512）からフレームレート `frame_hz = sample_rate / hop_size` を定める。ボコーダの設定が違えば、読み込み時にエラーにする（製品仕様 §6.1）。
- 各ステージの入出力テンソル名は、OpenUtau DiffSinger v2 の標準仕様と各モデルの `session.inputNames` / `session.outputNames` イントロスペクションを組み合わせて動的に適応する：
  1. **Linguistic + Duration (`linguistic.onnx` + `dur.onnx`)**
     - 入力: `tokens`, `word_div`, `word_dur`, `languages`（多言語モデル時）, `spk_embed`（マルチ話者時）
     - 出力: `ph_dur`（フレーム） → `alignPredictedDurations` で語ごとの時間に比例配分し（製品仕様 §6.2）、既定の音素境界 (`base_start`, `base_end`) を算出。
     - ここで `request.notes[].phonemes` の `offset`（サンプル単位）を適用し、順序保持・最小 1 サンプル長・先行子音の `lead` を確定し、調整後 `ph_dur` を次段へ渡す。
  2. **Pitch (`pitch.onnx`)**
     - 入力: `encoder_out` / `ph_dur` / `note_midi` / `note_rest` / `note_dur` / `pitch` / `expr` / `retake` / `steps`
     - 出力: `f0_pred`（フレーム単位の絶対 MIDI 音高）
     - `note.curves` の `expression: 1`（半音相対ピッチベンド）をフレーム単位へ補間し、`f0` に加算反映する。モデルの `pitch` 入力には `60` を渡し、ベンドを含めない。
  3. **Variance (`variance.onnx`, 任意)**
     - 入力: `encoder_out` / `ph_dur` / `pitch` / `retake` / `steps` / 各既定カーブ
     - 出力: `energy_pred`, `breathiness_pred`, `voicing_pred`, `tension_pred` 等
     - `request.parameters`（`control_hz = 100`）のオフセットをフレームレートへ線形補間して加算し、音源の有効範囲へクリップする。
  4. **Acoustic (`acoustic.onnx`)**
     - 入力: `tokens`, `durations`（フレーム数）, `f0`（Hz）, `gender`, `velocity`, バリアンス埋め込み, `spk_embed`, `steps` / `speedup`, `depth`
     - 出力: `mel` (`[1, T, num_mel_bins]`)
  5. **Vocoder (`vocoder.onnx`) → リサンプル**
     - 入力: `mel`, `f0`
     - 出力: `waveform` (`[1, N]`, `vocoder_sr`)
     - `vocoder_sr !== request.sample_rate` の場合、Windowed-Sinc（Blackman-Harris 窓）リサンプラで `request.sample_rate` へ変換し（係数は、44.1 → 48 kHz なら 160 通りを最初に計算して使い回す）、`Float32Array` 1 チャンネルと `lead`・`phonemes` を返す。

### 4.4 拡散ノイズの決定性対策（`rng.ts`）
- 種なしの `RandomNormalLike` などは、実行の順序と ONNX Runtime の起動で値が変わる。`seed` 属性を付けても、2 回目の推論では続きの乱数になる。実音源（CHiAKi v1.8.3）では、音高、バリアンス、音響、ボコーダの 4 モデルがこれを使う。
- `onnx-noise.ts` は、モデルのバイト列の中の乱数ノードを、標準の ONNX の演算に置き換える。1 次元の入力 `soraoto_noise`（標準正規乱数 1,048,573 個。素数）から値を取り、元の形、平均、幅、型にする。一様乱数は誤差関数で作り、上限には達しない。重みは写すだけで、連結は最後に 1 回だけ行う。
- 必要な数は、モデルを実行するまで分からない（CHiAKi のボコーダは 1 サンプルに 9 個使う）。そのため、数を合わせず、値の位置を計算で決める。最後の次元を列、残りを行とし、`行 × 648055 + 列`（素数での剰余）の値を取る。行の間隔は、素数の黄金比の点にする。1 つの列で同じ値に戻るのは 1,048,573 行（44.1 kHz のサンプルで約 24 秒）の後で、テンソルの大きさを変えても、同じ行と列は同じ値になる。
- 乱数ノードごと、`Loop` の回ごとに、取り始める位置をずらす。
- 乱数は、`seed` とモデルのパス（外部ボコーダは空文字列）から種を作り（`rng.ts`）、モデルごとに最後の種のものを持つ。
- 音響モデルが `noise` を入力に持つ場合も、同じ種から作る。

---

## 5. `soraoto_dsl` との統合設計

### 5.1 信頼境界とオンデマンド取得
- §31.16 により、`renderer` を持つ `.soraotoplug` は `soraoto_dsl` の `catalog.json` に SHA-256 を記載した標準プラグインとしてのみ実行できる。
- `diff-singer.soraotoplug` は約 8–10 MiB になるため、`soraoto_dsl` 側では以下を行う：
  - `CatalogEntry.file` に `lazy?: true`（任意）を導入し、`Plugins.stock()` および `sw.ts` の初回プリキャッシュ対象から外す。
  - 曲が `DiffSinger` を使用した初回のみ `Plugins.standard("diff-singer")` が `.soraotoplug` をダウンロードし、SHA-256 検証後に IndexedDB の `bodies` へキャッシュする。
- 開発時は `../soraoto_dsp_diff_singer/dist/diff-singer.soraotoplug`（または環境変数指定）を `soraoto_dsl/engine/build.ts` が取り込み、`catalog.json` と `web-player` の配信パス（`wasm/plugins/dsp/diff-singer/plugin.soraotoplug`）へ配置する。リリース時は `soraoto_dsp_diff_singer` の Release 成果物を SHA-256 固定で取り込む。

### 5.2 クレート依存
- 開発時は `Cargo.toml` で `../soraoto_dsl/engine/crates/soraoto-plugin-{abi,sdk,build}` および `soraoto-dsp` をパス参照する。
- 将来の単独 CI 用に、Git URL 依存とローカル `.cargo/config.toml` の `[patch]` へ切り替え可能な構造を保つ。

---

## 6. 検証計画

| 層 | ツール / 場所 | 検証内容 |
|---|---|---|
| Rust 単体 | `cargo test` (`soraoto-plugin-sdk/testing`) | ステート往復、不正ステート拒否、ZIP メタデータ検査、コマンド・メニュー動作、`rendered` バス＋`level` 処理 |
| ABI 適合 | `../soraoto_dsl/tools/soraoto-abi/soraoto_abi_check.py` | 静的検査＋`wasmtime` 動的検査（`dylink.0`, `simd128`, `shared-memory`, 非可変静的領域, ライフサイクル） |
| GUI 検査 | `npm run test:screen`（`tests/e2e/screen.ts`） | `readScreen` による画面の検査、日英の文言、全パラメータの有無。Host の `EditorInstance` で `plugin.wasm` を動かし、圧縮された音源の検査、描画、メニュー、ステートの引き継ぎを確かめる。`VOICEBANK_PATH` で実音源も調べる |
| ガイド検査 | `npm run test:guide`（`tests/e2e/guide.ts`） | `archive/docs/guide.md` の表が記述子のパラメータ、範囲、ステート、コマンドと、エラーの文とボタンの名前が合成器と画面のものと一致し、記述例が soraoto のコンパイラで誤りなく通ること。Web プレイヤーの AI 用ツールで、`dist/plugin.wasm` のガイドを最後まで読め、ガイドの手順どおりに音源とボコーダを選べること |
| Renderer 単体 | `vitest` | ZIP オンデマンド展開、日本語音素化、メリスマ、`phoneme_offsets` 制約、曲線リサンプル、Sinc リサンプラ、モデルの結果の再利用と上限、取り消し後の再開、デバイスロスト、WebGPU 非対応エラー |
| WebGPU E2E | Playwright (Chromium WebGPU 有効) | Blob URL Dedicated Worker＋COOP/COEP＋通信遮断下で `onnxruntime-web` WebGPU EP が実 ONNX モデルを推論し有限 PCM と `phonemes` を返すこと。GPU デバイスを破棄した後と、読み込みを取り消した後の要求が成功すること。ホストの実装の上で、読み込み中と推論中に GPU プロセスを落とした後と、読み込み中にメモリの確保が失敗した後の要求が成功すること |
