# DiffSinger プラグイン仕様

**状態:** 規範  
**上位仕様:** `soraoto_dsl` の `docs/specs/soraotoDSL/`（§22 パッケージ、§24 descriptor、§31.16 合成器、§39.7 歌、§69–70 専用 GUI・ステート・ファイル枠）

この文書は、`soraoto_dsp_diff_singer` が提供する DiffSinger プラグインの外から観察できる動作と公開の契約（WHAT）を定める。共通の soraotoDSL と Plugin ABI 1.0 の意味は再定義しない。

---

## 1. 識別とパッケージ

| 項目 | 値 |
|---|---|
| Plugin ID | `net.puchinya.soraoto.diff-singer` |
| 表示名 | `DiffSinger` |
| 種類 (`kinds`) | `["instrument"]` |
| パッケージ形式 | `.soraotoplug`（§22.1 ZIP コンテナ） |
| 必須エントリ | `/plugin.wasm`、`/renderer/main.js`、推論ランタイムの `/renderer/*.wasm` |
| 同梱アーカイブ (`soraoto.archive`) | `/ui/main.soraotoui`、`/docs/guide.md`、ライセンス全文 |
| モデル重みの同梱 | なし（音声モデルおよびボコーダは利用者がファイルの枠へ登録する） |

- `plugin.wasm` は Plugin ABI 1.0（位置独立、`dylink.0`、`simd128`、`shared-memory`、`no_std`）に適合しなければならない。
- `/renderer/main.js` は外部 `import` を持たない単一の ES モジュールとし、外部ネットワークと通信してはならない（§31.16）。

---

## 2. 動作環境と WebGPU の要件

- 合成器は **WebGPU（`navigator.gpu` および有効な GPU アダプタ/デバイス）** を必須とする。
- WebGPU が利用できない環境、または GPU アダプタ／デバイスの取得に失敗した環境では、CPU 推論へ暗黙に切り替えず、理由を含むエラーを返してそのフレーズの合成を失敗させなければならない。
- デバイスのロスト（`device.lost`）が発生した場合は、合成中のフレーズを、理由を含むエラーで失敗させ、次の要求で GPU とモデルを初期化し直す。WebGPU が使えなければ、理由を含むエラーを返す。推論エンジンが壊れてモデルを読めなくなったら、理由を付けて合成器を異常終了させ、ホストに作り直させる（§31.16）。フレーズの間に失われたときは、次の要求で初期化し直し、どのフレーズも失敗させない。

---

## 3. 入出力バスと合成器宣言

### 3.1 音声・イベントバス

| バス ID | 名前 | 向き | 役割 / 方言 | 配置 |
|---|---|---|---|---|
| 1 | `Notes` | input (event) | `soraoto-vocal-v1` | 1 チャンネル |
| 2 | `Main Out` | output (audio) | `main` | ステレオ (`L`, `R`) |
| 3 | `Voice` | input (audio) | `rendered` | ステレオ (`L`, `R`) |

### 3.2 `RendererDescriptorV1`（§31.16）

| フィールド | 値 |
|---|---|
| `bus_id` | `3` |
| `parameters` | 合成器が参照するパラメータ ID の一覧（§4 の合成器パラメータ） |
| `control_hz` | `100` |
| `timeout_ms` | `120000` |
| `timeline` | `none`（曲のテンポ、拍子、位置を使わない） |
| `phonemes` | `true` |

---

## 4. パラメータ

リアルタイム処理（`plugin.wasm`）で即時反映されるパラメータと、合成器（`/renderer/main.js`）でフレーズ再合成に使うパラメータを明確に分ける。

| ID | `path` | 型 | 範囲 | 既定値 | 補間 / オートメーション | 適用先 | 効果 |
|---|---|---|---|---|---|---|---|
| 1 | `level` | `float` | `0.0..2.0` | `1.0` | `linear` / `sample_accurate` | `plugin.wasm` | 出力ゲイン。変更しても再合成を起こさない |
| 2 | `gender` | `float` | `-1.0..1.0` | `0.0` | `linear` / `sample_accurate` | 合成器 | 声質・フォルマントのシフト量。正で低く太い声、負で高く明るい声（OpenUtau `GENC` の 1/100） |
| 3 | `velocity` | `float` | `0.5..2.0` | `1.0` | `linear` / `sample_accurate` | 合成器 | 音響モデルに渡す発声の速さの倍率（OpenUtau `VELC` 相当。`1.0` が元の速さ）。音素の長さは変えない。`use_speed_embed` に対応する音源だけで効く |
| 4 | `breathiness` | `float` | `-1.0..1.0` | `0.0` | `linear` / `sample_accurate` | 合成器 | 息成分のオフセット（音源が対応する場合） |
| 5 | `tension` | `float` | `-1.0..1.0` | `0.0` | `linear` / `sample_accurate` | 合成器 | 声の張りのオフセット（音源が対応する場合） |
| 6 | `energy` | `float` | `-1.0..1.0` | `0.0` | `linear` / `sample_accurate` | 合成器 | 声量ダイナミクスのオフセット（音源が対応する場合） |
| 7 | `voicing` | `float` | `-1.0..1.0` | `0.0` | `linear` / `sample_accurate` | 合成器 | 有声度のオフセット（音源が対応する場合） |
| 8 | `steps` | `int` | `1..100` | `20` | `step` / `none` | 合成器 | 音響モデルの拡散（またはフロー）推論のステップ数 |
| 9 | `depth` | `float` | `0.0..1.0` | `1.0` | `step` / `none` | 合成器 | Shallow Diffusion の深さ。音源の `max_depth`（省略時は `0`）を上限とし、超える値は上限にする。`use_variable_depth`（または `use_shallow_diffusion`）が偽の音源では常に `1.0` |
| 10 | `language` | `enum` | `auto`, `ja`, `en`, `zh`, `ko`, `es`, `fr`, `de`, `it`, `pt`, `ru`, `ar`, `th`, `vi` | `auto` | `step` / `none` | 合成器 | 歌詞の音素化に使う言語（`auto` は歌詞の `language` タグ・文字種・音源辞書から自動判定） |
| 11 | `pitch_steps` | `int` | `1..100` | `10` | `step` / `none` | 合成器 | ピッチ予測モデルの推論ステップ数（OpenUtau 既定 `10`） |
| 12 | `variance_steps` | `int` | `1..100` | `20` | `step` / `none` | 合成器 | バリアンス予測モデルの推論ステップ数（OpenUtau 既定 `20`） |
| 13 | `pitch_expr` | `float` | `0.0..1.0` | `1.0` | `linear` / `sample_accurate` | 合成器 | ピッチ予測の表現強度（OpenUtau `PEXP` 相当） |
| 14 | `tone_shift` | `float` (`semitone`) | `-12.0..12.0` | `0.0` | `linear` / `sample_accurate` | 合成器 | ボコーダ音高を変えずに音響・バリアンス側の声域を半音シフト（OpenUtau `toneShift` 相当） |
| 15 | `speaker_mix` | `float` | `0.0..1.0` | `0.0` | `linear` / `sample_accurate` | 合成器 | `speaker` から `speaker_b` へのフレーム単位の話者ブレンド比率 |

- 音源の `dsconfig.yaml` が対応していないバリアンス項目（例: `use_breathiness_embed` が偽の場合の `breathiness`）のパラメータ値は無視し、エラーにしない。

---

## 5. ファイルの枠と曲のステート

### 5.1 `file_slots`（§70.6）

| `id` | 拡張子 | `max_count` | `max_bytes` | `required` | 用途 |
|---|---|---|---|---|---|
| `voicebanks` | `zip`, `ouvb` | `16` | `1073741824` (1 GiB) | `true` | OpenUtau 形式の DiffSinger 音源アーカイブ |
| `vocoders` | `zip`, `oudep`, `onnx` | `8` | `536870912` (512 MiB) | `false` | 外部ボコーダ（音源非同梱時、または明示的な差し替え用） |

### 5.2 `song` ステート（§70.5）

`state_targets` は `["song"]` とする。`state_schema.song` は以下のキーを定義する。

| キー | 型 | 必須 | 説明 |
|---|---|---|---|
| `voicebank` | `file` | 任意 | `voicebanks` 枠から選んだ音源ファイル名 |
| `vocoder` | `file` | 任意 | `vocoders` 枠から選んだ外部ボコーダファイル名。未指定なら音源同梱ボコーダを使用 |
| `speaker` | `string` | 任意 | マルチ話者音源の主話者名。未指定なら音源の既定話者を使用（§6.1） |
| `speaker_b` | `string` | 任意 | `speaker_mix` でブレンドする副話者名。未指定ならブレンドしない |
| `seed` | `int` (`0..2147483647`) | 任意 | モデルの乱数の種（既定 `0`）。変えると、発音のタイミングと音符を変えずに、歌い方と声の細部が変わる |

- `voicebank` が未指定のまま合成要求を受けた場合、合成器は音源が未選択である旨の明確なエラーを返す。
- 音源にボコーダが同梱されておらず、`vocoder` も未指定の場合、合成器はボコーダが必要である旨の明確なエラーを返す。
- 未知のキーまたは型違反を含む `song` ステートは `CHECK_STATE` で問題箇所を報告し、`SET_STATE` で `SORAOTO_E_INVALID_ARGUMENT` を返す。

### 5.3 コマンド（§70.2, §70.8）

| コマンド ID | 引数 | 戻り値 | 説明 |
|---|---|---|---|
| `choose_voicebank` | `voicebanks: files` | `none` | 枠の音源一覧を検査し、1 件なら選択、複数なら `show_menu` で選択メニューを表示する |
| `choose_speaker` | `voicebanks: files` | `none` | 選択中の音源に含まれる話者一覧を検査し、`show_menu` で話者選択メニューを表示する |
| `choose_vocoder` | `vocoders: files` | `none` | 枠のボコーダ一覧（および「音源同梱を使用」）を `show_menu` で表示して選択する |
| `inspect_voicebank` | `voicebanks: files` | `choices` | 登録済み音源のメタデータ（表示名、対応モデル、話者数など）を返す |
| `choose_speaker_b` | `voicebanks: files` | `none` | `speaker_mix` でブレンドする副話者（および「なし」）を `show_menu` で選択する |

---

## 6. 対応する DiffSinger 音源形式と合成仕様

### 6.1 音源形式（OpenUtau DiffSinger v2 / 日本語および多言語）

アーカイブ（`.zip` / `.ouvb`）内のルートまたは単一トップレベルディレクトリ配下に以下を持つ音源を対象とする。

- 必須:
  - 音響設定 `dsconfig.yaml`（および `character.yaml` / `character.txt` のいずれか）
  - 音響モデル `acoustic.onnx`（または `dsconfig.yaml` の `acoustic` 指定パス）
  - 音素辞書 `dsdict-*.yaml` / `dictionary.txt` / `phonemes.json` / `phonemes.txt`
- 任意（v2 モジュール構成）:
  - 言語エンコーダ・継続長モデル: `dsdur/linguistic.onnx`、`dsdur/dur.onnx`（または `dsconfig.yaml` 指定）
  - 音高予測モデル: `dspitch/pitch.onnx`（および `dspitch/dsconfig.yaml`）
  - バリアンス予測モデル: `dsvariance/variance.onnx`（および `dsvariance/dsconfig.yaml`）
  - 同梱ボコーダ: `dsvocoder/*.onnx` + `vocoder.yaml`（または `vocoder` 指定パス）
  - 話者埋め込み: `dsconfig.yaml` の `speakers` と、それが指す `*.emb`

音源の読み方は OpenUtau に合わせる。

- **音素と言語の ID:** 音響・`dsdur`・`dspitch`・`dsvariance` は、それぞれの `dsconfig.yaml` が指す音素表と `languages.json` を使う。自分の表がないモデルは音響モデルの表を使う。自分の言語エンコーダがなく、別のモデルのものを代わりに使うモデルは、そのモデルの表を使う。`phonemes.txt` の ID は行番号とし、空行も数える。言語の接頭辞（`ja/` など）がない音素の言語 ID は `0` とする。
- **辞書:** 言語ごとに 1 つだけ使う。`dsdur/dsdict-<lang>.yaml` があればそれを、なければ `dsdur/dsdict.yaml` を使い、複数の辞書を混ぜない。言語タグのない歌詞（`und` を含む）は、文字種から言語が決まらず、日本語の辞書になくて `dsdict.yaml` にあれば、`dsdict.yaml` を使う。広東語（`yue`）の辞書は `dsdict-zh-yue.yaml` とする。フランス語は `dsdict-fr-millefeuille.yaml`、ドイツ語は `dsdict-de-marzipan.yaml` も、`dsdict-fr.yaml` と `dsdict-de.yaml` がなければ使う。そのほかの名前（`dsdict-en-tgm.yaml` など）の辞書は使わない。`symbols` で宣言していない音素は、項目から除く。`dsdur` に辞書がない音源では、ほかの場所の辞書と `dictionary*.txt` も同じ順で探す。
- **音素の種別:** 辞書の `symbols` の `type` が `vowel` なら母音、`semivowel` と `liquid` ならグライド、それ以外は子音とする。`SP` と `AP` は、辞書の宣言によらず母音とする。`symbols` で宣言していない音素には、内蔵の日本語の種別を使う。
- **`mel_base`:** `dsconfig.yaml` と `vocoder.yaml` のどちらも、省略時は `10` とする。
- **同梱ボコーダ:** `dsvocoder/vocoder.yaml` を優先し、なければ `dsconfig.yaml` の `vocoder` を使う。`state.vocoder` を指定した場合は、それをどちらよりも優先する。
- **既定の話者:** `speaker` が未指定なら、`character.yaml` の `subbanks` から選ぶ。`dsdur` は最初のサブバンク、ほかのモデルは色の名前順で最初の色（色なしが先頭）の最初のサブバンクを使う。その `suffix` に一致する話者がなければ、`speakers` の先頭を使う。
- **選んだ話者:** `speaker` と `speaker_b` は、`speakers` の全体、または末尾のパスと照合する（大文字と小文字の違いは許す）。音響モデル以外では、フォルダを除いた名前でも照合する。音響モデルに一致する話者がなければ、使える話者の名前を示すエラーにする。音響モデル以外にない場合、`speaker` は既定の話者を使い、`speaker_b` はブレンドしない。
- **ボコーダとの一致:** `dsconfig.yaml` と `vocoder.yaml` の `sample_rate`、`hop_size`、`win_size`、`fft_size`、`num_mel_bins`、`mel_fmin`、`mel_fmax`、`mel_scale` が違えば、違う項目と両方の値を示すエラーにする。省略時は順に `44100`、`512`、`2048`、`2048`、`128`、`40`、`16000`、`slaney` とする。`mel_base` の違いは変換する。`vocoder.yaml` のないボコーダは確認できないため、音源と一致するものとして扱う。
- **予測値の欠落:** 音響モデルが入力に取る `energy`、`breathiness`、`voicing`、`tension` をバリアンス予測モデルが出力しない場合、またはそのモデルがない場合は、足りない項目を示すエラーにする。継続長モデルと音高予測モデルの出力の長さが合わない場合もエラーにする。
- **エラー:** モデルの音素表にない音素、話者埋め込みの欠落や長さの不足は、対象の名前と確認するファイルを示すエラーにする。読めない歌詞（§6.2）は音符だけを無音にし、フレーズ全体は失敗させない。

### 6.2 歌詞・音素とタイミング（§31.16, §39.7）

- 歌詞の読みは `note.lyric.reading` が非空ならそれを用い、空なら `note.lyric.surface` を用いる。
- 1 つの単語を複数の音符で歌える。`+` で始まる歌詞の音符は、前の音符の単語の次の音節を歌う。音節は母音（子音＋グライド＋母音ではグライド）から始まり、次の音節までの子音は前の音節に付く。残った音節は、単語の最後の `+` の音符がまとめて歌う。
- メリスマ（`note.lyric.index > 0`）、`+~` か `+*` で始まる歌詞、`ー` の音符と、音節が足りない `+` の音符は、前の音符の母音を伸ばす。自分の音素を持たず、返す `phonemes` にも含めない。単語の終わりの子音は、最後に伸ばした音符の終わりに置く。音符の間の隙間も伸ばす。ブレスと無音も同じように伸ばす。
- 和音の音符（同時に始まり、歌詞とメリスマの中の位置が同じ音符）は、1 つの声がまとめて歌う。音素は最初の音符だけが持ち、`phoneme_offsets` は和音のどの音符のものも使う。同じ番号の値が複数あれば、先の音符のものを使う。
- メリスマの途中から始まるフレーズは、その歌詞の最後の母音から歌う。
- 歌詞のない音符は `a` で歌う。
- **読めない歌詞:** 辞書、音素の直接入力、内蔵の規則（日本語のかなとローマ字、英語のつづり）のどれでも読めない歌詞の音符は、推測で歌わず、無音にする。必要な音素が 1 つでも音源の音素表にない場合と、歌う単語のない `+`、`+~`、`+*`、`ー` も同じとする。返す `phonemes` の名前を `?` と歌詞（例: `?愛`）にして、利用者に知らせる。内蔵のかなの表だけは、音源にない音素を近い音素で代え、代えられなければ省く。
- 日本語のひらがな・カタカナ・ローマ字に加え、音源アーカイブに含まれる多言語辞書（`dsdict-<lang>.yaml` / `dictionary-<lang>.txt`）をオンデマンドで読み込み、歌詞の `language` タグ・文字種・`language` パラメータに応じて音素化する。促音（`っ`/`ッ`）、撥音（`ん`/`ン`）、ブレス（`AP`/`br`）、無音（`SP`/`R`）、直接音素入力を扱う。
- 歌詞の前後と途中の句読点と記号は、辞書にそのままの項目がなければ、除いて読む（`'` と `-` は除かない。日本語のかなとローマ字では、すべて除く）。
- 音素の長さは、継続長モデルの予測から決める。フレーズの先頭と休符の後の先行子音は、予測した長さのままとする。それ以外は、音符の開始位置（先行子音の後）から、音素を持つ次の音符の開始位置（または休符）までを 1 つの組とし、予測した長さの比率で配分する。組には、語尾の子音と、次の音符の先行子音を含む。継続長モデルがない音源では、子音とグライドを短い一定の長さとし、残りを母音に配分する。
- 合成器はすべての音符の音素について、ずれ適用前の既定位置（`base_start`, `base_end`）と、要求の `phonemes`（`phoneme_offsets`）適用後の位置（`start`, `end`）を返す。
- 音素の順序は常に保たれ、すべての音素が 1 サンプル以上の長さを持ち、`-lead <= start <= end <= 出力長` を満たす。

### 6.3 音高（`pitch` と `pitch_curve`）

- 音符の `pitch`（MIDI ノート番号、小数許容）をモデル入力の基礎音高とする。母音のない音符（無音、ブレス、読めない歌詞など）と、それを伸ばす音符は、音高予測モデルに休符として渡す。
- `note.curves` に `expression: 1`（ピッチベンド、半音単位の相対値）が含まれる場合、該当区間の F0 に反映する。
- 音高予測モデルの出力は絶対音高（MIDI ノート番号）として扱い、ピッチベンドは 1 回だけ加える。

### 6.4 出力音声と再現性

- 合成した音に、音符の強さ（`velocity`、soraotoDSL の `!` と `dynamics`）を音量として掛ける。倍率は `強さ / 0.65` とし、既定の `mf` で元の音量になる。強さは音符の最初の音素の始まり（音素のない音符では音符の始まり）から変わり、20 ms で滑らかにつなぐ。声質と、モデルへの入力（乱数を含む）は変えない。
- 出力音声はモノラル（1 チャンネル `Float32Array`）、サンプルレートは `request.sample_rate` に一致させ、すべてのサンプルが有限値でなければならない。
- 先行子音による開始前の発音長を `lead` サンプル（`0 <= lead <= 10 * sample_rate`）として返す。
- 出力長は `lead + request.length + 30 * sample_rate` を超えてはならない。極端な `phoneme_offsets` で超える分は切り捨てる。
- 入力と `state.seed` が同じモデルは、前の結果がメモリにある間、実行し直さずそれを使う。その間に `breathiness` だけを変えても、音素長、音高、ほかのバリアンスの予測は変わらない。結果は、量の上限（64 MiB）を超えたとき、音源を替えたとき、GPU デバイスが失われたときに捨てる。
- モデルが使う乱数は、`state.seed` とモデルだけから決める（モデルは音源の中のパスで区別し、外部ボコーダはファイルによらず同じとする）。同じ要求には、実行の順序や起動のたびによらず、同じ音を返す。
- 要求のほかの内容を変えても、乱数の種は変わらない。ただし、モデルはフレーズ全体を見て計算するため、編集の影響はほかの場所にも及び得る。
- グラフの中で乱数を作るモデル（`RandomNormal`、`RandomNormalLike`、`RandomUniform`、`RandomUniformLike`、`Bernoulli`）は、読み込むときに、乱数を入力として受け取る形に書き換える。乱数の分布は変えない。
- 次の乱数は書き換えられず、合成のたびに音が変わり得る。モデルの名前と演算の名前をコンソールに警告し、合成は続ける。
  - `Multinomial`、学習モードの `Dropout`（3 番目の入力を持つもの）、`Scan` の中、モデルの中で定義した関数の中の乱数
  - opset 10 以前のモデルの乱数と、opset 14 以前で `dtype` を省略した `RandomNormalLike`、`RandomUniformLike`、`Bernoulli`
  - 16、32、64 bit 浮動小数点以外の型の正規乱数と一様乱数
- opset 13 以前のモデルで、乱数の形の 2 番目以降の次元が 0 のものは、推論が失敗する。
- ただし WebGPU の浮動小数点演算は GPU やドライバによって最下位ビット単位の差が生じ得るため、`descriptor.deterministic_dsp` は `false` とする。

---

## 7. 適合条件と検証基準

1. `plugin.wasm` が `soraoto_dsl` の `tools/soraoto-abi/soraoto_abi_check.py` の静的・動的検査に合格する。
2. `archive/ui/main.soraotoui` が `soraoto_dsl` の `readScreen` 検査に誤り 0 件で合格する。
3. WebGPU 非対応環境で CPU フォールバックせず明示的なエラーを返す。
4. 外部通信を一切行わずに Blob URL の Dedicated Worker 内で WebGPU 推論が動作する。
5. GPU デバイスが失われた後の要求が、初期化し直して成功する。
6. `phoneme_offsets` の適用結果と返却 `phonemes` が `soraoto_dsl` の `phonemesOf` 検証を通過する。
