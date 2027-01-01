# OpenUtau DiffSinger との互換性および仕様差異

この文書は、`soraoto_dsp_diff_singer` の推論パイプラインと OpenUtau 本家（`stakira/OpenUtau` の `OpenUtau.Core/DiffSinger/*`）を突き合わせた結果を記録する。

## 1. OpenUtau と整合させている項目

| 領域 | 内容 | 対応箇所 |
|---|---|---|
| `dsdur` 語グループ化・伸縮 | `[SP, C0], [V0, C1], ..., [V_{n-1}]` 形式（末尾 `SP` なし）、累積丸め `word_dur`、`ph_midi`、語ごとの比例伸縮 `stretch()`。先頭と休符の後の先行子音は予測した長さのまま（`ProcessPart` 準拠） | `renderer/src/phonemizer/index.ts`, `renderer/src/pipeline/timing.ts` |
| `velocity` | 音響モデルの `velocity` 入力だけに使い、音素の長さは変えない（`VELC` 準拠） | `renderer/src/pipeline/synth.ts` |
| `depth` | 指定値と `max_depth` の小さい方。可変の深さに対応しない音源では `1.0`（`DiffSingerRenderer.Render` 準拠） | `renderer/src/pipeline/synth.ts` |
| 音高予測モデルの出力 | 常に絶対音高。`retake` は全フレーム `true`、`pitch` は `60`（`DiffSingerPitch.Process` 準拠） | `renderer/src/pipeline/synth.ts` |
| 設定の不一致と予測値の欠落 | ボコーダとのメル設定の不一致、音響モデルに必要なバリアンスの欠落はエラー（`InvokeDiffsinger` 準拠） | `renderer/src/voicebank.ts`, `renderer/src/pipeline/synth.ts` |
| 拗音（C-G-V）のノート開始位置 | 子音＋グライド＋母音のときグライドをノート内（母音側）に配置（`ProcessWord` 準拠）。辞書の `type` が `semivowel` または `liquid` の音素をグライドとする（`G2pDictionary.AddSymbol` 準拠） | `renderer/src/phonemizer/index.ts` |
| `pitch.onnx` ノートタイムライン | ノート境界（母音頭）基準の `note_dur` / `note_midi` / `note_rest`、休符群の最近傍ノート音高補間（`PaddedNoteTimeline` 準拠） | `renderer/src/pipeline/timing.ts` |
| 前後 `SP` パディングと累積丸め | `headFrames = 8`、`tailFrames = 8`、累積した長さを `round(x + 0.5)`（偶数丸め）でフレームに直す `DurationsMsToFrames` 準拠の丸め（`word_dur` / `ph_dur` / `durations` / `note_dur`）と、潰れたノート間 `SP` の除去 | `renderer/src/pipeline/timing.ts` |
| ピッチ表現とステップ数 | `pitch_expr`（`PEXP` → `expr` テンソル）、`pitch_steps`（既定 `10`）、`variance_steps`（既定 `20`）、`steps`（既定 `20`） | `descriptor.json`, `renderer/src/pipeline/synth.ts` |
| `tone_shift` と `pitch_controllable` | `variance.onnx` の `pitch` に `tone_shift` を加算し、ボコーダ `vocoder.yaml` の `pitch_controllable: true` のときのみ音響モデル `f0` にも適用（ボコーダ `f0` は非シフト） | `renderer/src/voicebank.ts`, `renderer/src/pipeline/synth.ts` |
| 単語と音符 | `+` は次の音節、`+~` と `+*` は母音の延長。延長の音符は音素を持たない（`ProcessWord` 準拠） | `renderer/src/phonemizer/index.ts` |
| 読めない歌詞 | 辞書にも音素表にもない歌詞、音素が 1 つでも欠ける歌詞は、その音符だけ無音にして知らせる（`GetSymbols`、`MachineLearningPhonemizer.Process` 準拠） | `renderer/src/phonemizer/index.ts`, `renderer/src/pipeline/timing.ts` |
| `gender` スケーリング | 正で低く太い声（Issue 7 の K4）。`dsconfig.yaml` の `augmentation_args.random_pitch_shifting.range` に基づく OpenUtau `GENC` の ±12 半音基準スケーリング（0 境界ガード付き） | `renderer/src/pipeline/curves.ts`, `renderer/src/pipeline/synth.ts` |
| Variance クランプ | `energy` / `breathiness` / `voicing` を `[-96, 0]`（±12 dB）、`tension` を `[-10, 10]`（±5）に制限（`ApplyVarianceDelta` 準拠） | `renderer/src/pipeline/synth.ts` |
| `mel_base` 変換 | 音響モデルとボコーダで `mel_base`（`e` / `10`）が異なる場合に `2.30259` / `0.434294` で変換。どちらも省略時は `10` | `renderer/src/voicebank.ts`, `renderer/src/pipeline/synth.ts` |
| 旧型推論モデル互換 | `use_continuous_acceleration: false` 時の `1000 % speedup == 0` 約数選択、`int64` `depth`、`use_shallow_diffusion` フォールバック、`max_depth / 1000` 正規化 | `renderer/src/voicebank.ts`, `renderer/src/pipeline/synth.ts` |
| モジュール間フレームレート差 | `dsdur` / `dspitch` / `dsvariance` / `acoustic` の `sample_rate` / `hop_size` が異なるとき `ResamplePaddedCurve` で head / body / tail を個別リサンプリング | `renderer/src/voicebank.ts`, `renderer/src/pipeline/curves.ts`, `renderer/src/pipeline/synth.ts` |
| 話者ブレンド | `speaker` と `speaker_b` の埋め込みを `speaker_mix` レーンでフレーム単位に凸結合 | `src/state.rs`, `src/lib.rs`, `renderer/src/pipeline/synth.ts` |
| 音素 ID と言語 ID | モデルごとに自分の音素表と `languages.json` を使用。`phonemes.txt` は行番号を ID とし、接頭辞のない音素の言語 ID は `0`。表にない音素はエラー | `renderer/src/voicebank.ts` |
| 話者の選択肢の名前 | `character.yaml` の `subbanks` の `color` を名前順に出す。色の最初のサブバンクを使う。`suffix` で `speakers` と照合する（`getSpeakerIndexBySuffix`） | `src/voicebank.rs`, `src/lib.rs` |
| 既定の話者 | `dsdur` は最初のサブバンク（`GetSpeakerAtIndex`）、ほかのモデルは色の名前順で最初の色のサブバンク（`PhraseSource`、`CLR` = 0）。`suffix` を `speakers` の全体または末尾のパスと照合し、一致しなければ先頭（`getSpeakerIndexBySuffix` 準拠）。埋め込みの欠落はエラー | `renderer/src/voicebank.ts`, `renderer/src/pipeline/speakers.ts` |
| 同梱ボコーダの優先順 | `dsvocoder/vocoder.yaml`、`dsconfig.yaml` の `vocoder` の順（`DiffSingerSinger.getVocoder` 準拠） | `renderer/src/voicebank.ts` |
| 多言語辞書・特殊記法 | 言語別の辞書があればそれだけ、なければ `dsdict.yaml` だけをオンデマンドで読込（`LoadG2p` 準拠）、文字種・BCP-47 タグ自動判定、`AP` / `br` / `SP` / 直接音素入力 | `renderer/src/voicebank.ts`, `renderer/src/phonemizer/index.ts` |

---

## 2. Soraoto DSL / Plugin ABI 1.0 の仕様上残る差異

以下は Soraoto DSL の §31.16 合成器契約・Plugin ABI 1.0・WebGPU 実行環境の仕様境界により、OpenUtau と完全には同一にならない項目である。

| 項目 | OpenUtau の挙動 | `soraoto_dsp_diff_singer` の挙動 | 理由（仕様境界） |
|---|---|---|---|
| **部分再生成（`retake`）と既存ピッチ保持** | 編集した音符区間のみ `retake = true` にし、未編集区間の既存ピッチ出力を保持して再推論する | フレーズ全体を `retake = true` として毎回推論し、ユーザー編集は `pitch_curve`（相対ベンド）として加算する | §31.16 合成器はフレーズ単位のステートレス再合成契約であり、ホストから前回推論済みフレーム配列や音符単位の retake マスクを渡す仕様を持たない。Issue 7 の K9 |
| **3 話者以上の同時ブレンド・音符単位の任意話者指定** | `character.yaml` のサブバンク接尾辞（音符単位）と複数の VoiceColor カーブ（`VC1`, `VC2`, …）で任意数の話者を同時ブレンドする | `state.speaker` と `state.speaker_b` の 2 話者間をフレーム単位の `speaker_mix` レーン（0..1）でブレンドする | Plugin ABI 1.0 のパラメータ定義は静的宣言であり、音源ごとの可変個数 VoiceColor カーブや音符ごとの任意文字列サフィックスは §31.16 `RenderNote` に存在しない。Issue 7 の K7 |
| **辞書外（OOV）の高度な多言語 G2P** | 言語別の専用 G2P プラグイン（英語 CMU/ONNX G2P、中国語ピンイン変換、韓国語音韻規則、フランス語・ドイツ語等）を個別に持つ | §1 の規則で選んだ 1 つの辞書だけを検索し、辞書外は日本語のかな/ローマ字規則と簡易英語規則だけで処理する。それでも決まらなければ、OpenUtau と同じく無音にして知らせる。中国語の漢字と韓国語のハングルは、辞書にその項目がなければ無音になる | プラグインパッケージに巨大・別ライセンスの外部 G2P モデルを同梱しない設計方針による（選んだ辞書に載っている語は、どの言語もそのまま引ける） |
| **外部ボコーダの選択** | 音源に同梱のもの、または `dsconfig.yaml` が名前で指すインストール済みのものを使う | `vocoders` 枠から選んだボコーダを、同梱のものより優先する | 音源の外のファイルはファイルの枠からしか読めないため、利用者が選ぶ仕様とした（製品仕様 §5） |
| **不足のある音源の読み込み** | 辞書や、モデルごとの音素表がなければエラー。話者埋め込みは、使わないものの欠落もエラー | 辞書がなければ `dictionary*.txt` や内蔵のかな表、音素表がなければ音響モデルの表を使う。話者埋め込みの欠落は、使う話者のときだけエラー | 1 つのフォルダに全モデルを置く音源なども読めるようにするため。そのほか、`symbols` のない辞書と、`symbols` と項目の両方で言語の接頭辞を省いた辞書も読む。いずれも OpenUtau では読めない、または音素が失われる音源だけに影響する |
| **`vocoder.yaml` のないボコーダ** | 読み込めない | 音源の設定と一致するものとして使う | `vocoders` 枠で `.onnx` 単体を選べる仕様のため（製品仕様 §5.1）。設定が分からないので、不一致は確認できない |
| **継続長モデルのない音源** | DiffSinger の音素化を使えない | 子音とグライドを短い一定の長さとし、残りを母音に配分する | 継続長モデルを任意とする仕様のため（製品仕様 §6.1） |
| **フレーズ内の休符** | 休符ごとに区切り、`dsdur` を別々に実行する | 1 回の実行にまとめ、休符を `SP` の語として渡す。休符の後の先行子音は、区切った場合と同じく予測した長さのまま | フレーズの単位は Soraoto エンジンが決めるため（§31.16） |
| **フランス語とドイツ語の辞書名** | 音素化の方式ごとに 1 つの名前。フランス語は `dsdict-fr-millefeuille.yaml`、ドイツ語は方式に応じて `dsdict-de.yaml` か `dsdict-de-marzipan.yaml` | `dsdict-<lang>.yaml` を優先し、なければこれらの名前を使う | 音素化の方式ではなく言語で選ぶため |
| **色の選択肢** | 色を文化に応じた順に並べる。同じ話者を指す色も別々に出す。`suffix` が `speakers` にない色は、先頭の話者にする。色のない話者は出さない | 英字の大小を区別しない文字コード順に並べる。同じ話者を指す色は「A / B」とまとめる。話者のない色は出さない。色のない話者も `speakers` の名前で出す | ステートが色ではなく話者の名前を持つため、同じ話者の色は区別できない。話者のない色で別人の声になることを避け、色の付いていない話者も使えるようにする |
| **サブバンクのない音源の既定の話者** | `prefix.map` があれば、それからサブバンクを作る | `speakers` の先頭を使う | `prefix.map` は音高別に録音した UTAU 音源のためのもので、DiffSinger 音源の話者は `character.yaml` で指定するため |
| **日本語の辞書の引き方** | かなをローマ字に直してから辞書を引く（`DiffSingerJapanesePhonemizer`） | 歌詞の表記とひらがなで辞書を引き、なければ内蔵のかな表を使う | Soraoto DSL の歌詞はかなで届き、かなの項目を持つ音源の辞書をそのまま使えるため。1 つの音符に複数のかなを書いた歌詞（読み `きょう` など、§39.8.5）も歌える。ローマ字の項目しかない辞書では、内蔵のかな表の音素になる |
| **和音** | 重なる音符はエラーになる | 同時に始まり、歌詞とメリスマの中の位置が同じ音符は、1 つの声がまとめて 1 回だけ歌う | Soraoto DSL の和音は、全部の音符が同じ歌詞を持って届くため（§39.8） |
| **メリスマ `_` と `ー`** | 続きの音符は `+~` か `+*` と書く | Soraoto DSL の `_`（`lyric.index > 0`）と、単独の `ー` も `+~` と同じに扱う | Soraoto DSL は `_` をメリスマ、`ー` を 1 つの歌詞の単位とするため（§39.8.3、§39.8.9）。Issue 7 の K1 |
| **単語の分け方** | 先頭の音符に単語全体を書き、続きに `+` を書く | その書き方に加えて、`Hel lo` のように音符ごとに分けた歌詞も、それぞれを 1 つの単語として読む | Soraoto DSL の歌詞は音符ごとに分けて書くため（§39.8.3）。Issue 7 の K2 |
| **音符の間の隙間と続きの音符** | 隙間があると、続きの音符として扱わない | フレーズの中なら、隙間も伸ばして続ける。`+` の次の音節では、隙間を休符にする | Soraoto の音符は、ゲートで短くなって届くため。0.2 秒以上の隙間はホストがフレーズを分ける（§31.16） |
| **読めない歌詞の知らせ方** | 音符にエラーを表示する | 音素の一覧で、歌詞に `unread: true` を付けて返す。表示はホストが行う | 合成器は画面の音符に表示できず、§31.16 が知らせ方をこの形に決めているため |
| **音符の強さ** | 音符の強さは使わず、`DYN` の曲線で合成後の音量を変える | 音符の強さを、合成後の音量に反映する | Soraoto DSL の `!` と `dynamics` は、音符ごとの強さとして届くため（§8、§47.3）。Issue 7 の K3 |
| **ステップ数と `depth`** | アプリ全体の設定 | 曲に保存するパラメータ。計算と既定値は OpenUtau と同じ | 同じ曲が、どの環境でも同じ音になるようにするため（§31.16）。Issue 7 の K5 |
| **言語の選択** | トラックごとに音素化の方式を選ぶ | 歌詞の言語タグと文字種から選び、`language` で上書きする | Soraoto DSL の歌詞は言語タグを持つため（§39.8）。Issue 7 の K10 |
| **利用者が選んだ話者がないとき** | 話者は音源のサブバンクから選ぶため、音源にない名前は選べない | 音響モデルになければエラー。ほかのモデルになければ、主話者は既定の話者、副話者はブレンドなし | `state.speaker` は文字列で、画面は ZIP 内の `.emb` の名前も候補に出すため。声を決める音響モデルだけは、黙って別の話者にしない |
| **フレーズ分割の閾値と自動マージ** | ピアノロール上の休符長と `DiffSingerMergeNearbyPhrases` 設定で OpenUtau 側がフレーズ分割する | フレーズ分割自体は Soraoto エンジン（§31.16）が行い、フレーズ内の 15 ms 超の隙間のみ `dsdur` の `SP` として扱い、子音前倒しで 1 フレーム未満に潰れた `SP` は除去する | フレーズ境界の所有権が Soraoto ホストエンジン側にあるため。Issue 7 の K8 |
| **拡散ノイズの乱数系列と浮動小数点丸め** | モデルの中の種なしの乱数を使い、推論し直すたびに音が変わる（結果をキャッシュから読む間は同じ） | `seed` とモデルから決めた乱数をモデルに入力し、ブラウザの WebGPU で計算する。同じ要求には同じ音を返す | 同じ要求に同じ音を返す規定（§31.16）を優先する。乱数の分布は変えない。Issue 7 の K6 |
| **モデルの結果のキャッシュ（`DiffSingerTensorCache`）と `.ds` の入出力** | モデルの結果をディスクに保存し、`.ds` ファイルを入出力する。ピッチモデルの結果は保存しない | モデルの結果を 64 MiB までメモリに持ち、ピッチモデルの結果も使い回す。`.ds` の入出力はない。合成済みの音は Soraoto エンジンがフレーズ単位で持つ | §31.16 合成器は外部通信・ローカル FS 直接アクセスを禁止されているため。OpenUtau は、利用者の操作か、音符や歌詞の編集の後（リアルタイムのピッチ生成。既定で無効）にピッチを推論して曲に書き込むため、ほかのパラメータを変えてもピッチは変わらない。本プラグインはフレーズを作るたびに推論するため、結果を使い回さないと、それだけでピッチが変わる |
| **予測したピッチの反映** | 予測したピッチを、元のピッチとの差（`PITD`、5 tick 刻み、1 セント単位）として曲線に書き、読み直して使う。このため、音符の境目など元のピッチが速く変わる所で、予測から数十セントずれることがある（3 の楽譜で最大 39 セント） | 予測したピッチを、フレームごとにそのまま使う | 曲線への書き戻しは、利用者が編集するための仕組みで、プラグインには要らない。ずれは意図した表現ではない |

---

## 3. 実音源での比較

`tests/openutau/run.ts` は、同じ音源と楽譜を OpenUtau のコード（音素化、ピッチの読み込み、合成）とこのプラグインで合成し、差を許容と比べる。許容を超えると失敗する。

```bash
OPENUTAU_SOURCE=<OpenUtau のソース> VOICEBANK_PATH=<音源.zip> node tests/openutau/run.ts
```

- macOS だけで動く。.NET SDK が要る。NuGet のパッケージは nuget.org から取得する。合成した音と、加工した音源は `build/openutau/` に置き、リポジトリには入れない。
- 音源には、次のことが要る。満たさなければエラーになる。
  - 日本語を歌え、音素の名前に `ja/` のような言語の接頭辞が付く
  - 44.1 kHz、ホップ長 512
  - ピッチモデルと、息成分と張りを予測するバリアンスモデルを持ち、バリアンスモデルのフレーム長が音響モデルと同じ
- OpenUtau の音符は、アプリで音符を置いたときと同じく、既定のポルタメントを持つ。
- モデルの中の乱数は、両方に同じ値を与える。これで、残る差は乱数以外の違いを表す。
- OpenUtau は CPU、このプラグインは Chromium の WebGPU で動かす。メルスペクトログラムは、合成した音から同じ方法で作る（40 Hz〜16 kHz、80 帯域、5 ms ごと）。

### 条件と結果

OpenUtau `8ec5dc6`、CHiAKi v1.8.3（同梱のボコーダ）、日本語の音素化、160 BPM。`steps`、`pitch_steps`、`variance_steps` は既定値、`depth` は音源の上限 0.3。楽譜は `tests/openutau/scores/` の 4 つで、`plain` は 8 音、`lyrics` は拗音、促音、撥音、`+`、速い音符を含む。`low-voice` と `high-voice` は、`plain` の `gender`、`velocity`、`breathiness`、`tension`、`tone_shift` を既定から動かす。

表は差の絶対値で、「平均 / 95 % 点 / 最大」の順に示す。許容もそれぞれに設け、1 つでも超えれば失敗とする。平均だけでは、1 か所の誤りを見逃すためである。許容は、4 つの楽譜の結果より少し大きい値にした。音素の始まりは音素ごと、ピッチは母音の両端 20 ms を除いた 5 ms ごと、ほかは 5 ms ごとに求めた。

| 項目 | 許容 | `plain` | `lyrics` | `low-voice` | `high-voice` |
|---|---|---|---|---|---|
| 音素の始まり（ms） | 0.2 / 0.5 / 0.6 | 0.12 / 0.38 / 0.38 | 0.07 / 0.37 / 0.37 | 0.12 / 0.38 / 0.38 | 0.12 / 0.38 / 0.38 |
| ピッチ（セント） | 2.4 / 8 / 40 | 1.6 / 5.7 / 17 | 1.9 / 6.0 / 29 | 1.6 / 5.7 / 17 | 1.6 / 5.7 / 17 |
| 息成分（dB） | 0.2 / 0.6 / 4 | 0.06 / 0.25 / 0.43 | 0.13 / 0.43 / 2.9 | 0.06 / 0.24 / 0.45 | 0.05 / 0.21 / 0.42 |
| 張り | 0.03 / 0.1 / 0.6 | 0.01 / 0.05 / 0.21 | 0.02 / 0.08 / 0.23 | 0.02 / 0.05 / 0.44 | 0.01 / 0.04 / 0.19 |
| 音量（dB） | 0.25 / 1.3 / 4.5 | 0.12 / 0.38 / 3.4 | 0.18 / 1.0 / 3.0 | 0.17 / 0.66 / 2.0 | 0.15 / 0.56 / 3.3 |
| メルスペクトログラム（dB） | 1.1 / 3.6 / 30 | 0.81 / 2.7 / 24 | 0.95 / 3.2 / 14 | 0.76 / 2.5 / 14 | 0.80 / 2.7 / 17 |

参考として、乱数だけを変えた OpenUtau 同士（`plain`、`makeNoise` の種 1 と 2）の差の平均は、ピッチ 27 セント、息成分 1.4 dB、張り 0.76、音量 2.5 dB、メルスペクトログラム 4.9 dB である。

- 音素の並びは、すべて一致した。許容を超えた差はない。
- 音素の始まりの差は、OpenUtau が位置を tick に丸めるために生じる。
- ピッチの差の主な原因は、OpenUtau がピッチを曲線に書き戻すことである（2 の「予測したピッチの反映」）。ピッチは後段のモデルの入力なので、ほかの項目の差にも影響する。
- `lyrics` 以外では、ピッチモデルの出力は全フレームで 0.01 セントまで一致した。`lyrics` では平均 0.84 セント、最大 39 セント違う。`h` の始まりが OpenUtau で 663.281 ms、このプラグインで 662.914 ms となり、モデルに渡す長さが 1 フレーム違うためである。tick への丸めがフレームの境目をまたいだと考えられる。
- 音量とメルスペクトログラムの最大の差は、短い区間や 1 つの帯域だけの値である。`plain` の音量の最大（3.4 dB）は、660〜690 ms の `k` の、音がごく小さい所（約 −40 dB）にある。
- 比較が誤りを見つけることを、わざと誤らせて確かめた。
  - 合成器: `gender` の向きを逆にする、`breathiness` を反映しない、`velocity` を反映しない、`depth` の上限を 0.1 にする、`pitch_steps` を 5 にする。
  - 結果: 音素 1 つを 10 ms、数音のピッチを 20 セント、音量を 0.4 dB ずらす、20 ms を無音にする、全体を 2 ms 遅らせる（これだけは `plain` では見つからず、`lyrics` で見つかる）。

確かめていないのは、日本語以外の歌詞、話者が複数の音源、OpenUtau の GPU での実行、音量の操作である。
