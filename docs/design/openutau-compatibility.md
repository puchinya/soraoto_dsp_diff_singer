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
| `gender` スケーリング | `dsconfig.yaml` の `augmentation_args.random_pitch_shifting.range` に基づく OpenUtau `GENC` の ±12 半音基準スケーリング（0 境界ガード付き） | `renderer/src/pipeline/curves.ts`, `renderer/src/pipeline/synth.ts` |
| Variance クランプ | `energy` / `breathiness` / `voicing` を `[-96, 0]`（±12 dB）、`tension` を `[-10, 10]`（±5）に制限（`ApplyVarianceDelta` 準拠） | `renderer/src/pipeline/synth.ts` |
| `mel_base` 変換 | 音響モデルとボコーダで `mel_base`（`e` / `10`）が異なる場合に `2.30259` / `0.434294` で変換。どちらも省略時は `10` | `renderer/src/voicebank.ts`, `renderer/src/pipeline/synth.ts` |
| 旧型推論モデル互換 | `use_continuous_acceleration: false` 時の `1000 % speedup == 0` 約数選択、`int64` `depth`、`use_shallow_diffusion` フォールバック、`max_depth / 1000` 正規化 | `renderer/src/voicebank.ts`, `renderer/src/pipeline/synth.ts` |
| モジュール間フレームレート差 | `dsdur` / `dspitch` / `dsvariance` / `acoustic` の `sample_rate` / `hop_size` が異なるとき `ResamplePaddedCurve` で head / body / tail を個別リサンプリング | `renderer/src/voicebank.ts`, `renderer/src/pipeline/curves.ts`, `renderer/src/pipeline/synth.ts` |
| 話者ブレンド | `speaker` と `speaker_b` の埋め込みを `speaker_mix` レーンでフレーム単位に凸結合 | `src/state.rs`, `src/lib.rs`, `renderer/src/pipeline/synth.ts` |
| 音素 ID と言語 ID | モデルごとに自分の音素表と `languages.json` を使用。`phonemes.txt` は行番号を ID とし、接頭辞のない音素の言語 ID は `0`。表にない音素はエラー | `renderer/src/voicebank.ts` |
| 既定の話者 | `dsdur` は最初のサブバンク（`GetSpeakerAtIndex`）、ほかのモデルは色の名前順で最初の色のサブバンク（`PhraseSource`、`CLR` = 0）。`suffix` を `speakers` の全体または末尾のパスと照合し、一致しなければ先頭（`getSpeakerIndexBySuffix` 準拠）。埋め込みの欠落はエラー | `renderer/src/voicebank.ts`, `renderer/src/pipeline/speakers.ts` |
| 同梱ボコーダの優先順 | `dsvocoder/vocoder.yaml`、`dsconfig.yaml` の `vocoder` の順（`DiffSingerSinger.getVocoder` 準拠） | `renderer/src/voicebank.ts` |
| 多言語辞書・特殊記法 | 言語別の辞書があればそれだけ、なければ `dsdict.yaml` だけをオンデマンドで読込（`LoadG2p` 準拠）、文字種・BCP-47 タグ自動判定、`+~` / `+*` スラー、`AP` / `br` / `SP` / 直接音素入力 | `renderer/src/voicebank.ts`, `renderer/src/phonemizer/index.ts` |

---

## 2. soraotoDSL / Plugin ABI 1.0 の仕様上残る差異

以下は soraotoDSL の §31.16 合成器契約・Plugin ABI 1.0・WebGPU 実行環境の仕様境界により、OpenUtau と完全には同一にならない項目である。

| 項目 | OpenUtau の挙動 | `soraoto_dsp_diff_singer` の挙動 | 理由（仕様境界） |
|---|---|---|---|
| **部分再生成（`retake`）と既存ピッチ保持** | 編集した音符区間のみ `retake = true` にし、未編集区間の既存ピッチ出力を保持して再推論する | フレーズ全体を `retake = true` として毎回推論し、ユーザー編集は `pitch_curve`（相対ベンド）として加算する | §31.16 合成器はフレーズ単位のステートレス再合成契約であり、ホストから前回推論済みフレーム配列や音符単位の retake マスクを渡す仕様を持たない |
| **3 話者以上の同時ブレンド・音符単位の任意話者指定** | `character.yaml` のサブバンク接尾辞（音符単位）と複数の VoiceColor カーブ（`VC1`, `VC2`, …）で任意数の話者を同時ブレンドする | `state.speaker` と `state.speaker_b` の 2 話者間をフレーム単位の `speaker_mix` レーン（0..1）でブレンドする | Plugin ABI 1.0 のパラメータ定義は静的宣言であり、音源ごとの可変個数 VoiceColor カーブや音符ごとの任意文字列サフィックスは §31.16 `RenderNote` に存在しない |
| **辞書外（OOV）の高度な多言語 G2P** | 言語別の専用 G2P プラグイン（英語 CMU/ONNX G2P、中国語ピンイン変換、韓国語音韻規則、フランス語・ドイツ語等）を個別に持つ | §1 の規則で選んだ 1 つの辞書だけを検索し、辞書外は日本語かな/ローマ字規則・簡易英語規則・文字単位辞書フォールバックで処理し、それでも決まらなければ `a`（音源になければ無音）で歌う。OpenUtau は専用の G2P でも決まらないときだけ、無音にして知らせる | プラグインパッケージに巨大・別ライセンスの外部 G2P モデルを同梱しない設計方針による（選んだ辞書に載っている語は、どの言語もそのまま引ける） |
| **外部ボコーダの選択** | 音源に同梱のもの、または `dsconfig.yaml` が名前で指すインストール済みのものを使う | `vocoders` 枠から選んだボコーダを、同梱のものより優先する | 音源の外のファイルはファイルの枠からしか読めないため、利用者が選ぶ仕様とした（製品仕様 §5） |
| **不足のある音源の読み込み** | 辞書や、モデルごとの音素表がなければエラー。話者埋め込みは、使わないものの欠落もエラー | 辞書がなければ `dictionary*.txt` や内蔵のかな表、音素表がなければ音響モデルの表を使う。話者埋め込みの欠落は、使う話者のときだけエラー | 1 つのフォルダに全モデルを置く音源なども読めるようにするため。そのほか、`symbols` のない辞書と、`symbols` と項目の両方で言語の接頭辞を省いた辞書も読む。いずれも OpenUtau では読めない、または音素が失われる音源だけに影響する |
| **`vocoder.yaml` のないボコーダ** | 読み込めない | 音源の設定と一致するものとして使う | `vocoders` 枠で `.onnx` 単体を選べる仕様のため（製品仕様 §5.1）。設定が分からないので、不一致は確認できない |
| **継続長モデルのない音源** | DiffSinger の音素化を使えない | 子音とグライドを短い一定の長さとし、残りを母音に配分する | 継続長モデルを任意とする仕様のため（製品仕様 §6.1） |
| **フレーズ内の休符** | 休符ごとに区切り、`dsdur` を別々に実行する | 1 回の実行にまとめ、休符を `SP` の語として渡す。休符の後の先行子音は、区切った場合と同じく予測した長さのまま | フレーズの単位は soraoto エンジンが決めるため（§31.16） |
| **フランス語とドイツ語の辞書名** | 音素化の方式ごとに 1 つの名前。フランス語は `dsdict-fr-millefeuille.yaml`、ドイツ語は方式に応じて `dsdict-de.yaml` か `dsdict-de-marzipan.yaml` | `dsdict-<lang>.yaml` を優先し、なければこれらの名前を使う | 音素化の方式ではなく言語で選ぶため |
| **サブバンクのない音源の既定の話者** | `prefix.map` があれば、それからサブバンクを作る | `speakers` の先頭を使う | `prefix.map` は音高別に録音した UTAU 音源のためのもので、DiffSinger 音源の話者は `character.yaml` で指定するため |
| **日本語の辞書の引き方** | かなをローマ字に直してから辞書を引く（`DiffSingerJapanesePhonemizer`） | 歌詞の表記とひらがなで辞書を引き、なければ内蔵のかな表を使う | 辞書にない歌詞の扱いと合わせて見直す（Issue 7）。ローマ字の項目しかない辞書では、内蔵のかな表の音素になる |
| **歌詞 `-`** | 特別扱いせず、辞書を引く（Chiaki の辞書では `SP`） | 前の母音を伸ばす | `+` と `ー` と同じ続きの記号として扱う。続きの記号の扱いは Issue 7 で見直す |
| **利用者が選んだ話者がないとき** | 話者は音源のサブバンクから選ぶため、音源にない名前は選べない | 音響モデルになければエラー。ほかのモデルになければ、主話者は既定の話者、副話者はブレンドなし | `state.speaker` は文字列で、画面は ZIP 内の `.emb` の名前も候補に出すため。声を決める音響モデルだけは、黙って別の話者にしない |
| **`gender` パラメータの符号方向** | `GENC` は正で声が低く太く（フォルマント下降）、負で高く明るく（フォルマント上昇） | `gender` は負で太く、正で明るく（`descriptor.json` 定義）。スケール係数（`±1.0 = ±12 半音` を `random_pitch_shifting.range` で正規化）は OpenUtau と同一 | DAW / soraotoDSL の直感的な極性（負＝低い／太い、正＝高い／明るい）に合わせている |
| **フレーズ分割の閾値と自動マージ** | ピアノロール上の休符長と `DiffSingerMergeNearbyPhrases` 設定で OpenUtau 側がフレーズ分割する | フレーズ分割自体は soraoto エンジン（§31.16）が行い、フレーズ内の 15 ms 超の隙間のみ `dsdur` の `SP` として扱い、子音前倒しで 1 フレーム未満に潰れた `SP` は除去する | フレーズ境界の所有権が soraoto ホストエンジン側にあるため |
| **拡散ノイズの乱数系列と浮動小数点丸め** | CPU/DirectML/CoreML 上の ONNX Runtime と OpenUtau 側の乱数生成を用いる | 要求内容と `state.seed` から導出した決定的 PRNG（`DeterministicRng`）とブラウザ WebGPU シェーダ演算を用いる | 同一入力でも OpenUtau とビット完全一致はしない（聴感上は同等） |
| **UI テンソルキャッシュ（`.ds` エクスポート・ローカルキャッシュ）** | ディスク上の `DiffSingerTensorCache` や `.ds` ファイル入出力を持つ | ブラウザサンドボックス内のメモリ上で推論し、合成済み PCM を soraoto エンジンがフレーズ単位でキャッシュする | §31.16 合成器は外部通信・ローカル FS 直接アクセスを禁止されているため |
