# DiffSinger

WebGPU 上で OpenUtau 形式の DiffSinger 音源（`.zip` / `.ouvb`）を歌わせる歌声合成プラグインです。

## 必要なもの

- WebGPU に対応したブラウザ
- 利用者ご自身で用意した OpenUtau DiffSinger v2 形式の音源アーカイブ（`.zip` または `.ouvb`）
- 音源にボコーダが同梱されていない場合は、対応する NSF-HiFiGAN 等のボコーダ（`.zip` または `.onnx`）

## 使い方

1. 「音源 (.zip / .ouvb)」の枠に DiffSinger 音源を追加し、「音源を選ぶ」を押します。
2. 音源にボコーダが同梱されていない場合は、「外部ボコーダ」の枠にボコーダを追加して選択します。
3. トラックに歌詞（`Vocal.lyrics { ... }`）を書いて再生すると、WebGPU でフレーズごとに歌声を合成します。
4. 音素の発音位置は `phoneme_offsets` または音素タイミング編集から調整できます。

## DSL の記述例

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
