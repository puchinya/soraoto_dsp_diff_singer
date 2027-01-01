# 文書の案内

`soraoto_dsp_diff_singer` の製品仕様と実装設計を置く。共通の Soraoto DSL 言語と Plugin ABI 1.0 の規範仕様は `soraoto_dsl` リポジトリ（`docs/specs/soraotoDSL/`）が定める。

| 対象 | 文書 | 責務 |
|---|---|---|
| DiffSinger プラグインの製品仕様 | [`specs/diff-singer-spec.md`](specs/diff-singer-spec.md) | 外から観察できる動作、公開インターフェース、形式、範囲、誤り条件（WHAT） |
| DiffSinger プラグインの実装設計 | [`design/diff-singer-design.md`](design/diff-singer-design.md) | 内部構造、WebGPU 推論、パイプライン処理、ビルドと検証の方法（HOW） |
| OpenUtau 互換性と仕様差異 | [`design/openutau-compatibility.md`](design/openutau-compatibility.md) | OpenUtau 本家との整合項目および Soraoto DSL / Plugin ABI 1.0 の仕様境界上残る差異 |

仕様と設計が食い違うときは仕様が優先し、共通の Plugin ABI 1.0 や §31.16 合成器の規則と食い違うときは `soraoto_dsl` の規範仕様が優先する。
