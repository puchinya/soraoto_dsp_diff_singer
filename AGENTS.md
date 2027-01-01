# Repository Agent Workflow

This is the shared repository entry point for AI agents, including Codex and Claude Code. `CLAUDE.md` is only the Claude Code router and must defer to this file for shared rules.

Use `rtk` before shell commands. Use `rtk gh` for GitHub operations and `rtk git` for local Git operations.

## Scope and authority

`soraoto_dsp_diff_singer` builds the WebGPU-based DiffSinger singing synthesis plugin (`.soraotoplug`) for [Soraoto DSL](https://github.com/puchinya/soraoto_dsl).

- Start documentation lookup at [`docs/README.md`](docs/README.md).
- [`docs/specs/diff-singer-spec.md`](docs/specs/diff-singer-spec.md) owns the normative product contract (WHAT) of this plugin. It cannot redefine the shared Soraoto DSL language or Plugin ABI 1.0, which are owned by `soraoto_dsl` (`docs/specs/soraotoDSL/`).
- [`docs/design/diff-singer-design.md`](docs/design/diff-singer-design.md) owns the implementation architecture and engineering decisions (HOW).
- Source code (`src/`, `renderer/src/`) is the implementation, and tests (`tests/`, Rust unit tests, `soraoto-abi-check.ts`) are executable evidence.

## Documents and versions

- Keep only the latest specification and design. Edit them in place; do not add `-v2`, amendment, or review files.
- Put no version number in the filename of a specification, design, source, test, or data file.
- The plugin's version is its crate `version` in `Cargo.toml` only.
- The product is unreleased: write no compatibility code, legacy shims, or migration steps unless required by the DiffSinger voicebank format defined in the spec.
- Write Markdown documents in Japanese. Files for AI agents (`AGENTS.md`, `CLAUDE.md`) stay in English.

## Wording and terms

Follow the same terminology and Japanese wording rules as `soraoto_dsl`:

- Use established DAW terms (Logic Pro official user guide first) in UI strings, messages, and guides.
- Write コンピューター (never PC), デバイス, スマートフォン (never スマホ), and product terms (接続 / 切断 / 使用する, etc.).
- Do not bundle copyrighted voicebank weights or vocoder weights into this repository or the built `.soraotoplug`.

## Engineering rules

- **Match OpenUtau:** Align behavior with upstream OpenUtau (`stakira/OpenUtau`, mainly `OpenUtau.Core/DiffSinger/`) as closely as possible. Before changing or proposing synthesis behavior, defaults, or error conditions, check the current upstream source instead of relying on memory. Deviate only where the Soraoto DSL specification, Plugin ABI 1.0, or the WebGPU environment requires it, or where the user explicitly decides so, and record each deviation and its reason in [`docs/design/openutau-compatibility.md`](docs/design/openutau-compatibility.md).
- **Report conflicts between Soraoto and OpenUtau:** When OpenUtau behavior conflicts with a generic Soraoto DSL feature (lyrics, melisma, dynamics, note expressions, language tags, `phoneme_offsets`, parameters and automation, phrase splitting, caching, and so on), do not resolve it silently. Before implementing, tell the user both behaviors, the spec sections or source files involved, and a recommended option. A normative Soraoto DSL requirement (MUST / MUST NOT) always wins; otherwise wait for the user's decision. Record the outcome in [`docs/design/openutau-compatibility.md`](docs/design/openutau-compatibility.md).
- **Plugin ABI 1.0 compliance:** `plugin.wasm` must be a `no_std`, position-independent (`dylink.0`), `simd128` + `shared-memory` Core Wasm module that passes `soraoto-abi-check.ts` (static and dynamic checks).
- **Renderer isolation (§31.16):** `/renderer/main.js` must be a single self-contained ES module with no external `import` statements and no network access. It loads packaged binaries only via `host.read()` and user files only via `host.file()`.
- **WebGPU required:** The renderer assumes WebGPU (`navigator.gpu`). Do not add silent CPU inference fallback when WebGPU is unavailable; return an explicit, actionable error instead.
- **Keep `plugin.wasm` lightweight:** Never load full voicebank archives or `.onnx` weights into WASM memory. Inspect ZIP metadata via `asset_read` streaming only.
- **Verification:** Run focused verification covering Rust tests, ABI check, renderer unit tests, and WebGPU browser tests as applicable. Report each check as PASS, FAIL, NOT RUN, or BLOCKED with the command and result.
- After any branch switch, run `rtk cargo clean` before building or testing, so that stale build artifacts are never reused.
