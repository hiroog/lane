# Lane — AIネイティブ性能特化プログラミング言語 設計メモ（v0.1 ドラフト）

> **ステータス**: 構想・方針策定中
> **言語名**: **Lane**（ファイル拡張子: `.lane` / CLIコマンド: `lane`）
> **目的**: 決まった方針やアイデアをいつでも振り返れるようにまとめたメモ。厳密な仕様書ではなく、プロトタイプを作りながら更新していく前提。

---

## 1. コンセプトと背景（Why）

- **AIがコードを書くことを前提にした、新しいプログラミング言語**を作る。
- 既存言語の複雑さの多くは「人間が楽に書くため」に積み上がってきたもの。AI前提なら、仕様を大幅に削ぎ落としてシンプルにできる。
- **コンパイラの最適化よりも、今後のAIの能力向上のほうが速い**。コンパイラが下手に最適化するより、AIが最適化されたコードを直接書いたほうが良い結果になり得る。
- したがって、コンパイラと言語仕様の役割は **「AIの最適化を阻害しないこと」** にある。
- 安全性・検証重視の言語は今後多数出てくるはずなので、あえて **システム・ゲーム・エンジン向けの「性能特化」** に振り切る（C言語のようなシンプルさ）。
- 特定CPUに依存するアセンブラレベルではなく、**CPU非依存（ポータブル）** を前提とする。

---

## 2. AIとコンパイラの役割分担

| 担当 | 領域 | 具体的な内容 |
| :--- | :--- | :--- |
| **AI** | 高〜中レイヤの最適化 | アルゴリズム選択、データ配置（AoS/SoA）、キャッシュ局所性、ループ変換・展開、明示SIMD化、インライン判断、分岐レス化、メモリ確保戦略（Arena/Pool等） |
| **コンパイラ** | 低レイヤ変換・CPU吸収・フィードバック | レジスタ割り当て、ターゲットCPU（x86_64 / ARM64等）への命令選択、最小限の局所処理、超高速コンパイル、AI向け最適化メトリクス出力 |

> **基本原則**: 自動ベクトル化（Auto-vectorization）や複雑なエイリアス解析をコンパイラに期待しない。代わりに、AIがコードで明示的に書けるようにし、コンパイラはそれを忠実に機械語へ落とす。

---

## 3. 設計の5つの柱

1. **隠れたコストゼロ・極限シンプルな構文**
   - 暗黙の型変換、隠れたメモリ確保、暗黙のコピー、例外、RAIIの暗黙呼び出しを持たない。
   - ヘッダファイル、プリプロセッサ、オーバーロード、糖衣構文などCの複雑な遺産を廃止し、「1つの意味に1つの書き方（One Way to Say It）」にする。
2. **ポータブルSIMDを第一級の型にする**
   - 自動ベクトル化の壊れやすさを回避し、AIが最初からSIMD前提のコードを移植性高く書けるようにする。
3. **メモリレイアウトとエイリアスの完全制御**
   - 構造体レイアウト・アライメント・キャッシュ操作・ポインタの非エイリアス保証を言語仕様として素直に露出させる。
4. **コンパイラへの「お願い」ではなく「命令」にする**
   - インライン展開、分岐ヒント、分岐レス選択、末尾呼び出しなどを曖昧なヒントではなく明示的なディレクティブとし、コンパイラが原則そのまま従う。
5. **AIの最適化ループを加速するコンパイラ出力**
   - AIが「書く → コンパイル → 計測 → 改善」を高速に回せるよう、超高速コンパイルと、AIが読みやすい構造化フィードバック（JSON等）を標準装備する。

---

## 4. 決定済みのコア方針

| 項目 | 決定内容 | 理由・補足 |
| :--- | :--- | :--- |
| **構文スタイル** | **最小C/Zig風の手続き型構文** | LLMの事前学習知識が活きやすく生成精度が高い。人間もレビュー・確認しやすい。 |
| **ポインタのエイリアス規約** | **関数パラメータはデフォルト `noalias`** | C最大の性能足かせ（エイリアスの疑いによるロード/ストア阻害・ループ複製）を解消。重なり得る引数だけ `*alias T` と明示する。デバッグ時 `--check-alias` で違反検査できるようにする。 |
| **整数オーバーフロー等のUB** | **基本は2の補数ラップで完全定義** | コンパイラのUB前提最適化による予測不能な挙動を防ぐ。性能上必要な場合のみ `add_nsw` 等で明示する。 |

---

## 5. 言語仕様たたき台（v0.1 イメージ）

### 5.1 型システム（完全明示・暗黙変換なし）
- **スカラー型**
  - 符号付き整数: `i8`, `i16`, `i32`, `i64`
  - 符号なし整数: `u8`, `u16`, `u32`, `u64`, `uptr`（ポインタ幅整数）
  - 浮動小数点: `f32`, `f64`（将来的に `f16`）
  - 論理: `bool`（1バイト固定）
- **ポータブルSIMD型（第一級）**
  - 固定幅ベクトル: `f32x4`, `f32x8`, `f64x2`, `f64x4`, `i32x4`, `i32x8`, `u8x16`, `u8x32` 等
  - マスク型: `mask4`, `mask8`, `mask16`
  - 主なプリミティブ: `splat`, `fma`, `shuffle`, `select(mask, a, b)`, `load_aligned`, `load_unaligned`, `store_aligned`, `store_nt`（Non-temporal store）
- **複合型**
  - `struct`（宣言順でレイアウト確定。勝手なフィールド並び替えなし）
  - `union`（タグなしメモリ共有）
  - 固定長配列 `[T; N]`、関数ポインタ `fn(...) -> R`
- **明示的な型変換**
  - 値変換: `cast(x, T)`
  - ビット再解釈: `bitcast(x, T)`

### 5.2 ポインタ・メモリ・レイアウト・FFI
- **ポインタ型**
  - `*T`, `*const T`（関数パラメータ時はデフォルト `noalias`）
  - `*alias T`, `*const alias T`（重なり得る場合のみ明示）
  - ※関数内で同一ポインタから派生させたローカルポインタ同士は普通にエイリアス可。
- **レイアウト・キャッシュ制御**
  - `struct align(64) Chunk { ... }` のようにアライメントを明示（キャッシュライン意識）
  - コンパイル時定数: `sizeof(T)`, `alignof(T)`, `offsetof(T, field)`
  - キャッシュ操作: `prefetch_r(ptr, level)`, `prefetch_w(ptr, level)`
- **C ABI 互換**
  - `extern "C"` を標準サポート（OS API、Vulkan/DirectX、SDL、既存Cライブラリと直接連携）。

### 5.3 制御フローと最適化ディレクティブ
- **最小の制御構文**: `loop` / `break` / `continue`、`if` / `else`、`switch`（`for` 等の糖衣構文は持たない）
- **関数ディレクティブ**:
  - `@inline(always)` / `@inline(never)`
  - `@hot` / `@cold`
  - `@cc(fast | c)`（呼び出し規約）
- **命令・分岐ディレクティブ**:
  - `select(cond, a, b)`（分岐なし条件選択、`cmov` 相当）
  - `if @likely(cond)` / `if @unlikely(cond)`
  - `musttail return f(...)`（末尾呼び出し保証）
  - `assume(cond)` / `unreachable()`
- **並列・メモリオーダリング**:
  - `atomic_load`, `atomic_store`, `atomic_cas`, `atomic_rmw`（`relaxed`, `acquire`, `release`, `seq_cst` を明示）
  - `fence(...)`

### 5.4 AIフィードバック出力（`--report=json` 構想）
コンパイル時にAIがチューニング判断に使える構造化データを返す：
- 全 `struct` のサイズ、アライメント、フィールドオフセット、**パディングバイト数**
- 各関数のスタックフレームサイズ、**レジスタスピル回数**、命令数、SIMD命令数、分岐数、実際のインライン結果
- ターゲット別の関数単位アセンブリ

### 5.5 コードのイメージ例

```text
@inline(never)
fn integrate_x(
    px: *f32,           // デフォルト noalias
    vx: *const f32,     // デフォルト noalias
    count: u64,
    dt: f32,
) -> void {
    let dt4: f32x4 = splat(f32x4, dt);
    var i: u64 = 0;
    loop {
        if @unlikely(i >= count) { break; }
        let p: f32x4 = load_aligned(f32x4, ptr_add(px, i));
        let v: f32x4 = load_aligned(f32x4, ptr_add(vx, i));
        store_aligned(ptr_add(px, i), fma(v, dt4, p));
        i = i + 4;
    }
}
```

---

## 6. v0.1 最小プロトタイプ（MVP）の構成と計画

- [x] **言語の名前**: **Lane**（`.lane` / `lane` コマンド）
- [x] **実装言語＆バックエンド（v0.1）**: **Python 3.12（フロントエンド） + LLVM IR (`.ll`) 出力 → `clang 18` でネイティブ化**
  - 追加インストール不要で即プロトタイピング可能。
  - 仕様とベンチマークが固まった段階で、コンパイラ本体を Rust (+ Cranelift) / C / Lane 自身へ高速化する想定。
  - **忠実なローワリング（Faithful Lowering）の仕組み**:
    - LLVM のレジスタ割り当て・命令選択（AVX2/FMA 等）は活かしつつ、ループにはデフォルトで `llvm.loop.vectorize.enable = false` / `llvm.loop.unroll.disable` メタデータを付与し、**コンパイラがAIの知らないところで勝手にループ展開や自動ベクトル化を行わない**ようにする。
- [x] **v0.1 MVP 実装スコープ**:
  - 宣言: `fn`、`extern "C" fn`、`struct`（`align(N)` 対応）
  - 型: `void`, `bool`, `i8..i64`, `u8..u64`, `uptr`, `f32`, `f64`, `f32x4`, `f32x8`, `i32x4`, `i32x8`, `*T`, `*const T`, `*alias T`, `*const alias T`, `[T; N]`
  - 構文: `let` / `var`、代入、二項・単項演算（整数は2の補数ラップ定義、明示 `add_nsw` 等）、`loop` / `break` / `continue`、`if` / `else`、`return`、`musttail return`
  - ディレクティブ・組み込み: `@inline(always|never)`, `@hot`, `@cold`, `@likely`, `@unlikely`, `splat`, `fma`, `select`, `load_aligned`, `load_unaligned`, `store_aligned`, `store_unaligned`, `store_nt`, `prefetch_r`, `prefetch_w`, `ptr_add`, `cast`, `bitcast`, `sizeof`, `alignof`, `offsetof`, `assume`, `unreachable`
  - AIフィードバック出力 (`--report=json`): `struct` サイズ・アライメント・オフセット・パディング量、関数ごとの命令数・SIMD命令数・分岐数・スタックサイズ・レジスタスピル推定・生成アセンブリ
- [x] **最初のベンチマーク目標**:
  - パーティクル位置更新（SoA + `f32x8` AVX2/FMA SIMD）を Lane で書き、`clang -O3` のC実装と生成アセンブリ・実行速度を比較・検証済み（`examples/particle_bench/`）。
- [x] **v0.2 SIMDマスク拡張 & 分岐あり衝突物理ベンチマーク**:
  - 追加機能: `mask2..mask32`、ベクトル比較（`<`, `<=`, `>`, `>=`, `==`, `!=`）、マスクビット演算（`&`, `|`, `^`, `!`）、レーン単位 `select(maskN, a, b)`、`any(maskN)` / `all(maskN)`、`bitmask(maskN)`、`abs`、`shuffle`
  - 検証（`examples/collision_bench/` — 3Dパーティクル統合＋地面バウンド＋球体衝突判定 `sqrt`）:
    - `clang -O3 -march=native`（`restrict` + `assume_aligned` + `fmaf`）に対し、Lane の明示 `f32x8` + `mask8` + `any(mask8)` 早期スキップ + `--report=json` を用いたAIレジスタスピル削減チューニングで **2.2〜2.35倍高速**（数値誤差 `0.00e+00`）を達成。

- [x] **v0.3 コア言語拡張 & `--check-alias`**:
  - マルチファイルモジュール `import "path.lane";`（相対パス解決・ダイヤモンド重複排除・循環インポート検出）
  - `switch` 文（フォールスルーなし、複数ラベル `case 1, 2:`、重複値チェック、LLVM `switch` ジャンプテーブル直結）
  - 関数ポインタ型 `fn(T1, T2) -> R`、ポインタ経由の自己参照構造体、間接呼び出し、および間接 `musttail return` ディスパッチテーブル（`examples/vm_demo/`）
  - `--check-alias` フラグ（リリース時はコストゼロ、テスト時のみデフォルト `noalias` ポインタ引数間のメモリ重なりを実行時検出し診断＋アボート）
- [x] **AI最適化＆ベンチマーク評価基盤（`tools/lane_eval.py`）**:
  - バイトコードVM対決（`examples/vm_bench/`）：レジスタ固定 `musttail` ディスパッチがランダム命令列で C `-O3` `switch` 比 **1.11倍**、構造化命令列で Lane `switch` が **1.32倍**。
  - レイトレーシング交差判定（`examples/ray_bench/`、4,096球 × 2,048レイ）：C `-O3`（11.52ms）に対し、Lane の段階的AI最適化（分岐レスSIMD 3.14ms → `any(mask8)` 早期スキップ 1.71ms → 4レイパケット 1.25ms → 順次評価チューニング **1.10ms**）で **10.51倍高速（7.65 G ray-sphere/sec、結果完全一致）** を達成。
  - 3D フラスタムカリング＋ストリーム圧縮（`examples/culling_bench/`、262,144エンティティ × 100フレーム、`ctz`/`popcnt` 追加）：ランダム配置で完全分岐レス圧縮（`br=2`）が **12.76倍高速（29.86ms / 878M entities/sec）**、クラスタ配置で早期2平面スキップ＋256bit一括ストアが **4.12倍高速（14.91ms / 1.76G entities/sec）**（出力IDリスト完全一致）。
- [x] **ドキュメント整備**: `README.md` および言語リファレンス `docs/LANGUAGE.md` を作成。
- [x] **100% Lane 3D レイトレーサー実アプリ（`examples/raytracer/`）**:
  - 4ファイル `import` 構成（`scene.lane`, `intersect.lane`, `render.lane`, `main.lane`）＋可変長 `extern "C"` (`...`) 対応。
  - 1280×720 4xAA・64球・4バウンス鏡面反射・影・チェッカーボード床を 100% Lane でレンダリング（`render_lane.png`）。シングルスレッド **331 ms（3.01 FPS）** で、同等の C `-O3 -march=native` 版（`1,083 ms / 0.92 FPS`）に対し **3.26倍高速**。

- [x] **v0.4 Atomic / Fence & マルチコア並列化**:
  - `atomic_load` / `atomic_store` / `atomic_add` / `atomic_sub` / `atomic_xchg` / `atomic_cas` / `fence`（明示メモリオーダリング `relaxed`, `acquire`, `release`, `acq_rel`, `seq_cst`）および `-pthread` 自動リンクを実装。
  - 100% Lane 3D レイトレーサーを `atomic_add` 動的ワークスティーリングで 6コア並列化し、**92.71 ms（10.79 FPS、ビット完全一致）** を達成（6コア C `-O3` 292.84 ms 比 **3.16倍**、1コア C `-O3` 1,195 ms 比 **12.89倍**）。
  - 512bit AVX-512 型（`f32x16`, `f64x8`, `i32x16`, `u32x16`, `u8x64`, `mask64`）を追加し、`--march=znver4` で `%zmm` + `%k` ハードウェアマスク命令生成を確認。
  - `clang -dumpmachine` による自動ターゲットトリプル検出・`--target` 指定・Windows ネイティブ対応（`bin/lane.cmd`, MSVC リンク分岐, `--check-alias` の `puts` 対応）を追加。

### v0.5 〜 v1.0 達成マイルストーン
- [x] **v0.5**: `union`・`@fastmath`・`compress_store` (`vpcompressd`)・マルチターゲット出力（ARM64 NEON / WebAssembly SIMD128）
- [x] **v0.6**: `const`・`0b`/`null`・配列/SIMDリテラル・`while`・複合代入・`hsum`/`hmin`/`hmax`/`extract`/`insert`・1命令 `rsqrt_approx`/`rcp_approx`
- [x] **v0.7**: リッチキャレット診断 & `--error-format=json`・間接構造体ポインタ対応 `--check-alias` v2・自然ループ単位スピル/レジスタ圧/命令ミックス解析 (`report.py` + `lane_eval.py`)
- [x] **v0.8**: 文字リテラル・型付きゼロコスト `enum`・`@cfg(...)` ターゲット分岐・`import "std/..."` & クロスプラットフォーム標準モジュール 5 本 (`mem`, `io`, `time`, `rand`, `thread`)
- [x] **v0.9 / v0.9.1**: `f16`/`f16x32` (AVX-512 FP16)・`bf16`/`bf16x32`/`dot_bf16` (Zen 5 `vdpbf16ps` / ARM64 `bfdot`)・`gather`/`scatter` (`vgatherdps`/`vscatterdps`)・ビット操作 5 種・`@export` & `--emit-shared` (DLL/SO)
- [x] **v1.0（セルフホスト達成！）**: `lanec/`（100% Pure-Lane 製ネイティブコンパイラ）が自分自身全 8 ファイルを **4.72 ms**（Python 版比 **18.8倍**）でコンパイルし、Stage 1 → Stage 2 → Stage 3 の **SHA-256 ビット完全一致不動点ブートストラップ** を Windows / Linux 両方で達成！
- [x] **NVIDIA GPU 対応（最小版）**: `@kernel`・`gpu_global_id` などの組み込み・PTX 出力（Python 版 / `lanec` 両方）・`std/gpu.lane`（CUDA ドライバを実行時に読み込み）・グループ内の共有メモリ `gpu_shared` とバリア `gpu_barrier`
- [x] **AMD GPU 対応（最小版）**: 同じ `@kernel` を `--target amdgcn-amd-amdhsa` で LLVM IR として出力し、`std/gpu.lane` の `gpu_open_amd` がドライバ内蔵のコンパイラ（comgr）で実行時に機械語へ変換。SDK も機種別ビルドも不要（Windows の R9700・Ryzen 7 9700X の内蔵 GPU と、Linux の Radeon 8060S で確認）
