# Lane v1.0 言語リファレンス

人間とAIエージェントの双方が短時間で正確に Lane コードを書けるようにまとめた仕様リファレンスです。

---

## 1. モジュールとトップレベル宣言

トップレベルには以下の7種類のみを記述します（ヘッダファイル・プリプロセッサなし）。全トップレベル宣言は `@cfg(windows|posix|linux|macos|wasm|x86_64|aarch64|gpu|nvptx|amdgpu)` によるターゲット条件コンパイルに対応しています（v0.8）。

```text
import "math.lane";                                 // 相対パスで読み込み（重複排除・循環検出あり）
import "std/mem.lane";                              // 標準モジュール検索パス `std/`（拡張子 `.lane` 省略可）
struct align(64) Particle { x: f32, y: f32, z: f32 }
union FloatBits { f: f32, u: u32 }
enum TokenKind: u16 { Eof = 0, Ident, Number = 10 } // 明示基底型 enum（ゼロコスト・型安全・v0.8）
const MASK_LOW: u32 = 0b1111_0000 & 0xFF;           // ゼロコスト定数（スカラー・ベクトル・読み取り専用配列）
const WEIGHTS: [f32; 4] = [1.0, 2.0, 3.0, 4.0];
@cfg(windows) extern "C" fn QueryPerformanceCounter(out: *i64) -> i32;
extern "C" fn printf(fmt: *const u8, ...) -> i32;   // C 可変長引数 (`...`) 対応

@inline(never)
@hot
@fastmath
fn step(p: *Particle, dt: f32) -> void { ... }
```

---

## 2. 型システム

**暗黙の型変換は一切ありません。** リテラル（整数・浮動小数）のみ文脈の型に合わせられます。

### 2.1 スカラー型
- 符号付き整数: `i8`, `i16`, `i32`, `i64`
- 符号なし整数: `u8`, `u16`, `u32`, `u64`, `uptr`（ポインタ幅・64bit）
- 浮動小数点: `f16`（半精度 IEEE-754 binary16・v0.9）, `bf16`（Brain Float 16・v0.9.1）, `f32`, `f64`
- 論理・空: `bool`（メモリ上 1バイト）, `void`

### 2.2 ポータブル SIMD ベクトル型 & マスク型
- 浮動小数ベクトル: `f16x4`, `f16x8`, `f16x16`, `f16x32`（AVX-512 FP16 対応）, `bf16x4`, `bf16x8`, `bf16x16`, `bf16x32`（AVX-512 BF16 / ARM64 BF16 対応・v0.9.1）, `f32x4`, `f32x8`, `f32x16`, `f64x2`, `f64x4`, `f64x8`
- 整数ベクトル: `i32x4`, `i32x8`, `i32x16`, `i64x2`, `i64x4`, `i64x8`, `u32x4`, `u32x8`, `u32x16`, `u64x2`, `u64x4`, `u64x8`, `i8x16`, `i8x32`, `i8x64`, `u8x16`, `u8x32`, `u8x64`
- マスク型: `mask2`, `mask4`, `mask8`, `mask16`, `mask32`, `mask64`
  - ベクトル同士の比較（`<`, `<=`, `>`, `>=`, `==`, `!=`）は対応レーン長の `maskN` を返します。
  - マスク同士は `&`, `|`, `^`, `!`（または `~`）で論理演算できます。
  - 512bit 型（`f32x16`, `mask16` 等）は AVX-512 CPU では `%zmm` / `%k` レジスタへ1対1で落ち、AVX2 CPU でも自動的に 256bit×2 に分割されてポータブルに動作します。

### 2.3 ポインタ型とデフォルト `noalias`
| 表記 | 書き込み | エイリアス規約（関数引数時） |
| :--- | :---: | :--- |
| `*T` | 可 | **非エイリアス（`noalias`）** |
| `*const T` | 不可 | **非エイリアス（`noalias readonly`）** |
| `*alias T` | 可 | エイリアス可 |
| `*const alias T` | 不可 | エイリアス可（`readonly`） |

- 関数パラメータのポインタはデフォルトで重ならない前提（Fortran 流儀）になります。
- テスト時に `lane run --check-alias` / `lane build --check-alias` を付けると、重なり違反を実行時に検出し診断メッセージを出してアボートします（`*const` 同士の重複や `*alias` 引数は正常に許可）。

### 2.4 複合型・関数ポインタ
- **構造体**: `struct [align(N)] Name { field: Type, ... }`
  - フィールドは**宣言順どおり**に配置され、コンパイラによる勝手な並び替えはありません。
  - ポインタ経由の自己参照（`next: *Node` 等）が可能です。
- **共有体（v0.5）**: `union [align(N)] Name { field: Type, ... }`
  - C 互換のタグなしメモリ共有（全フィールドのオフセットは `0`、サイズ・アライメントは最大フィールドおよび `align(N)` から確定）。
  - リテラルは 1 フィールドのみ初期化します（例: `FloatBits { f: 1.0 }`）。
- **列挙型（v0.8）**: `enum Name [: IntType] { Variant [= val], ... }`
  - 基底整数型省略時は `u32`。`Name.Variant` で参照し、LLVM IR 上は基底整数と同一のゼロコスト即値。
  - `switch`・`==`/`!=`/`<`・`const`・構造体フィールドに対応し、整数との変換は `cast(e, u32)` / `cast(raw, Name)` で明示します。
- **固定長配列**: `[T; N]`
- **関数ポインタ**: `fn(T1, T2) -> R`（C ABI）
  - 関数名をそのまま値として代入・引数渡し可能。配列に入れてディスパッチテーブルを作れます。

---

## 3. 変数・演算・制御構文

### 3.1 束縛・リテラル・代入
```text
let x: f32 = 1.0;                      // 不変束縛（再代入不可）
var i: u64 = 0;                        // 可変変数
var buf: [f32; 8];                     // 未初期化スタック変数
let p: *const u8 = null;               // ヌルポインタリテラル（文脈のポインタ型に適合）
let ch: u8 = '\n';                     // 文字リテラル ('a', '\n', '\0', '\'', '\\', '\t', '\r'・v0.8)
let mask: u32 = 0xFF00_00FF | 0b1010;  // 16進 (0x)・2進 (0b)・桁区切り (_)
let w: [f32; 4] = [0.25, 0.5, 0.75, 1.0];    // 配列リテラル
let v: u32x4 = [1, 2, 4, 8];                 // SIMD ベクトルリテラル（定数なら 1 命令ロード）
i += 1;                                // 複合代入 (+=, -=, *=, /=, %=, &=, |=, ^=, <<=, >>=)
```

### 3.2 演算子と整数オーバーフロー
- 算術: `+`, `-`, `*`, `/`, `%`（`+`, `-`, `*`, `/` は SIMD ベクトルにも対応）
- ビット: `&`, `|`, `^`, `<<`, `>>`, `~`
- 比較: `==`, `!=`, `<`, `<=`, `>`, `>=`
- 短絡論理: `&&`, `||`, `!`（`bool`）
- ポインタ: `&lvalue`（アドレス取得）, `*ptr`（参照外し）, `ptr[i]`, `p.field`
- **整数の `+`, `-`, `*` は2の補数ラップに完全定義**（UB なし）。オーバーフローしない前提をコンパイラへ明示したい場合は `add_nsw(a, b)` / `sub_nsw(a, b)` / `mul_nsw(a, b)` を使います。

### 3.3 制御構文（最小セット）
`loop` と `while` はいずれもデフォルトで Faithful Lowering メタデータ（自動展開/自動ベクトル化 OFF）が付与されます。

```text
// loop / while / break / continue
loop {
    if @unlikely(i >= n) { break; }
    if cond { continue; }
    i += 1;
}

while @likely i < n {
    i += 1;
}

// if / else（分岐ヒント @likely / @unlikely 対応）
if @likely(x > 0.0) {
    ...
} else if x < 0.0 {
    ...
} else {
    ...
}

// switch（フォールスルーなし、複数ラベル・文字リテラル・enum対応、LLVMジャンプテーブル直結）
switch tok {
    case TokenKind.Eof: { return 0; }
    case TokenKind.Ident, TokenKind.Number: { acc += 1; }
    default: { unreachable(); }
}

// 通常の return と、末尾呼び出し保証 musttail return（直接・間接どちらにも対応）
musttail return table[next_op](ip, table, acc);
```

---

## 4. 関数ディレクティブ

| ディレクティブ | 意味 |
| :--- | :--- |
| `@inline(always)` / `@inline(never)` | インライン展開を明示強制・禁止 |
| `@hot` / `@cold` | 命令キャッシュ配置の最適化（`.text.hot` / `.text.unlikely`） |
| `@cc(c)` / `@cc(fast)` | 呼び出し規約の指定（デフォルトは `c`） |
| `@fastmath` / `@fastmath(approx)` | 関数単位で高速浮動小数点最適化を明示許可（`@fastmath` は NR 1回精度の `vrsqrt14ps`/`vrcp14ps`、`@fastmath(approx)` は 1 命令ハードウェア近似）。デフォルトは厳密 IEEE-754 |
| `@export`（v0.9） | 共有ライブラリ（`--emit-shared`）向けにシンボルをエクスポート（Windows では `dllexport`、POSIX では `dso_local`）。Python `ctypes` や C/Rust から直接呼び出し可能 |
| `@kernel` / `@kernel(N)` | GPU で実行する関数の入口。`N` は 1 グループの大きさの上限。戻り値は `void`。GPU ターゲット専用で、ホストからだけ起動できる（[8 章](#8-gpunvidia--amd)） |

---

## 5. 組み込みプリミティブ（Builtins）

### SIMD・数値
- `splat(VecType, scalar) -> VecType` — スカラーを全レーンにブロードキャスト
- `fma(a, b, c)` — ハードウェア積和演算 `a * b + c`（`f16`, `bf16`, `f32`, `f64` および各浮動小数ベクトル）
- `dot_bf16(acc_f32xN, a_bf16x2N, b_bf16x2N) -> f32xN`（v0.9.1） — BF16 ペア積和の FP32 累積（`N = 4, 8, 16`）。Zen 4/5 AVX-512 BF16 では 1 命令 `vdpbf16ps`、ARM64 NEON では `bfdot`、非対応 CPU ではポータブル展開へ自動低下
- `lookup16(table: i8x16, index: u8x16) -> i8x16` — 16 要素の表を引く。各レーンは `table[index & 15]`。ARM64 では 1 命令 `tbl`、ほかのターゲットでは要素ごとの読み出しに展開
- `dot_i8(acc: i32x4, a: i8x16, b: i8x16) -> i32x4` — 隣り合う 4 組の `i8` の積の和を、各レーンの `acc` に足す。ARM64 では 1 命令 `sdot`、ほかのターゲットでは整数の積和に展開
- `matmul_i8(acc: i32x4, a: i8x16, b: i8x16) -> i32x4` — `a` と `b` をそれぞれ 8 要素 2 行の行列とみなし、`acc + a * b^T` を行優先の 2x2 で返す。ARM64 では 1 命令 `smmla`（ARMv8.6 の I8MM が必要）、ほかのターゲットでは整数の積和に展開
  - ARM64 では、プログラムが `dot_i8`（DotProd）・`matmul_i8`（I8MM）・`dot_bf16`（BF16）を 1 つでも使うと、その命令の使用を全関数に許可する（関数ごとに違うと LLVM がインライン化しないため）。その命令を持たない CPU では実行できない
- `sqrt(x)` / `abs(x)` / `min(a, b)` / `max(a, b)` — スカラー・SIMD 両対応
- `rsqrt_approx(x)` / `rcp_approx(x)`（v0.6） — 1 命令の高速ハードウェア近似逆平方根・逆数（AVX-512 `vrsqrt14ps`/`vrcp14ps`、AVX2 `vrsqrtps`/`vrcpps`、ARM64 `frsqrte`/`frecpe`、Wasm フォールバックへポータブル低下）
- `hsum(vec)` / `hmin(vec)` / `hmax(vec)`（v0.6） — SIMD ベクトルの水平リダクション（`@llvm.vector.reduce.*`）
- `extract(vec_or_mask, idx)` / `insert(vec_or_mask, idx, val)`（v0.6） — SIMD レーン抽出・挿入
- `select(cond_or_mask, a, b)` — `bool` なら分岐レス条件選択（`cmov`）、`maskN` ならレーン単位ブレンド（`vblendvps`）
- `any(maskN) -> bool` / `all(maskN) -> bool` — マスクの横方向リダクション（`vptest` 等）
- `bitmask(maskN) -> u32 | u64` — マスクを整数ビット列へ変換（`mask2..mask32` は `u32`、`mask64` は `u64`、`vmovmskps` / `kmovw`）
- `shuffle(vecA, vecB, idx0, idx1, ...)` — 定数レーンシャッフル。`vecA` と `vecB` は同じ型で、インデックスは `vecA`、`vecB` の順に通し番号を付けたレーンを選ぶ整数リテラル（`N` レーンなら `0..2N-1`）。結果のレーン数はインデックスの個数で決まる（`f32x16` から 4 個選ぶと `f32x4`、`f32x4` 2 本から 8 個選ぶと `f32x8`）。その幅のベクトル型がなければ型エラー

### メモリ・キャッシュ・ポインタ
- `load_aligned(Type, ptr)` / `load_unaligned(Type, ptr)`
- `store_aligned(ptr, val)` / `store_unaligned(ptr, val)`
- `store_nt(ptr, val)` — Non-temporal 書き込み（キャッシュ非汚染）
- `compress_store(ptr, vec, mask)` — マスクが真のレーンだけを先頭から隙間なく詰めて書き出す（AVX-512 では 1 命令 `vpcompressd` / `vcompressps` へ直結、非 AVX-512 でもポータブル動作）
- `gather(VecType, base_ptr, idx_vec, mask, passthru) -> VecType`（v0.9） — マスク付きインデックス集約ロード（AVX-512 `vgatherdps` へ直結）
- `scatter(base_ptr, idx_vec, val_vec, mask) -> void`（v0.9） — マスク付きインデックス分散ストア（AVX-512 `vscatterdps` へ直結）
- `ptr_add(ptr, offset)` — 要素単位のポインタ加算
- `prefetch_r(ptr, locality)` / `prefetch_w(ptr, locality)`（`locality` は `0..3`）

### Atomic・メモリオーダリング・並列（v0.4）
メモリオーダリングは識別子で明示します：`relaxed` / `acquire` / `release` / `acq_rel` / `seq_cst`。
実行ファイル生成時は `-pthread` が自動リンクされるため、`extern "C" fn pthread_create(...)` 等と組み合わせてそのままマルチスレッド実行できます。

- `atomic_load(ptr, ordering) -> T`（`relaxed | acquire | seq_cst`）
- `atomic_store(ptr, val, ordering) -> void`（`relaxed | release | seq_cst`）
- `atomic_add(ptr, val, ordering) -> T` / `atomic_sub` / `atomic_xchg`（旧値を返す RMW）
- `atomic_cas(ptr, expected, desired, ordering) -> bool`（成功時 `true`）
- `fence(ordering) -> void`（`acquire | release | acq_rel | seq_cst`）

### 型変換・レイアウト・ビット操作・ヒント
- `cast(expr, TargetType)` — 明示的な値変換（スカラーおよび同レーン長の SIMD ベクトル間変換 `f32x16 <-> i32x16` 等に対応）
- `bitcast(expr, TargetType)` — 同一サイズ型のビット再解釈
- `sizeof(Type)` / `alignof(Type)` / `offsetof(StructType, field)` — コンパイル時定数
- `ctz(int)` / `clz(int)`（v0.9） — 末尾 / 先頭ゼロビット数（`tzcnt` / `lzcnt`）
- `popcnt(int)` — 立っているビット数（`popcnt`）
- `bswap(int)` / `bitreverse(int)` / `rotl(int, shift)` / `rotr(int, shift)`（v0.9） — バイトスワップ・ビット反転・ビット回転（1 命令 LLVM 組み込み直結）
- `assume(bool)` / `unreachable()` — AIが保証する不変条件・到達不能の通知

---

## 6. CLI・リッチ診断・`--check-alias` v2・AIフィードバックレポート（v0.7）

```bash
lane check <file.lane> [--report=json] [--check-alias] [--target=TRIPLE] [--error-format=text|json]
lane build <file.lane> [-o OUT] [--emit-ir | --emit-asm | --emit-obj | --emit-shared]
                       [--opt=O0|O1|O2|O3] [--march=native] [--target=TRIPLE]   # GPU は 8 章
                       [--allow-backend-loop-opt] [--check-alias]
                       [--error-format=text|json]
                       [--report=json | --report-file=PATH]
lane run   <file.lane> [--check-alias] [--error-format=text|json] [args...]
```

- **ARM64 版 Windows の exe**: x64 の Windows から `--target aarch64-pc-windows-msvc` で作れます。Visual Studio Installer の「個別のコンポーネント」で、MSVC の ARM64 用ビルドツールを追加しておいてください。
- **マルチファイル・キャレット診断 & `--error-format=json`（v0.7）**：
  - `import` 先を含む全ファイルで、ファイルパス・行/列・該当ソース行・`^` キャレット・Lane 固有の修正ヒント（暗黙変換 → `cast`、C 型名 → Lane 型名など）を表示します。
  - `--error-format=json` で AI ツール向けの構造化エラー JSON を出力します。
- **`--check-alias` v2（間接構造体ポインタエイリアス検査・v0.7）**：
  - 引数ポインタ同士の直接重なりに加え、関数および呼び出し先で実際にアクセスされる構造体ポインタフィールド（最大2段 `p.f` / `p.f.g`）を NULL ガード付きで他引数と照合し、`-O2` のみで踏みがちな間接 `noalias` 違反を偽陽性ゼロで即座に検出します。
- **`--report=json`（ループ単位メトリクス & レジスタ圧・v0.7）**：
  - `timings_ms`: `parse_ms`, `check_ms`, `codegen_ms`, `backend_ms`
  - `structs[]`: `size_bytes`, `align_bytes`, `total_padding_bytes`, `tail_padding_bytes`, 各フィールドの `offset` / `padding_before`
  - `unions[]`: `size_bytes`, `align_bytes`, 各フィールドの `offset`（`0`） / `size_bytes`
  - `functions[]`: `fastmath`, および `codegen`:
    - `instruction_count`, `simd_instruction_count`, `simd_ratio`, `fma_instruction_count`, `mem_instruction_count`
    - `branch_count`, `call_count`, `stack_frame_bytes`, `register_spills_and_reloads`
    - **ループ単位解析（v0.7）**: `loop_count`, `loop_spills_and_reloads`, `innermost_loop_spills`, `loops[]`（各ループの `header`, `depth`, 命令数, FMA/MEM数, スピル数）
    - **レジスタ圧 & 命令ミックス（v0.7）**: `registers`（`zmm`, `ymm`, `xmm`, `k_mask` / ARM64 `vec`）, `instruction_mix`（`fma`, `simd_alu`, `mem`, `branch`, `call`, `other`）
    - `assembly`: 関数単位の生成アセンブリ全文

---

## 7. クロスプラットフォーム最小標準モジュール（`std/`・v0.8）

`import "std/..."`（`.lane` 省略可）で、プリプロセッサ不要・ゼロ隠れコストの標準モジュールを利用できます（Windows / Linux / macOS 共通 API）：

- `std/mem.lane`: `alloc_bytes` / `free_bytes`、`alloc_aligned64` / `free_aligned64`、`mem_zero` / `mem_copy` / `mem_eq` / `cstr_len`、線形バンプ `Arena`、動的文字列・バイナリ構築用 `ByteBuf`
- `std/io.lane`: `io_read_file` / `io_write_file`
- `std/time.lane`: 単調高精度クロック `time_now_sec()` / `time_now_ms()`（`@cfg(windows)` QPC / `@cfg(posix)` `clock_gettime`）
- `std/rand.lane`: 高速決定論的 PRNG `xorshift32` / `rand_f32` / `xorshift64` / `rand_f64`
- `std/thread.lane`: `thread_cpu_count()` + 永続マルチコア `ThreadPool`（`thread_pool_create` / `thread_pool_run` / `thread_pool_destroy`、`@cfg(windows)` Win32 / `@cfg(posix)` pthreads）
- `std/gpu.lane`: NVIDIA / AMD GPU の操作（8 章）。Windows / Linux 用

---

## 8. GPU（NVIDIA / AMD）

GPU で動かす関数（カーネル）と、それを呼び出す CPU 側のプログラム（ホスト）を別のファイルに書き、別々にビルドします。CUDA SDK は不要で、ビルドには `clang`、実行には GPU のドライバだけを使います。まず NVIDIA の場合を説明します。AMD での違いは[この章の最後](#amd-の-gpu)にあります。

```text
// kernel.lane
@kernel
fn add(dst: *f32, src: *const f32, n: u32) -> void {
    let i: u32 = gpu_global_id(0);      // この関数は要素ごとに並列に呼ばれる
    if i < n { dst[i] = dst[i] + src[i]; }
}
```

```bash
lane build kernel.lane --target nvptx64-nvidia-cuda   # -> kernel.ptx
```

```text
// main.lane（エラー処理は省略）
import "std/gpu.lane";

var g: Gpu;
gpu_open(&g, 0);
let k: *u8 = gpu_kernel(&g, gpu_load_file(&g, "kernel.ptx"), "add");
var dst: u64 = gpu_alloc(&g, bytes);                  // GPU メモリのアドレスは u64
var src: u64 = gpu_alloc(&g, bytes);
gpu_upload(&g, dst, cast(a, *u8), bytes);
gpu_upload(&g, src, cast(b, *u8), bytes);

var args: [*u8; 3];                                   // 各引数の値を指すポインタ
args[0] = cast(&dst, *u8);
args[1] = cast(&src, *u8);
args[2] = cast(&n, *u8);                              // n は引数と同じ u32 で用意する
gpu_dispatch(&g, k, n, 128, &args[0]);                // n 個を 128 個ずつのグループで開始
gpu_download(&g, cast(a, *u8), dst, bytes);           // 計算が終わるのを待ってから読み戻す
gpu_close(&g);
```

- **番号の取得**: `gpu_global_id(d)`（全体での番号）、`gpu_local_id(d)`（グループ内の番号）、`gpu_local_size(d)`、`gpu_group_id(d)`、`gpu_group_count(d)`。`d` は `0`〜`2` のリテラル、戻り値は `u32` です。
- **グループ内の共有メモリ**: `gpu_shared([T; N])` は、同じグループの全員が読み書きできる高速なメモリを `*T` で返します。中身は初期化されません。書いた場所ごとに 1 つ確保され、1 グループで合計 48 KB ほどまでです。
- **バリア**: `gpu_barrier()` は、グループの全員がここに来るまで待ちます。共有メモリに書いてから他の要素が読むまでの間に入れます。グループの全員が必ず通る場所に置いてください（一部だけが通ると止まります）。
- **グループの大きさの上限**: `@kernel(256)` のように書くと、そのカーネルの 1 グループは最大 256 個（`gpu_local_size(0)` × `(1)` × `(2)`、1〜1024 のリテラル）と宣言できます。AMD では、コンパイラが 1 個あたりに使えるレジスタが増え、レジスタを多く使うカーネルが速くなることがあります。超える大きさで起動すると `gpu_dispatch` が `false` を返します。NVIDIA では何も変わらず、超えてもエラーになりません。
- **個数の端数**: `gpu_dispatch` はグループ単位に切り上げて実行するので、カーネル側で `i < n` を確認します。2 次元・3 次元で実行するときは `gpu_dispatch3` を使います。
- **エラー**: `std/gpu.lane` の関数は失敗すると `false` / `0` / `null` を返します。理由は `gpu_error_name(&g)`、カーネルの読み込みエラーの詳細は `g.log` で分かります。
- **`noalias`**: カーネルのポインタ引数も標準で `noalias` です。同じ GPU メモリを 2 つの引数に渡すときは `*alias T` にします。
- **対象の GPU**: NVIDIA では、標準で RTX 20 シリーズ（`sm_75`）以降で動く PTX を出力します。`--march sm_89` のように変更できます。
- **SIMD 型**: GPU では `f32x8` は「8 個のレジスタ」になります。1 命令で 8 個計算できるわけではありませんが、読み込みをまとめたり、値のブロックをレジスタに置いたりするのに使えます（`examples/gpu_gemm/`）。
- **使えないもの**: `printf` などの C の関数はカーネルから呼べません。`--check-alias` と `--report=json` の命令数の集計も GPU には対応していません。
- `--opt O0` では、使っていない関数が PTX に残り、読み込みに失敗することがあります。

### AMD の GPU

カーネルのソースは同じです。違うのは、ビルドのターゲットと、GPU を開く関数だけです。

```bash
lane build kernel.lane --target amdgcn-amd-amdhsa   # -> kernel.ll
```

```text
gpu_open_amd(&g, 0);                                  // gpu_open の代わり
let k: *u8 = gpu_kernel(&g, gpu_load_file(&g, "kernel.ll"), "add");
```

- **機種ごとのビルドは不要**: 出力は LLVM IR のままです。読み込むときに、ドライバに入っているコンパイラがその PC の GPU に合わせて機械語にします。そのため `--opt` と `--march` は効かず、`--emit-asm` は使えません。大きなカーネルでは読み込みに数秒かかることがあります。
- **必要なもの**: Windows では AMD のドライバだけです。Linux では ROCm の実行用ライブラリ（AMD の apt リポジトリの `hip-runtime-amd`）が必要で、ユーザーを `render` グループに入れます。
- **動作確認**: Radeon AI PRO R9700（RDNA 4、Windows）、Ryzen AI Max+ 395 の内蔵 GPU Radeon 8060S（RDNA 3.5、Ubuntu 24.04 + ROCm 7.2.4）、Ryzen 7 9700X の内蔵 GPU（RDNA 2、Windows）で確認しています。
- **`device_index`**: CPU の内蔵 GPU も 1 台と数えます。どれが開いたかは `g.name` で分かります。環境変数 `HIP_VISIBLE_DEVICES=1` のように指定すると、その番号の GPU だけが見えるようになります。
- **`gpu_close`**: そのプログラムが同じ GPU で使っているものを、ほかの `Gpu` の分も含めてすべて解放します。
- **片方だけのコード**: `@cfg(nvptx)` / `@cfg(amdgpu)` で分けられます。`@cfg(gpu)` は両方に当てはまります。

動く例は `examples/gpu_nbody/`（基本）と `examples/gpu_gemm/`（共有メモリとバリア）にあります。
