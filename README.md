# Lane

**Lane** は、**「AIがコードを書いて直接最適化する」ことを前提に設計された、Cライク・CPU非依存の性能特化プログラミング言語**です（現在 **v1.2 完全スタンドアロン・セルフホスト達成（Python 不要）**）。

> **基本思想**: コンパイラの自動最適化よりも、今後のAIの能力向上のほうが速い。
> コンパイラが複雑な解析や勝手な変形（自動ベクトル化・自動展開・UB前提の最適化）でAIの意図を邪魔するのではなく、**言語仕様を極限までシンプルかつ明示的にし、コンパイラは「忠実な変換器＋AI向けフィードバック器」に徹する**。

---

## 特徴（5つの柱）

1. **隠れたコストゼロ・極限シンプルな構文**
   - 暗黙の型変換・暗黙のメモリ確保・例外・RAII・ヘッダファイル・プリプロセッサを廃止。
   - 整数演算はデフォルトで2の補数ラップに完全定義（予測不能なUBを排除。必要な時のみ `add_nsw` 等で明示）。
2. **第一級ポータブル SIMD & マスク型（128 / 256 / 512bit）**
   - `f32x4`, `f32x8`, `f32x16`, `i32x16`, `u32x16`, `mask8`, `mask16`, `mask64` 等を標準型として提供。
   - `fma`, `select(mask, a, b)`, `any`, `all`, `bitmask`, `shuffle`, `ctz`, `popcnt`, `load_aligned`, `store_nt` で AVX2/FMA・AVX-512（`%zmm` + `%k`）・ARM64 NEON 相当へ素直に落ちるコードを移植性高く書ける。
3. **メモリレイアウトとエイリアスの完全制御**
   - `struct align(64)` で宣言順どおりにレイアウト確定（勝手な並び替えなし）。
   - **関数パラメータのポインタはデフォルト `noalias`**（重なり得る場合のみ `*alias T` と明示）。デバッグ時は `--check-alias` で実行時違反を即座に検出可能。
4. **コンパイラへの「お願い」ではなく「命令」**
   - `@inline(always|never)`, `@hot`, `@cold`, `@likely`, `@unlikely`, `musttail return`（間接末尾呼び出しジャンプ）, `switch`（フォールスルーなし）, `prefetch_r/w`, `assume`, `unreachable`。
   - ループにはデフォルトで `llvm.loop.vectorize.enable=false` / `llvm.loop.unroll.disable` を付与し、AIが書いたSIMDや展開構造を忠実に保つ（Faithful Lowering）。
5. **AI最適化ループ向けフィードバック（`--report=json`）**
   - コンパイル時に `struct` のオフセット・パディング量、各関数の命令数・SIMD比率・FMA数・分岐数・スタックサイズ・**レジスタスピル回数**・生成アセンブリを JSON で返却。

---

## ベンチマーク結果（vs `clang 18 -O3 -march=native`）

測定環境: Linux x86_64（AMD Ryzen 7 5825U / AVX2 + FMA、シングルスレッド）。
全ケースで C 側も `restrict` + `__builtin_assume_aligned` + `fmaf` を入れたチューニング版と比較し、出力の完全一致を検証しています。

| ベンチマーク | C naive (`-O3`) | C tuned (`-O3`) | **Lane（AI最適化）** | 最大高速化 | ポイント |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **3D フラスタムカリング＋圧縮**（ランダム 262k×100） | 380.82 ms | 369.02 ms | **29.86 ms** (878M/s) | **12.76x** | `f32x8`+`bitmask`+完全分岐レス圧縮（`br=2`） |
| **3D フラスタムカリング＋圧縮**（クラスタ 262k×100） | 61.36 ms | 54.56 ms | **14.91 ms** (1.76G/s) | **4.12x** | 早期2平面スキップ＋全可視256bit一括ストア＋`ctz` |
| **レイ vs 球体群 交差判定**（4,096球×2,048レイ） | 11.52 ms | 10.71 ms | **1.10 ms** (7.65G/s) | **10.51x** | `any(mask8)` 早期スキップ＋4レイパケット共有 |
| **100% Lane 3Dレイトレーサー（1コア）**（1280×720 4xAA 4反射） | — | 1,195.09 ms | **374.81 ms** (2.67 FPS) | **3.19x** | カメラ`co`/`c`事前計算＋4レイAAパケット＋`@cc(fast)` 0スピル |
| **100% Lane 3Dレイトレーサー（6コア並列）**（1280×720 4xAA 4反射） | — | 292.84 ms (6T) | **92.71 ms** (10.79 FPS) | **3.16x** (vs 1T C: **12.89x**) | `atomic_add` ロックフリー動的ワークスティーリング（ビット完全一致） |
| **3D 衝突物理**（地面バウンド＋球体衝突 `sqrt`） | 13.44 ms | 12.77 ms | **5.72 ms** (1.72G/s) | **2.35x** | 地面分岐レス＋球体 `any` スキップ＋JSONスピル削減 |
| **バイトコードVM**（ランダム命令 50k×200） | 68.85 ms | — | **62.24 ms** (161M/s) | **1.11x** | `ip` レジスタ固定の間接 `musttail` ディスパッチ |
| **3D パーティクル積分**（単純SoA 262k×200） | 22.25 ms | 22.14 ms | **21.95 ms** (2.39G/s) | **1.01x** | 自動ベクトル化OFFでも `clang -O3` と同等以上 |

### Zen 5 / AVX-512 実測（AMD Ryzen 7 9700X・`clang 19 -O3 -march=znver5` 比）

512-bit SIMD（`f32x16`, `u32x16`, `mask16`）＋ハードウェア `vpcompressd`（`compress_store`）＋ 32本の `%zmm` レジスタを活かした実測結果：

| ベンチマーク | C (`clang 19 -O3 znver5`) | **Lane AVX-512（AI最適化）** | 対 C 倍率 | ポイント |
| :--- | ---: | ---: | ---: | :--- |
| **3D フラスタムカリング＋圧縮（ランダム 262k×100）** | 237.1 ms (tuned 222.8 ms) | **4.78 ms** (5.48 G/s) | **49.57x** (tuned 比 **46.57x**) | 2x展開 `f32x16` + `compress_store` (`vpcompressd`)・`br=2`・0スピル |
| **3D フラスタムカリング＋圧縮（クラスタ 262k×100）** | 35.03 ms (tuned 28.16 ms) | **3.21 ms** (8.17 G/s) | **10.92x** (tuned 比 **8.78x**) | 2平面早期スキップ + `compress_store` (`vpcompressd`)・0スピル |
| **レイ vs 球体群 交差判定（4,096球×2,048レイ, 1T）** | 5.54 ms (tuned 5.41 ms) | **0.286 ms** (29.37 G/s) | **19.41x** (tuned 比 **18.95x**) | 32レイ×16球パケット + `%k` `kortestw`（Zen 5 FMAルーフライン9割超） |
| **100% Lane 3Dレイトレーサー（1280×720 4xAA 4反射, 1T）** | 538.68 ms (1.86 FPS) | **57.57 ms** (17.37 FPS) | **9.36x** | 16-Ray Wavefront 512-bit シェーディング＋`sqrt`レスシャドウ（1Tで16T C超え） |
| **100% Lane 3Dレイトレーサー（同上, 16T 並列, WSL2）** | 76.30 ms (13.11 FPS) | **8.19 ms** (122.07 FPS) | **9.32x** (1T C 比 **65.8x**) | `atomic_add` ロックフリー動的ワークスティーリング（1T/16T ビット完全一致） |
| **100% Lane 3Dレイトレーサー（同上, 16T, ネイティブ Windows）** | — | **3.74 ms** (267.4 FPS) | 1T: **34.76 ms** (28.8 FPS) | 光線を囲む円すいで候補の球だけを選んで判定 + LLVM 23 + `@fastmath` + Win32 `CreateThread`（WSL2 と共通コア・`vcvarsall` 不要で自動リンク） |
| **100% Lane 4,096球 BVH16 + ガラス屈折（1280×720 6反射, 16T Win）** | — | **4.42 ms** (**226.2 FPS**, 1xAA) | 4xAA: **16.99 ms** (**58.9 FPS**) | 4×4 16レイパケット BVH16＋コーンカリング＋並列シャドウ＆仮想カメラ床反射＋解析ガラス屈折（動的再構築 **0.167 ms**） |
| **100% Lane 3D N-Body 銀河衝突（16,384星・厳密 $O(N^2)$・16T Win）** | — | **2.82 ms** (**354.4 FPS**) | 物理 **2.37 ms** (**113.1 Gpairs/s**) | v0.6 `rsqrt_approx`（1命令 `vrsqrt14ps`）+ `32×2` AVX-512（換算 **2.26 TFLOP/s**）＋16T HDR Bloom & ACES |
| **100% Lane リアルタイム・パストレーサー（1280×720 7反射 GI, 16T Win）** | — | **7.63 ms** (**131.0 FPS**, 1spp+Denoise) | 128 spp 収束 **0.67 秒** | 16 パス同時追跡（終わったレーンに次の光線を即補充）＋NEE 面光源サンプリング＋16-wide G-Buffer エッジ保持 À-Trous デノイザ（帯単位で 3 パス連続処理・**2.15 ms**）（**168.2M パス/秒**） |
| **100% Lane リアルタイム粒子流体シミュレータ（20,480粒子・720p, 16T Win）** | — | **0.687 ms** (**1,454.8 FPS**) | 物理 **0.419 ms** + 描画 **0.269 ms** | O(N) 空間ハッシュ連続ソート＋2サブステップ DDR 流体物理（近傍 16 並列 SIMD）＋表面張力＋染料混合＋720p メタボール透明液体シェーダー |
| **100% Lane Qwen3-0.6B LLM 推論エンジン（BF16 / Q4_1, Win）** | — | **Q4_1: 114.8 tok/s**（8.7 ms/tok）<br>BF16: **40.6 tok/s**（24.6 ms/tok） | Q4 Prefill **159.0 tok/s**<br>12T量子化 **118 ms**（355 MB） | **ゼロ外部MLライブラリ・ゼロ変換**で 1.5 GB `model.safetensors` を直接 `mmap`＋64B完全アライン非対称 Q4_1（`vpmovzxbd`+`vcvtdq2ps`+`fma`）/ BF16（`vdpbf16ps`）＋ロックフリースピンバリア＋UTF-8 BPE。自前 `lanec` 単体 **3.2 ms** でビルド＆日本語爆速生成！ |
| **100% Lane AVX-512 BF16 GEMM（`1536³` / `3072³`, 8物理コア Win）** | 39.03 ms (185.7 GFLOP/s) | **1.466 ms** (**4.94 TFLOP/s**!) | **26.6x**（1T: **673.4 GFLOP/s** / **19.0x**） | `dot_bf16`（`vdpbf16ps` 64 FLOPs/命令）+ `6×64` 24-ZMM ループ内 0スピル＋`bf16x16` SIMD VNNI パック（パック込み **4.28 TFLOP/s**、`3072³` 持続 **4.09 TFLOP/s**、Pythonゼロ `lanec` 単体ビルド実行！） |
| **100% Lane 完全スタンドアロン・コンパイラ `lanec` v1.2** | — | **2.3〜5.6 ms**（全4デモ・**14〜16x 高速化**） | 自己ビルド **7.8 ms**（1.41MB IR） | **Python 完全不要！** `lanec build / run / check`＋Win32/MSVC SDK 自動検出内蔵。Stage 2 `lanec2` 単体で自分自身と全4大 AVX-512 デモ（流体 268 FPS / 銀河 364 FPS / パストレーサ 53 FPS / BVH16 152 FPS）を直接ビルド＆実行可能 |

### CPU非依存ポータブル SIMD 実証（同一ソース無変更：AVX2 16コア vs AVX-512 8コア）

`f32x16` / `mask16` / `rsqrt_approx` 等で書いた **100% 同一の Lane ソースコード**を、AVX-512 非対応の **Ryzen 9 3950X（Zen 2・16C/32T・AVX2 のみ）** と **Ryzen 7 9700X（Zen 5・8C/16T・AVX-512）** の両方でネイティブビルドして実測（1280×720）：

| 3D リアルタイムデモ（1280×720） | **Ryzen 9 3950X**（Zen 2 / 16C32T / **AVX2**） | **Ryzen 7 9700X**（Zen 5 / 8C16T / **AVX-512**） |
| :--- | ---: | ---: |
| **パストレーシング**（GI＋デノイザ）※ | **97.3 FPS** | 131.0 FPS |
| **BVH16 レイトレーシング**（4,096球・反射屈折・1xAA）※ | **204.9 FPS** | 226.2 FPS |
| **粒子流体シミュレーション**（20,480粒子・メタボール液体）※ | **590.1 FPS** | 1,454.8 FPS |
| **3D N-Body 銀河衝突**（16,384星・厳密 $O(N^2)$） | **169.8 FPS** | 354.4 FPS |
| **3D レイトレーシング**（64球・4xAA・4反射）※ | **192.7 FPS** | 267.4 FPS |

※ パストレーシング、BVH16、粒子流体、3D レイトレーシングは高速化後の値です（`--bench` 計測の中央値）。パストレーシングと粒子流体は同一ソースのまま、起動時に CPU を調べて AVX-512 では 16 並列、AVX2 では 8 並列に切り替えます。

- **パストレーシング**: 高速化前は 3950X で 55.3 FPS、9700X で 53.6 FPS。Core i7-13700（AVX2・24T）では約 100 FPS です。
- **BVH16 レイトレーシング**: 高速化前は 3950X で 142.6 FPS、9700X で 153.3 FPS。Core i7-13700 では約 190 FPS です。
- **3D レイトレーシング**: 高速化前は 3950X で 74.9 FPS、9700X で 132.6 FPS。Core i7-13700 では約 172 FPS です。
- **粒子流体**: 高速化前は 3950X で 184.8 FPS、9700X で 270.3 FPS。Core i7-13700 では約 960〜1,090 FPS です。

### 100% Lane v0.6 製 リアルタイム粒子流体シミュレータ（20,480〜32,768粒子・表面張力・染料混合・1,450 FPS）

![Realtime Particle Fluid Simulator](examples/fluid_sim/render_fluid.png)

> `bin\lane.cmd run examples\fluid_sim\realtime_win.lane -l user32 -l gdi32` 一発で起動（100% Pure Lane v0.6・4ファイル構成）。GPU なしで **20,480 粒子・毎フレーム 2 サブステップ** の O(N) 空間ハッシュ連続ソート＋Clavet Double-Density Relaxation（非圧縮性＋表面張力＋XSPH粘性＋リアルタイム染料混合）を **0.419 ms** で解き、1280×720 の滑らかなメタボール透明液体シェーダー（法線メニスカス・ウェットスペキュラ・フレネルリム・Beer-Lambert 吸収・白波フォーム）を **0.269 ms**、合計 **0.687 ms（1,454.8 FPS）** で描画（Ryzen 7 9700X・`--bench` 計測。ウィンドウ表示時は画面転送などが加わります）。左ドラッグでかき混ぜ、右ドラッグで渦ジェット、WASD/矢印で重力傾け、4シナリオ（ダム決壊／2色津波衝突／3色滝ピンボール／無重力液滴融合）をリアルタイム操作できます。

### 100% Lane v0.6 製 リアルタイム・モンテカルロ・パストレーサー（本物の GI・色移り・ソフトシャドウ・集光・DOF）

![Realtime Monte Carlo Path Tracer](examples/pathtracer/render_pt.png)

> `bin\lane.cmd run examples\pathtracer\realtime_win.lane -l user32 -l gdi32` 一発で起動（100% Pure Lane v0.6・4ファイル構成）。GPU なしで **本物のグローバルイルミネーション（色移り・面光源ソフトシャドウ・ガラス集光コースティクス・ブラシ仕上げ金属・薄レンズ被写界深度ボケ）** を **168.2M パス/秒** で計算。操作中は 16-wide エッジ保持 À-Trous デノイザと合わせて 1 フレーム **7.63 ms（131.0 FPS）** で描画し、128 spp のフォトリアル GI は **0.67 秒** で計算できます（Ryzen 7 9700X・`--bench` 計測。ウィンドウ表示時は画面転送などが加わります）。

### 100% Lane 製 3D 銀河衝突シミュレーション（16,384〜32,768星・厳密 $O(N^2)$ 重力・113 Gpairs/s）

![3D N-Body Galaxy Collision](examples/galaxy_sim/render_galaxy.png)

> `bin\lane.cmd run examples\galaxy_sim\realtime_win.lane -l user32 -l gdi32` 一発で起動（100% Pure Lane・4ファイル構成）。GPU なしで **16,384星の厳密全対 $O(N^2)$ 重力計算（毎フレーム 2.68 億ペア）** を **2.37 ms（113.1 Gpairs/s・換算 2.26 TFLOP/s）** で解きながら、1280×720 HDR 加算グロー＋ACES フィルミックトーンマップを **354 FPS**（**32,768星でも 100+ FPS**！）で描画。右ドラッグで超大質量ブラックホールを空間に落として星々を振り回せます。

### 100% Lane 製 4,096球 BVH16 + クリスタルガラス屈折 リアルタイム 3D レイトレーサー

![4,096-Sphere BVH16 Crystal Galaxy](examples/bvh_raytracer/render_bvh.png)

> `bin\lane.cmd run examples\bvh_raytracer\realtime_win.lane -l user32 -l gdi32` 一発でリアルタイム 3D ウィンドウが起動（100% Pure Lane・4ファイル構成）。箱の表面積が小さくなる位置で分割する 3段16-wide AVX-512 `BVH16` を **0.167 ms（167 µs）** で動的再構築しつつ、4×4 16レイパケット BVH16・タイルコーンカリング・並列太陽光シャドウパケット・仮想鏡像カメラ床反射パケット・解析的ガラス弦屈折を組み合わせ、4,096球＋透明ガラス＋クローム鏡面＋発光ネオンを 1280×720・6バウンスで **226.2 FPS（1xAA） / 58.9 FPS（4xAA）** リアルタイム描画します。

### 100% Lane 製 3D レイトレーサー出力サンプル（1280×720, 4xAA, 64球, 4バウンス反射・影）

![100% Lane 3D Raytracer](examples/raytracer/render_lane.png)

> `./bin/lane run examples/raytracer/main.lane` 一発でレンダリング可能（Cハーネスなし・4ファイル `import` 構成）。6コア並列（`atomic_add` ロックフリー動的ワークスティーリング）で **92.71 ms（10.79 FPS）**、同等の 6コア C `-O3 -march=native` 版（`292.84 ms / 3.41 FPS`）の **3.16倍高速**（単一コア C 比 **12.89倍**）。

---

## クイックスタート

必要環境: `python3` (3.12+) と `clang` (18+)。追加パッケージ不要です。
Linux / WSL2 / macOS に加え、**ネイティブ Windows（`bin\lane.cmd` / `python -m lane` + Visual Studio / Windows SDK ライブラリ自動検出）** にも完全対応しています。

```powershell
# ネイティブ Windows（通常の PowerShell からそのまま実行可能・vcvarsall 不要）
bin\lane.cmd run examples\vm_demo\main.lane
bin\lane.cmd run examples\raytracer\main_win.lane                           # 100% Lane 3D レイトレーサー（Win32 並列・267 FPS）
bin\lane.cmd run examples\raytracer\realtime_win.lane -l user32 -l gdi32        # 100% Lane リアルタイム 3D ウィンドウ（64球・4xAA で 230〜260 FPS、1xAA で 680〜820 FPS）
bin\lane.cmd run examples\bvh_raytracer\realtime_win.lane -l user32 -l gdi32    # 4,096球 BVH16 + クリスタルガラス屈折 リアルタイムウィンドウ
bin\lane.cmd run examples\galaxy_sim\realtime_win.lane -l user32 -l gdi32       # 3D 銀河衝突 N-Body（16,384星・113 Gpairs/s・354 FPS）
bin\lane.cmd run examples\pathtracer\realtime_win.lane -l user32 -l gdi32       # リアルタイム・パストレーサー（GI/色移り/集光/デノイザ・131 FPS）
bin\lane.cmd run examples\fluid_sim\realtime_win.lane -l user32 -l gdi32        # リアルタイム粒子流体シミュレータ（20,480粒子・メタボール液体・1,450 FPS）
bin\lane.cmd build lanec\main.lane -o lanec.exe                                # セルフホストコンパイラをビルド → 以降は Python 不要！
.\lanec.exe build lanec\main.lane -o lanec2.exe                                # Python ゼロで自分自身を直接ネイティブビルド（フロントエンド 7.8 ms!）
.\lanec.exe run examples\qwen3\main.lane --march znver5 -- --q4 --max-tokens 160 # Python ゼロで Qwen3-0.6B Q4_1 日本語 LLM 推論（114.8 tok/s・355 MB!）
.\lanec.exe run examples\qwen3\main.lane --march znver5 -- --max-tokens 160     # 同 BF16 モード（40.6 tok/s・5 ms 起動!）
.\lanec.exe run examples\bf16_gemm\main.lane --march znver5                    # Python ゼロで AVX-512 BF16 GEMM ビルド＆実行（4.94 TFLOP/s・C比 26.6x!）
.\lanec.exe run examples\galaxy_sim\realtime_win.lane -l user32 -l gdi32 -- --bench   # Python ゼロで3D銀河衝突デモをビルド＆実行（364 FPS / 2.34 TFLOPS!）
bin\lane.cmd build examples\gpu_nbody\kernel.lane --target nvptx64-nvidia-cuda  # GPU 用の kernel.ptx を作成（CUDA SDK 不要）
bin\lane.cmd run examples\gpu_nbody\main.lane                                 # NVIDIA GPU で N 体計算（65,536 体・175 Gpairs/s）
bin\lane.cmd build examples\gpu_gemm\kernel.lane --target nvptx64-nvidia-cuda   # GPU 行列積も同じ手順
bin\lane.cmd run examples\gpu_gemm\main.lane                                  # f32 の行列積（4096×4096・12.9 TFLOP/s）
bin\lane.cmd build examples\gpu_gemm\kernel.lane --target amdgcn-amd-amdhsa     # AMD GPU 用の kernel.ll を作成（ソースは同じ）
bin\lane.cmd run examples\gpu_gemm\main.lane examples\gpu_gemm\kernel.ll amd    # Radeon AI PRO R9700 で 4096×4096・14.4 TFLOP/s
python tools\lane_eval.py examples\bvh_raytracer\realtime_win.lane -l user32 -l gdi32 --top 8 --max-spills bvh16_trace_shadow=0 -- --bench
python -m unittest discover -s tests -v                                         # 全 46 テスト PASS（v1.2 スタンドアロン lanec・v1.1 フル機能 lanec2・v1.0 Stage1->2->3 不動点・v0.9 f16/bf16/gather/DLL・v0.8 std/enum・v0.7 診断/alias v2 含む）
```

```bash
# 1. マルチファイルデモを実行（import + switch + 関数ポインタ + musttail）
./bin/lane run examples/vm_demo/main.lane

# 2. デフォルト noalias 違反を実行時チェック付きで実行
./bin/lane run --check-alias examples/vm_demo/main.lane

# 3. コンパイル + AI向け JSON フィードバックレポートを確認
./bin/lane build examples/collision_bench/collision.lane --emit-obj --report=json

# 4. ベンチマーク評価ツール（コンパイル + レポート + C比較を一括実行）
./tools/lane_eval.py examples/ray_bench/raycast.lane examples/ray_bench/bench.c
./tools/lane_eval.py examples/culling_bench/culling.lane examples/culling_bench/bench.c
./tools/lane_eval.py examples/vm_bench/vm.lane examples/vm_bench/bench.c

# 5. 全ユニットテスト実行
python3 -m unittest discover -s tests -v
```

---

## コードの雰囲気

```text
@inline(never)
@hot
fn integrate_x(px: *f32, vx: *const f32, count: u64, dt: f32) -> void {
    // ポインタ引数はデフォルトで noalias（重なる時だけ *alias f32）
    let dt8: f32x8 = splat(f32x8, dt);
    var i: u64 = 0;
    loop {
        if @unlikely(i >= count) { break; }
        let p: f32x8 = load_aligned(f32x8, ptr_add(px, i));
        let v: f32x8 = load_aligned(f32x8, ptr_add(vx, i));
        store_aligned(ptr_add(px, i), fma(v, dt8, p));
        i = i + 8;
    }
}
```

---

## ドキュメント・ディレクトリ構成

- [DESIGN.md](DESIGN.md) — 設計思想・決定事項・ロードマップメモ
- [docs/LANGUAGE.md](docs/LANGUAGE.md) — **Lane v0.9 言語リファレンス**（`f16`/`f16x32`・`bf16`/`bf16x32`/`dot_bf16`・`gather`/`scatter`・`clz`/`bswap`/`bitreverse`/`rotl`/`rotr`・`@export`/`--emit-shared`・`enum`・文字リテラル・`@cfg`・`std/`・`const`・`union`・`rsqrt_approx`・`compress_store`・`@fastmath`・Atomic/Fence・リッチ診断・`--check-alias` v2・ループ単位 JSON レポート仕様）
- `lane/` — リファレンスコンパイラ本体（Python フロントエンド → LLVM IR → `clang` ネイティブ化・x86_64 / ARM64 / Wasm 対応）
- `lanec/` — **100% Pure-Lane 製 完全スタンドアロン・セルフホスト・コンパイラ（v1.2・Python 不要）**（`tokens.lane` / `ast.lane` / `parser.lane` / `codegen.lane` / `driver.lane` / `main.lane`、内蔵 `clang` ドライバ＋MSVC/Windows SDK 自動検出により `lanec build` / `lanec run` / `lanec check` / `--emit-shared` を単体バイナリ1本で完結。Stage 2 == Stage 3 SHA-256 ビット完全一致、全4大 AVX-512 デモを **2.3〜5.6 ms** で自己ビルド）
- `std/` — クロスプラットフォーム最小標準モジュール（`mem` [Arena/ByteBuf/Aligned64]・`io`・`time`・`rand`・`thread` [Win32/POSIX 永続マルチコア ThreadPool]・`gpu` [NVIDIA GPU、Windows/Linux]）
- `bin/lane` — CLI エントリポイント
- `tools/lane_eval.py` — AI 最適化ループ用のクロスプラットフォーム評価ハーネス（Windows/POSIX対応・Pure-Lane & Cハーネス両対応・ベースライン差分比較・PPM/スピル回帰ガード・アセンブリ表示・JSONL実験ログ）
- `examples/` — デモおよび C (`clang -O3`) 比較ベンチマーク集
  - `examples/qwen3/` — **100% Lane Qwen3-0.6B BF16 / Q4_1 LLM 推論エンジン**（`safetensors` 直接 `mmap`＋64Bアライン非対称 Q4_1 **114.8 tok/s（Prefill 159 tok/s・118 ms オンザフライ並列量子化）** / BF16 `vdpbf16ps` **40.6 tok/s**＋ロックフリースピンバリア＋QK-Norm/Split-Half RoPE/GQA/SwiGLU＋UTF-8 BPE、日本語 & `--think` 推論対応、自前 `lanec` 単体ビルド対応）
  - `examples/bf16_gemm/` — **100% Lane AVX-512 BF16 GEMM（`vdpbf16ps`・4.94 TFLOP/s）**（`6×64` 24-ZMM マイクロカーネル＋`bf16x16` SIMD VNNI パック＋`std/thread.lane` 並列、C `-O3 -march=znver5 -ffast-math` 比 **26.6x**、スタンドアロン `lanec` 単体ビルド対応）
  - `examples/fluid_sim/` — **100% Lane v0.6 リアルタイム粒子流体シミュレータ**（20,480〜32,768粒子・O(N) 空間ハッシュソート＋2サブステップ DDR 流体物理 0.419 ms＋1280×720 メタボール透明液体シェーダー 0.269 ms＝**1,454.8 FPS**・左かき混ぜ／右渦ジェット／4シナリオ）
  - `examples/pathtracer/` — **100% Lane v0.6 リアルタイム・モンテカルロ・パストレーサー**（コーネルギャラリー GI・色移り・ガラス集光・NEE・16-wide G-Buffer エッジ保持デノイザ **131.0 FPS**・128 spp 0.67 秒収束）
  - `examples/galaxy_sim/` — **100% Lane 3D 銀河衝突 N-Body シミュレーション**（16,384〜32,768星・厳密 $O(N^2)$ 重力 **113 Gpairs/s / 354 FPS**・HDR グロー＋ACES トーンマップ・右ドラッグでブラックホール操作）
  - `examples/bvh_raytracer/` — **100% Lane 4,096球 BVH16 + クリスタルガラス屈折リアルタイム 3D レイトレーサー**（16-wide AVX-512 パケット BVH16 動的再構築 0.167 ms、1280×720 6反射 **226.2 FPS** / 4xAA **58.9 FPS**）
  - `examples/raytracer/` — **100% Lane マルチファイル 3D レイトレーサー**（1280×720 4xAA、16T Win 3.74 ms / 267 FPS、リアルタイム版は 4xAA で 230〜260 FPS、1xAA で 680〜820 FPS）
  - `examples/gpu_nbody/` — **100% Lane GPU N 体計算**（NVIDIA GPU、CUDA SDK 不要。RTX 5060 Ti で 65,536 体の全ペア重力 **24.5 ms / 175 Gpairs/s**、CPU で実行した同じ関数と結果が一致）
  - `examples/gpu_gemm/` — **100% Lane GPU 行列積**（f32、グループ内の共有メモリを使用。RTX 5060 Ti で 4096×4096 が **10.6 ms / 12.9 TFLOP/s**、2048×2048 で単純な GPU 版の約 **13 倍**、調べた 16 行は CPU の結果と一致）
  - `examples/particle_bench/` — 3D SoA パーティクル積分
  - `examples/collision_bench/` — 3D 地面バウンド＋球体衝突物理
  - `examples/ray_bench/` — レイ vs 球体群 交差判定（10.5x）
  - `examples/culling_bench/` — 3D フラスタムカリング＋ストリーム圧縮（12.8x）
  - `examples/vm_bench/` — バイトコードVM `switch` vs `musttail`
  - `examples/vm_demo/` — `import` を使ったマルチファイル構成デモ
- `tests/` — エンドツーエンド自動テストスイート

---

## ライセンス

[MIT License](LICENSE) © 2026 Hiroyuki Ogasawara
