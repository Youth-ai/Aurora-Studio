# Aurora Studio 全局完成度台账（第四阶段 DS-4A）

基线：`03a90dc`（`perf: eliminate detail.rs nested rayon/allocs, cap draft preview size, tighten source cache and CPU subset checks`）。
机器可读副本：`docs/architecture/MASTER-COMPLETION-LEDGER.json`（39 行 × 13 字段，字段集合已校验）。

## 状态口径（严格区分，不得互相替代）

| 状态 | 含义 | 本台账用法 |
|---|---|---|
| `DESIGNED` | 类型、接口或契约存在，尚无可执行路径 | 仅描述设计/桥接草案 |
| `IMPLEMENTED` | 代码存在、调用点存在 | 不等于编译、不等于设备验证 |
| `COMPILED` | 有本会话实际 `cargo check/test` 输出 | 本次仅 `cargo check -p aurora-engine --lib --offline -j 2` exit 0（327 warnings） |
| `SYNTHETIC_OK` | 合成/单测通过 | 仅继承来源报告，未在本会话重跑时须注明 |
| `DEVICE_OK` | 真实设备执行有日志 | 引用来源报告中的设备、驱动、测试数 |
| `PARITY_OK` | 有数值对拍证据 | 原厂同图为 0 的项明确写 0，不写通过 |
| `PRODUCTION_WIRED` | 生产路径实际消费 | `IMPLEMENTED(非 PRODUCTION_WIRED)` 表示代码在但未端到端接线 |
| `PERF_OK` | 有 P50/P95 等性能门禁产物 | 本台账无此证据，一律 `UNVERIFIED` |
| `UNVERIFIED` | 无真机/无原厂同图/未重跑 | 默认状态；不推断通过 |

补充规则：`READY/PARTIAL/PENDING/MISSING` 是 `contract.rs::Status` 的 UI 徽标语义，不是完成度证据；`ev1..ev7` 是人像七级证据；`L-A/B/C` 是原厂同图判级。计数漂移（147/148/149/150）在条目中逐条标注，禁止混用。

## 本会话验证记录（只写实际执行过的命令）

```text
cargo check -p aurora-engine --lib --offline -j 2 --message-format short  → Finished dev profile, EXIT=0, 327 warnings
cargo check -p aurora-engine --all-targets --offline -j 2 --message-format short  → E0425 crates/engine/src/raw.rs:175 libraw::status（并行未提交改动导致，未修）
cargo check --workspace --all-targets --offline -j 2  → 在带并行未提交改动的树上失败（E0133/E0204/E0502/E0609/E0425），未在干净 03a90dc 重跑
cargo test -p aurora-performance-contracts --offline -j 1/2 --lib  → 3 次运行均超时或停止，未取得 test result，判 UNVERIFIED
docs/frontend-contract/portrait-capability-registry-20261124.tsv 解析 → 154 行 = 148 effect + 6 test_gap；ev5 8/148、ev6 0/148、ev7 0/148
crates/engine/src/portrait_registry.rs @ 03a90dc → WIRED_EFFECT_DESCRIPTORS 150 个唯一 PF（历史报告 147/149 为不同快照）
```

工作树观察：在扫描期间有其他 lane 并行写入 `pending_effects.rs`、`xmp_sidecar.rs`、`resource_governor.rs`、`crates/perf-contracts/` 等未提交文件；这些均**不计入 03a90dc 基线**，台账中不将其写成已实现。

来源文档：`crates/app/src/contract.rs`、`docs/frontend-contract/catalog.md`、`docs/architecture/WORKFLOW-GAPS.zh-CN.md`、`docs/architecture/REMAINING-GAPS.md`、`06_reports/PIXCAKE-PORTRAIT-1TO1-GAP-LEDGER-20261128.md`、`06_reports/PHASE3-PLATFORM-ADAPT-COMPLETION-2026-11-29.md`，以及当前 `crates/engine/src/`、`crates/portrait/src/` 源码。

---

## 01. RAW-DECODE

| 字段 | 内容 |
|---|---|
| ID | RAW-DECODE |
| 需求 | RAW 传感器解码（不得静默退回内嵌 JPEG）、故障降级可解释、导入/预览/导出同源 |
| 实现位置 | crates/engine/src/raw.rs（libraw 运行时探测、decode/decode_fallback_provenance）；crates/engine/src/aurora_raw/rust_raw/{dng,nef,arw,cr2,ljpeg}.rs（纯 Rust stage1）；crates/engine/src/raw_cache.rs；crates/engine/src/native_raw.rs 路径在 file_engine.rs；native/cuda/raw_demosaic.cu/.ptx、raw_linear_post.cu；aurora_raw/gpu_probe.rs |
| 剩余缺口 | WORKFLOW-GAPS §1.2：macOS 需用户自装 libraw（P0）；03a90dc 无 bundle Frameworks 搜索、无 libraw_status 降级标记（这两项仅见未提交改动，不计）。Capture One 机身配色依赖本机安装（§1.1，需 owner 裁决）。原厂同图 RAW 1:1 未闭合。 |
| CPU 参考 | IMPLEMENTED：libraw 16-bit 线性 → sRGB 编码；无 libraw 时内嵌 JPEG 预览降级并记 provenance；rust_raw 对 DNG/NEF/ARW/CR2 等做 bit-exact stage1，Unsupported 时回退 libraw；aurora_raw/stage1_reference.rs 为参考实现。 |
| 硬件支持 | CUDA raw_demosaic / linear_post（Windows 既有设备测试）；WGSL + Metal demosaic/develop/detail 在 gpu_crossplatform.rs；Metal 单 CommandBuffer raw_demosaic + develop_stage 在 metal_host.rs。 |
| UI 接线 | IMPLEMENTED(部分)：source_status 提示降级来源（WORKFLOW-GAPS 引 planned.rs:48）；UI 不区分 libraw 缺失与压缩不支持（03a90dc 无该标记）。 |
| 生产接线 | IMPLEMENTED：导入/预览/导出均经 raw::decode 与 native_raw_source 路径；导出主路 raw_cache::get_or_decode_source16 全尺寸解码（PIXCAKE 账 G113）。 |
| 导出接线 | IMPLEMENTED：RAW → 渲染 → JPEG/TIFF/PNG/WebP/PSD/DNG；PNG16 全尺寸导出已真跑（R45/R46：6048×4032，IHDR depth=16），但仍属 lane 证据而非 03a90dc 重跑。 |
| 编译/测试状态 | COMPILED：本会话 cargo check -p aurora-engine --lib --offline -j 2 exit 0（327 warnings）；cargo check --workspace --all-targets 在带并行未提交改动的树上失败（E0425 raw.rs:175 libraw::status），未在干净 03a90dc 重跑全目标检查。SYNTHETIC_OK 仅继承 06_reports 历史记录。 |
| 硬件证据 | DEVICE_OK（Apple M2，metal_host raw_demosaic/develop_stage 12/12，PHASE3 §4）；DEVICE_OK（Windows RTX 4070 Ti，既有 CUDA demosaic 测试，PIXCAKE G102/G103）。其余平台 UNVERIFIED。 |
| 阻塞项 | macOS libraw 打包/签名；Capture One 安装路径依赖（owner 裁决）；Z6III 配置阻塞（BLOCKER-c1-parse-z6iii-cfg-20261123）；无原厂同图无损基线（PIXCAKE G001/G006）。 |
| 验收判据 | 各目标平台从传感器数据解码（非 JPEG 预览），降级原因可查；同 NEF 在 CPU/CUDA/Metal 上颜色与几何可复现；原厂同图 L-A 判据（IoU≥0.85、残差≤1cv）通过。当前原厂对拍 0 组，判 UNVERIFIED。 |

## 02. RAW-C1-STAGES

| 字段 | 内容 |
|---|---|
| ID | RAW-C1-STAGES |
| 需求 | Capture One 风格 NEF / Nikon HE / X-Trans / Z6III 阶段链与镜头数据解析 |
| 实现位置 | crates/engine/src/aurora_raw/{c1_nef_he,c1_nikon_he,c1_raw_he,c1_rb_core,c1_stage1_*,c1_stage2_basic,c1_stage3_*,xtrans,nikon_he_bitstream}.rs；c1_nef_lensdata.rs；z6iii/reconstruct；native/cuda/z6iii_raw.cu/.ptx |
| 剩余缺口 | Z6III 配置缺失仍被外部阻塞报告点名；部分 stage 常量为 LIVE_ONLY/NOT_FOUND，未取得原厂同图逐阶段对拍；C1 曲线/profile 读取本机安装（WORKFLOW-GAPS §1.1）。 |
| CPU 参考 | IMPLEMENTED：stage1_reference.rs + 各 c1_stage* 纯 Rust 阶段；有默认帧字节对拍测试（PIXCAKE G2 验收项，未在本会话重跑）。 |
| 硬件支持 | CUDA Z6III/raw 阶段；Metal develop_stage（PHASE3 §3）；其余 UNVERIFIED。 |
| UI 接线 | DESIGNED/IMPLEMENTED(弱)：自动曝光/白平衡等结果进入既有调色面板，无阶段级可视化。 |
| 生产接线 | IMPLEMENTED：接入 raw::decode_bayer16 与 develop 路径；具体阶段是否全部命中取决于相机/文件。 |
| 导出接线 | IMPLEMENTED：经统一 develop → output 链；无单独 C1 阶段导出模式。 |
| 编译/测试状态 | COMPILED（随 engine lib）；SYNTHETIC_OK 仅继承历史仓库测试记录，本会话未执行阶段专项测试。 |
| 硬件证据 | DEVICE_OK（Apple M2 develop_stage，PHASE3）；Z6III CUDA 与 Windows 设备路径 UNVERIFIED（本会话无设备日志）。 |
| 阻塞项 | Z6III 配置授权；原厂阶段中间产物真值；无 stage-level 分层对拍设施（PIXCAKE G084d）。 |
| 验收判据 | 每阶段有固定 NEF + 原厂同图逐阶段残差记录；Z6III 配置闭合；默认帧字节对拍保持通过。 |

## 03. COLOR-ICC

| 字段 | 内容 |
|---|---|
| ID | COLOR-ICC |
| 需求 |  ICC 配置文件发现、四种渲染意图、软打样、机身默认配置与纸白/油墨模拟 |
| 实现位置 | crates/engine/src/icc.rs（03a90dc 仅 Relative 被 honoured；profile_dir 指向 Windows C1 安装目录）；camera_profile.rs；lcp.rs/lcp_lens.rs；display profile 相关 file_engine/ preview 路径；contract.rs DISPLAY_PROFILE/SOFT_PROOF |
| 剩余缺口 | contract.rs:68 纸白/油墨近似；contract.rs:128 缺 profile 时静默回退、无色域警告；WORKFLOW-GAPS §2.6 仅相对比色意图（Perceptual 不可用）；机身 profile 只查 C1 Windows 目录（§1.1 P0）；macOS ColorSync 通用 profile 无法替代机身配置。未提交的 4 意图 patch 不属 03a90dc，不计。 |
| CPU 参考 | IMPLEMENTED：矩阵/TRC 与 3D-LUT(PCS Lab) 双路径，Relative + BPC 有限支持；DISPLAY_PROFILE 8-bit 软打样已用于预览。 |
| 硬件支持 | IMPLEMENTED/COMPILED（CPU）；GPU develop_stage 输出 sRGB 编码，ICC 转换在 CPU 侧；无独立 ICC 设备路径。 |
| UI 接线 | IMPLEMENTED(Partial)：偏好设置可选 profile，面板显示 Partial 标记；缺 profile 不提示色域警告。 |
| 生产接线 | IMPLEMENTED：预览软打样与导出 embed ICC 已接线；导出 profile 落盘在 PIXCAKE G093 中相机 profile 为 NOT_FOUND。 |
| 导出接线 | IMPLEMENTED：JPEG/TIFF/PNG/PSD/DNG 嵌入 ICC（TIFF16 实测嵌 Windows sRGB ICC 3144B，SHA 2B3AA164…）；DNG 不套输出 ICC。 |
| 编译/测试状态 | COMPILED（engine lib exit 0 本会话）；HEAD 源码含 unsupported intent 测试（icc.rs:1718，断言保持原样），说明非 Relative 明确拒绝而非静默误用。 |
| 硬件证据 | UNVERIFIED：无真实打印机/显示器硬件校验；无 C1 对拍 ICC 证据。 |
| 阻塞项 | owner 决定机身配色来源；macOS/无 C1 用户路径；原厂 ICC 对拍；未提交 patch 合入前意图能力仍按 HEAD 记。 |
| 验收判据 | 四种意图在真实 profile 上有逐像素参考；缺 profile 时 UI 明确警告；打印/软打样与导出在同一 ICC 链上；原厂同图色差 ≤ 1cv。 |

## 04. COLOR-EDITOR

| 字段 | 内容 |
|---|---|
| ID | COLOR-EDITOR |
| 需求 | C1 色彩编辑器 18 字段（中心色、色相/饱和度带宽、平滑、均匀度、反转、明度边界） |
| 实现位置 | crates/engine/src/processing/color.rs；crates/app/src/contract.rs:50 COLOR_EDITOR；crates/app/src/tools/color.rs |
| 剩余缺口 | contract.rs:50 明示明度边界未使用；03a90dc 只有 hue/chroma 两因子权重；未提交的 value_band patch 不计数。18 字段仅用 5 类（catalog.md:40）。 |
| CPU 参考 | IMPLEMENTED(部分)：中心色/色相带/饱和度带/平滑/均匀度/反转映射；明度边界权重缺失。 |
| 硬件支持 | CPU 路径；无专属 GPU kernel。 |
| UI 接线 | IMPLEMENTED：四组滑块 + Partial 徽标；value 边界 UI 若开放则当前无效果。 |
| 生产接线 | IMPLEMENTED：进入 develop 链与预览/导出。 |
| 导出接线 | IMPLEMENTED：随配方进入导出；颜色与预览一致性 UNVERIFIED。 |
| 编译/测试状态 | COMPILED（engine lib exit 0 本会话）；03a90dc 无 value_band 相关测试。 |
| 硬件证据 | UNVERIFIED：无真机/原厂同图颜色对拍。 |
| 阻塞项 | 明度边界语义确认；原厂 18 字段逐项对拍。 |
| 验收判据 | 18 字段全部影响像素且与 C1 同图同参偏差 ≤ 1cv；未使用字段不得在 UI 显示为可用。 |

## 05. BASE-TONE

| 字段 | 内容 |
|---|---|
| ID | BASE-TONE |
| 需求 | 曝光/白平衡/HDR/色阶/曲线/色彩平衡/清晰度/去雾/黑白/锐化/降噪/颗粒/暗角/裁剪旋转/胶片曲线/预设样式 |
| 实现位置 | crates/engine/src/adjust.rs；processing/{tone,color,clarity,grain,geometry,encoding,statistics}.rs；camera_curve.rs/filmcurve.rs(4166 条)；presets.rs/styles.rs；crates/app/src/tools/*；contract.rs 基础状态 |
| 剩余缺口 | 白平衡为黑体近似，未与原厂对拍（WORKFLOW-GAPS §2.4）；摩尔纹仅 3×3 低通；镜头校正/梯形方向为假设（contract.rs:52/53）；胶片曲线读本机 C1 安装（§1.1）。 |
| CPU 参考 | IMPLEMENTED：catalog.md:21-35 标为 ready，12 组滑块 + 5 通道曲线 + 四向色彩平衡；63/281 测试基线来自 2026-11-11，当前未复跑。 |
| 硬件支持 | IMPLEMENTED：CPU 主路径；develop/clarity/detail GPU 变体存在（CUDA/WGSL/Metal），默认普通调色仍走 CPU（catalog.md:103）。 |
| UI 接线 | IMPLEMENTED：全部 ready 滑块有控件；partial 项带说明。 |
| 生产接线 | IMPLEMENTED：预览、拾色器与导出共享 AdjustmentSet → render_plan → processing。 |
| 导出接线 | IMPLEMENTED：JPEG/TIFF/PNG/WebP/PSD/DNG。 |
| 编译/测试状态 | COMPILED（engine lib exit 0 本会话，327 warnings）；SYNTHETIC_OK 继承 catalog 281 测试基线，本会话未重跑。 |
| 硬件证据 | DEVICE_OK（develop/detail/clarity GPU 在 Apple M2 与 Win RTX 环境，见 PHASE3/PIXCAKE 历史）；具体到每个滑杆的 GPU 数值对拍 UNVERIFIED。 |
| 阻塞项 | 原厂 WB/镜头方向对拍；C1 曲线/profile 本机安装依赖。 |
| 验收判据 | ready 项在预览与导出同参逐像素一致；partial 项缺口在 UI 明示；C1/LR 同图对拍纳入回归。 |

## 06. NOISE-BANDING

| 字段 | 内容 |
|---|---|
| ID | NOISE-BANDING |
| 需求 | 亮度降噪、颗粒、摩尔纹、条纹抑制（按 ISO 规则自动生效） |
| 实现位置 | crates/engine/src/processing/{grain,clarity}.rs；camera_noise_profiles.rs/noise_defaults.rs；c1_banding.rs/banding_camera_rules.rs；adjust.rs；contract.rs BANDING/MOIRE |
| 剩余缺口 | contract.rs:51 摩尔纹无频域滤波；contract.rs:74/75 条纹只对已实测机型自动，其他机型需手动幅度；AI 降噪另见 PENDING-AI_DENOISE。 |
| CPU 参考 | IMPLEMENTED：亮度降噪、颗粒、3×3 低通、ISO 规则；banding_camera_rules 为实测机型表。 |
| 硬件支持 | IMPLEMENTED：CUDA nr_gpu、clarity_gpu；Metal nr_gpu/detail_histogram（PHASE3 Apple M2 DEVICE_OK）；WGPU 版本存在。 |
| UI 接线 | IMPLEMENTED：滑块 + Partial 标记。 |
| 生产接线 | IMPLEMENTED：进入 develop 链。 |
| 导出接线 | IMPLEMENTED：随配方导出；GPU/CPU 数值一致性仅 CUDA nr 历史测试。 |
| 编译/测试状态 | COMPILED（engine lib exit 0 本会话）；专项测试未在本会话重跑。 |
| 硬件证据 | DEVICE_OK（Metal nr_gpu/detail_histogram 3/5 dispatch 单 CommandBuffer，PHASE3）；PARITY_OK UNVERIFIED（无原厂同图噪声对拍）。 |
| 阻塞项 | 频域摩尔纹算法；未实测机型的 ISO 规则；原厂噪声纹理对拍。 |
| 验收判据 | 自动 ISO 规则覆盖目标机型；GPU 与 CPU 噪声输出 ≤1cv；原厂同图噪声纹理经 L-A 判据。 |

## 07. PENDING-AI_DENOISE

| 字段 | 内容 |
|---|---|
| ID | PENDING-AI_DENOISE |
| 需求 | Capture One AI Denoise / ONNX 降噪：模型探测、分块推理与渲染可视化 |
| 实现位置 | crates/engine/src/ai_denoise.rs（probe_model、DEFAULT_TILE=512/OVERLAP=32、16bit↔f32 分块 cosine feather 接口）；crates/app/src/tools/details.rs:227 AIDenoiseAmount；crates/app/src/contract.rs:73；crates/app/src/capability.rs:285 |
| 剩余缺口 | contract.rs:73 明确“随变体保存、引擎尚无 AI 降噪”；ai_denoise.rs 仅有接口/模型探测，未在 render_plan 或 processing 中消费。工作区未提交的 pending_effects.rs 实现的是经典确定性 CPU 参考（DenoiseProvenance::ClassicalReference，is_neural=false）且未在 lib.rs 声明 —— 不计入 03a90dc。 |
| CPU 参考 | DESIGNED：ai_denoise.rs 预处理/融合可复用，但无推理提供者；经典 CPU 参考不构成 AI 对拍。 |
| 硬件支持 | DESIGNED/UNVERIFIED：无 ONNX Runtime 实际执行证据；ORT 探测见 aimask/ort.rs（模型未安装则不可用）。 |
| UI 接线 | IMPLEMENTED(仅控件)：滑块带 Pending/未接入徽标，参数只存 extra["AIDenoiseAmount"]。 |
| 生产接线 | NOT WIRED：渲染管线不读取该参数。 |
| 导出接线 | NOT WIRED：导出与预览均忽略。 |
| 编译/测试状态 | COMPILED（模块随 engine lib 编译）；无渲染路径测试。 |
| 硬件证据 | UNVERIFIED：无真机、无模型、无原厂同图降噪对拍。 |
| 阻塞项 | ONNX 降噪模型授权；ORT/CUDA/DirectML provider 真机；经典参考不得冒充 AI（PIXCAKE 账 G106 同类教训）。 |
| 验收判据 | 真实 ONNX 模型在 CPU/GPU 上执行，分块无接缝，AI 语义与经典参考在 UI/回执中严格区分；原厂同图 L-A 通过。 |

## 08. PENDING-RETOUCH

| 字段 | 内容 |
|---|---|
| ID | PENDING-RETOUCH |
| 需求 | 修饰/污点 healing：参数保存并渲染；与局部蒙版/图层一致 |
| 实现位置 | crates/app/src/tools/lens.rs:279 BlemishRemovalAmount + contract.rs:86；crates/engine/src/retouch_c1.rs/c1_retouch.rs；processing/spots.rs；mock/retouch.rs（G2 待裁决）；PIXCAKE 账 L4 G040/G043 |
| 剩余缺口 | contract.rs:86 明确“随变体保存，渲染管线尚未实现”；contract.rs:63 污点修复为近似；PIXCAKE G040 判定 PF0 走 21 槽位模型链而原厂是 blur-difference，条件净收益需 flag；G043 算子已证但生产未接线；mock/retouch.rs 在 G2 中待 dead/alive 裁决。未提交 pending_effects.rs 不计。 |
| CPU 参考 | IMPLEMENTED(部分)：processing/spots.rs 近似修复；PIXCAKE 账中 blur-difference law 与鼻部 warp 算子已有隔离实现，均未接生产。 |
| 硬件支持 | IMPLEMENTED(部分)：CUDA blemish_gainmap / portrait_pixcake_repair；无统一生产后端路由。 |
| UI 接线 | IMPLEMENTED(仅控件)：Pending 徽标，仅保存参数。 |
| 生产接线 | NOT WIRED：render_plan/processing 不消费 BlemishRemovalAmount。 |
| 导出接线 | NOT WIRED：导出不体现该参数。 |
| 编译/测试状态 | COMPILED（engine lib exit 0 本会话）；渲染链路无专项测试。 |
| 硬件证据 | UNVERIFIED：无原厂同图像素对拍；隔离内核测试不等于设备验收。 |
| 阻塞项 | blur-difference 的输入（s_blur/facemask/skinmask）缺失；PF0 语义裁决；mock/retouch.rs dead/alive 裁决。 |
| 验收判据 | 控件改动在预览与导出产生一致像素；law 与输入来源有原厂证据；原厂同图残差 ≤1cv。 |

## 09. PENDING-SURFACE_NOISE

| 字段 | 内容 |
|---|---|
| ID | PENDING-SURFACE_NOISE |
| 需求 | 表面平滑/表面噪点（SurfaceSmoothnessAmount）在预览与导出可见 |
| 实现位置 | crates/app/src/tools/details.rs:217 + contract.rs:87；crates/engine/src/processing/ 无对应字段（03a90dc）；工作区未提交 pending_effects.rs::apply_surface_smooth_rgba_f32（不计） |
| 剩余缺口 | contract.rs:87 明示“表面平滑尚无引擎字段”；catalog.md 未列为 ready；未提交 CPU 参考未声明进 lib.rs 且未经真机验证。 |
| CPU 参考 | DESIGNED/UNVERIFIED：无 03a90dc 生产 CPU 实现。 |
| 硬件支持 | NONE：无 GPU 对应实现。 |
| UI 接线 | IMPLEMENTED(仅控件)：滑块带 Pending 徽标。 |
| 生产接线 | NOT WIRED：无引擎字段、无渲染路径。 |
| 导出接线 | NOT WIRED。 |
| 编译/测试状态 | COMPILED（app/engine 编译通过）；无该参数测试。 |
| 硬件证据 | UNVERIFIED。 |
| 阻塞项 | 缺少引擎字段与生产路径；参数语义未定。 |
| 验收判据 | 增加引擎字段并在预览/导出生效；控件与回执一致；有 synthetic 与原厂对拍证据。 |

## 10. PENDING-LENS_BLUR

| 字段 | 内容 |
|---|---|
| ID | PENDING-LENS_BLUR |
| 需求 | 镜头模糊：景深估计、焦距/FocusNear/FocusFar/Bokeh 参数渲染 |
| 实现位置 | crates/app/src/tools/details.rs:276 + contract.rs:130；crates/engine/src/lens_correct.rs/lcp_lens.rs（几何校正，非景深）；工作区未提交 pending_effects.rs::apply_lens_blur_rgba_f32（不计） |
| 剩余缺口 | contract.rs:130 明示“随变体保存，引擎尚无景深估计与镜头模糊”；PIXCAKE 账 G054 附注提到 LensBlur XYZ 局部线性化例外，但无生产链路。 |
| CPU 参考 | DESIGNED/UNVERIFIED：仅有隔离 CPU 思路；03a90dc 无生产实现。 |
| 硬件支持 | NONE。 |
| UI 接线 | IMPLEMENTED(仅控件)：状态区显示 Pending，参数保存。 |
| 生产接线 | NOT WIRED。 |
| 导出接线 | NOT WIRED。 |
| 编译/测试状态 | COMPILED；无该参数测试。 |
| 硬件证据 | UNVERIFIED。 |
| 阻塞项 | 深度图来源；景深模型与原厂 blur kernel 语义。 |
| 验收判据 | 有深度图生产者并接预览/导出；同图同参通过 L-A；缺深度时 UI 明确不可用。 |

## 11. PORTRAIT-147

| 字段 | 内容 |
|---|---|
| ID | PORTRAIT-147 |
| 需求 | PixCake 人像 1:1 复刻：147 项效果（七级证据 ev1..ev7）与 UI 可用性 |
| 实现位置 | docs/frontend-contract/portrait-capability-registry-20261124.tsv（03a90dc 实测 154 行 = 148 effect + 6 test_gap，catalog.md 仍写 147+6）；crates/engine/src/portrait_registry.rs（WIRED_EFFECT_DESCRIPTORS 150 个唯一 PF）；crates/engine/src/portrait_stage.rs::supports_effect；crates/portrait/src/kernels/*；crates/app/src/contract.rs BANDS/PORTRAIT/UNRESOLVED |
| 剩余缺口 | 七级证据实测：ev5 8/148、ev6 0/148、ev7 0/148、ev4 80/148、ev2 139/148。PIXCAKE 账 §3.2：L-A 0 / L-B 0 / L-C 147（无一项完成同图对拍）；L3 真跑 28/149（历史树，18.8%），假 wired 121；UI-only 人像子集 217 项 COVERED 2 / MISSING 107；父功能级人像缺口 21 组。计数漂移：147（catalog）→148（TSV）→149（R25）→150（03a90dc 描述符），不得混用。 |
| CPU 参考 | IMPLEMENTED(部分)：148 行 ev1 有内核落点、139 行 ev2 有 CPU 参考；但 wired 常量不可作完成度（R25 M1）。 |
| 硬件支持 | IMPLEMENTED(部分)：GPU 内核/探针 48 行 ev3（其中 8 行 diff_px=0 属空操作）；多数未验证。 |
| UI 接线 | IMPLEMENTED：14 个 BANDS + 285 参数（contract.rs）/30 unresolved 灰显；仅 ev5 允许标可用，当前 8 行。 |
| 生产接线 | IMPLEMENTED(部分)：supports_effect 可达 147/149（历史口径）；4 项到达即强制 NotImplemented（8050/8051/90001/100005）；PIXCAKE G099 修正 access 语义但仍有未反演路径。 |
| 导出接线 | IMPLEMENTED(部分)：人像 stage 同源进入预览与导出（R16 单一 render_sized），但 12 条端到端分支不同源（G092）；全尺寸 PNG16 + 参数导出真跑（G113/G114）。 |
| 编译/测试状态 | COMPILED：本会话 engine lib exit 0；PHASE3 报告 Windows aurora-portrait lib 1217 通过、engine portrait 相关 140/0/2（均为 42893b9 基线证据，本会话未重跑）。 |
| 硬件证据 | DEVICE_OK（CUDA RTX 4070 Ti：teeth PTX JIT、CPU/GPU worst=0、PF109/110 逐字节相同，PIXCAKE G103）；Apple M2 Metal 人像像素融合 DEVICE_OK（PHASE3 §3）。原厂 1:1 PARITY_OK 0/147，判 UNVERIFIED（明确为 0）。 |
| 阻塞项 | 原厂同图无损基线（G001/G006/G121）；参数语义 809 行 diff（G028b）；同帧输入 95 项（G030）；PF205 生产需求列表缺项；PF0/PF90033/PF90131/PF206 等待合入候选；G9 许可证裁决。 |
| 验收判据 | 每项有 ev1..ev7 逐项证据；ev5 后才可标可用；L-A 判据 IoU≥0.85、changed_px_ratio∈[0.8,1.25]、残差≤1cv（8bit 域），当前 0 项达成。 |

## 12. PORTRAIT-PARAM-SEMANTICS

| 字段 | 内容 |
|---|---|
| ID | PORTRAIT-PARAM-SEMANTICS |
| 需求 | 厂商 effect.json 参数（degree range、control curve、names、slot）→ Rust 描述符的逐项映射 |
| 实现位置 | crates/portrait/src/vendor_slots.rs/vendor_slot_binding.rs/effect_descriptor.rs；crates/engine/src/portrait_vendor_config.rs/portrait_vendor_models.rs；kernel 侧 body_geometry_params.rs/face_geometry.rs |
| 剩余缺口 | PIXCAKE G020：147 项里仅 2 项真读自己那行配置（PF107、PF90033）；809 行 (pf,field) 分类 C1 值错 92 / C2 读不到 136 / C3 无落点 518 / C0 一致 63；146 交集里 73 键名不一致、5 处真语义错配；4 个 PF 标度仍 SCALE_UNKNOWN（108/30013/90001/90004）。 |
| CPU 参考 | IMPLEMENTED(部分)：VendorSlots 独立方案（裁决 B.9）保留字段名；R20 loader 递归扩展在隔离补丁，未合入基线。 |
| 硬件支持 | N/A（参数层）；GPU 内核读取硬编码代表值时同样受影响。 |
| UI 接线 | IMPLEMENTED：portrait-algorithms.json 285 参数 + 30 unresolved 灰显；解析≠可渲染。 |
| 生产接线 | IMPLEMENTED(弱)：仅 PF107/PF90033 有生产读者；其余按硬编码代表值。 |
| 导出接线 | 同预览（共享 stage），因此参数错在两端一致。 |
| 编译/测试状态 | COMPILED（engine/portrait lib）；R20 报告的检查 exit=0、portrait_vendor_config 8 passed 属隔离树证据。 |
| 硬件证据 | UNVERIFIED：无原厂 UI 双读回；默认 0.7（PF101）标 AWAITING_PARITY（裁决 B.10）。 |
| 阻塞项 | 二进制按 8 字节名分发前必须先修 73 个键名；loader 递归补丁合入；原厂 degree scale 真值。 |
| 验收判据 | 809 行 diff 全部有 C0/C1/C2/C3 归类并闭合；名字分发可用；每 PF 有原厂 UI 双读回证据。 |

## 13. PORTRAIT-RUNTIME-INPUTS

| 字段 | 内容 |
|---|---|
| ID | PORTRAIT-RUNTIME-INPUTS |
| 需求 | 同帧运行期输入（face mesh digest、body pose、makeup bundle、plump、historical tone/skin）可用且身份校验正确 |
| 实现位置 | crates/engine/src/portrait_stage.rs（digest 过滤 ~:5918）；portrait_face_stage.rs:1020；portrait_historical_skin.rs:490；portrait_body_producer.rs:350；portrait_makeup_wiring.rs；portrait_plump_stage.rs；portrait_historical_tone.rs |
| 剩余缺口 | PIXCAKE G030：95 项 incomplete_input；G031/G036 同帧身份闸门会重算 current 造成自拒（一处统一可解锁 33 项）；G037 plump 单一常量吞错误；G038 makeup bundle 静默跳材料行；G039 body geometry 抢跑；G032 69 槽 oriSkeleton 无名字表；G033 human parsing 为 AI-server 数据。 |
| CPU 参考 | IMPLEMENTED(部分)：生产者代码基本在仓（SELF_PRODUCIBLE≈69、NEEDS_UPSTREAM_STAGE=12），卡在接线与自设闸门。 |
| 硬件支持 | IMPLEMENTED(部分)：部分输入由 CUDA/ONNX 推理产出；模型/后端身份未统一进缓存键（G095）。 |
| UI 接线 | DESIGNED：缺输入项在 UI 显示未接入；不显示具体拒绝原因。 |
| 生产接线 | IMPLEMENTED(部分)：stage 已消费部分输入；95 项不可用。 |
| 导出接线 | 同预览；导出主路 native_portrait_source 已保证全尺寸（G113）。 |
| 编译/测试状态 | COMPILED；专项 probe 日志仅存在于隔离 lane（AURORA_PROBE_LOG_ALL）。 |
| 硬件证据 | UNVERIFIED：无真机同帧身份与帧 digest 的原始日志入库。 |
| 阻塞项 | 同帧身份闸门语义裁决；69 槽 skeleton / extJson 样本；human parsing 本地替代网；私有资产授权。 |
| 验收判据 | 95 项按 SELF_PRODUCIBLE/UPSTREAM/EXTERNAL 分层给出生产者与同帧证据；拒绝原因具名且可诊断。 |

## 14. PORTRAIT-PIXEL-MATH

| 字段 | 内容 |
|---|---|
| ID | PORTRAIT-PIXEL-MATH |
| 需求 | P15 皱纹/皮肤、几何形变、妆容、取整与色彩空间等像素数学与原厂一致 |
| 实现位置 | crates/portrait/src/kernels/{facial_smooth,skin_adjust,face_geometry,body_geometry,makeup,mask_compose,texture_mask_blend,hair_body}.rs；native/cuda/{portrait_stage_effects,stage_mask_radius,hair_detail}.cu/.ptx；crates/engine/src/portrait_face_input_stage.rs |
| 剩余缺口 | PIXCAKE G041：P15 base/residual 身份错（src/盒式模糊替代 residual/base），顺序错；G041c6 单一增益 g=3/7 已隔离实现但未合入；G041c7 mask 内 c 无关 1 LSB 分量未定位；G050f 我们把原厂 1 pass 拆约 20 次写回、bilinear vs Catmull-Rom；G065 非恒等几何下蒙版未逆映射（波及 134 项）；G051c blemish_blend 0x3B12E50 违规顶替判 STUB。 |
| CPU 参考 | IMPLEMENTED(部分)：R19/R28 量化规则明确（中间 ties-even、最终 half-away、producer trunc），CPU 字节写回 123 处已分类；tie patch 在隔离树。 |
| 硬件支持 | IMPLEMENTED：CUDA 内核与 PTX 存在；R28 硬件级 red/green 实测 cvt.rni→[20,40,60] FAILED、patch→[21,41,61] PASSED（RTX 4070 Ti/driver 610.88/sm_89）；此为 DEVICE_OK 局部证据。 |
| UI 接线 | N/A（数学层）；驱动上限仅通过非中性档参数体现。 |
| 生产接线 | IMPLEMENTED(部分)：生产路径存在但大量 law 与原厂不同（G040/G041/G065）。 |
| 导出接线 | IMPLEMENTED：走同一人像 stage；预览/导出 12 条分支差异见 G092。 |
| 编译/测试状态 | COMPILED（engine/portrait lib）；隔离补丁测试（R27/R34/R41）不在 03a90dc。 |
| 硬件证据 | DEVICE_OK（局部：tie 规则硬件级 red/green、teeth PTX JIT、CPU/GPU worst=0）；PARITY_OK 原厂同图 0/147 → UNVERIFIED（未通过）。 |
| 阻塞项 | 原厂同图无损基线；base/residual 与 warp 同帧真值；几何逆采样；量化 helper 调用点（13 处共享）；PTX 工具链不可复现重生成（580 行差异）。 |
| 验收判据 | 每条 law 有原厂 GLSL/二进制证据与同图像素残差；量化按阶段分派；P15 改动区落 8bit 码值域判据。 |

## 15. PORTRAIT-VENDOR-PARITY

| 字段 | 内容 |
|---|---|
| ID | PORTRAIT-VENDOR-PARITY |
| 需求 | 原厂同图同参同 ROI 的 1:1 验收尺子（L-A/L-B/L-C）与原厂无损导出基线 |
| 实现位置 | 06_reports/PIXCAKE-PORTRAIT-1TO1-GAP-LEDGER-20261128.md §0/L0/§3；90_work/lanes/portrait-parse/gap-matrix-20261128/{r15-baseline,r33,r49}/；parity_gate.py、pixdiff.py（lane 工具） |
| 剩余缺口 | G001 147 项 ev6 全未验证；G006 位深曾不匹配（已由 G111/G121 解除：原厂支持 TIFF16、我方 PNG16 真16bit）；G116/G117 判据 bug 已修（量错对象、amp 不敏感）；G124 _DSC2719 跨会话不复现；G119→G122 对拍提速后 20 组 MVP 约 10 分钟。当前 0 组完成原厂比较。 |
| CPU 参考 | IMPLEMENTED：pixdiff/parity_gate 自测 8/8；PNG16 格点验证真 16bit（on_k257 0.391%/2.176%，阳性对照 100%）。 |
| 硬件支持 | N/A（验收层）。 |
| UI 接线 | N/A（不进入应用 UI）。 |
| 生产接线 | DESIGNED：判据要求导出走与验收同一路径（G092）；当前端到端 12 条分支不同源。 |
| 导出接线 | IMPLEMENTED：PNG16/TIFF16 全尺寸导出路径可用（R45/R46）。 |
| 编译/测试状态 | N/A（Python/脚本工具）；R49 包装层等价 proof L1 10/10、L2/L3 3/3 PASS。 |
| 硬件证据 | UNVERIFIED：原厂同图已比较 0 组；不存在 DEVICE_OK/PARITY_OK 证据。 |
| 阻塞项 | 用户采集原厂无损基线（PNG8 即可，非 JPEG）；全零中性 record；2719 跨会话漂移根因。 |
| 验收判据 | L-A：IoU≥0.85、changed_px_ratio∈[0.8,1.25]、残差_full_max≤1cv（8bit 域）；L-B：IoU≥0.6 且符号一致；当前 147/147 为 L-C。 |

## 16. LAYERS-MASKS

| 字段 | 内容 |
|---|---|
| ID | LAYERS-MASKS |
| 需求 | 图层合成、蒙版（局部调整复制蒙版）、复制蒙版读取停用/后置源图层语义 |
| 实现位置 | crates/engine/src/layers.rs（NodeGraph/MixContract）；mask_store.rs；processing/frame_map.rs；crates/app/src/ui/layers.rs；contract.rs LOCAL_ADJUSTMENTS:55 |
| 剩余缺口 | contract.rs:56-62 节点图 Partial（见 NODE-GRAPH）；G2 render_sized/layer 权重仍在 mock（本会话未重跑裁决）；G3 运行时几何字段仍在 AdjustmentSet；未提交 layers.rs 的 branch_fingerprints / MixContractError 属并行 lane，不计。 |
| CPU 参考 | IMPLEMENTED：CPU 合成路径被预览、导出与拾色器共享；源图层蒙版复制语义已修（contract.rs:54 Ready）。 |
| 硬件支持 | IMPLEMENTED(CPU)；无 GPU 图层合成生产路径。 |
| UI 接线 | IMPLEMENTED：图层面板 + 局部调整控件；状态 Ready。 |
| 生产接线 | IMPLEMENTED：render_plan 消费 Layer 与 masks。 |
| 导出接线 | IMPLEMENTED：导出复用同一合成路径；PSD 导出仍为合并 RGB（无图层）。 |
| 编译/测试状态 | COMPILED（engine lib exit 0 本会话）；layers 26 个 #[test] 在带未提交改动的工作树中，本会话未执行。 |
| 硬件证据 | UNVERIFIED：无 GPU/真机图层合成对拍。 |
| 阻塞项 | G2/G3 架构迁移；PSD 图层写出；原厂混合模式对拍。 |
| 验收判据 | 复制蒙版语义在停用/后置/循环引用下有回归；预览/导出/拾色器三者像素一致；默认帧字节对拍保持。 |

## 17. NODE-GRAPH

| 字段 | 内容 |
|---|---|
| ID | NODE-GRAPH |
| 需求 | 节点图随变体保存、并行/图层混合器语义、断连节点剪枝、缓存键与脏标记一致 |
| 实现位置 | crates/engine/src/render_plan.rs（编译后的执行视图、order/pruned/node_revision）；layers.rs::NodeGraph；crates/app/src/ui/node_graph.rs；contract.rs:59-62 |
| 剩余缺口 | contract.rs:59 仍标 Partial：并行混合器求和、图层混合器按蒙版叠放；接入图层混合器的混合器按不透明处理。PIXCAKE G050p 缓存指纹不含调度序；未提交 render_plan node_revision/layer_params patch 不计。 |
| CPU 参考 | IMPLEMENTED：CPU 路径共享预览/导出/拾色器；G050j 顺序表 key() 二分陷阱已修（隔离补丁，非本基线）。 |
| 硬件支持 | N/A/CPU 路径。 |
| UI 接线 | IMPLEMENTED：节点图编辑器 + Partial 徽标。 |
| 生产接线 | IMPLEMENTED：render_plan 剪枝已用于渲染与导出。 |
| 导出接线 | IMPLEMENTED：与渲染共用计划。 |
| 编译/测试状态 | COMPILED（engine lib exit 0 本会话）；架构规则 11/0 为 2026-11-25 快照，本会话未重跑。 |
| 硬件证据 | UNVERIFIED：无调度序真机性能/像素证据；R35 顺序 patch 用中性值造成假零。 |
| 阻塞项 | RENDER_VERSION 带调度序；非中性档顺序回归；G2/G3 边界。 |
| 验收判据 | 断连节点不被渲染/导出；切换调度序后非中性档有可测像素差且指纹变化；架构规则保持 11/0。 |

## 18. AI-MASK-ORT

| 字段 | 内容 |
|---|---|
| ID | AI-MASK-ORT |
| 需求 | 主体/背景/皮肤 AI 蒙版，ONNX Runtime 动态加载与模型存在性判断 |
| 实现位置 | crates/engine/src/aimask/{mod,ort,body_pose,lru}.rs；mask_store.rs；crates/app/src/contract.rs:65 AI_MASK；crates/app/src/ui/ 蒙版面板 |
| 剩余缺口 | contract.rs:65 仅主体/背景/皮肤，且需本机装模型与 ORT；catalog.md:67 仍写 missing（过时，以 contract 为准）；REMAINING-GAPS G6：本机 macOS arm64、未安装/未运行 ORT，dlopen/dlsym 存在但无执行证据。G084 skinMasking/subjectMasking 的 resize/pad/通道序/mean-std 仍 NOT_FOUND。 |
| CPU 参考 | IMPLEMENTED：CPU 推理可用（需 ORT）；aimask-letterbox 候选在隔离补丁，默认路径一行像素不变。 |
| 硬件支持 | DESIGNED/UNVERIFIED：ORT EP（CPU/CUDA/DirectML）未量化数值差（G072）；无真机 EP 对拍。 |
| UI 接线 | IMPLEMENTED：Partial 徽标 + 模型缺失时不可用。 |
| 生产接线 | IMPLEMENTED(条件)：模型/ORT 存在时进入主体/背景/皮肤蒙版；其余类别不开放。 |
| 导出接线 | IMPLEMENTED(条件)：蒙版随 stage 复用；缓存键缺 EXIF 方向与几何版本（G095）。 |
| 编译/测试状态 | COMPILED（engine lib exit 0 本会话，ort.rs 多项 dead_code 警告）；aimask 22 passed/0 failed/7 ignored 为 R22 隔离树证据。 |
| 硬件证据 | UNVERIFIED：无 ORT 真机执行日志、无 CUDA/CPU EP 数值对拍。 |
| 阻塞项 | 模型与 ORT 安装/授权；掩码几何契约（NOT_FOUND）；缓存键补全。 |
| 验收判据 | 列出已安装 ORT 版本/EP/设备名与推理日志；主体/背景/皮肤蒙版有真值对拍；缺模型时明确不可用。 |

## 19. LIBRARY-FILES

| 字段 | 内容 |
|---|---|
| ID | LIBRARY-FILES |
| 需求 | 图库文件管理：改名/移动/复制/删除（废纸篓或永久）/重新定位/同步文件夹，整批预检与失败恢复 |
| 实现位置 | crates/engine/src/catalog.rs::LibraryAction；library_ops.rs；file_engine.rs::manage_files；crates/app/src/state/files.rs:158；ui/browser.rs/ui/workspace.rs |
| 剩余缺口 | WORKFLOW-GAPS §2.2 多项 P0 曾称 UI 不接 manage_files —— 该条在 03a90dc 已由 state/files.rs 接线（状态更新，旧文档过时）；仍未接：离线标记/筛选/重新定位对话框、文件监视与同步文件夹、废纸篓区分移出图库与系统废纸篓、批量 IPTC/元数据模板、缓存维护工具。write_atomic 无 fsync（G10）。 |
| CPU 参考 | IMPLEMENTED：library_ops 有整批检查与恢复测试。 |
| 硬件支持 | N/A（文件系统）。 |
| UI 接线 | IMPLEMENTED(部分)：右键菜单/快捷键已调用 manage_files 的部分动作；同步/离线对话框未接。 |
| 生产接线 | IMPLEMENTED：engine.manage_files 在 app 状态层调用（03a90dc 已证）。 |
| 导出接线 | N/A。 |
| 编译/测试状态 | COMPILED（engine lib exit 0 本会话）；library_ops 测试未在本会话重跑。 |
| 硬件证据 | UNVERIFIED：Windows rename/fsync 语义需真机核对（G10）。 |
| 阻塞项 | owner 资产边界（不动用户照片/catalog/sidecar）；G10 事务性；元数据模板授权。 |
| 验收判据 | 所有 LibraryAction 有 UI 入口；同目录并发写不互覆；失败可恢复且有测试输出。 |

## 20. XMP-SIDECAR

| 字段 | 内容 |
|---|---|
| ID | XMP-SIDECAR |
| 需求 | XMP 写回、外部变更检测与冲突解决、.P1X |
| 实现位置 | crates/engine/src/xmp.rs（parse/render/save 方法）；xmp_preset.rs（只读预设导入）；store.rs（.portrait/adjust/*.json）；工作区未提交 xmp_sidecar.rs（未声明进 lib.rs，不计） |
| 剩余缺口 | WORKFLOW-GAPS §1.3：调整只写自家 JSON，从不写 XMP；contract.rs:84 XMP 写回与 .P1X 未接；catalog.md:70 missing。03a90dc 中 xmp::save 无生产调用点（仅 lib.rs 声明）。 |
| CPU 参考 | IMPLEMENTED(库级)：xmp.rs 可解析/渲染/保存 XMP 包；未接生产。 |
| 硬件支持 | N/A。 |
| UI 接线 | NOT WIRED：无写回按钮、无外部改动提示与冲突选择。 |
| 生产接线 | NOT WIRED：导入/保存路径不调用 xmp::save。 |
| 导出接线 | NOT WIRED：导出不写 sidecar（元数据策略仅嵌入输出文件）。 |
| 编译/测试状态 | COMPILED（engine lib exit 0 本会话）；未提交的 xmp_sidecar 测试未运行。 |
| 硬件证据 | UNVERIFIED：无跨软件往返验证。 |
| 阻塞项 | XMP 字段映射与 C1/LR 往返语义；用户 sidecar 授权边界；未提交补丁合入与独立测试。 |
| 验收判据 | 保存后 sidecar 可被 C1/LR 读取；外部修改有冲突提示；同字节重写不算冲突。 |

## 21. SESSION-CATALOG-IMPORT

| 字段 | 内容 |
|---|---|
| ID | SESSION-CATALOG-IMPORT |
| 需求 | Capture One Catalog/Session (.cocatalog/.cos) 与 Lightroom .lrcat 只读导入 |
| 实现位置 | crates/engine/src/c1catalog.rs/c1import.rs/c1session_export.rs/lrcat_import.rs/sqlite_write.rs；crates/app/src/state/source.rs:44；ui/welcome.rs:211 |
| 剩余缺口 | contract.rs:64-69：集合+WAL only、Session/.lrcat 只读、.lrcat 相册（集合）界面未接；catalog.md:65；WORKFLOW-GAPS §2.2 P1：.lrcat 相册在 UI 看不到（堆叠已支持）。 |
| CPU 参考 | IMPLEMENTED：SQLite WAL 读取与路径映射。 |
| 硬件支持 | N/A。 |
| UI 接线 | IMPLEMENTED(部分)：欢迎页只读导入入口；集合树未完整呈现。 |
| 生产接线 | IMPLEMENTED：经 source 路径进入图库。 |
| 导出接线 | N/A（只读导入）；.P1X 未接。 |
| 编译/测试状态 | COMPILED（engine lib exit 0 本会话）；导入测试未重跑。 |
| 硬件证据 | UNVERIFIED：无真实 C1/LR 目录端到端验证。 |
| 阻塞项 | 用户提供合法 catalog 样本；集合树 UI；.P1X 语义。 |
| 验收判据 | 只读导入不改源文件；评级/色标/Develop 应用正确；集合在 UI 可见。 |

## 22. EXPORT-CORE

| 字段 | 内容 |
|---|---|
| ID | EXPORT-CORE |
| 需求 | JPEG/TIFF/PNG/WebP 导出、缩放策略、输出锐化、水印、元数据策略、取消与回滚 |
| 实现位置 | crates/engine/src/output.rs（ExportFormat::ALL/is_supported/ensure_supported）；batch.rs（03a90dc 单线程顺序）；file_engine.rs 导出入口；save_queue.rs；crates/app/src/ui/export.rs |
| 剩余缺口 | WORKFLOW-GAPS §2.6：批量导出单线程串行（P1）；配方缺忽略裁剪/大小上限/按标记分子目录；重名只加后缀；导出与预览颜色一致性 UNVERIFIED。未提交 batch 并发池不计。 |
| CPU 参考 | IMPLEMENTED：8 种格式中 JPEG/TIFF/PNG/WebP/DNG/PSD 支持，HEIF 运行时库、JXL 不支持；临时目录 + rename 回滚。 |
| 硬件支持 | IMPLEMENTED(CPU)；GPU develop 结果进入导出链。 |
| UI 接线 | IMPLEMENTED：导出面板、配方、进度与取消。 |
| 生产接线 | IMPLEMENTED：save_queue 为生产保存路径（G11 已关闭）。 |
| 导出接线 | IMPLEMENTED：JPEG/TIFF/PNG/WebP；PNG16 全尺寸真跑（R45/R46）。 |
| 编译/测试状态 | COMPILED（engine lib exit 0 本会话）；未提交 batch/ICC/output 改动不计。 |
| 硬件证据 | UNVERIFIED：无导出/预览逐像素一致性实测；无 Windows 原生 Release 实测。 |
| 阻塞项 | 批量并发的资源治理（AAPE 未接线）；颜色一致性对拍。 |
| 验收判据 | 同一配方在预览与导出同像素；失败回滚无残file；并发导出有资源上限证据。 |

## 23. EXPORT-ADVANCED

| 字段 | 内容 |
|---|---|
| ID | EXPORT-ADVANCED |
| 需求 | PSD/DNG/HEIF/JXL 与 EXIF/ICC/水印等高级输出 |
| 实现位置 | crates/engine/src/{psd_write,dng_write,heif,heif_write,jxl,iptc,exif}.rs；output.rs；未提交 embed_psd_metadata/embed_dng_metadata/embed_output_metadata 不计 |
| 剩余缺口 | catalog.md:60-63：PSD 合并 RGB、8/16bit、嵌 ICC，无图层无 EXIF；DNG 为 LinearRaw、固定 16bit、不套输出 ICC、无 EXIF、未经 Adobe 验证器；HEIF 依赖运行时 libheif；JXL 返回 UnsupportedFormat。WORKFLOW-GAPS §2.6 P1。 |
| CPU 参考 | IMPLEMENTED(部分)：各编码器存在且按 is_supported 门控；PSD/DNG 元数据写入在 03a90dc 缺失（未提交 patch 未完成）。 |
| 硬件支持 | N/A/CPU。 |
| UI 接线 | IMPLEMENTED：格式选择器按 format_ready/format_label 灰显不可用格式（contract.rs:91-108）。 |
| 生产接线 | IMPLEMENTED：ensure_supported 在生产路径拒绝不支持格式。 |
| 导出接线 | IMPLEMENTED(部分)：如上格式矩阵；JXL 明确失败不回退 JPEG。 |
| 编译/测试状态 | COMPILED（engine lib exit 0 本会话）；高级格式专项测试未重跑。 |
| 硬件证据 | UNVERIFIED：HEIF 无 libheif 真机安装验证；DNG 无 Adobe 验证器结果。 |
| 阻塞项 | libheif 运行时依赖；Adobe 验证器；PSD 图层与 EXIF；未提交元数据 patch 合入。 |
| 验收判据 | 每个声明 ready 的格式有回读验证；DNG 通过 Adobe 验证器；缺运行时库时明确不可用。 |

## 24. PRINT

| 字段 | 内容 |
|---|---|
| ID | PRINT |
| 需求 | 单页 PDF、系统打印机、多图版式、ICC 打样 |
| 实现位置 | crates/engine/src/print.rs（printer_names/print_rgb_page Windows GDI；PageSpec/PrintTemplate/write_image_pdf/write_images_pdf/render_template_pdf）；crates/app/src/ui/print.rs:141；contract.rs:85 PRINT |
| 剩余缺口 | contract.rs:85 单页 PDF 可用；系统打印机、多图版式、ICC 打样未接。03a90dc 的 app/ui/print.rs 只调用 write_image_pdf，未调用 print_rgb_page/printer_names；引擎内部已有模板与多页函数但 UI 未接。contract.rs:128 软打样缺 profile 不警告。 |
| CPU 参考 | IMPLEMENTED：PDF 写出与页面合成；Windows GDI 打印函数在 engine 内。 |
| 硬件支持 | IMPLEMENTED(Windows GDI 代码路径)；macOS/Linux 返回 NoPrinter。 |
| UI 接线 | IMPLEMENTED(部分)：打印面板只导出 PDF；无系统打印机选择与版面编辑。 |
| 生产接线 | IMPLEMENTED(PDF only)：系统打印生产路径未接。 |
| 导出接线 | IMPLEMENTED(PDF)；与 ICC proof 链未接。 |
| 编译/测试状态 | COMPILED（engine lib exit 0 本会话）；打印测试未重跑。 |
| 硬件证据 | UNVERIFIED：无真实打印机输出、无 ICC 打样样张。 |
| 阻塞项 | Windows 真机打印机；多图模板 UI；ICC proof 与色域警告。 |
| 验收判据 | 系统打印选择与多图版式可用；样张与软打样同色；缺 profile 时明确告警。 |

## 25. TETHER

| 字段 | 内容 |
|---|---|
| ID | TETHER |
| 需求 | 联机拍摄：触发拍摄/实时取景、读取相机设置与对焦 |
| 实现位置 | crates/engine/src/tether.rs；crates/app/src/ui/tether.rs；contract.rs:66 TETHER |
| 剩余缺口 | contract.rs:66 Linux libgphoto2 / Windows WIA；拍摄与取景取决于驱动；设置与对焦未读取；catalog.md:68 写 missing（过时，以 contract 为准）。 |
| CPU 参考 | IMPLEMENTED(部分)：驱动桥接存在。 |
| 硬件支持 | IMPLEMENTED(部分)/UNVERIFIED：需具体相机与驱动。 |
| UI 接线 | IMPLEMENTED(Partial)：面板显示 Partial 说明。 |
| 生产接线 | IMPLEMENTED(部分)：可触发拍摄/取景。 |
| 导出接线 | N/A（拍摄直接落盘）。 |
| 编译/测试状态 | COMPILED（engine lib exit 0 本会话）；tether 测试未重跑。 |
| 硬件证据 | UNVERIFIED：无相机真机证据。 |
| 阻塞项 | 相机设备与驱动；设置/对焦协议。 |
| 验收判据 | 至少一台真机完成拍摄+取景+设置读取+对焦全流程并附日志。 |

## 26. PLATFORM-CPU-SIMD

| 字段 | 内容 |
|---|---|
| ID | PLATFORM-CPU-SIMD |
| 需求 | CPU 标量 / x86 AVX2 / ARM64 NEON+DotProd INT8，SIMD 采用判定与数值对拍 |
| 实现位置 | crates/portrait/src/simd_ops.rs（SimdAdoption/matmul_i8_simd/conv2d_i8_quantized_simd/cpu_simd_int8_dot）；crates/engine/src/simd_fallback.rs；native_infer/cpu_session.rs |
| 剩余缺口 | PHASE3 §1：真机曾发现 ARM64 dot_i8_neon_block 四通道重复累加 acc 的 bug（已修）；SVE2/SME 仍 Unsupported；其余 CPU 路径未做 perf 门禁。 |
| CPU 参考 | IMPLEMENTED/BIT-EXACT：SIMD 与标量参考按 PHASE3 记为 PARITY_OK (Bit-exact)。 |
| 硬件支持 | IMPLEMENTED：x86 AVX2/AVX-VNNI 与 ARM64 NEON/DotProd。 |
| UI 接线 | IMPLEMENTED：性能页显示 CPU 特性（prefs 第 8 页，03a90dc 存在）。 |
| 生产接线 | IMPLEMENTED：原生推理 CPU 会话采用。 |
| 导出接线 | IMPLEMENTED：与普通导出链共用。 |
| 编译/测试状态 | COMPILED：PHASE3 Windows portrait lib 全绿、Apple M2 simd_ops 测试通过；本会话未重跑。 |
| 硬件证据 | DEVICE_OK（Win x64 & Apple M2，PHASE3 §2/§4）；PARITY_OK（Bit-exact）；PERF_OK UNVERIFIED（无 P50/P95 原始产物）。 |
| 阻塞项 | 跨平台性能门禁与原始日志；SVE2/SME 需求裁决。 |
| 验收判据 | SIMD 与标量逐字节相等；真机 CPU 特性检测与采用判定一致；P50/P95 有可复算输出。 |

## 27. PLATFORM-CUDA

| 字段 | 内容 |
|---|---|
| ID | PLATFORM-CUDA |
| 需求 | NVIDIA CUDA 像素/推理后端：raw、develop、detail、人像融合与原生推理 |
| 实现位置 | crates/portrait/src/cuda*.rs（40+ 模块：cuda_mesh/cuda_wrinkle/cuda_makeup/cuda_teeth/native_infer_cuda 等）；crates/engine/src/{aurora_raw/demosaic_cuda,linear_post_cuda,blemish_gainmap_cuda,mock/*_gpu}.rs；native/cuda/*.cu/.ptx；compute_bridge.rs |
| 剩余缺口 | PIXCAKE G094/G105 的 CUDA 测试隔离缺陷已修（隔离树证据）；G107 .cu/.ptx 12 组 kernel 名无脱钩但同源码重编译不字节可复现（580 行寄存器分配差异）；PIXCAKE G103 已解除“无 GPU 不能验”的旧限定。非 Windows 返回 no_driver (Unavailable)。 |
| CPU 参考 | IMPLEMENTED：CPU/CUDA 对拍用例（teeth/wrinkle/skin LUT）；R41 worst=0。 |
| 硬件支持 | IMPLEMENTED/PRODUCTION_WIRED：Windows 运行期探针，非 feature 门控；不支持时明确 Unavailable。 |
| UI 接线 | IMPLEMENTED：后端选择/设备信息在偏好设置。 |
| 生产接线 | IMPLEMENTED：人像融合、RAW 阶段、细节阶段。 |
| 导出接线 | IMPLEMENTED：导出主路可用 CUDA（R41 引擎级 PF109/110 backend=Cuda 且 dispatches 非空）。 |
| 编译/测试状态 | COMPILED：PHASE3 Windows 1217 portrait 测试 + engine 140/0/2；本会话未重跑。 |
| 硬件证据 | DEVICE_OK（RTX 4070 Ti，driver 32.0.16.1088 / 610.88，sm_89；teeth PTX JIT 32,418B SHA AC5D9735，module_load_calls 0→1，无 INVALID_PTX；CPU/GPU worst=0）；PARITY_OK（P2 既有对拍）。 |
| 阻塞项 | PTX 工具链绑定；私有资产门控的测试；跨会话 2719 不复现（G124）。 |
| 验收判据 | 设备名/驱动/dispatch 数入回执；CPU↔CUDA 字节差 ≤1cv；PTX kernel 名与 .cu 一致。 |

## 28. PLATFORM-NATIVE-METAL

| 字段 | 内容 |
|---|---|
| ID | PLATFORM-NATIVE-METAL |
| 需求 | Apple Silicon 原生 Metal：raw_demosaic/develop_stage/detail_histogram/nr_gpu 单 CommandBuffer 连续编码；Metal 人像后端 |
| 实现位置 | crates/engine/src/metal_host.rs（13 个 #[test]，CoreMlModelRunner/MpsGraphCandidate）；crates/portrait/src/{metal,metal_backend,metal_mesh,metal_smile}.rs；native/apple/AuroraMetalBridge.swift |
| 剩余缺口 | contract.rs:132-135 METAL 仍为 Pending（Apple GPU 完整模型验收未完成，需在偏好设置做本机设备检查）；catalog.md:103 称 Metal 仅 roadmap（过时）；PHASE3 的 DEVICE_OK 是 metal_host 适配器 12/12，不等于产品级模型验收。MPSGraph 仅候选/拒绝路径（metal_host.rs:463-534）；Swift 未独立 swiftc 编译。 |
| CPU 参考 | IMPLEMENTED：WGSL/Metal 与 CPU oracle 对比（gpu_crossplatform.rs）。 |
| 硬件支持 | IMPLEMENTED/COMPILED：仅 macOS 目标链接 Metal crate；Windows 构建不感知。 |
| UI 接线 | IMPLEMENTED：偏好设置 General 的本机设备检查入口；状态徽标 Pending。 |
| 生产接线 | IMPLEMENTED(适配器级)：单 CommandBuffer 2/3/5 dispatch 连续编码；产品级全模型接线 UNVERIFIED。 |
| 导出接线 | IMPLEMENTED(部分)：develop/detail 可入导出；与 CPU 导出逐像素一致性 UNVERIFIED。 |
| 编译/测试状态 | COMPILED：PHASE3 Apple M2 cargo test -p aurora-engine --lib -- metal_host 12 passed / 0 failed；本会话未重跑。 |
| 硬件证据 | DEVICE_OK（Apple M2 / macOS 27.2.1：metal_host 12/12 真机执行 4 个 dispatch 阶段；PARITY_OK 记于 PHASE3，本会话未复算）。完整 Apple GPU 模型验收 UNVERIFIED（合同口径）。 |
| 阻塞项 | 产品级全模型验收；Swift 独立编译；MPSGraph 真执行；3 个冲突文档状态需统一。 |
| 验收判据 | 每台目标 Apple 机型跑设备检查并留存日志；metal_host 12/12 与用户可见状态一致；导出/预览逐像素一致。 |

## 29. PLATFORM-WGPU

| 字段 | 内容 |
|---|---|
| ID | PLATFORM-WGPU |
| 需求 | WGPU 跨平台（Metal/DX12/Vulkan）develop/demosaic/detail 与人像像素计算后端 |
| 实现位置 | crates/portrait/src/{wgpu_backend,wgpu_compute_backend}.rs（12 个 #[test]）；crates/engine/src/gpu_crossplatform.rs；native/wgsl/*.wgsl |
| 剩余缺口 | PHASE3 将 NativeMetal 与 WgpuOnMetal 分开记账；执行回执 provenance 需区分请求/资源归属/实际后端（platform_dispatch.rs）。无 Vulkan/Linux 真机日志。 |
| CPU 参考 | IMPLEMENTED：每阶段有 CPU oracle；gpu_crossplatform.rs 同像素质量约束。 |
| 硬件支持 | IMPLEMENTED：WGPU 30.0.1；Metal/DX12/Vulkan 后端可选。 |
| UI 接线 | IMPLEMENTED：性能中心展示设备能力。 |
| 生产接线 | IMPLEMENTED：PHASE3 标 PRODUCTION_WIRED。 |
| 导出接线 | IMPLEMENTED(部分)：与 develop 链共用；逐像素对拍 UNVERIFIED。 |
| 编译/测试状态 | COMPILED：PHASE3 Apple M2 wgpu_compute_backend 与 Win 测试通过；本会话未重跑。 |
| 硬件证据 | DEVICE_OK（Win & Apple M2，PHASE3 §2/§4）；PARITY_OK（PHASE3 记法，原厂同图仍 UNVERIFIED）；Linux Vulkan UNVERIFIED。 |
| 阻塞项 | Vulkan/Linux 设备；跨后端 provenance 与缓存键（G095）。 |
| 验收判据 | 每种 WGPU 后端有设备名与回执；同视口拖动/静止像素质量一致；跨后端差有量化记录（历史 1–103 码值）。 |

## 30. PLATFORM-DX12

| 字段 | 内容 |
|---|---|
| ID | PLATFORM-DX12 |
| 需求 | Direct3D 12 原生推理算子（Resize/LayerNorm/GroupNorm/ConvTranspose2d/32-slot CBV）与 D3D12 计算设备 |
| 实现位置 | crates/portrait/src/{dx12.rs,dx12/,native_infer/dx12_session.rs}；native/hlsl/infer_core.hlsl；native_infer/dx12_session.rs 测试 |
| 剩余缺口 | PHASE3 §2：真机执行仅 COMPILED（静态计划与 HLSL 契约已测，未跑真实 D3D12 推理全图）；数值对拍/生产接线记为 IMPLEMENTED 而非 PARITY_OK/PRODUCTION_WIRED。03a90dc 中 dx12 为 #[cfg(windows)]。PIXCAKE G104 的 compute_bridge OpenCl 断言属陈旧断言。 |
| CPU 参考 | IMPLEMENTED：算子契约与 CPU 参考对照在 native_infer 测试内。 |
| 硬件支持 | IMPLEMENTED(Windows)：VendorId 限定 AMD/Intel，排除 NVIDIA/WARP；动态加载系统 DLL。 |
| UI 接线 | IMPLEMENTED(部分)：设备信息页显示。 |
| 生产接线 | IMPLEMENTED（非 PRODUCTION_WIRED）：原生推理会话可选后端。 |
| 导出接线 | IMPLEMENTED(部分)：全图推理导出未验证。 |
| 编译/测试状态 | COMPILED：PHASE3 Windows portrait lib 1217 通过（含 dx12_session）；本会话未重跑。 |
| 硬件证据 | UNVERIFIED：未跑真实 D3D12 推理全图；无设备名/驱动/帧输出证据。 |
| 阻塞项 | Windows 真机 D3D12 全图推理；HLSL 与 CPU 数值对拍；陈旧 OpenCL 断言。 |
| 验收判据 | 真实 D3D12 设备上每个算子有输出与 CPU 残差；dispatch 回执可审计；全图导出可复现。 |

## 31. PLATFORM-AMD-HIP

| 字段 | 内容 |
|---|---|
| ID | PLATFORM-AMD-HIP |
| 需求 | AMD HIP/ROCm（RDNA GPU、HSACO、Wave32/64、APU/dGPU 策略）与 Ryzen AI NPU 候选 |
| 实现位置 | crates/engine/src/amd_hip_host.rs（940 行）；crates/portrait/src/hip_backend.rs（2601 行，LoadLibraryA/dlopen 动态解析）；native/hip/*.hip |
| 剩余缺口 | PHASE3 §1/§2：真机编译/执行 UNVERIFIED（无 AMD GPU/ROCm），数值对拍与生产接线仅 IMPLEMENTED；REMAINING-GAPS G6 同样记未验证。 |
| CPU 参考 | IMPLEMENTED：host 策略与 manifest 校验有纯 Rust 单测；无 CPU↔HIP 像素对拍。 |
| 硬件支持 | IMPLEMENTED(适配器)：amdhip64.dll / libamdhip64.so 运行时解析；缺驱动返回 BackendUnavailable（不静默 CPU 回退）。 |
| UI 接线 | IMPLEMENTED(部分)：性能中心设备信息显示候选。 |
| 生产接线 | IMPLEMENTED（非 PRODUCTION_WIRED）：host 策略存在，端到端未证。 |
| 导出接线 | UNVERIFIED：无经 HIP 导出的图。 |
| 编译/测试状态 | COMPILED：PHASE3 Windows engine amd_hip_host 测试在 140/0/2 集合内；本会话未重跑。 |
| 硬件证据 | UNVERIFIED：无 AMD GPU、无 ROCm、无 HSACO 执行日志。 |
| 阻塞项 | AMD GPU/ROCm 设备；Ryzen AI NPU SDK；真机对拍。 |
| 验收判据 | 真实 RDNA 设备上列出 device/driver/kernel image 与实际 dispatch；HIP↔CPU 残差 ≤1cv；Ryzen AI 候选有 NPU 执行证据。 |

## 32. PLATFORM-INTEL-LEVELZERO-OPENVINO

| 字段 | 内容 |
|---|---|
| ID | PLATFORM-INTEL-LEVELZERO-OPENVINO |
| 需求 | Intel Level Zero / SYCL（SPIR-V/ZEBIN、SIMD8/16、XmxJointMatrix）与 OpenVINO C API 2.x NPU 推理 |
| 实现位置 | crates/engine/src/intel_ze_host.rs（1224 行）；crates/portrait/src/sycl_openvino_backend.rs（2563 行，ze_loader/openvino_c 动态解析） |
| 剩余缺口 | PHASE3 §1/§2：Intel Arc / Core Ultra GPU 与 OpenVINO NPU 真机执行 UNVERIFIED（无设备）；对拍与生产接线仅 IMPLEMENTED；NPU 不得在 CPU 回退后被报告。 |
| CPU 参考 | IMPLEMENTED：manifest/SIMD 策略纯 Rust 单测；无 CPU↔LevelZero 像素对拍。 |
| 硬件支持 | IMPLEMENTED(适配器)：ze_loader.dll/libze_loader.so、openvino_c.dll/libopenvino_c.so 动态解析；缺库显式 BackendUnavailable。 |
| UI 接线 | IMPLEMENTED(部分)：设备信息显示候选。 |
| 生产接线 | IMPLEMENTED（非 PRODUCTION_WIRED）。 |
| 导出接线 | UNVERIFIED。 |
| 编译/测试状态 | COMPILED：PHASE3 engine intel_ze_host 测试在 140/0/2 集合内；本会话未重跑。 |
| 硬件证据 | UNVERIFIED：无 Intel GPU/NPU 设备、无 SPIR-V/ZEBIN 执行日志。 |
| 阻塞项 | Arc/Core Ultra 与 NPU 设备；OpenVINO 2.x 运行时；真机对拍。 |
| 验收判据 | 真机列出 Level Zero driver/SIMD 宽度与实际 dispatch；OpenVINO NPU 模型执行；与 CPU 残差 ≤1cv。 |

## 33. PLATFORM-ANDROID

| 字段 | 内容 |
|---|---|
| ID | PLATFORM-ANDROID |
| 需求 | Android ARM64：Vulkan Compute、QNN HTP NPU、ADPF 热/内存预算与 JNI 桥接 |
| 实现位置 | crates/portrait/src/android_qnn_vulkan.rs（5382 行）；native/android/{aurora_jni.cpp,aurora_jni.c,CMakeLists.txt,AuroraPortraitBridge.kt}；工作区新增 AuroraPortraitSmoke.kt 不计入 03a90dc |
| 剩余缺口 | PHASE3 §1/§2：无 Android NDK/设备，真机编译与 Vulkan/QNN 执行 UNVERIFIED；宿主仅编译纯 Rust 候选/缓存状态机；QNN/ADPF 动态加载器仅 Android 编译，无设备时报 Unavailable。 |
| CPU 参考 | IMPLEMENTED(宿主单测)：候选选择、shader 变体、预算算术、QNN context cache 状态机；无真机像素对拍。 |
| 硬件支持 | IMPLEMENTED(计划层)/UNVERIFIED(设备)：Vulkan 设备特性门控为纯 Rust。 |
| UI 接线 | DESIGNED：移动端 FFI（mobile_ffi.rs）存在；无 UI 真机证据。 |
| 生产接线 | IMPLEMENTED（非 PRODUCTION_WIRED）：JNI 桥存在，端侧执行未证。 |
| 导出接线 | UNVERIFIED：无设备导出图。 |
| 编译/测试状态 | COMPILED (Host)：PHASE3 Windows 宿主测试通过；Android NDK 编译 UNVERIFIED。 |
| 硬件证据 | UNVERIFIED：无 Android 真机、无 QNN HTP 执行日志。 |
| 阻塞项 | Android NDK/设备；QAIRT/QNN 库授权；Vulkan Compute 真机对拍。 |
| 验收判据 | NDK 构建 exit 0；真机列出 Vulkan 设备/QNN HTP 后端与 dispatch；端侧输出与 CPU 参考残差 ≤1cv。 |

## 34. PLATFORM-HARMONYOS

| 字段 | 内容 |
|---|---|
| ID | PLATFORM-HARMONYOS |
| 需求 | HarmonyOS NEXT：Vulkan/NNRt/CANN 分层、XComponent surface 与 Node-API 桥接 |
| 实现位置 | crates/portrait/src/harmony_ohos.rs（2772 行，严格独立于 Android）；native/harmony/{aurora_napi.cpp,CMakeLists.txt,Index.d.ts,AuroraBridge.ets} |
| 剩余缺口 | PHASE3 §1/§2：无 DevEco NDK/设备，真机编译与 OHOS Vulkan/NNRt/CANN 执行 UNVERIFIED；宿主仅编译计划层；无真机像素对拍。 |
| CPU 参考 | IMPLEMENTED(宿主单测)：tier 顺序、Vulkan feature gating、336B uniform/绑定布局、surface 生命周期建模。 |
| 硬件支持 | IMPLEMENTED(计划层)/UNVERIFIED(设备)。 |
| UI 接线 | DESIGNED：ArkTS/XComponent 声明存在；无真机 UI 证据。 |
| 生产接线 | IMPLEMENTED（非 PRODUCTION_WIRED）：Node-API 桥存在。 |
| 导出接线 | UNVERIFIED。 |
| 编译/测试状态 | COMPILED (Host)；DevEco NDK 编译 UNVERIFIED。 |
| 硬件证据 | UNVERIFIED：无 HarmonyOS 设备与 NNRt/CANN 日志。 |
| 阻塞项 | DevEco SDK/设备；NNRt/CANN 授权；真机对拍。 |
| 验收判据 | DevEco 构建 exit 0；真机执行 Vulkan/NNRt 并附设备与输出证据；与 CPU 残差 ≤1cv。 |

## 35. PLATFORM-IOS-COREML

| 字段 | 内容 |
|---|---|
| ID | PLATFORM-IOS-COREML |
| 需求 | iPhone/iPad：Xcode 构建、CoreML/ANE 模型执行、Swift/Metal 桥接 |
| 实现位置 | crates/engine/src/metal_host.rs::CoreMlModelRunner（Objective-C 运行时）；crates/portrait/native/apple/{AuroraMetalBridge.swift,Package.swift}；metal_host.rs MpsGraphCandidate（仅候选/拒绝） |
| 剩余缺口 | PHASE3 §1/§2：iPhone/iPad 真机 Xcode 编译与 CoreML ANE 执行 UNVERIFIED；Swift 未独立 swiftc 编译；CoreML 标 IMPLEMENTED、MPSGraph 标 DESIGNED；contract.rs METAL 产品验收仍 Pending。 |
| CPU 参考 | IMPLEMENTED：metal_host 测试含 CPU-only 配置载入（2109 行附近）；无 ANE 数值对拍。 |
| 硬件支持 | DESIGNED/IMPLEMENTED(桥)：CoreML 使用 Objective-C runtime；ANE 无设备证据。 |
| UI 接线 | DESIGNED：设备检查入口沿用 Metal 偏好设置；iOS UI 未验证。 |
| 生产接线 | IMPLEMENTED（Runner 类）/ UNVERIFIED（端侧端到端）。 |
| 导出接线 | UNVERIFIED。 |
| 编译/测试状态 | IMPLEMENTED：Swift 未单独编译；Xcode 构建 UNVERIFIED。 |
| 硬件证据 | UNVERIFIED：无 iPhone/iPad 真机、无 CoreML/ANE 模型执行记录。 |
| 阻塞项 | Xcode/iOS 设备；CoreML 模型转换与授权；ANE 精度对拍。 |
| 验收判据 | 真机 Xcode 构建 exit 0；CoreML 模型在 ANE 执行且有 compute units 记录；输出与 CPU 参考残差 ≤1cv。 |

## 36. AAPE-CONTRACTS

| 字段 | 内容 |
|---|---|
| ID | AAPE-CONTRACTS |
| 需求 | AAPE 性能契约：硬件能力/运行时压力/资源预算/工作负载/执行策略/派发回执六信封与统一词汇 |
| 实现位置 | 工作区未提交 crates/perf-contracts/{Cargo.toml,src/lib.rs}（CONTRACT_VERSION=aape.contracts.v1，9 个 #[test]）；crates/engine/src/resource_governor.rs（未提交、lib.rs 中未声明）；03a90dc HEAD 中不存在该 crate |
| 剩余缺口 | 03a90dc 的 Cargo.toml members 只有 engine/app/portrait；工作区 Cargo.toml/Cargo.lock 的 perf-contracts 成员与依赖为未提交改动，不计入基线。crates/*/Cargo.toml 中无任何 crate 依赖 aurora-performance-contracts；resource_governor.rs 只在文档注释中提到契约类型，未实际 import。AAPE 测试运行尝试超时/被停止，无测试通过证据。 |
| CPU 参考 | DESIGNED：纯数据 crate（#![forbid(unsafe_code)]），MeasuredValue::Unknown 显式序列化；无 CPU 算法。 |
| 硬件支持 | DESIGNED：BackendId/CpuCapabilities/GpuCapabilities/NpuCapabilities/DriverVersions 等类型齐备；无设备实测填充者。 |
| UI 接线 | UNVERIFIED：03a90dc 性能页（prefs.rs 第 8 页）使用 engine/hardware_diag，而非 AAPE 信封。 |
| 生产接线 | NOT WIRED：无 crate 依赖、无生产生产者/消费者。 |
| 导出接线 | NOT WIRED；report schema 仍用 engine/perf_report.rs v1 自有格式。 |
| 编译/测试状态 | UNVERIFIED：未提交 crate 的 9 个测试本会话 3 次运行均超时/被停止（cargo test -p aurora-performance-contracts --offline），未取得 test result；不能写通过。 |
| 硬件证据 | UNVERIFIED：无设备回执样例。 |
| 阻塞项 | 未提交补丁合入；依赖边与资源治理器接线；测试环境构建超时；契约版本与 perf_report v0→v1 对齐。 |
| 验收判据 | crate 进入 workspace 成员且被 engine/portrait/app 依赖；cargo test 有明确 test result；真实 DispatchReceipt 有设备身份与 provenance；Unknown 不冒充 0。 |

## 37. PERF-TELEMETRY

| 字段 | 内容 |
|---|---|
| ID | PERF-TELEMETRY |
| 需求 | 硬件自检、AutoTune 参数映射、10 域基准、性能报告脱敏/迁移、注册表服务端与客户端零网络门控 |
| 实现位置 | crates/engine/src/{hardware_diag.rs,bench_suite.rs,perf_report.rs,registry_client.rs,bin/aurora_hardware_registry.rs}；crates/app/src/ui/prefs.rs 第 8 页；scripts/{build_all_platforms.ps1,package_test_bundle.ps1,package_test_bundle.sh} |
| 剩余缺口 | PHASE3 §4 的测试数字均来自 42893b9 基线（engine 140/0/2、registry bin 7/0、workspace check exit 0），本会话未在 03a90dc 重跑；未提交的 prefs.rs/scripts 改动不计。默认上报关闭，ConsentRequired 门控；无跨设备实测汇总。 |
| CPU 参考 | IMPLEMENTED：SplitMix64 + SHA-256 确定性素材；4 计时边界分离；调度器取消/超时/panic/断点恢复。 |
| 硬件支持 | IMPLEMENTED：BackendTruthRecord/AdapterExecutionEvidence 分离 driver_ready/device_available/kernel_compiled/execution_verified；Strict 不被 AutoFallback 覆盖。 |
| UI 接线 | IMPLEMENTED：偏好设置第 8 页刷新设备信息、快速自检/完整测试、导出本地 JSON（03a90dc 已存在页面骨架）。 |
| 生产接线 | IMPLEMENTED（本地）；远程上报默认关闭且需显式同意。 |
| 导出接线 | IMPLEMENTED：本地 JSON 导出；registry 服务端 /api/v1/autotune/export 7 维分组导出。 |
| 编译/测试状态 | COMPILED：PHASE3 Windows engine 140 passed/0 failed/2 ignored、bin 7 passed/0 failed；本会话未重跑。 |
| 硬件证据 | DEVICE_OK（PHASE3 中的 Win/Apple M2 设备自检）；PERF_OK UNVERIFIED：无 P50/P95 冷/暖帧原始产物（G7）。 |
| 阻塞项 | 真实多设备 Registry 数据；P50/P95 基准产物；跨后端 provenance；用户同意流程审计。 |
| 验收判据 | 每个设备有自检报告与派发回执；冷/暖帧与 P50/P95 可复算；未授权时零网络请求；脱敏预览可人工审查。 |

## 38. TEST-INFRA

| 字段 | 内容 |
|---|---|
| ID | TEST-INFRA |
| 需求 | 默认 CI 只跑 synthetic、外部 fixture 显式 ignore、架构规则 11/0、失败集与 skip 列表一致 |
| 实现位置 | crates/engine/tests/{architecture_rules.rs,architecture_regression.rs,desktop_workflow.rs,quality_parity.rs,metal_runtime_macos.rs,portrait_metal_skin.rs}；crates/portrait/tests/*（含 cuda_* / metal_* / wgpu_backend.rs）；scripts/testdata-skips.txt；REMAINING-GAPS G2/G3/G6/G7/G8/G10/G12 |
| 剩余缺口 | REMAINING-GAPS G8：engine 29 failed / app 1 failed / portrait 2 failed（历史快照，均缺资产），scripts/testdata-skips.txt 与失败集不完全一致；G2/G3/G5/G10/G12/G13 尚未闭合；G6/G7/G9 blocked/needs-owner。本会话的 cargo check --workspace --all-targets 在带并行未提交改动的树上曾失败（E0133/E0204/E0502/E0609；后续 E0425 raw.rs:175），未取得干净树全目标通过证据。 |
| CPU 参考 | IMPLEMENTED：synthetic 基准与 CPU oracle 测试存在。 |
| 硬件支持 | IMPLEMENTED(部分)：设备测试以 #[ignore] 或 cfg 门控；macOS metal_runtime 测试仅 macOS 可用。 |
| UI 接线 | N/A。 |
| 生产接线 | N/A（CI 基建）。 |
| 导出接线 | N/A。 |
| 编译/测试状态 | COMPILED（部分）：本会话 cargo check -p aurora-engine --lib --offline -j 2 exit 0（327 warnings）；architecture_rules 11/0 为 2026-11-25 快照，本会话未重跑；全目标检查失败（见 remaining_gaps）。 |
| 硬件证据 | UNVERIFIED：无本机全量 cargo test 通过输出；PHASE3 的 1217/140/7 数字不作本会话结论。 |
| 阻塞项 | 外部资产授权；并行未提交补丁的编译错误；owner 裁决（许可证 G9）；测试隔离与假绿（PIXCAKE G112：cfg 编译掉断言）。 |
| 验收判据 | 默认 cargo test 无缺资产失败；忽略项显式标 external fixture；架构规则 11/0 有本树输出；每个命令证据附树/HEAD。 |

## 39. ARCH-REFACTOR

| 字段 | 内容 |
|---|---|
| ID | ARCH-REFACTOR |
| 需求 | 架构边界：app 只经 ImageEngine、engine 不依赖 UI、portrait 独立、processing 不导入 mock/GPU、存储临时名事务性与公共面收窄 |
| 实现位置 | crates/engine/src/{engine.rs,file_engine_services.rs,contracts/*,render_plan.rs,render_plan_types.rs,store.rs,lib.rs}；crates/engine/tests/architecture_rules.rs；REMAINING-GAPS G2/G3/G5/G10/G12/G13 |
| 剩余缺口 | G2 render_sized/layer 权重/retouch 仍在 mock（retouch.rs dead/alive 待裁决）；G3 运行时几何字段仍在 AdjustmentSet（PartialEq 已排除）；G5/G13 app history 与 filter/sort/nodes 未分组；G10 write_atomic 固定 .tmp 无 fsync；G12 公共面约 56 处 pub use；G9 MIT vs Proprietary 需 owner 裁决。本会话工作树另有资源治理器/AAPE/元数据等未提交补丁，不计。 |
| CPU 参考 | IMPLEMENTED：架构规则测试覆盖 11 条边界；G1/G4/G11 已关闭。 |
| 硬件支持 | N/A。 |
| UI 接线 | N/A（app 仅通过 ImageEngine 的约束需保持）。 |
| 生产接线 | IMPLEMENTED：当前生产路径经 ImageEngine。 |
| 导出接线 | IMPLEMENTED：save_queue 为生产保存路径（G11 已关闭）。 |
| 编译/测试状态 | COMPILED：本会话 engine lib exit 0；architecture_rules 11/0 未在本会话重跑（2026-11-25 快照）。 |
| 硬件证据 | UNVERIFIED：G10 Windows rename 原子语义需真机核对。 |
| 阻塞项 | owner 许可证裁决；retouch 裁决；并发未提交改动冲突；不得通过删/放宽测试修复。 |
| 验收判据 | 架构规则本树 11/0；G2/G3/G5/G10/G12/G13 有逐项验收输出；不新增依赖环；许可证由 owner 书面裁决。 |

---

# Phase 5–6 全平台自主攻关追加台账（60 项任务 `P56-A01` .. `P56-J06`）

基线：`1c87653344114216ede2e83479d268005a8d1951` | 机器可读副本：`docs/architecture/MASTER-COMPLETION-LEDGER.json`（共 99 行 = 原 39 行 + Phase 5–6 60 行）。

| ID | 需求摘要 | 实现位置 | 编译与测试状态 | 硬件证据 | 剩余缺口/阻塞 |
|---|---|---|---|---|---|
| P56-A01 | 全局基线与任务去重：扫描 1c87653 基线与已有台账，建立 60 项任务依赖图 | 90_work/lanes/ag-phase56/a01-baseline.md; 90_work/lanes/ag-phase56/PHASE56-TASK-BOARD.md | N/A（文档基线） | N/A | DONE（静态基线与任务板已建立） |
| P56-A02 | 算子级硬件能力注册：分离 driver_ready / device_available / kernel_compiled / real_executed / numeric_verified / perf_verified | crates/portrait/src/device.rs; crates/engine/src/portrait_runtime_probe.rs | macOS ARM64 COMPILED + SYNTHETIC_OK (portrait --lib 1403/0); Windows Windows MSVC COMPILED (workspace --all-targets 0 errors) + SYNTHETIC_OK (portrait 1508/0/41ign, contracts 20/0, arch 11/0) | UNVERIFIED（需真机执行日志） | 需补 Windows 真机各 GPU 实测回执 |
| P56-A03 | 统一严格执行模式：Strict 禁止隐式 CPU 回退 | crates/portrait/src/device.rs; crates/engine/src/portrait_runtime_probe.rs; crates/engine/src/portrait_stage.rs | macOS ARM64 COMPILED + SYNTHETIC_OK; Windows Windows MSVC COMPILED (workspace --all-targets 0 errors) + SYNTHETIC_OK (portrait 1508/0/41ign, contracts 20/0, arch 11/0) | UNVERIFIED | 需在无 GPU 环境实测 Strict 拒绝回归 |
| P56-A04 | 统一设备资源身份：Buffer/Texture/Tensor 设备归属、上下文代际与所有权校验 | crates/engine/src/resource_governor.rs; crates/portrait/src/compute_backend.rs; crates/portrait/src/platform_runtime.rs | macOS ARM64 COMPILED + SYNTHETIC_OK; Windows Windows MSVC COMPILED (workspace --all-targets 0 errors) + SYNTHETIC_OK (portrait 1508/0/41ign, contracts 20/0, arch 11/0) | UNVERIFIED | Metal Resident 内存尚缺后端细粒度释放接口（已在文档写明） |
| P56-A05 | 资源控制器生产接线：UMA/独立显存预算、压力回收与缓存协同 | crates/engine/src/resource_governor.rs; crates/engine/src/preview_cache.rs; crates/engine/src/raw_cache.rs | macOS ARM64 COMPILED + SYNTHETIC_OK; Windows Windows MSVC COMPILED (workspace --all-targets 0 errors) + SYNTHETIC_OK (portrait 1508/0/41ign, contracts 20/0, arch 11/0) | UNVERIFIED | 需补长时压力真机观测 |
| P56-A06 | 统一真实执行回执：记录请求/实际后端、传输量、分配/同步次数、耗时与回退原因，未测项保持 None/Unknown | crates/portrait/src/device.rs; crates/engine/src/portrait_runtime_probe.rs; crates/perf-contracts/src/lib.rs | macOS ARM64 COMPILED + SYNTHETIC_OK (contracts 20/0); Windows Windows MSVC COMPILED (workspace --all-targets 0 errors) + SYNTHETIC_OK (portrait 1508/0/41ign, contracts 20/0, arch 11/0) | UNVERIFIED | 部分历史路径仍使用局部 receipt 字段 |
| P56-B01 | 长期后端实例：FusionRouter 为 Metal/HIP/SYCL 提供长期实例与池化管理 | crates/portrait/src/platform_runtime.rs; crates/portrait/src/cuda_backend.rs | macOS ARM64 COMPILED + SYNTHETIC_OK; Windows Windows MSVC COMPILED (workspace --all-targets 0 errors) + SYNTHETIC_OK (portrait 1508/0/41ign, contracts 20/0, arch 11/0) | DEVICE_OK（macOS WGPU/Metal 探测）；CUDA/HIP/SYCL UNVERIFIED | HIP/SYCL 需对应真机驱动验证 |
| P56-B02 | CUDA 常驻计算闭环：有界 pinned staging 环、chain_tokens 有界裁剪、多阶段链零回读 | crates/portrait/src/cuda_backend.rs | macOS ARM64 COMPILED + SYNTHETIC_OK (无 CUDA 路径); Windows Windows MSVC COMPILED (workspace --all-targets 0 errors) + SYNTHETIC_OK (portrait 1508/0/41ign, contracts 20/0, arch 11/0) | UNVERIFIED（需 NVIDIA GPU） | 需 Windows NVIDIA 显卡真机运行 |
| P56-B03 | HIP / Level Zero 常驻计算：连续计算链、Fence/Event、设备丢失恢复 | crates/portrait/src/hip_backend.rs; crates/portrait/src/sycl_openvino_backend.rs; crates/portrait/src/platform_runtime.rs | macOS ARM64 COMPILED + SYNTHETIC_OK; Windows Windows MSVC COMPILED (workspace --all-targets 0 errors) + SYNTHETIC_OK (portrait 1508/0/41ign, contracts 20/0, arch 11/0) | UNVERIFIED（缺 AMD/Intel 独立真机） | 需 AMD ROCm/HIP 与 Intel Level Zero 真机执行 |
| P56-B04 | Metal / WGPU 常驻计算：Buffer-to-Buffer / Texture-to-Texture 单提交多阶段编码 | crates/portrait/src/metal_backend.rs; crates/portrait/src/wgpu_backend.rs; crates/portrait/src/wgpu_compute_backend.rs | macOS ARM64 COMPILED + SYNTHETIC_OK + DEVICE_OK (wgpu_compute_backend 全过); Windows Windows MSVC COMPILED (workspace --all-targets 0 errors) + SYNTHETIC_OK (portrait 1508/0/41ign, contracts 20/0, arch 11/0) | DEVICE_OK（macOS Apple Silicon M2 WGPU/Metal） | DX12/Vulkan 真机需 Windows 侧验证 |
| P56-B05 | 异步提交系统：SubmissionToken/Fence/状态机/取消与过期丢弃/返回设备句柄 | crates/portrait/src/compute_backend.rs; crates/portrait/src/platform_runtime.rs | macOS ARM64 COMPILED + SYNTHETIC_OK; Windows Windows MSVC COMPILED (workspace --all-targets 0 errors) + SYNTHETIC_OK (portrait 1508/0/41ign, contracts 20/0, arch 11/0) | UNVERIFIED | 需 UI 管线异步取消压测 |
| P56-B06 | GPU 直接显示：计算输出到 GPUI 显示资源路径与零 CPU 往返桥接 | crates/engine/src/gpu_display_bridge.rs; crates/engine/src/lib.rs | macOS ARM64 COMPILED + SYNTHETIC_OK; Windows Windows MSVC COMPILED (workspace --all-targets 0 errors) + SYNTHETIC_OK (portrait 1508/0/41ign, contracts 20/0, arch 11/0) | UNVERIFIED | GPUI 跨平台原生纹理共享句柄仍受限于上游 GPUI 纹理导入 API |
| P56-C01 | D3D12 Shape / Size：精确 ONNX 整数形状计算 | crates/portrait/src/native_infer/dx12_session.rs; crates/portrait/native/hlsl/infer_core.hlsl | macOS ARM64 COMPILED; Windows Windows MSVC COMPILED (workspace --all-targets 0 errors) + SYNTHETIC_OK (portrait 1508/0/41ign, contracts 20/0, arch 11/0) | UNVERIFIED（需 Windows D3D12 设备） | 需 Windows D3D12 显卡真机运行 |
| P56-C02 | D3D12 Gather：多维 Gather、负索引、不同 axis 与边界校验 | crates/portrait/src/native_infer/dx12_session.rs; crates/portrait/native/hlsl/infer_core.hlsl | macOS ARM64 COMPILED; Windows Windows MSVC COMPILED (workspace --all-targets 0 errors) + SYNTHETIC_OK (portrait 1508/0/41ign, contracts 20/0, arch 11/0) | UNVERIFIED | 需 Windows D3D12 真机对拍 |
| P56-C03 | D3D12 ScatterND：整数索引、更新与 reduction 语义（禁止浮点近似） | crates/portrait/src/native_infer/dx12_session.rs; crates/portrait/native/hlsl/infer_core.hlsl | macOS ARM64 COMPILED; Windows Windows MSVC COMPILED (workspace --all-targets 0 errors) + SYNTHETIC_OK (portrait 1508/0/41ign, contracts 20/0, arch 11/0) | UNVERIFIED | 需 Windows D3D12 真机对拍 |
| P56-C04 | D3D12 ConstantOfShape：动态形状输入、张量分配与多 dtype 常量填充 | crates/portrait/src/native_infer/dx12_session.rs; crates/portrait/native/hlsl/infer_core.hlsl | macOS ARM64 COMPILED; Windows Windows MSVC COMPILED (workspace --all-targets 0 errors) + SYNTHETIC_OK (portrait 1508/0/41ign, contracts 20/0, arch 11/0) | UNVERIFIED | 需 Windows D3D12 真机对拍 |
| P56-C05 | D3D12 动态计算图：形状子图求值、临时 Tensor 分配与 arena 重规划（禁止激活张量 CPU 冒充 GPU） | crates/portrait/src/native_infer/cpu_shape_eval.rs; crates/portrait/src/native_infer/arena.rs; crates/portrait/src/native_infer/graph.rs | macOS ARM64 COMPILED + SYNTHETIC_OK; Windows Windows MSVC COMPILED (workspace --all-targets 0 errors) + SYNTHETIC_OK (portrait 1508/0/41ign, contracts 20/0, arch 11/0) | UNVERIFIED | 需完整 ONNX 模型真机测试 |
| P56-C06 | D3D12 完整模型执行：subjectMasking.onnx 等算子清单、缺失清单、Strict D3D12 与 CPU 对拍 | crates/portrait/src/native_infer/dx12_session.rs; crates/portrait/src/native_infer/graph.rs | macOS ARM64 COMPILED; Windows Windows MSVC COMPILED (workspace --all-targets 0 errors) + SYNTHETIC_OK (portrait 1508/0/41ign, contracts 20/0, arch 11/0) | UNVERIFIED | 缺私有 ONNX 模型资产与 Windows D3D12 真机 |
| P56-D01 | AMD HIP 编译与分发：HSACO/Fatbin 识别、ABI Manifest 校验、12KiB 属性缓冲与缓存 | crates/engine/src/amd_hip_host.rs; crates/portrait/src/hip_backend.rs; crates/portrait/native/hip/pixel_fusion.hip | macOS ARM64 COMPILED + SYNTHETIC_OK (含 ABI 结构解析器测试); Windows Windows MSVC COMPILED (workspace --all-targets 0 errors) + SYNTHETIC_OK (portrait 1508/0/41ign, contracts 20/0, arch 11/0) | UNVERIFIED（缺 AMD GPU 与 hipcc） | 未上真实 AMD ROCm/HIP SDK 编译 .hip/.hsaco |
| P56-D02 | AMD RAW / Develop：HIP RAW 去马赛克与 Develop Kernel 生产链路 | crates/engine/src/amd_hip_host.rs; crates/portrait/src/hip_backend.rs | macOS ARM64 COMPILED + SYNTHETIC_OK; Windows Windows MSVC COMPILED (workspace --all-targets 0 errors) + SYNTHETIC_OK (portrait 1508/0/41ign, contracts 20/0, arch 11/0) | UNVERIFIED | 需 AMD GPU 真机对拍 |
| P56-D03 | AMD 降噪与细节：wave32/64 架构校验、精确 LDS 预算、APU mapped 降级标记 | crates/engine/src/amd_hip_host.rs; crates/portrait/src/hip_backend.rs | macOS ARM64 COMPILED + SYNTHETIC_OK; Windows Windows MSVC COMPILED (workspace --all-targets 0 errors) + SYNTHETIC_OK (portrait 1508/0/41ign, contracts 20/0, arch 11/0) | UNVERIFIED | APU 零拷贝尚未实现（已如实标记降级） |
| P56-D04 | Intel Level Zero 编译：OpenCL C/SPIR-V/ZEBIN 模块加载、subgroup/SLM/USM 差异处理 | crates/engine/src/intel_ze_host.rs; crates/portrait/src/sycl_openvino_backend.rs; crates/portrait/native/intel/pixel_fusion.cl | macOS ARM64 COMPILED + SYNTHETIC_OK; Windows Windows MSVC COMPILED (workspace --all-targets 0 errors) + SYNTHETIC_OK (portrait 1508/0/41ign, contracts 20/0, arch 11/0) | UNVERIFIED | 需 Intel GPU 与 Level Zero SDK 真机测试 |
| P56-D05 | Intel RAW / Develop / Detail：Intel Host 调度连接真实执行器 | crates/engine/src/intel_ze_host.rs; crates/portrait/src/sycl_openvino_backend.rs | macOS ARM64 COMPILED + SYNTHETIC_OK; Windows Windows MSVC COMPILED (workspace --all-targets 0 errors) + SYNTHETIC_OK (portrait 1508/0/41ign, contracts 20/0, arch 11/0) | UNVERIFIED | 需 Intel GPU 真机验证 |
| P56-D06 | OpenVINO 原生推理：模型读取、编译、InferRequest、区分 CPU/GPU/NPU 真实执行 | crates/portrait/src/sycl_openvino_backend.rs; crates/engine/src/intel_ze_host.rs | macOS ARM64 COMPILED + SYNTHETIC_OK; Windows Windows MSVC COMPILED (workspace --all-targets 0 errors) + SYNTHETIC_OK (portrait 1508/0/41ign, contracts 20/0, arch 11/0) | UNVERIFIED | 需本机 OpenVINO Runtime + NPU 驱动真机验证 |
| P56-E01 | CUDA 兼容性：PTX 版本、SM 架构（含 sm_100=8.7）、缺失 .target 拒绝、审计与重标 | crates/portrait/src/cuda.rs | macOS ARM64 COMPILED + SYNTHETIC_OK; Windows Windows MSVC COMPILED (workspace --all-targets 0 errors) + SYNTHETIC_OK (portrait 1508/0/41ign, contracts 20/0, arch 11/0) | UNVERIFIED（macOS 无 CUDA） | 需多代际 NVIDIA 显卡真机验证 |
| P56-E02 | CUDA 调度优化：Stream/Event/PinnedMemory/CUDA Graph 与同步缩减 | crates/portrait/src/cuda.rs; crates/portrait/src/native_infer/cuda_graph.rs | macOS ARM64 COMPILED + SYNTHETIC_OK; Windows Windows MSVC COMPILED (workspace --all-targets 0 errors) + SYNTHETIC_OK (portrait 1508/0/41ign, contracts 20/0, arch 11/0) | UNVERIFIED | 需 Windows NVIDIA 显卡 Graph 真机 benchmark |
| P56-E03 | CUDA 原生推理：Tensor arena、算子融合、Tensor Core 候选与 Fp32ParityGate 逐字节门禁 | crates/portrait/src/native_infer_cuda.rs; crates/portrait/src/cuda.rs | macOS ARM64 COMPILED + SYNTHETIC_OK; Windows Windows MSVC COMPILED (workspace --all-targets 0 errors) + SYNTHETIC_OK (portrait 1508/0/41ign, contracts 20/0, arch 11/0) | UNVERIFIED | 需 Windows NVIDIA 真机算子对拍 |
| P56-E04 | x86 SIMD：SSE4.1/AVX2/FMA/AVX-512/VNNI 路径分尺寸优化 | crates/portrait/src/simd_ops.rs; crates/engine/src/simd_fallback.rs | macOS ARM64 COMPILED; Windows Windows MSVC COMPILED (workspace --all-targets 0 errors) + SYNTHETIC_OK (portrait 1508/0/41ign, contracts 20/0, arch 11/0) | UNVERIFIED（需 Windows x86 测试运行） | x86 AVX-512/VNNI 需对应 x86 CPU 运行单测 |
| P56-E05 | ARM SIMD：NEON/DotProd/I8MM/SVE2 门控及修复 RGBA->RGB NEON lane::<2> 尾部错误 | crates/portrait/src/simd_ops.rs; crates/engine/src/simd_fallback.rs | macOS ARM64 COMPILED + DEVICE_OK (pack_and_compact + wide_conversions 通过); Windows Windows MSVC COMPILED (workspace --all-targets 0 errors) + SYNTHETIC_OK (portrait 1508/0/41ign, contracts 20/0, arch 11/0) | DEVICE_OK（Apple M2 ARM64 NEON） | SVE2/SME 需支持该指令集的硬件 |
| P56-E06 | WGPU / Vulkan / DX12 通用计算：BufferPool、256 行对齐、单 submit 链与 DX12 设备丢失恢复 | crates/portrait/src/wgpu_backend.rs; crates/portrait/src/wgpu_compute_backend.rs; crates/portrait/src/dx12.rs | macOS ARM64 COMPILED + DEVICE_OK (wgpu_backend + wgpu_compute_backend 全过); Windows Windows MSVC COMPILED (workspace --all-targets 0 errors) + SYNTHETIC_OK (portrait 1508/0/41ign, contracts 20/0, arch 11/0) | DEVICE_OK（macOS WGPU）；DX12/Vulkan UNVERIFIED | Windows DX12/Vulkan 需本机真机测试 |
| P56-F01 | macOS 构建及依赖：ARM64 全工作区编译与单测，检查 Metal/libraw/Frameworks 打包 | scripts/build-macos.sh; scripts/package-macos.sh; scripts/build_all_platforms.ps1 | macOS ARM64 COMPILED (cargo check --workspace --all-targets 0 errors; portrait 1403/0; app 211/0; arch 11/0) | DEVICE_OK（maclan Apple Silicon） | 外发 dmg 签名公证与内置 libraw dylib 打包仍需发布机 |
| P56-F02 | Metal RAW 生产接线：Metal RAW 去马赛克 + Develop + 降噪 + 细节 + 直方图单 CommandBuffer | crates/engine/src/metal_host.rs; crates/engine/src/metal_runtime.rs | macOS ARM64 COMPILED + DEVICE_OK | DEVICE_OK（maclan Apple Silicon Metal） | 需补全真实 NEF 生产管线端到端渲染对比 |
| P56-F03 | Metal 降噪与细节：统一内存 StoragePlan 优化与连续 GPU 处理 | crates/engine/src/metal_host.rs; crates/engine/src/metal_runtime.rs | macOS ARM64 COMPILED + DEVICE_OK | DEVICE_OK（maclan Apple Silicon Metal） | 需补 M2 P95 性能基准产物 |
| P56-F04 | Metal 人像与原生模型：MSL 人像核、蒙版、变形与推理（含 o3b_masked_lut_whiten.metal 同步） | crates/portrait/src/metal_backend.rs; crates/portrait/src/metal.rs; crates/portrait/native/metal/o3b_masked_lut_whiten.metal; crates/engine/native/metal/o3b_masked_lut_whiten.metal | macOS ARM64 COMPILED + DEVICE_OK (portrait --lib 1403/0) | DEVICE_OK（maclan Metal）；portrait_metal_skin 缺 LUT 资产 | portrait_metal_skin 3 项因远端目录缺 whiten.png 资产未过 |
| P56-F05 | Core ML / ANE：Core ML Runner 扩展与严格区分 CPU/GPU/ANE 执行证据 | crates/portrait/src/native_infer/metal_session.rs; crates/engine/src/metal_host.rs | macOS ARM64 COMPILED + SYNTHETIC_OK | UNVERIFIED（缺 .mlmodelc 资产） | 需真实 .mlmodelc 模型在 macOS M2 跑 ANE 验证 |
| P56-F06 | Apple 芯片专项优化：Apple GPU Family Threadgroup/Tile/内存候选与 M2 优先验收 | crates/engine/src/metal_host.rs; crates/portrait/src/metal_backend.rs | macOS ARM64 COMPILED + DEVICE_OK（maclan） | DEVICE_OK（maclan）；其他 Apple Family UNVERIFIED | 其他 Apple Silicon（M1/M3/M4）缺设备标记 UNVERIFIED |
| P56-G01 | iOS / iPadOS GPU 接线：Swift Bridge、Metal 计算后端、内存/热状态/异步与 Package.swift | crates/portrait/native/apple/AuroraMetalBridge.swift; crates/portrait/native/apple/Package.swift; crates/portrait/src/mobile_ffi.rs | macOS ARM64 Rust COMPILED + SYNTHETIC_OK; swift build 待 module.modulemap; Windows Windows MSVC COMPILED (workspace --all-targets 0 errors) + SYNTHETIC_OK (portrait 1508/0/41ign, contracts 20/0, arch 11/0) | UNVERIFIED（缺 iOS/iPadOS 真机） | swift build 触发严格 module.modulemap 守门（需提供 AURORA_FFI_MODULE_MAP 与静态库） |
| P56-G02 | Android Vulkan：Vulkan Pipeline/Descriptor/CommandBuffer/Submit/Fence 与 Adreno/Mali/Immortalis 候选 | crates/portrait/src/android_qnn_vulkan.rs; crates/portrait/native/android/aurora_jni.cpp; crates/portrait/native/android/AuroraPortraitBridge.kt | macOS ARM64 COMPILED + SYNTHETIC_OK; Windows Windows MSVC COMPILED (workspace --all-targets 0 errors) + SYNTHETIC_OK (portrait 1508/0/41ign, contracts 20/0, arch 11/0) | UNVERIFIED（缺 Android NDK 与真机） | 需 Android NDK 编译与 Android 真机测试 |
| P56-G03 | Qualcomm QNN / QAIRT：HTP 模型加载、上下文、执行、量化校验与真实推理回执 | crates/portrait/src/android_qnn_vulkan.rs; crates/portrait/native/android/aurora_jni.cpp; crates/portrait/native/android/AuroraPortraitSmoke.kt | macOS ARM64 COMPILED + SYNTHETIC_OK; Windows Windows MSVC COMPILED (workspace --all-targets 0 errors) + SYNTHETIC_OK (portrait 1508/0/41ign, contracts 20/0, arch 11/0) | UNVERIFIED（缺 QNN SDK 与真机） | 需 Qualcomm QNN SDK 与骁龙真机验证 |
| P56-G04 | HarmonyOS Vulkan：Shader ABI 审计、Buffer 绑定、严格模式与设备生命周期 | crates/portrait/src/harmony_ohos.rs; crates/portrait/native/vulkan/pixel_fusion_ohos.comp; crates/portrait/native/harmony/aurora_napi.cpp | macOS ARM64 COMPILED + SYNTHETIC_OK; Windows Windows MSVC COMPILED (workspace --all-targets 0 errors) + SYNTHETIC_OK (portrait 1508/0/41ign, contracts 20/0, arch 11/0) | UNVERIFIED（缺 OHOS NDK 与真机） | 需 HarmonyOS NDK 编译与真机测试 |
| P56-G05 | HarmonyOS 原生 AI：MindSpore Lite / NNRt / CANN Kit 独立路径 | crates/portrait/src/harmony_ohos.rs; crates/portrait/native/harmony/AuroraBridge.ets; crates/portrait/native/harmony/Index.d.ts | macOS ARM64 COMPILED + SYNTHETIC_OK; Windows Windows MSVC COMPILED (workspace --all-targets 0 errors) + SYNTHETIC_OK (portrait 1508/0/41ign, contracts 20/0, arch 11/0) | UNVERIFIED（缺 OHOS NDK 与真机） | 需 HarmonyOS NDK 与真机验证 |
| P56-G06 | 移动端 SDK 和测试包：iOS/iPadOS/Android/HarmonyOS 最小测试包与热/低内存/长时/取消清单 | scripts/build_all_platforms.ps1; scripts/package_test_bundle.ps1; scripts/package_test_bundle.sh | DryRun 验证 EXIT=0 (build_all_platforms -DryRun WOULD_BUILD 1|BLOCKED 8|FAILED 0; package_test_bundle -DryRun EXIT=0) | UNVERIFIED（缺交叉工具链与真机） | 跨平台交叉编译依赖各平台 NDK/Xcode runner |
| P56-H01 | 美白、红润和肤色色温：PF90005/PF90007/PF30096 等价皮肤蒙版 + SkinAdjust LUT GPU 算法 | crates/portrait/src/effect_router.rs; crates/portrait/native/metal/o3b_masked_lut_whiten.metal; crates/engine/native/metal/o3b_masked_lut_whiten.metal | macOS ARM64 COMPILED + SYNTHETIC_OK; Windows Windows MSVC COMPILED (workspace --all-targets 0 errors) + SYNTHETIC_OK (portrait 1508/0/41ign, contracts 20/0, arch 11/0) | UNVERIFIED（缺 LUT 资产全图对拍） | 需补充真机皮肤蒙版+LUT 原厂同图对拍 |
| P56-H02 | PF205 等生产效果验收：PF205/PF5/PF90080/PF90118/PF90131 输入/参数/输出/边界校验 | crates/portrait/src/vendor_slot_binding.rs; crates/engine/src/portrait_stage.rs | macOS ARM64 COMPILED + SYNTHETIC_OK; Windows Windows MSVC COMPILED (workspace --all-targets 0 errors) + SYNTHETIC_OK (portrait 1508/0/41ign, contracts 20/0, arch 11/0) | UNVERIFIED | 需真实 NEF + 原厂同图最终对照 |
| P56-H03 | 人像推理缓存：人脸/关键点/姿态/分割/深度绑定源图身份，调色与平移缩放不重跑模型 | crates/portrait/src/viewport_coord.rs; crates/engine/src/portrait_face_input_stage.rs; crates/engine/src/preview_cache.rs | macOS ARM64 COMPILED + SYNTHETIC_OK; Windows Windows MSVC COMPILED (workspace --all-targets 0 errors) + SYNTHETIC_OK (portrait 1508/0/41ign, contracts 20/0, arch 11/0) | UNVERIFIED | 需端到端 UI 平移/缩放计数真机观测 |
| P56-H04 | 人像几何与蒙版投影：统一源图/预览/裁剪/镜头畸变坐标变换与半像素中心对齐 | crates/portrait/src/viewport_coord.rs; crates/engine/src/portrait_face_input_stage.rs | macOS ARM64 COMPILED + SYNTHETIC_OK (viewport_coord 14 项 + zoom_scale 通过); Windows Windows MSVC COMPILED (workspace --all-targets 0 errors) + SYNTHETIC_OK (portrait 1508/0/41ign, contracts 20/0, arch 11/0) | UNVERIFIED | 无 |
| P56-H05 | Vendor 参数语义：参数映射/默认值/单位/范围/材质与实际算法消费核查 | crates/portrait/src/vendor_slot_binding.rs; crates/engine/src/portrait_stage.rs | macOS ARM64 COMPILED + SYNTHETIC_OK; Windows Windows MSVC COMPILED (workspace --all-targets 0 errors) + SYNTHETIC_OK (portrait 1508/0/41ign, contracts 20/0, arch 11/0) | UNVERIFIED | 部分长尾效果需原厂参数逆向对照 |
| P56-H06 | 原厂画质一致性：正式人像效果验收矩阵（缺原厂数据时诚实标 UNVERIFIED） | crates/portrait/src/vendor_slot_binding.rs; docs/architecture/MASTER-COMPLETION-LEDGER.md | macOS ARM64 COMPILED + SYNTHETIC_OK; Windows Windows MSVC COMPILED (workspace --all-targets 0 errors) + SYNTHETIC_OK (portrait 1508/0/41ign, contracts 20/0, arch 11/0) | UNVERIFIED（0 组新增原厂同图） | 缺全量原厂同图无损真值 |
| P56-I01 | 真实性能埋点：记录输入->排队->计算->GPU->回传->纹理上传->呈现全链路时间链 | crates/engine/src/perf_report.rs; crates/engine/src/bench_suite.rs | macOS ARM64 COMPILED + SYNTHETIC_OK; Windows Windows MSVC COMPILED (workspace --all-targets 0 errors) + SYNTHETIC_OK (portrait 1508/0/41ign, contracts 20/0, arch 11/0) | UNVERIFIED | 需真机交互会话采集真实端到端数据 |
| P56-I02 | Draft / Final 调度：1280px Draft、旧请求取消与 Final 恢复 | crates/engine/src/file_engine_services.rs; crates/engine/src/bench_suite.rs | macOS ARM64 COMPILED + SYNTHETIC_OK; Windows Windows MSVC COMPILED (workspace --all-targets 0 errors) + SYNTHETIC_OK (portrait 1508/0/41ign, contracts 20/0, arch 11/0) | UNVERIFIED | 需真机视觉与滑块响应测试 |
| P56-I03 | CPU 热点优化：消除嵌套 Rayon/克隆/临时分配 | crates/engine/src/simd_fallback.rs; crates/engine/src/raw_cache.rs; crates/engine/src/bench_suite.rs | macOS ARM64 COMPILED + SYNTHETIC_OK; Windows Windows MSVC COMPILED (workspace --all-targets 0 errors) + SYNTHETIC_OK (portrait 1508/0/41ign, contracts 20/0, arch 11/0) | UNVERIFIED（缺 P95 门禁产物） | 需真实大图 P95 对比 |
| P56-I04 | 缓存体系：源图/RAW/处理阶段/人像/Tile/磁盘预览缓存与精确失效依赖 | crates/engine/src/preview_cache.rs; crates/engine/src/raw_cache.rs | macOS ARM64 COMPILED + SYNTHETIC_OK; Windows Windows MSVC COMPILED (workspace --all-targets 0 errors) + SYNTHETIC_OK (portrait 1508/0/41ign, contracts 20/0, arch 11/0) | UNVERIFIED | 需长时编辑内存观测 |
| P56-I05 | 批量处理与导出：并发任务数、峰值内存与前台交互抢占控制 | crates/engine/src/batch.rs; crates/engine/src/file_engine_services.rs | macOS ARM64 COMPILED + SYNTHETIC_OK; Windows Windows MSVC COMPILED (workspace --all-targets 0 errors) + SYNTHETIC_OK (portrait 1508/0/41ign, contracts 20/0, arch 11/0) | UNVERIFIED | 需大批量真实导出测试 |
| P56-I06 | 性能门禁：10 大固定基准场景（P50/P95/P99/峰值内存/GPU 内存/传输量/实际后端） | crates/engine/src/bench_suite.rs | macOS ARM64 COMPILED + SYNTHETIC_OK (bench_suite JSON round-trip 通过); Windows Windows MSVC COMPILED (workspace --all-targets 0 errors) + SYNTHETIC_OK (portrait 1508/0/41ign, contracts 20/0, arch 11/0) | PERF_OK UNVERIFIED（需真机执行 10 场景） | 当前仅有确定性模拟/合成执行器产物，缺真实硬件 10 场景基准结果 |
| P56-J01 | 全工作区构建修复：修复 workspace 编译错误与测试断言，确保缺失资产行为可解释 | Cargo.toml; crates/*/Cargo.toml; crates/portrait/src/*; crates/engine/src/* | macOS ARM64 COMPILED (0 errors); Windows Windows MSVC COMPILED (workspace --all-targets 0 errors) + SYNTHETIC_OK (portrait 1508/0/41ign, contracts 20/0, arch 11/0) | DEVICE_OK（macOS） | macOS 已 0 errors；Windows 待单槽完成后确认 |
| P56-J02 | 全平台测试包：完善 build_all_platforms 与 package_test_bundle（含设备/正确性/性能入口与 4 类清单） | scripts/build_all_platforms.ps1; scripts/package_test_bundle.ps1; scripts/package_test_bundle.sh | DryRun EXIT=0 (build_all_platforms.ps1 & package_test_bundle.ps1) | UNVERIFIED（需真实二进制打包） | 非 Windows 宿主目标需在对应平台构建打包 |
| P56-J03 | Performance Contracts 接线：aurora-performance-contracts 接入 engine/portrait/app | Cargo.toml; crates/engine/Cargo.toml; crates/app/Cargo.toml; crates/perf-contracts/src/lib.rs; crates/portrait/src/autotune.rs | macOS ARM64 & Windows COMPILED + SYNTHETIC_OK (contracts 20 passed, 1 doctest passed) | DEVICE_OK（跨平台契约一致性验证通过） | 无 |
| P56-J04 | Dot 接口适配：提供 Capabilities/Workload/CandidateRegistry/ParamRange/Strict/Receipt/Budget/Policy（不重复造 AutoTune） | crates/perf-contracts/src/lib.rs; crates/portrait/src/autotune.rs | macOS ARM64 & Windows COMPILED + SYNTHETIC_OK (contracts 20/0 + autotune 单测全过) | UNVERIFIED | 等待 Dot AutoTune 消费集成 |
| P56-J05 | 硬件性能登记：Hardware Registry、报告脱敏、默认关闭远程上报、schema_version:1 上传信封对齐 | crates/engine/src/perf_report.rs; crates/app/src/ui/prefs.rs | macOS ARM64 COMPILED + SYNTHETIC_OK (app prefs 单测 9/9 通过); Windows Windows MSVC COMPILED (workspace --all-targets 0 errors) + SYNTHETIC_OK (portrait 1508/0/41ign, contracts 20/0, arch 11/0) | UNVERIFIED（需真实联调） | 真实服务端上传需显式用户同意与网络端点 |
| P56-J06 | 全局验收与最终台账：更新 MASTER-COMPLETION-LEDGER.{md,json} 与 Phase 5-6 交付包 | docs/architecture/MASTER-COMPLETION-LEDGER.md; docs/architecture/MASTER-COMPLETION-LEDGER.json | 脚本就绪 | N/A | 待 Windows MSVC 实测完成后定稿最终数字 |
