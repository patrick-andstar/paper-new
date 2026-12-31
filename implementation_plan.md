# DR-FoAgent Phase 1 干净分支重建实施计划（v2 精简定稿）

> **版本说明**：本版（`v2` 定稿）整合了对 `youqiwong/ForgeryVCR` 官方源码与 HuggingFace 压缩包清单的实证核查及多轮审核意见，保留了全部会真实导致崩溃、算错、OOM 或爆盘的硬核防坑项，并主动剥离了过度防御条款。

## 执行进度清单（Checklist）

**Step 0：满血锚点对账（Gate 0 已通过）**
- [x] `0A` Classic-7（4,148 张）`832×832` 缓存、`Sentinel-800`（800 张）抽样及 12,444 张 ELA/NPP/FFT 工具图生成
- [x] `0B` 满血官方 `ForgeryVCR/GRPO` 全量 Classic-7 对账（实测 `81.77%` 对齐作者 Issue #2 同环境复测 `81.80%`，Macro FPR `25.40%`）
- [x] `0C` 冻结原版 `MMFusion v1` 原生图全量 Classic-7 评测（`79.77%`，Macro FPR `13.86%`，Macro AUROC `0.8799`，`0 OOM`，与 `e012` 100% 一致）
- [x] `Gate 0` 人工审核通过，已删除 `step0_anchors/tool_maps/` 回血 `10 GB`（当前余 `65 GB`）

**Step 1：裸考摸底与 `Agent-RGB` 单轮无工具 LoRA（已完成，Gate 1 条件放行）**
- [x] 备份旧实验 `*.json` 结果表并清理 `60 GB` 旧目录 `runs/multi-agent-forgery/`（可用空间扩至 `~124 GB`）
- [x] `1-Base` Zero-Shot 单轮无工具裸考全量评测（Classic-7 `78.64%` / Non-CASIA1 `71.95%` / Macro FPR `39.20%` / AUROC `0.8599`；`Sentinel-800`: `NIST16 67.67%`, `SID-Set 83.80%`）
- [x] `1-Probe` **5 秒双分支摸底审计**（Oracle `94.38%`；`std` 尺度比 `3.18x`；`Aligned 0.5/0.5: 83.08%`, `0.3/0.7: 84.52%`），据此锁定轻量均衡配比
- [x] `1A` 拉取官方 `CASIA v2`（`7,491 / 5,123`）并构建严格域内 1:1 轻量均衡集（`CASIA2 1,000:1,000 + IMD2020 414:414`，`--min-box-side 32`，`train 2,686 / val 142`；`--verify-only` 40/40 往返核验通过）
- [x] `1B` `ms-swift` 单轮 LoRA SFT（10-step 冒烟 -> 1 epoch / 168 steps 正式训练，`lr=1.5e-5, save_steps=50, --save_only_model true`，实测峰值显存 **`23.06 GiB`**, 0 OOM）
- [x] `1C` 调用 `swift export --merge_lora true` 合并并全量评测 `step-50 / step-100 / step-168`（`lora_step50` Classic-7 `82.54%`, Non-CASIA1 `76.89%`, Macro FPR `18.14%`, AUROC `0.8617`, format `100.0%`, 判假有框率 `99.43%`；`lora_step168` `82.11%`, `SID-Set AUROC 0.9344`）
- [x] `Gate 1` **条件放行**（单分支 Macro FPR `18.14% / 25.10% / 21.96%` 未达书面 `<=15.0%`，融合后 `step50` 降至 `13.96%` 达标；同时暴露 `SID-Set` 负向截距漂移 `FNR 41.2%~44.0%` 的 P0-1 隐患。**所有 Phase 1 权重 `lora_step50/100/168` 永久保留不删**，Phase 2 新开目录做多域均衡小样本 SFT 补强后横向择优）

**Step 2：双分支四象限与普通规则基线审计（已完成，已执行双专家后验审计）**
- [x] `2A` Classic-7 逐样本对齐精确 `z_rgb` 与 `z_mmf_v1`：`lora_step50` `Raw 85.17%` / 探索性 `Aligned 85.85%`（Macro FPR `13.96%`, Oracle `93.39%`）；`lora_step168` `Aligned 86.07%`（Oracle `93.73%`），零训练规则融合均已突破原论文 Table 1 `85.05%`
- [x] `2B` 分歧样本剖析与后验逐样本纠偏：查明 `flat (m_max < 0.25)` 仅 91 张且 `82.4%` 为 `CocoGlide` 内部互搏，真正留给 Arbiter 的 **313 张（`+7.55%`）残余错题主战场中有 `80.2%`（251/313）落在强峰/弱框对比度与 `Q2-FN` 冲突**
- [x] `Gate 2` 已完成 Phase 1 后验审核与 Phase 2 `Agent-Arbiter` 双专家（Neon + Astra）融合方案定稿

**Step 3（Phase 2A）：上游 `SID-Set` 域偏置治本修复与原生缓存准备（优先前置 `3A-v2` 拉齐全 9 集大盘）**
- [x] `3A-v1` 导出零泄漏 `MagicBrush` Turn-1 `600:600`（剔除 45 张 `CocoGlide` COCO ID，统一 `500×500`），完成首轮多域 LoRA SFT（`CASIA2 1k:1k + IMD2020 414:414 + MagicBrush 600:600 = 4,028` 条，永久保留 Phase 1 `lora_step50/100/168`），暂锁 **`md_step200`**（Classic-7 单分支 `82.67%` / 融合 `Aligned 86.02%` / Macro FPR `13.98%` / Oracle `93.42%`；`SID-Set` 排序力 `AUROC` 升至 `0.9378` [最优阈值 `~89%`]，但因训练集画质低清且传统 PS 占比仍偏高，默认 `0` 线 ACC 仅 `77.00%`、FNR `41.6%`）
- [ ] `3A-v2` **上游 `Agent-RGB` 高清局部扩散多域均衡重训（当前最高优先级，从训练集治本、绝不在偏置阈值上硬挪制造跷跷板）**：新开独立目录引入 **`TGIF2_flux1dev`**（WIFS 2024/JIS 2026，FLUX.1-dev `-sp` 局部拼接子集保证背景 100% 真图、带精确 mask、剔除 CocoGlide 重叠 ID）+**本机 4090D 开源 `SDXL-Inpainting` 对独立 `1024px` 自然真图原位生成 `600–800` 张面积 `5%–25%` 精确局部重绘图**（彻底避开真假反转的 `OmniEdit` 且零接触 `OpenSDI / SID_Set`），与传统 PS（`CASIA2 + IMD2020`）按近 **`1:1`** 多域均衡配比微调，目标是 **Classic-7 单分支稳守 `>=82.0%`（融合 `>=86.0%`, FPR `<=15.0%`）的同时，把占全 9 集 `78.2%` 权重的 `SID-500` 默认 `0` 线 ACC 直接拉回 `>=84.0%`（FNR `<=22%`）**，消除 `Q4-FN` 死区
- [x] `3B-1` 改造 `run_frozen_mmfusion_v1.py` 补齐 Classic-7 全量原生 `peak_roi_xyxy` + `832×832` 无损压缩 PNG 热力图（`164 MB`，逐集 Diff `0.00%`）；完成原生 `SID-Set` 20,000 张流式原字节导出与 `NIST16` 清单构建；完成 `native_sidset_s500` 物理探针（`ACC 66.0%, AUROC 0.7554, 0 tiled`）
- [ ] `3B-2` 压测原生 `NIST16` 超大真图（12–24MP）滑窗聚合口径，并在 `3A-v2` 上游与 `4C-v2` 裁决器定版后跑完原生全量 `NIST16 (1,440)` + `SID-Set (20,000)` 双路上游缓存

**Step 4（Phase 2B）：VLM 裁决器 `Agent-Arbiter` 与全 9 集终局盲测（经 Neon+Astra 红队双盲审计修订为纯视觉 `832` 路线）**
- [x] `4A` **L0 标量对照**（纯 CPU，L2 LR + 浅层 GBDT，禁用 `file_ext`/分辨率/库名）：5-Fold `85.83%` / LODO `85.32%`，全线低于 `Aligned 86.02%`，证实纯标量不可分、必须引入多视图视觉仲裁
- [x] `4B` **L1 Zero-Shot 摸底（含 6 标量 Prompt 旧版）**：裸 `Qwen3-VL-4B-Instruct` 实测 **`832×832 × 3` 全面优于 `512×512 × 3`**（`832`: `z_arb AUROC 0.7131`, Residual `86.21% [+0.19%]`, FPR `11.49%`; `512`: `AUROC 0.7095`），但净增 `< +1.0%`
- [x] `4C-v1` **首版 L2 轻 LoRA SFT（ms-swift 8-token 模板 + 6 标量 Prompt + 视觉全冻结，负结果与红队法医复盘完成）**：`832×832 × 3` 峰值显存仅 `15.53 GiB`，Classic-7 仅 `86.26%–86.36%`（`SID-500` `78.40%`）。Neon + Astra 联合重算揭露核心真相：**全体 `D` 的 `0.7131` 被 `Aligned-RIGHT (705张)` 拉高，在真正决定涨分的 `Aligned-WRONG (307张)` 上 `L1/L2` 的 `AUC` 仅 `0.4791 / 0.4558`**；OLS 回归证实 Prompt 里的 6 个上游数字解释了 `z_arb` `55.0%` 方差（标量回声在 `307` 张错题上 `AUC=0.3188` 反向毒杀裁决），**剥离标量回声后的纯视觉残差在 `307` 张错题上真实 `AUC` 立刻跳回 `0.6412`**
- [ ] `4B-Probe` **10 分钟零训练双探针（先验证再动训练，直锁输入与底座）**：① **探针 A（去标量纯视觉 3-View）**：裸 `4B` 在 `832×832 × 3` 下彻底删掉 Prompt 中 `a, b, Conflict, m_max, area_gt05, delta` 六个数字，直测 `Aligned-WRONG (307)` 条件 AUROC 是否从 `0.4791` 跳回 `0.64+`；② **探针 B（取证底座原生裁剪）**：无标量零训练测 `ForgeryVCR/GRPO` 在原生 1:1 高清局部裁剪 `View 2 (L)` 上的真实视觉天花板
- [ ] `4C-v2` **新版纯视觉 `832×832 × 3` L2 裁决器（彻底砍掉 `512`，与 `3A-v2` 定版上游联动）**：① 若探针 A 过关，锁定**纯 3 图无上游标量输入**切断数字捷径；② **重造高信噪比大训练集并彻底与 `3A-v2` 分家**（踢掉 `ultraedit_reg`、禁复用上游 `MagicBrush / TGIF2`；训练池用 `gokaygokay/object_removal` + `COCO_Inpaint` [剔除 CocoGlide/TGIF2 重叠 ID] + 严洗后 `lorenzo_splicing` 纯拼接，**完整留出 `AutoSplice` 作为独立 LOSO 跨源验证集**；用真实分歧主干 [sample_weight 均衡] + 上游难例扩充至 **`2,500–4,000` 条**）；③ 原生 PyTorch 单步训练且**训练-推理公式 100% 同构**（`Direct-only BCE` 基线 + 去常数漂移同构联合损失 `BCE(z_arb, y) + λ * m_dis * BCE(z_sum + γ * z_arb, y)`，非分歧 Hard Cases 强制 `m_dis=0` 不进残差项）；④ **全程直上 `832×832 × 3`**（仅先跑 10 步显存冒烟），跑 1–2 档稳健视觉解冻（`LLM LoRA + Aligner + ViT 顶层 2 层`），监控面板强制盯死**跨源验证集 `Aligned-WRONG` 条件 AUROC 与净翻转数**
- [ ] `Gate 3` 锁定经 `3A-v2` 补强拉齐 `SID-Set` 零点的唯一上游权重、定版 `832` 纯视觉 `L2-v2` 裁决器与无标签 `std` 标尺后，一次性盲测全 9 集（25,588 张），主表透明汇报 Classic-7、全 9 集与严格未见 20,640 张子集，并补跑 `Raw / Classic-7 / Full-9` `std` 敏感度与去标量/视图消融表

---

### v1 -> v2 核心修订对照

| 级别 | 修复项 | v1 隐患 | v2 定稿改法 |
| :--- | :--- | :--- | :--- |
| **P0-1** | `CASIA v2` 计数、域内平衡与域间占比控制 | 误写 `casia2_au.zip` 为 `5,123` 张；用老域 `CASIA2_au` 补现代域 `IMD2020_tp` 会诱发现代域 83% 假图捷径；全量 `CASIA2 (10,246)` 配 `IMD2020 (828)` 存在 `12.4:1` 老域体量压倒现代域、把 `GRPO` 底座洗回老域的风险 | 按实测校验 `7,491` 真 / `5,123` 假；**域内严格 1:1 且严控域间占比**：先跑 `1-Base` 全量 + 5 秒四象限摸底看牌，再决定训练集配比（若底座辨别力已强，将 `CASIA2` 下采样如 `1,000:1,000` 配 `IMD2020 414:414` 做轻量格式对齐；若陌生域偏弱，直接用 `--fr_dir` 混入现代域 `FantasticReality` 补平）；按数据集 × 真假分层随机切 5% `val`（不做 SHA-256 去重） |
| **P0-2** | Step 2 标尺对齐的规则基线与分歧切片 | GRPO 后 RGB 分支 logits 极度过自信（`p_rgb≈0.0001/0.9999`），与温和的 `MMFusion v1` 直接做 `Score Avg / Max-Confidence` 会导致物理分支被一票否决、规则基线失效；Classic-7 传统 PS 占 75% 易掩盖物理分支在 Diffusion 假图上的漏检盲区 | 保留三张直白报表：① 拆开 FP/FN 的默认阈值四象限与相对原论文 `85.05%` 的 Oracle 提升空间；② 无学习规则基线同步汇报**原始版（`Raw Score Avg`）**与**Logit 尺度对齐版（`Aligned Score Avg`）**（注：等权 `Score Avg / Max-Conf / Prob Sum 0.5 / Logit Sum 0.5` 二分类数学恒等，论文消融表只保留 1 行核心对齐代表 + 1 行 Raw 对照；全程采用无标签 `std` 尺度对齐，Phase 2 附 `Raw / Classic-7 / Full-9` 敏感度对照）；③ 分歧解剖在按数据集 + 纯视觉/空间对比特征基础上，单独输出 `CocoGlide` 切片并按**残余错题主战场（强峰/弱框对比度 + `Q2-FN`）**归因，**明文禁用 `file_ext` 与绝对分辨率** |
| **P0-3** | Step 0A 工具图口径与 Step 0B 温度 | 默认 `temperature=0.0` 偏离官方多轮轨迹；缓存口径与官方 HF 包存在潜在像素漂移 | 实际 `build_eval_manifests.py` 执行 `Image.resize((832, 832), LANCZOS)` 并**统一存盘为 `.png`**（实测与官方 HF 832x 缓存包及工具图逐像素 `mean_abs_diff = 0.0000`）；Step 0B 按官方原版 **`temperature=1.0, seed=42`** 跑通全量对账，实测 `81.77%` 精准对齐作者 Issue #2 同环境复测 `81.80%` |
| **P0-4** | `z_rgb` 精确对数几率提取 | 依赖 `vLLM` `top_logprobs=20`，高置信样本对立词必掉出 Top-20 导致假 fallback 与截断失真 | 采用**双阶段推理**：vLLM 单轮极速生成拿文本与 bbox + 照抄官方 `experts/inference_realtoken.py` 拼 `<answer>` 做 HF 1 步 batched prefill 取全词表 raw logits，直接算 `z_rgb = (logit_fake - logit_real).float()`（**0 fallback、0 下溢**） |
| **P0-5** | Bbox 坐标与 `MAX_PIXELS` 对齐 | 手写死 `img_size=832` 换算易截断非 832 标注；训练脚本缺 `MAX_PIXELS` 与统一尺寸预处理 | 直接沿用官方 `experts/build_qa_dataset.py` 的 `ms-swift` 原生 `<bbox>` + `objects` 协议（由框架按实际图宽高自动映射到 `[0,1000]`）；显式锁死 `MAX_PIXELS=1003520`（**绝不照抄 `sft_notool.sh` 的 `--freeze_llm true`**）；增加坐标反画与官方解析器 100% 往返校验 |
| **P0-6** | 冻结 `MMFusion v1` 大图 OOM 与统计顺序 | 低估原生大图（DSO 2048×1536 / Korus 1920×1080）显存为 `<2.5 GB`；`--limit 20` 顺序抽样全是小图 | Smoke Test 改为按**像素面积降序挑 Top-20 最大图**压测 24GB 峰值显存，核对历史 `e012` 的 `fp16`/padding 写法并设 OOM 兜底；空间统计量在**原生全分辨率热力图**算完后再下采样存 `128×128` |
| **P1-1** | Zero-Shot 裸考摸底与 Non-CASIA1 拆表 | 缺零训练单轮基线与训练前四象限摸底；硬卡 `W_ACC >= 84.5%` 易被占 41.5% 权重的 CASIA1 绑架 | Step 1 最前面先跑 **Zero-Shot 单轮无工具裸考全量 + 5 秒双分支四象限摸底**，看清底座真实短板和相对 `85.05%` 的提升空间后再决定 `1A/1B` 数据配比；Gate 1 单独拆出 **Non-CASIA1 6 集均值、Classic-6 Macro FPR、AUROC 与 ECE** |
| **P1-2** | 轻量化微调配方与基础小目标过滤 | `lr=5e-5` 配合 4–5 token 极短输出易过自信与跨域遗忘 | 降 `lr` 至 **`1.5e-5`**，加密 `save_steps=50` 并加 `--save_only_model true`（省空间、方便挑早期权重）；支持 `--min-box-side 32`（判定式 `max(w,h)<32`，默认开启，可置 0 关闭）过滤极小框假图；首跑维持干净 `1×` 不做上采样，预留 `--fr_dir` 开关 |
| **P1-3** | 重算磁盘峰值与及时清理回血 | 低估 `832x` + 3 套高频工具图体积（实占 12–20 GB 而非 4.5 GB），叠加原 69 GB 剩余空间有爆盘风险 | Step 0B 验收后已删除 `tool_maps/`（余 `65 GB`）；同步获准备份 `*.json` 后清理 60 GB 旧实验目录 `runs/multi-agent-forgery/`，可用空间扩至 **`~125 GB`**，彻底消除磁盘压力 |
| **P1-4** | `NIST16 / SID-Set` 轻量哨兵温度计 | Phase 1 完全移出后两集，缺失现代 AIGC 与多操作域视野 | 增设固定种子 **`Sentinel-800`**（`NIST16 150真+150假` + `SID-Set 250真+250假`），**跳过 Step 0A/0B 工具链**。因抽自 HF `832×832 PNG` 压缩图，Phase 1 **专职盯 `Agent-RGB` 防现代 AIGC 遗忘**，不混入 Step 2 物理分支互补结论；Phase 2 补齐原生全 9 集（25,588 张） |

---

## Goal Description

前期实验（`E007`–`E023`）因叠加引入 `OpenSDI-4` 导致严重的跨域跷跷板，且在 `Agent-RGB` 上误用了假报错/有损 JPEG 缓存、在 `Agent-Phys` 上对 `MMFusion` 过度微调导致非 JPEG 域真图误报爆炸（Columbia FPR `53.55%`）、在 `Agent-Arbiter` 上塞入 90% 人造反事实数据导致 Raw FPR 飙至 `64.65%~87%`，最终在 Classic-7 基准上未能超过原版 ForgeryVCR（`85.05%`）。

本计划在服务器新建完全隔离的干净目录 `/root/autodl-tmp/dr_foagent_clean/`，**零继承旧实验权重、旧缓存与过度清洗脚本**，在 Phase 1 严格聚焦以下目标：

1. **评测范围与学术边界声明**：
   - **主评估基准（Classic-7，共 `4,148` 张，只读引用原图）**：严格对齐 ForgeryVCR 论文（arXiv:2602.14098）中这 7 个集的官方样本量：`CASIA1 1,720`（800 真 / 920 假）、`Coverage 200`（100 真 / 100 假）、`CocoGlide 1,024`（512 真 / 512 假）、`Columbia 363`（183 真 / 180 假）、`DSO 200`（100 真 / 100 假）、`Korus 440`（220 真 / 220 假）、`In-the-Wild 201`（0 真 / 201 假）。双标尺锚点：**终局论文超越目标**为原论文 Table 1（已下架 `vLLM 0.12.1.dev`）加权 ACC **`85.05%`**（Non-CASIA1 加权约 **`80.27%`**）；**同环境零 bug 复现校验线**为官方 GitHub Issue #2（`vllm==0.23.0`）加权 ACC **`81.80%`**（本机 Step 0B 实测 **`81.77%`**，Classic-6 Macro FPR **`25.40%`**，Non-CASIA1 `W_ACC 75.58%`）。
   - **轻量哨兵温度计（`Sentinel-800`，共 `800` 张）**：从 ForgeryVCR 完整 9 集余下的两个大集按固定 `seed=42` 分层抽样——`NIST16` `300` 张（150 真 + 150 假）+ `SID-Set` `500` 张（250 真 + 250 假）。因抽自 HF 官方 `832×832 PNG` 重采样包，Phase 1 **专职监控 `Agent-RGB`（1-Base / 1C）是否遗忘现代 AIGC / 多操作域**（每次 1–2 分钟），不用于评估吃未缩放原图的物理分支 `MMFusion` 互补上限（Phase 1 物理分支的 Diffusion 域风险统一由 100% 原生图 `CocoGlide` 专项切片提前暴露）。
   - **学术范围边界**：Phase 1 所有结论聚焦于 **Classic-7 图像级检测（ACC / Class_F1 / FPR / AUROC / ECE）+ Sentinel-800 诊断参考**；完整 `NIST16`（1,440 张）与 `SID-Set`（20,000 张，占全 9 集 `78.2%` 权重）在 Phase 2 统一补齐作为最终全 9 集（`25,588` 张）大考。
2. **上游双分支干净重建**：
   - **`Agent-RGB`**：以官方 `ForgeryVCR/GRPO` 权重为起点，先跑 **Zero-Shot 单轮无工具裸考全量 + 5 秒四象限摸底**，看清底座真实短板和双分支提升空间后，再用**域内 1:1 且控老域占比**的均衡训练集（预留 `--fr_dir` 现代域开关）做**单轮无工具极简轻量化 LoRA SFT**（无长文本 CoT，无假报错，沿用官方 `build_qa_dataset.py` 坐标协议与 `MAX_PIXELS=1003520`），并以「vLLM 单轮生成 + HF `<answer>` 单步 prefill」提取 **0 fallback 精确 `z_rgb`**。
   - **`Agent-Phys`**：直接冻结官方预训练原版 **`MMFusion v1`**（`early_fusion_detection.pth`，零微调），严格输入 100% 未缩放原始图像（`.tif/.jpg/.png`），先用 Top-20 最大分辨率图压测峰值显存并对齐历史 `e012` 精度。
3. **三步硬审核闸门（Human-in-the-Loop Gates）**：拆分为 `Step 0 -> Step 1 -> Step 2`，**每一步跑完必须停机交付结构化对账表，经人工审核通过才允许进入下一步**。
4. **明确暂缓项（Phase 1 不触碰）**：`PixFuse` 像素级定位、`Agent-Arbiter` 正式训练与架构定案（待 Step 2 四象限与分歧诊断出炉后共同拍板）、全量 `NIST16 (1,440) / SID-Set (20,000)` 评测、跨模型工具幻觉扩展实验。

---

## Resource Budget & Safety Guardrails

> [!IMPORTANT]
> **硬件、真实磁盘峰值与耗时预算（单卡 RTX 4090D 24GB，Step 0 已完余 `65 GB`，清旧目录后 `~125 GB`）**
> - **Step 0（满血锚点对账，已完成并验收）**：
>   - `0A` Classic-7 `832×832` 缓存（`3.3 GB`）+ `Sentinel-800`（`537 MB`）+ 12,444 张工具图（`10 GB`）；
>   - `0B` 满血官方 `ForgeryVCR/GRPO` 全量 Classic-7 实测 **`81.77%`**（对齐作者 Issue #2 同环境 `vllm==0.23.0` 复测 **`81.80%`**，差 `-0.03%`），**验收后已删除 `tool_maps/` 回血 `10 GB`**；
>   - `0C` 冻结官方 `MMFusion v1` 原生分辨率全量 Classic-7 实测 **`79.77%`**（Macro FPR **`13.86%`**, Macro AUROC **`0.8799`**, `0 OOM`，与历史 `e012` 100.00% 一致）。
> - **Step 1 前磁盘清理（已获用户批准）**：先备份 `/root/autodl-tmp/runs/multi-agent-forgery/` 内的轻量 `*.json` 结果表，随后删除该 `60 GB` 旧实验废权重目录，可用磁盘从 **`65 GB` 扩充至 `~125 GB`**。
> - **Step 1（Zero-Shot 裸考摸底 + `Agent-RGB` 单轮无工具 LoRA）**：
>   - `1-Base` Zero-Shot 单轮无工具裸考 Classic-7 + Sentinel-800（vLLM 生成 + HF 单步 prefill）：显存 `~20 GB`，耗时 `8–10 分钟`；
>   - `1-Probe` 用 `1-Base` 与已有 `Step 0C MMFusion v1` 跑 5 秒四象限摸底（纯 CPU，检验 Oracle 相对 `85.05%` 提升空间 + 校准对齐基线 + `CocoGlide` 切片），据此拍板 `1A/1B` 训练集配比；
>   - `1A` 从 `hf-mirror.com` 下载 `CASIA v2`（`casia2_au.zip` 5.38 GiB + `casia2_tp.zip` 4.02 GiB），解压校验后立即删除 zip，净占磁盘 `~10.5 GB`（按需补 `--fr_dir`）；
>   - `1B` `ms-swift` 单轮 LoRA SFT（1 epoch，轻量均衡集 ~2,800 条实测耗时 `17m38s`，`bf16 + gradient_checkpointing + --save_only_model true`，`save_steps=50`）：**实测单图 `bs=2` 峰值显存达 `23.06 GiB`**（距 24GB 上限仅余 ~1.4 GiB；Phase 2 多图 `Agent-Arbiter` 训练必须锁定 `bs=1, grad_accum=16`）；
>   - `1C` 串行合并 LoRA（`swift export --merge_lora true`，每个 `~8.5 GB`，测完非优步数可清）+ vLLM 单轮生成 + HF 单步 prefill 精确 `z_rgb`：单次评测约 `8–10 分钟`。
> - **Step 2（双分支四象限与普通规则基线审计）**：纯 CPU 统计分析，耗时 `< 5 秒`，显存 `0 GB`。

> [!WARNING]
> **四项已锁定的核心技术设定（零歧义执行基准）**
> 1. **Step 0A 工具图与 Step 0B 锚点协议**：Step 0A 实测将 `832×832` 缓存**统一存为 `.png`**（经核验与 HF 官方 `datasets/test/832x` 及工具图逐像素 `mean_abs_diff = 0.0000`）；Step 0B 严格沿用官方 **`temperature=1.0, seed=42`** 跑通同环境对账（`81.77%` vs 官方 Issue #2 `81.80%`）。
> 2. **Step 1 数据配比铁律（先摸底看牌、各源域内严格 1:1、严控老域占比）**：严禁用任何数据源 A 的真图跨源补齐数据源 B 的假图（包括 `CASIA2_au` 补 `IMD2020_tp`，以及 `FR_au` 跨源补 `IMD2020_tp`），**同时严禁拿全量老域 `CASIA2 (10,246)` 配 `IMD2020 (828)` 形成 `12.4:1` 冲刷 `GRPO` 底座**。Phase 1 实跑轻量配比（`CASIA2 1k:1k + IMD2020 414:414`）暴露纯传统 PS 域 SFT 引发 `SID-Set` 负向截距漂移（`FNR 41.2%~44.0%`）；Phase 2 补强采取**多域均衡小样本 SFT**（保留全部既有 `lora_step50/100/168` 权重不删，新开目录混入小比例严格域内 1:1 零泄漏公开 AIGC 样本），修复 `build_sft_jsonl.py` 中 `--fr-dir` 跨源补齐 bug 使每个数据源内部严格 1:1。
> 3. **Step 1 训练配方（对照官方 `sft_notool.sh` 的照抄区 vs 禁抄区）**：
>    - **照抄**：`MAX_PIXELS=1003520`、`--system 'You are a helpful assistant in natural image tampering detection.'`、`experts/build_qa_dataset.py` 的 `<bbox>` + `objects` 原生坐标协议；
>    - **禁止照抄**：绝不照抄 `sft_notool.sh`（给裸底座训专家用）的 `--freeze_llm true / lr=1e-4 / epochs=10`！本任务起点为 `ForgeryVCR/GRPO`，锁定 **`--freeze_vit true --freeze_aligner true --freeze_llm false`**、`lora_rank=16, lora_alpha=32, target_modules=all-linear`、`lr=1.5e-5`、`adam_beta1=0.9, adam_beta2=0.95, weight_decay=0.1`、`num_train_epochs=1`、`eval_steps=100, save_steps=50, --save_only_model true`。
> 4. **Step 2 标尺对齐、残余主战场与特征禁用红线**：
>    - **标尺与消融去重**：因等权 `Score Avg / Max-Confidence / Prob Sum (0.5) / Logit Sum (0.5)` 二分类数学恒等，论文消融表只保留 `Aligned Score Avg (0.5/0.5)` + `Raw Score Avg (0.5/0.5)` 对照；全程采用无标签 `std` 尺度对齐（不另造外部校准集 `C`），Phase 2 附 `Raw / Classic-7 / Full-9` 敏感度对照证明标尺稳健；
>    - **真实残余错题归因（修正旧平图叙事）**：Step 2 逐样本实证 `flat (m_max < 0.25)` 仅 91 张（82.4% 为 `CocoGlide` 内部互搏）；真正留给 Arbiter 的 **313 张（`+7.55%`）残余错题中 80.2% 落在强峰/弱框对比度与 `Q2-FN` 冲突**（`Trad6_Q2_FP 81`、`CocoGlide_Q2_FP 62`、`Trad6_Q2_FN 61`、`CocoGlide_Q3_FN 47`），Arbiter 触发必须覆盖全部真实分歧（含 `m_max >= 0.75` 强峰冲突）；
>    - **严格禁用泄漏特征**：`Columbia`（`.jpg=100%假, .tif=100%真`）与 `SID-Set`（`.png=100%假, .jpg=100%真`）存在 180° 反向后缀-标签绑定，**明文禁止 `file_ext / is_jpeg`、绝对分辨率与 `dataset_name` 输入 `Agent-Arbiter`**。

> [!CAUTION]
> **绝对只读红线**：原有 `/root/autodl-tmp/ForgeryVCR/`、`/root/autodl-tmp/native_9bench/`、`/root/autodl-tmp/phys_train/`、`/root/autodl-tmp/mmfusion_expert/` **全程严格只读，零修改、零覆盖**；所有新建脚本、下载数据、缓存、权重与日志仅写入 `/root/autodl-tmp/dr_foagent_clean/`。若清理历史实验目录（`e007`–`E023`），必须先确认保留全部 `*.json` / 评测汇总表后再删大体积中间缓存/废权重。

---

## Architecture & Dataflow

```mermaid
flowchart TD
    RAW["只读原生数据源<br/>Classic-7 (4,148张) + Sentinel-800 (800张)<br/>+ IMD2020 + HF CASIA v2 (+ 可选 FR 开关)"] --> S0["Step 0: 满血锚点对账<br/>step0_anchors/"]

    subgraph S0_BOX ["Step 0 (Gate 0: 人类审核)"]
        S0A["0A: 对齐官方 832x 缓存<br/>+ 仅对 Classic-7 预生成 ELA/NPP/FFT"] --> S0B["0B: 满血官方 ForgeryVCR/GRPO<br/>(Classic-7, T=1.0, seed=42, 完整 4 工具)<br/>验完即删工具图回血 12-20GB"]
        RAW --> S0C["0C: 冻结官方 MMFusion v1<br/>(Classic-7 + Sentinel-800 未缩放原图<br/>Top-20 最大图先压测, 原图分辨率算统计量)"]
    end

    S0B --> G0{"Gate 0 已通过:<br/>官方 Classic-7 81.77% (对齐复测 81.80%)<br/>MMFusion v1 79.77% 对齐 e012 且 0 OOM"}
    S0C --> G0

    G0 -- "已删工具图 + 清 60GB 旧权重" --> S1["Step 1: 裸考摸底 + Agent-RGB 单轮 LoRA<br/>step1_agent_rgb/"]

    subgraph S1_BOX ["Step 1 (先摸底看牌 -> Gate 1 门控)"]
        S1BASE["1-Base: Zero-Shot 单轮无工具裸考<br/>(Classic-7 + Sentinel-800<br/>vLLM stop=</answer> + HF 单步精确 z_rgb)"] --> S1PROBE["1-Probe: 5 秒双分支摸底<br/>(1-Base vs MMFusion v1 四象限<br/>验 Oracle 相对 85.05% 提升空间 + CocoGlide 切片)"]
        S1PROBE --> S1A["1A: 按摸底定均衡配比 (严控老域占比)<br/>域内 1:1 (下采样 CASIA2 或补 FR)<br/>分层随机切 5% val + 原生 bbox+objects 协议"]
        S1A --> S1B["1B: ms-swift LoRA SFT<br/>MAX_PIXELS=1003520, freeze_vit/aligner=true<br/>lr=1.5e-5, save_steps=50, save_only_model<br/>对比早期/中期/末期 ckpt 泛化表现"]
        S1B --> S1C["1C: swift export 合并 + 双阶段评测<br/>(Classic-7 + Sentinel-800)<br/>vLLM 出框 + HF 精确 z_rgb 主判"]
    end

    S1C --> G1{"Gate 1 审核 (拆 CASIA1 vs Non-CASIA1):<br/>优于 1-Base 与官方实测 75.58%, AUROC/FNR 不塌<br/>Classic-6 Macro FPR <= 15.0% (官方 25.4%)<br/>format >= 99.5%, 假图有框率正常, fallback=0%<br/>Sentinel-800 (仅盯 RGB) 无崩塌"}

    G1 -- "审核通过" --> S2["Step 2: 双分支四象限与标尺对齐基线审计<br/>step2_synergy_audit/"]

    subgraph S2_BOX ["Step 2 (Gate 2: 裁决设计会诊)"]
        S2A["逐样本对齐精确 z_rgb 与 z_phys<br/>拆 FP/FN 四象限 + Oracle vs 85.05% 提升空间<br/>+ 原始/Logit 尺度对齐规则基线 (Score Avg / Max-Conf)"] --> S2B["分歧样本双视角剖析 + CocoGlide 专项切片<br/>(传统真图 Q2-FP vs Diffusion 假图 Q3-FN 对照)<br/>进入 VLM Agent-Arbiter 联合设计"]
    end
```

---

## Proposed Changes

所有新文件统一创建在干净分支根目录 `/root/autodl-tmp/dr_foagent_clean/` 下：

```text
/root/autodl-tmp/dr_foagent_clean/
├── common/
│   ├── metrics_and_io.py             # 统一指标（Classic-7 / Non-CASIA1 / Classic-6 / Sentinel-800）
│   └── extract_exact_z_rgb.py        # 照抄官方 inference_realtoken.py：拼 <answer> 单步 prefill 取 0-fallback raw logits
├── step0_anchors/
│   ├── build_eval_manifests.py       # 扫描 Classic-7 (4,148) + Sentinel-800 (800) + 对齐官方 832x 缓存
│   ├── gen_official_toolmaps.py      # 复用官方 tools API 仅对 Classic-7 生成 ELA/NPP/FFT（Gate 0 后清理）
│   ├── run_official_forgeryvcr.py    # 满血官方 ForgeryVCR/GRPO 多轮推理（Classic-7, T=1.0, seed=42）
│   └── run_frozen_mmfusion_v1.py     # 冻结原版 MMFusion v1 原生图推理（Top-20 最大图压测 + 原分辨率统计量）
├── step1_agent_rgb/
│   ├── download_casia2_official.sh   # hf-mirror 拉取官方 CASIA v2（按 7,491 真 / 5,123 假核验）并删 zip
│   ├── build_sft_jsonl.py            # 分层切 5% val + 域内 1:1/控老域占比 (--casia2-per-class / --fr_dir) + 官方 <bbox>+objects 协议
│   ├── train_agent_rgb_lora.sh       # ms-swift LoRA SFT（MAX_PIXELS=1003520, lr=1.5e-5, save_steps=50, save_only_model）+ swift export 合并
│   └── eval_agent_rgb_singleturn.py  # 通用单轮无工具评测（复用于 1-Base 裸考与 1C 微调后：vLLM stop=</answer> + exact z_rgb）
└── step2_synergy_audit/
    └── audit_dual_branch_quadrants.py # 复用于 1-Probe 摸底与 Step 2：四象限/Oracle vs 85.05% + 原始/Logit 对齐规则基线 + CocoGlide 切片
```

---

### Component 1: Common Foundation (`common/`)

#### [NEW] [metrics_and_io.py](file:///root/autodl-tmp/dr_foagent_clean/common/metrics_and_io.py)
- 钉死评测口径与正类定义（**正类统一为 `fake = 1`，负类为 `real = 0`**）：
  - `CLASSIC7 = ["casia1", "coverage", "cocoglide", "columbia", "dso", "korus", "in_the_wild"]`（共 `4,148` 张）；
  - `NON_CASIA1_6 = ["coverage", "cocoglide", "columbia", "dso", "korus", "in_the_wild"]`（共 `2,428` 张，防 CASIA1 单集 41.5% 权重掩盖陌生集掉点）；
  - `CLASSIC6_BAL = ["casia1", "coverage", "cocoglide", "columbia", "dso", "korus"]`（前 6 个含真图的平衡集，排除全假图的 `in_the_wild`，专用于 **`Classic-6 Macro FPR`**）；
  - `SENTINEL800 = ["nist16_s300", "sid_set_s500"]`（`800` 张哨兵集，独立制表，不混入 Classic-7 均值）。
- 统一指标计算 `compute_image_metrics(gts, logits, preds=None)`：
  - 逐集输出 `TP / FP / TN / FN`、`ACC`、`Class_F1`、`FPR`、`AUROC`、`ECE`；
  - 汇总输出按样本加权的 `Classic-7 W_ACC / W_F1`、`Non-CASIA1 6 集 W_ACC & Macro ACC`、`Classic-6 Macro FPR & Macro AUROC`。
- 复用官方 `parse_model_response_strict` 做格式解析，记录 `format_valid_rate` 与 `tool_call_leak`。

#### [NEW] [extract_exact_z_rgb.py](file:///root/autodl-tmp/dr_foagent_clean/common/extract_exact_z_rgb.py)
- 直接参考官方 `experts/inference_realtoken.py`（L102–L115），彻底消除 `vLLM` `top_logprobs=20` 的高置信截断与假 fallback 陷阱：
  - 对单轮 prompt 拼接 `text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True) + "<answer>"`；
  - 使用 HuggingFace `AutoModelForVision2Seq`（`bf16`, `torch.inference_mode()`）执行**单步 batched prefill 前向**（不自回归生成，4,148 张图约 `2–3 分钟`），读取末尾位置全词表 raw logits `logits[:, -1, :]`；
  - **直接用 raw logit 差避免 `bf16` softmax 下溢**：
    ```python
    z_rgb = (logits[:, fake_id].float() - logits[:, real_id].float()).item()
    p_rgb = torch.sigmoid(torch.tensor(z_rgb)).item()
    ```
  - 逐样本保存 `z_rgb_exact`, `p_rgb_exact`, `logit_fake`, `logit_real`, `top1_is_real_or_fake`（实现 **0% fallback**，同时确认模型在 `<answer>` 后紧跟 `real`/`fake`）。

---

### Component 2: Step 0 — 满血锚点对账 (`step0_anchors/`)

#### [NEW] [build_eval_manifests.py](file:///root/autodl-tmp/dr_foagent_clean/step0_anchors/build_eval_manifests.py)
- 只读扫描 `/root/autodl-tmp/native_9bench/`，严格核验样本量并生成两份独立清单：
  1. `classic7_manifest.json`（严格 `4,148` 张：`casia1 1720`, `coverage 200`, `cocoglide 1024`, `columbia 363`, `dso 200`, `korus 440`, `in_the_wild 201`）；
  2. `sentinel800_manifest.json`（固定 `seed=42` 分层抽样：`NIST16 150 真 + 150 假 = 300`、`SID-Set 250 真 + 250 假 = 500`，共 `800` 张，永久锁定样本 ID 供 Step 0C / 1-Base / 1C 纵向对照）。
- **实际 `832×832` 预处理口径**：
  - `build_eval_manifests.py` 对 Classic-7 原图执行 `Image.resize((832, 832), LANCZOS)` 并**统一存为 `.png`**（经与 HF 官方 `datasets/test/832x` 缓存包逐像素校验 `mean_abs_diff = 0.0000`）；
  - 生成的 `img_832_path` 同时在 manifest 中保留 `native_path`（未缩放原图路径）、`orig_w`, `orig_h`, `pixel_area`, `file_ext`, `gt_fake`（注：`file_ext` 与绝对分辨率仅用于只读审计与数据核验，**严禁传入 `Agent-Arbiter`**）。

#### [NEW] [gen_official_toolmaps.py](file:///root/autodl-tmp/dr_foagent_clean/step0_anchors/gen_official_toolmaps.py)
- 临时启动 `/root/autodl-tmp/ForgeryVCR/tools/start.sh`（端口 5000），按官方 `data/prepare/generate_tool_maps.py` **仅对 `classic7_manifest.json`（4,148 张）** 的 `img_832_path` 批量生成 `ELA / NPP / FFT` 工具图并写入 `step0_anchors/tool_maps/`；
- 生成完成后**立即关闭全部工具服务进程并清空显存**。
- **磁盘回血机制**：附带 `--cleanup-after-gate0` 选项，待 Step 0B 验收通过后一键删除 `step0_anchors/tool_maps/` 释放 `12–20 GB`（仅保留轻量 JSON 指标与推理轨迹）。

#### [NEW] [run_official_forgeryvcr.py](file:///root/autodl-tmp/dr_foagent_clean/step0_anchors/run_official_forgeryvcr.py)
- 严格复刻 `/root/autodl-tmp/ForgeryVCR/eval/inference.py` 的官方完整多轮协议（仅跑 Classic-7）：
  - 加载 `/root/autodl-tmp/ForgeryVCR/weights/ForgeryVCR/GRPO`；
  - 保留官方完整 4 工具 schema（`ELA`, `NPP`, `FFT`, `zoom_in`）与 `agent_templates['hermes']()`；
  - 保留 `max_tokens=3072`、`max_model_len=8192`、`limit_mm_per_prompt={"image": 5}`、`gpu_memory_utilization=0.85`、`temperature=1.0, seed=42`；
  - 逐样本保存完整多轮输出、工具调用统计与官方 `parse_model_response_strict` 解析结果；输出 `official_forgeryvcr_classic7.json` 并与原论文 Table 1 逐集对账。

#### [NEW] [run_frozen_mmfusion_v1.py](file:///root/autodl-tmp/dr_foagent_clean/step0_anchors/run_frozen_mmfusion_v1.py)
- 独占 GPU 加载冻结官方原版 `/root/autodl-tmp/mmfusion_expert/ckpt/early_fusion_detection.pth`（零修改、零微调）。
- **执行前对齐与防 OOM 机制**：
  - 核查 `/root/autodl-tmp/e012_9bench/` 历史脚本的 `dtype`（`fp16/autocast` vs `fp32`）与 padding 逻辑并 100% 复刻；
  - **Top-20 最大图烟雾压测（`--smoke-largest 20`）**：按 `orig_w * orig_h` 降序抽取分辨率最大的 20 张原图压测峰值显存与单图耗时；若超 `2200×1600 (3.52 MP)` 启用确定性 `1024×1024` 滑窗兜底并标记 `tiled_flag`（**Phase 2 必查红线**：原生 `NIST16` 含大量 12–24MP 超高清真图，跑全量前必须专测超大真图 `tile_dets` 分布，严防 `max(tile_dets)` 多重极值偏置拉爆真图 FPR）；
- **空间统计量计算顺序（严防下采样抹平小峰值）**：
  - 在**原生全分辨率预测概率图**上先计算图像级 `z_mmf_v1`、`p_mmf_v1 = sigmoid(z_mmf_v1)` 及空间特征（`m_max`, `m_p95`, `area_gt05`, `peak_to_noise`），**计算完毕后再下采样保存 `128×128 uint8` 压缩热力图**（供 Step 2 计算 RGB 框与物理热力图空间重合度）；
  - 输出 `frozen_mmfusion_v1_classic7.json`（并与历史 `e012_phys_summary.json` 做数值一致性核验）与 `frozen_mmfusion_v1_sentinel800.json`。

---

### Component 3: Step 1 — 裸考基线与 `Agent-RGB` 单轮无工具 LoRA (`step1_agent_rgb/`)

#### [NEW] [eval_agent_rgb_singleturn.py](file:///root/autodl-tmp/dr_foagent_clean/step1_agent_rgb/eval_agent_rgb_singleturn.py)
- 统一复用于 **Step 1-Base（Zero-Shot 单轮无工具裸考 `ForgeryVCR/GRPO`）** 与 **Step 1C（微调合并后的 `merged_agent_rgb` 评测）**，保证前后 100% 同口径对比：
  - 使用单轮无工具固定 System Prompt（对齐官方 `sft_notool.sh`：`"You are a helpful assistant in natural image tampering detection."`）与单轮 User Prompt（固定官方 `experts/build_qa_dataset.py` 的 `notool` 模板，**全程不注入任何工具 schema**）；
  - **阶段 1（vLLM 极速生成，6–8 分钟）**：`temperature=0.0, max_tokens=256, stop=["</answer>"]`（配 `include_stop_str_in_output=True`，根除实测在 `in_the_wild` 出现的 Greedy 死循环复读），拿到完整输出文本、`pred_fake`、`pred_boxes`、`format_valid`、`tool_call_leak`，并统计**模型判假样本（`n_pred_fake`）有效有框率（`valid_box_rate_on_pred_fake`，非全部 GT 假图分母）与满屏废框率（面积 `>= 0.95`）**防止 LoRA 把画框能力训偏；
  - **阶段 2（HF 单步 prefill，2–3 分钟）**：调用 `common/extract_exact_z_rgb.py` 拼 `<answer>` 前向一次拿全词表精确 `z_rgb_exact`（**0 fallback**）；
  - **主判与幽灵框清理口径**：分类主判与连续分数锁定为与训练同源的 HF `transformers 4.57.6` 精确 `z_rgb_exact > 0`，`vLLM` 负责假图定位 bbox；**当 `hf_pred_fake == False` 时强制清空下游 `pred_boxes / has_valid_box` 根除双引擎临界翻转产生的幽灵框**，对极少数 `hf_pred_fake == True` 但无框样本显式标记兜底；
  - 同步评测 Classic-7（4,148 张）与 Sentinel-800（800 张），自动生成三方对照表（官方满血多轮 vs Zero-Shot 单轮裸考 vs LoRA 微调单轮），明确拆分 **CASIA1** 与 **Non-CASIA1 6 集均值**。
  - **摸底联动**：`1-Base` 全量跑完后，直接把输出喂给 `step2_synergy_audit/audit_dual_branch_quadrants.py` 跑一次 5 秒摸底审计，先看清双分支相对原论文 `85.05%` 的理论提升空间与 `1-Base` 真实短板，再进入 `1A/1B`。

#### [NEW] [download_casia2_official.sh](file:///root/autodl-tmp/dr_foagent_clean/step1_agent_rgb/download_casia2_official.sh)
- 通过国内加速镜像下载官方预处理 `832x` 版 `CASIA v2`：
  ```bash
  export HF_ENDPOINT=https://hf-mirror.com
  export HF_HOME=/root/autodl-tmp/hf-cache
  /root/autodl-tmp/envs/forgeryvcr/bin/huggingface-cli download \
      --repo-type dataset ForgeryVCR-Team/ForgeryVCR \
      datasets/train/sft/casia2_au.zip datasets/train/sft/casia2_tp.zip \
      --local-dir /root/autodl-tmp/dr_foagent_clean/step1_agent_rgb/raw_dl
  ```
- 解压至 `step1_agent_rgb/train_raw/casia2_au/` 与 `casia2_tp/`，**严格按 HF 官方包实测规模校验**：
  - `casia2_au/casia2_au.txt` 应为 **`7,491` 行真图**（非 5,123）；
  - `casia2_tp/casia2_tp.txt` 应为 **`5,123` 行假图**且 `casia2_tp.json` 路径有效、图片尺寸确为 `832×832`；
- 校验通过后**立即删除两个 `.zip` 释放 ~10 GB 空间**。

#### [NEW] [build_sft_jsonl.py](file:///root/autodl-tmp/dr_foagent_clean/step1_agent_rgb/build_sft_jsonl.py)
- 简洁直接的 5 步数据构建流水线（不做 SHA-256 去重、不搞脆弱的原图组正则分组，贴齐官方标准范式）：
  1. **输入尺寸与坐标系一致性校验**：校验 `CASIA v2` 与盘内 `IMD2020`（`/root/autodl-tmp/phys_train/raw/`）每张图的实际 `(W, H)` 与对应 JSON `bboxes` 最大坐标是否匹配；若 `IMD2020` 为原生变分辨率，离线统一生成 `832×832` 副本并按比例同步缩放 `bboxes`（仅剔除空框、越界或退化 `x1>=x2` 的损坏标注）。
  2. **可选小目标框过滤（`--min-box-side 32`，置 `0` 可关闭）**：默认剔除 `832×832` 下最大篡改框宽/高均 `< 32` 像素的极小假图，打印剔除数与占比。
  3. **域内严格 1:1 + 域间老域占比控制（支持 `--casia2-per-class` 与 `--fr_dir` 开关）**：
     - **红线**：绝不用老域 `CASIA2_au` 补齐现代域 `IMD2020_tp`，**也不盲目用全量 `CASIA2 (10,246)` 配 `IMD2020 (828)` 形成 `12.4:1`（92.5% 老域）去重洗 `GRPO` 底座**；
     - **轻量格式/边界对齐模式（若 `1-Base` 摸底辨别力已够硬）**：通过 `--casia2-per-class 1000` 将 `CASIA v2` 下采样至 `1,000 真 : 1,000 假`，配 `IMD2020 414 真 : 414 假`（总计 `2,828` 条，老域:现代域压至 `2.4:1`，轻对齐 `<answer>` 与 bbox，最大化保留原版 GRPO 泛化力）；
     - **多域均衡扩充模式（Phase 2 P0-1 修复 / 启用 `--fr_dir` 或 `--aigc_dir`）**：严格遵守**每个数据源内部各自 1:1**（绝不拿 `FR_au` 跨源补平 `IMD2020_tp`，防止出现 `IMD2020` 82.9% 假 / `FR` 35.7% 假的次级域-标签混淆），在保留既有 `lora_step50/100/168` 权重的前提下，新开目录混入小比例零测试泄漏的现代 AIGC/Diffusion 1:1 训练对以拉齐 PS 与 AIGC 零点；不做 SHA-256 去重，支持 `--min-box-side 32` 过滤极小框假图。
  4. **分层随机切分 5% 验证集**：按 `dataset × real/fake` 分层随机切出 5% `val_sft.jsonl`（`seed=42`），其余 95% 为 `train_sft.jsonl`。
  5. **沿用官方 `experts/build_qa_dataset.py` 原生 `ms-swift` 坐标协议（零手写换算错误）**：
     ```python
     # 真图 assistant: "<answer>real</answer>"
     # 假图 assistant: f"<answer>fake, {'<bbox>' * len(bboxes)}</answer>"
     # 假图附带: "objects": {"bbox": bboxes}  # 像素坐标，与当前 832x832 输入图严格对齐
     ```
     由 `ms-swift` 模板底层自动完成 `Qwen3-VL` `[0, 1000]` 归一化与 `<|box_start|>(x1,y1),(x2,y2)<|box_end|>` 展开；脚本 `--verify-only` 模式抽样 10 张假图将框反画存盘供目检，并对模板展开后的目标串用官方 `parse_model_response_strict` 做 100% 往返验证。

#### [NEW] [train_agent_rgb_lora.sh](file:///root/autodl-tmp/dr_foagent_clean/step1_agent_rgb/train_agent_rgb_lora.sh)
- 对齐官方 `MAX_PIXELS=1003520` 与单轮 system prompt，同时**严守冻结 ViT/Aligner + 轻学习率微调 LLM**（绝不照抄 `sft_notool.sh` 的 `--freeze_llm true`）：
  ```bash
  export MAX_PIXELS=1003520
  /root/autodl-tmp/envs/forgeryvcr/bin/python \
    /root/autodl-tmp/ForgeryVCR/ms-swift/swift/cli/sft.py \
    --model /root/autodl-tmp/ForgeryVCR/weights/ForgeryVCR/GRPO \
    --model_type qwen3_vl \
    --train_type lora \
    --dataset /root/autodl-tmp/dr_foagent_clean/step1_agent_rgb/sft_data/train_sft.jsonl \
    --val_dataset /root/autodl-tmp/dr_foagent_clean/step1_agent_rgb/sft_data/val_sft.jsonl \
    --system 'You are a helpful assistant in natural image tampering detection.' \
    --torch_dtype bfloat16 \
    --attn_impl sdpa \
    --num_train_epochs 1 \
    --per_device_train_batch_size 2 \
    --per_device_eval_batch_size 2 \
    --gradient_accumulation_steps 8 \
    --learning_rate 1.5e-5 \
    --adam_beta1 0.9 \
    --adam_beta2 0.95 \
    --weight_decay 0.1 \
    --lora_rank 16 \
    --lora_alpha 32 \
    --target_modules all-linear \
    --freeze_vit true \
    --freeze_aligner true \
    --freeze_llm false \
    --gradient_checkpointing true \
    --max_length 1536 \
    --eval_steps 100 \
    --save_steps 50 \
    --save_only_model true \
    --save_total_limit 14 \
    --logging_steps 20 \
    --warmup_ratio 0.05 \
    --output_dir /root/autodl-tmp/dr_foagent_clean/step1_agent_rgb/ckpt_lora \
    --seed 42
  ```
- **Checkpoint 诊断与选型**：`val_sft.jsonl` 负责监控训练收敛不发散；LoRA 合并统一调用官方标准命令 `swift export --adapters <ckpt> --merge_lora true`（防漏拷贝 processor/template 配置）；按实际训练集规模（轻量对齐模式 ~170 step，或现代域均衡模式 ~650 step）合并关键步数做正常跨库泛化对比，选择**既学会单轮格式、又在 Non-CASIA1 陌生集上最稳（无过拟合 CASIA1 现象）**的统一单一 checkpoint 进入 Step 2（绝不在测试集上拟合逐集专属阈值，且 Phase 2 保留完整 21,440 张 `NIST16 + SID-Set` 做最终大考）。

---

### Component 4: Step 2 — 双分支四象限互补与标尺对齐规则基线审计 (`step2_synergy_audit/`)

#### [NEW] [audit_dual_branch_quadrants.py](file:///root/autodl-tmp/dr_foagent_clean/step2_synergy_audit/audit_dual_branch_quadrants.py)
- 复用于两处：① **`1-Probe` 训练前 5 秒摸底**（对齐 `1-Base` 与 `Step 0C MMFusion v1`）；② **正式 Step 2**（对齐 `1C` 与 `Step 0C MMFusion v1`）。逐样本严格按 `idx` 对齐 Classic-7 的精确 `z_rgb_exact` / `pred_boxes` 与 `z_mmf_v1` / 空间特征 / `128×128` 物理热力图（**`Sentinel-800` 因是 832x PNG 压缩图不混入物理互补结论**），产出 `step2_synergy_audit/dual_branch_audit.json`，直接给出一目了然的三张表：
  1. **拆开 FP/FN 的四象限分布表与相对原论文 `85.05%` 的 Oracle 提升空间（逐数据集 + Classic-7 / Non-CASIA1 汇总）**：
     - 统计默认阈值下的 `Q1`（双对）、`Q2-FP`（RGB 误报、物理护真）、`Q2-FN`（RGB 漏检、物理抓假）、`Q3-FP/FN`（RGB 救物理）、`Q4`（双错）与理论 Oracle 天花板（`Q1 + Q2 + Q3`），**直接判定双分支原料相对原论文 Table 1 `85.05%`（Non-CASIA1 `80.27%`）是否具备足够大的提升空间**；
     - 空真实类集（`In-the-Wild`）单独列示 Recall，不混入 FPR 均值。
  2. **论文消融表标准「普通规则裁决」基线（去重合并 + 冻结标尺规划）**：
     - **原始未对齐版**（`Raw Score Avg (0.5/0.5)`，无 transductive 争议）；
     - **Logit 尺度对齐版**（因 $\sigma(-x)=1-\sigma(x)$，等权 `Score Avg`、`Max-Confidence`、`Prob Sum (0.5)`、`Logit Sum (0.5)` 二分类结果数学 100% 恒等，论文消融表只保留 **`Aligned Score Avg (0.5/0.5)`** 1 行核心代表，另可附 `0.3/0.7` 偏物理权衡参考）；
     - **标尺参数口径**：全程使用无标签 `std` 尺度对齐（不额外构造外部校准集 `C`），Phase 2 用 `--std-presets` 同步输出 `Raw / Classic-7 / Full-9` 敏感度对照证明跨集稳健。
  3. **分歧样本（Q2 / Q3）主战场剖析与特征禁用红线**：
     - **按数据集与残余错题主战场视角**：定位 `Aligned 0.5/0.5` 未解的 **313 张（`+7.55%`）残余错题**分布，实证其中 **80.2%（251/313）集中在强峰/弱框对比度与 `Q2-FN` 冲突**（`Trad6_Q2_FP 81`、`CocoGlide_Q2_FP 62`、`Trad6_Q2_FN 61`、`CocoGlide_Q3_FN 47`），彻底纠偏“仅平图 `m_max < 0.25` 呈 50/50 冲突”的早期归因；
     - **内生特征与严禁泄漏红线**（供 Phase 2 `Agent-Arbiter` 使用）：仅允许使用脱敏后的对齐分数差 $|\tilde{p}_{\text{rgb}} - \tilde{p}_{\text{phys}}|$、物理热力图空间统计（`m_max / peak_to_noise`）及**有合法非满屏 RGB 框（面积 `< 0.95`）样本的 `in_box_mean - out_box_mean`**（无框/满屏跳过防除零）；**明文禁止 `dataset_name`、`file_ext / is_jpeg` 与绝对分辨率进入 `Agent-Arbiter` 输入**（`Columbia` 与 `SID-Set` 呈 180° 反向后缀-标签绑定）。

---

## Verification Plan

### Automated Smoke Checks（每步全量跑卡前 `< 60 秒` 必过）

1. **Step 0 烟雾验证**：
   ```bash
   # 1. 验证 Classic-7 严格 4,148 张、Sentinel-800 严格 800 张且原图路径全部可读
   /root/autodl-tmp/envs/forgeryvcr/bin/python /root/autodl-tmp/dr_foagent_clean/step0_anchors/build_eval_manifests.py --verify-only
   # 2. 按像素面积降序挑 Top-20 最大图压测冻结 MMFusion v1 峰值显存与单图耗时（严防大图 OOM）
   /root/autodl-tmp/envs/forgeryvcr/bin/python /root/autodl-tmp/dr_foagent_clean/step0_anchors/run_frozen_mmfusion_v1.py --smoke-largest 20
   # 3. 抽 20 张分层样本验证官方 ForgeryVCR 多轮工具链路无 OOM、无工具网关断连
   /root/autodl-tmp/envs/forgeryvcr/bin/python /root/autodl-tmp/dr_foagent_clean/step0_anchors/run_official_forgeryvcr.py --limit 20
   ```
2. **Step 1 数据与训练冒烟校验**：
   ```bash
   # 校验 7,491/5,123 解压数、域内严格 1:1、分层 5% val、坐标反画无越界、
   # ms-swift 展开与官方 parse_model_response_strict 100% 往返一致
   /root/autodl-tmp/envs/forgeryvcr/bin/python /root/autodl-tmp/dr_foagent_clean/step1_agent_rgb/build_sft_jsonl.py --verify-only
   # 跑 10 step 训练冒烟：确认有效序列长度零截断、Loss 正常下降且 0 OOM（10-step 冒烟峰值 22.2 GiB，正式 1-epoch bs=2 峰值 23.06 GiB）
   ```
3. **Step 1 评测与 `z_rgb` 零 fallback 校验**：
   ```bash
   # 抽 50 张验证单轮无工具调用（tool_call_leak = 0%）、format_valid >= 99.5%、
   # HF 单步 prefill 精确 z_rgb（fallback = 0%、零 NaN/Inf）及样本 idx 100% 对齐
   /root/autodl-tmp/envs/forgeryvcr/bin/python /root/autodl-tmp/dr_foagent_clean/step1_agent_rgb/eval_agent_rgb_singleturn.py --limit 50
   ```

### Manual Verification（Human-in-the-Loop 硬审核闸门）

每个阶段跑完**自动停机**，交付结构化对账表经人工批准后才放行下一阶段：

| 闸门 | 必须交付的核验表 | 通过标准 | 不通过时的处置 |
| :--- | :--- | :--- | :--- |
| **Gate 0** | ① 官方满血 ForgeryVCR（Classic-7, `T=1.0, seed=42`）vs 论文 Table 1 & 官方 Issue #2 (`vllm==0.23.0`) 逐集表；② 冻结 `MMFusion v1` 逐集表（Classic-7 + Sentinel-800，含 AUROC、ECE、Top-20 最大图峰值显存） | 官方 Classic-7 匹配同环境官方复测 `81.80%`（实测 `81.77%`, 差 `-0.03%`）且与论文 `85.05%` 差异归因明确；`MMFusion v1` 与历史 `e012` 一致且全量 `0 OOM`。**通过后立刻删除 `tool_maps/` 回血 10 GB** | 排查 `832x` 预处理后缀或工具网关协议差异，不通过绝不进 Step 1 |
| **Gate 1（已条件放行）** | 三方逐集对照表（官方满血多轮 vs **1-Base Zero-Shot 单轮裸考** vs **1C 单轮 LoRA**），单独列出 **`CASIA1`**、**`Non-CASIA1 6 集均值`**、Classic-6 Macro FPR、AUROC、FNR、ECE、**模型判假有框率（分母为 `n_pred_fake`）/满屏废框率**及 `Sentinel-800`（仅看 RGB） | 实测 `lora_step50` 在 Non-CASIA1 (`76.89%`)、AUROC (`0.8617`)、format (`100%`)、判假有框率 (`99.43%`) 与 `fallback=0%` 均达标，但单分支 `Classic-6 Macro FPR = 18.14% > 15.0%`（`step100/168` 为 `25.10%/21.96%`），故记为**条件放行**（Step 2 双分支融合后降至 `13.96%` 达标）；同时记录 `SID-Set` 负截距漂移（`FNR 41.2%~44.0%`, `AUROC 0.9318~0.9344`）为 Phase 2 P0-1 修复项 | 永久保留 `lora_step50/100/168` 权重，Phase 2 新开目录做多域均衡小样本 SFT（传统 PS + 小比例 1:1 零泄漏公开 AIGC）修复 `SID-Set` 零点后横向择优 |
| **Gate 2（已完成并审核收口）** | ① 拆开 FP/FN 的默认阈值四象限逐集表 + 相对原论文 **`85.05%`** 的事后 Oracle 提升空间（`93.39%~93.73%`）；② 去重后的 `Raw Score Avg` (`85.17%`) vs `Aligned Score Avg` (`85.85%~86.07%`) 规则基线表；③ 残余错题主战场（313 张，80.2% 在强峰/弱框对比度与 `Q2-FN`）剖析与特征禁用红线 | ① 确认零训练规则融合已打穿原论文 `85.05%`，理论 Oracle 仍有 `+7.5%` 空间；② 纠偏旧“平图 50/50”叙事，明确 Arbiter 必须覆盖强峰分歧冲突；③ 封杀 `file_ext` / 分辨率 / `dataset_name` 输入 | 转入 Phase 2：① P0-1 多域均衡小样本 SFT（保留旧权重）；② 锁定**原版 `Qwen3-VL-4B-Instruct`**（非 GRPO、非 8B）设计 3 图 VLM `Agent-Arbiter`（零二阶泄漏、0% 人造反事实、`bs=1` 防 23GB OOM）；③ 压测 `NIST16` 大真图滑窗并盲测全 9 集（25,588 张，单列未查看的 20,640 张） |

---

## Phase 2 实施计划：上游治本收口、纯视觉 `832` `Agent-Arbiter` 与全 9 集大考（2026-12-31 联合红队审计修订定稿）

> 本章节整合 Neon 与 Astra (`gpt-6.3-astra high`) 双盲红队审计结论及用户对齐决策：将占全 9 集 `78.2%` 权重的 **`SID-Set` 上游域偏置治本修复（`3A-v2`）前置为最高优先级**；裁决器 `Agent-Arbiter` 全面转向**去上游标量纯视觉 3-View + 全程锁定 `832×832 × 3`（彻底砍掉 `512`）+ 扩容干净多域训练池 + 独立跨源验证集 + 训练/推理同口径对齐**，先跑 10 分钟零训练双探针验证后再正式开训。

### 1. Phase 1 -> Phase 2 交接硬底线（前置已锁）
1. **上游权重只读保护与磁盘容量管理**：永久保留 Phase 1 与 `3A-v1` 全部 LoRA adapter（`sft_data/`、`ckpt_lora/`、`ckpt_lora_multidomain/`，仅 `1.1 GB`，随时 1 分钟 `swift export` 无损重建）及三个核心对照 merged 权重（`lora_step50 / lora_step168 / md_step200`）；清理非核心历史 merged 副本（`lora_step100 / md_step100 / md_step240`）回血 `~25 GB`（可用空间从 `45 GB` 扩至 `~70 GB`），后续每轮新训练测完非优步数随手删 merged 仅留 adapter，所有新训练与新数据均在独立目录展开。
2. **双引擎与幽灵框清零**：上游继续沿用 `vLLM` 吐框 + `HF` 精确 `z_rgb` 主判；合并脚本已强制在 `hf_pred_fake == False` 时清空下游 `pred_boxes`。
3. **脚本预修完成态**：`build_sft_jsonl.py` 已补齐 `--fr-dir / --aigc-dir` 域内严格 1:1、832 缓存路径短哈希防同名覆盖及满屏框预警；`audit_dual_branch_quadrants.py` 已去重等权规则行、移除格式/分辨率分桶、支持多套 `std` 预设与全 9 集通用规模（无 `4148` 硬编码）。

---

### 2. Phase 2A：上游 `SID-Set` 域偏置治本修复与全 9 集原生缓存（Step 3A-v1 / 3A-v2 / 3B）

#### Step 3A-v1（已完成归档）— 初轮多域 SFT (`md_step100 / 200 / 240`)
- 在 `CASIA2 1k:1k + IMD2020 414:414` 基础上混入 `MagicBrush` Turn-1 `600:600`（剔除 45 张 `CocoGlide` COCO ID，统一 `500×500`），`md_step200` 将 Classic-7 单分支推至 `82.67%`（最优阈值恰好落于 `+0.00`）、融合 `Aligned 86.02%`（Macro FPR `13.98%`），`SID-500` 排序力 `AUROC` 推高至 **`0.9378`**（最优阈值下可达 `~89%`）。
- **核心遗留问题（P0 战略瓶颈）**：`SID-Set` 占全 9 集 **`78.2%`（20,000 / 25,588）** 权重；按当前 `md_step200` 实测（Classic-7 `86.02%`、`SID-500` 融合 `77.80%`、`NIST16` 约 `78%`），全 9 集加权仅约 **`79.14%`**（落后论文 `~82.46%` 达 `-3.32%`），且 `SID-500` 大量假图落在 `Q4-FN`（两分支均判真，完全旁路裁决器）。
- **域偏置定量诊断（为何不能靠挪阈值，必须改训练集）**：
  - 盘上逐样本 `z_rgb` 分布核查证实：`1base_zeroshot` 上 `Classic-7` 均分 `+4.96`（最优线 `+4.50`），`SID-500` 均分 `-0.65`（最优线 `-3.50`）；微调后 `lora_step168 / md_step200` 把 `Classic-7` 最优线精准拉回 `+0.00`，但 `SID-500` 最优线仍留在 `-2.75 ~ -2.0`（真图均分 `-4.0`、假图均分 `+0.9`，最优线 ACC 高达 **`88.8%–89%`**，默认 `0` 线却跌至 `77.0%`）；
  - 全局偏置调整已实证为典型**跷跷板**（左移 `+1.5` 救 `SID-Set` 会直接把 Classic-7 FPR 拉爆至 `34.6%`）；**严禁在推理偏置/阈值上打补丁，必须从上游训练集配方彻底治本**。

#### Step 3A-v2（当前最高优先级，前置执行）— 高清局部扩散多域均衡重训
- **诊断 `3A-v1` 未拉齐零点的两个训练集根因**：
  1. **画质/分辨率不匹配**：`SID-Set` 全为 `1024px` 级清澈自然摄影图 + 仅占全图 `5.2%–6.5%` 面积的精细局部扩散重绘；而 `3A-v1` 中的 `MagicBrush` 仅为 `500×500` 老式 DALL-E 2 糊图，模型遇到 `1024px` 极清晰、95% 未改动自然图仍下意识判真；
  2. **域间比例仍偏老域**：`3A-v1` 中传统 PS（`2,828` 条）仍是低清 `MagicBrush`（`1,200` 条）的 `2.36` 倍，老域依然主导了决策零点。
- **新训练集配方（独立目录 `step1_agent_rgb/sft_data_multidomain_v2/`，采用方案 A，彻底避开真假反转的 `OmniEdit` 与 `OpenSDI`）**：
  - **现代局部扩散源 1（现成高质量 FLUX.1 局部拼接）**：从 `KhangTruong/Tampered-Images-Combined-Dataset-2` 仅提取 **`TGIF2_flux1dev`**（WIFS 2024 / JIS 2026，`1,986:1,986`，`-sp` 局部拼接子集保证非编辑区 100% 原始真图、带官方精确二值 mask、同尺寸 `640×480`、零 `SID_Set` 接触、按 COCO ID 剔除一切 `CocoGlide` 重叠样本，按独立底图 `1:1` 切分，仅留 mask 面积 `1%–45%` 样本）；
  - **现代局部扩散源 2（本机 4090D 开源 `SDXL-Inpainting` 原位生成 `1024px` 精确局部重绘）**：选取独立 `>=1024px` 自然开源真图（严格零接触 `SID_Set` / 9-bench / L2 裁决池），按独立底图 1:1 切分真/假池，在假池原图上随机生成面积 `5%–25%` 局部前景/区域 mask，用开源 `SDXL-Inpainting` 仅对 mask 内部重绘并按软边/掩码原位合回原图（**非编辑区 100% 保持原始相机像素、同编码/同分辨率 100% 对称、精确二值 mask 与 `bbox` 100% 确凿**），生成 `600–800` 对并抽检反画目检；
  - **多域近 `1:1` 均衡配比**（严控传统 PS 不压倒现代局部扩散）：传统 PS 侧 `CASIA2 800:800 + IMD2020 414:414`（共 `2,428` 条）+ 现代局部扩散侧 `本地 1024px SDXL-Inpaint 600:600 + TGIF2_flux1dev 400:400 + MagicBrush 200:200`（共 `2,400` 条），合计约 `4,828` 条，新目录 `ckpt_lora_multidomain_v2/` 沿用单卡轻 `lr=1e-5 ~ 1.5e-5`、`save_steps=50`、`--save_only_model true` 训 1 epoch；
  - **强制双域验收门控（拒绝跷跷板）**：新权重必须同时满足 ① **Classic-7 单分支 `>= 82.0%`、双分支融合 `>= 86.0%`、Classic-6 Macro FPR `<= 15.0%`**；② **`Sentinel sid_set_s500` 默认 `0` 线单分支 ACC `>= 84.0%`（FNR `<= 22%`）、原生 `native_sidset_s500` 双分支融合 `>= 84.5%`**；横向对比既有 `lora_step50 / md_step200` 锁定唯一最优上游权重（彻底保留未见 `20,640` 张 `NIST16 + SID-Set` 盲测集零触碰）。

#### Step 3B — 原生全量 `NIST16 (1,440)` 与 `SID-Set (20,000)` 双路缓存
- **大真图滑窗防爆压测**：全量跑原生 `NIST16` 前，先以 `--smoke-largest 20` 专测 12–24MP 超高清真图在 `max(tile_dets)` 下的极值误报风险，必要时对比 `max` 与保守聚合（如 `top-2 mean`）并锁定唯一物理聚合口径。
- **原生峰框 + `832×832` 无损热力图直存（已完成 `3B-1`）**：在原生全分辨率概率图 `M` 上计算空间统计量与连通域积分能量 Top-1 框（`peak_roi_xyxy`），同时直接将原生 `M` 按等比+灰边下采样存为 **`832×832 uint8` 无损压缩 PNG 热力图**（单张 ~40–80 KB，全 9 集仅 ~1.5–2 GB，零放大失真）。
- **全量缓存（`3B-2`）**：待 `3A-v2` 锁定最终上游权重后，串行跑完原生 `NIST16 (1,440)` + `SID-Set (20,000)` 的冻结 `MMFusion v1` 与定版 `Agent-RGB` 缓存。

---

### 3. Phase 2B：纯视觉 `832` VLM 裁决器 `Agent-Arbiter` 完整架构（Step 4A / 4B / 4B-Probe / 4C-v2）

#### 3.1 底座选型（由 10 分钟探针实证锁定）与唯一极简路由
- **候选底座（先探针摸底，不拍脑袋预设）**：
  - **主候选**：干净原版 **`Qwen3-VL-4B-Instruct`**（与上游 `Agent-RGB` 权重 100% 独立、无同源确认偏误）；
  - **对照探针**：现有唯一具备像素级取证预训练的 **`ForgeryVCR/GRPO`**（上游只看过整图缩放版，从未看过原生未缩放 1:1 高清局部裁剪 `View 2 (L)`）；先在 `4B-Probe` 花 4 分钟做无标量零训练摸底，按 **`Aligned-WRONG` 条件 AUROC** 的真实差距决定最终 L2 底座（不扩 8B、不做 GRPO 裁决器）。
- **单一干净路由**：仅对**双分支分歧样本 `D (pred_rgb != pred_phys)`** 触发裁决（Classic-7 约 `24.5%`，全 9 集预计 `21%–27%`）；所有一致样本（`Q1 / Q4`）直接旁路保留 `Aligned` 结果（`SID-Set` 的 `Q4-FN` 死区由上游 `3A-v2` 治本解决）。

#### 3.2 3 图视觉证据协议与双向原生高清裁剪（全程锁死 `832×832 × 3`，彻底砍掉 `512`）
经 `L1` 与 `L2-v1` 实测验证：① `832×832 × 3` 全面优于 `512×512 × 3`（`512` 会糊掉高清局部裁剪中的细微伪影，导致调参误判）；② `832×832 × 3` 在 24GB 4090D 上推理仅占 `9.86 GiB`、LoRA 训练仅占 `15.53 GiB`，显存余量充足。**故正式彻底砍掉 `512` 降档与快筛路线，全程唯一锁定 `832×832 × 3` (`MAX_PIXELS=1003520`, `2,028` visual tokens)**：

| 槽位 | 图像内容与纯净规则 | 唯一锁定画布（`MAX_PIXELS=1003520`） |
| :--- | :--- | :---: |
| **View 1 (`G`)** | 全局原图（**100% 纯净原图，不画人工框线**，与 `H` 共用同一 letterbox 变换） | `832 × 832` (`676` tok) |
| **View 2 (`L`)** | **100% 未缩放原图**双向高清裁剪（**纯净无框线**，看真实像素边界与纹理） | `832 × 832` (`676` tok) |
| **View 3 (`H`)** | 原生物理热力图叠图（由 `832×832` 无损 PNG 直接叠绘，零放大失真）：**阈值渐进透明**（`pm < 0.20` 100% 透明，`>= 0.20` 线性渐进橙红 `max_alpha=0.50`），**仅在 H 上画 2px 青色细框**标出外扩 clamp 后实际裁剪区域 `crop_xyxy` | `832 × 832` (`676` tok) |
| **总计** | **L2 训练解冻视觉层前仅跑 2 分钟 10-step 显存冒烟确认 `<= 21.5 GiB`，直接稳跑 `832`** | **`2,028` visual tokens** |

- **双向原生高清裁剪算法**：
  1. **`RGB=FAKE` 且存在合法非满屏框（面积 `< 0.95`）**：取面积最大有效单框映回未补边原图，外扩 **`1.5×`**（最小边长 `max(128, 0.20 * min(W, H))`，越界做边界 clamp）直接从原生原图裁剪，并将实际裁剪框 `crop_xyxy` 画回 View 3 (`H`) 的青色细框；
  2. **`RGB=REAL` 无框（`Q2-FN / Q3-FP`）及极少数判假无框/满屏兜底**：对原生物理概率图 `M` 做 `3×3` 高斯平滑，取 `thr = max(0.50, 0.60 * max(M_s))` 二值化，按 8-邻域**连通域积分能量** $\sum M_s$ 选 Top-1 连通域包围框（抗 1px 孤立热噪点），外扩 **`1.75×`**（最小边长 `max(128, 0.20 * min(W, H))`，越界 clamp 并记录 `crop_xyxy` 画回 `H`）从原生原图裁剪；若 `max(M_s) < 0.25` 或分量近满屏，退化为居中 `70%` 窗口。

#### 3.3 纯视觉去标量 Prompt 与零 Fallback 精确合流协议（核心修订）
- **为何必须剥离旧版 Prompt 中的 6 个上游数字（红队法医铁证）**：
  - 对 `L1-832` 与 `L2-v1` 的逐样本 OLS 分解证实：旧版 Prompt 传入的 `a, b, Conflict, m_max, area_gt05, delta` 解释了 `z_arb` 高达 **`R² = 0.5500`（`r = 0.7416`）** 的方差；由于外部残差合流已经使用 `z_aligned = a + b`，内部再剧透 `a, b` 导致裁决器偷懒复读标量，在真正决定涨分的 **`Aligned-WRONG (307张)` 上 `L1/L2` 的 `AUC` 被毒杀至 `0.4791 / 0.4558`**（标量回声项 `AUC = 0.3188 / 0.2178`），而剥离标量回声后的纯视觉残差 `AUC` 立刻反弹至 **`0.6412 / 0.6554`**。
- **新版主协议 — 纯视觉 3-View Prompt（彻底切断数字捷径）**：
  - **严禁泄漏字段**：Prompt 中**零出现** `file_ext / is_jpeg`、绝对分辨率、`dataset_name`、`Q` 编号或文件名；
  - **彻底删去上游数字结论**：**不再向 Prompt 传入 `a, b, Conflict, m_max, area_gt05, delta`**（物理热力图强度与空间对应已由 `View 3 (H)` 与青色裁剪框直接视觉呈现），仅保留三视图说明 + 3 条像素取证查验指引（区分自然高频纹理假红峰 vs 局部扩散微弱伪影 vs 高清大图局部 PS 拼接边界），迫使裁决器输出与 `z_aligned` **真正正交互补的独立视觉判决分 `z_arb`**（旧版含 6 标量 Prompt 仅保留为论文消融对照）。
- **零 Fallback 极速打分与合流机制**：
  - 沿用 **HF 1-step prefill (`logits_to_keep=1, use_cache=False`)**，模板末尾拼 `<answer>` 直接提取 `z_arb = float32(logit("fake") - logit("real"))`；
  - 统一定义对齐基础分 $z_{\text{aligned}} \equiv z_{\text{sum}} = \frac{z_{\text{rgb}}}{\sigma_{\text{rgb}}} + \frac{z_{\text{phys}}}{\sigma_{\text{phys}}}$，主推 **Residual Logit Arbitration**：
    $$z_{\text{final}} = z_{\text{aligned}} + \gamma \cdot \frac{z_{\text{arb}} - b_{\text{arb}}}{\sigma_{\text{arb}}}$$
    同步附报 **Hard Override** 与保护带 `$|z_{\text{sum}}| < 1.2$` 对照。

#### 3.4 验证阶梯与新版 `L2 v2` 修订协议（L0/L1/L2-v1 已归档 -> `4B-Probe` -> `4C-v2`）
1. **已完成历史对照归档（`L0` / `L1-6scalar` / `L2-v1`）**：
   - `L0` 纯标量 5-Fold `85.83%` / LODO `85.32%` 全败于 `Aligned 86.02%`；
   - `L1-6scalar` (`832`): `D` 总 AUROC `0.7131`，但 `Aligned-WRONG (307)` 仅 `0.4791`，Classic-7 `86.21% (+0.19%)`；
   - `L2-v1`（ms-swift 8-token + 6 标量 + 冻视觉 + `ultraedit_reg` 脏池）：实质仅做温度压缩（`Spearman=0.9574`），Classic-7 `86.26%–86.36%`（`Aligned-WRONG` 跌至 `0.4558`，`C6 AUROC` 反跌至 `0.9074`），`SID-500` `78.40%`。
2. **`4B-Probe`（10 分钟零训练双探针，立即先跑、先验后训）**：
   - **探针 A（去标量纯视觉 3-View 探针，~6 分钟）**：裸 `Qwen3-VL-4B-Instruct` 在 `832×832 × 3` 上彻底删掉 Prompt 里 6 个数字，直跑 Classic-7 `D=1,012` 与 `SID-500` `D=157`，重点验收：① `Aligned-WRONG (307)` 条件 AUROC 是否从 `0.4791` 跳回 `0.64+`；② 接回 `z_aligned` 后 Classic-7 `W_ACC` 与 `C6 AUROC` 是否同步正增益；
   - **探针 B（取证视觉底座原生裁剪探针，~4 分钟）**：同口径无标量零训练跑 `ForgeryVCR/GRPO` 看原生 1:1 高清局部裁剪 `View 2 (L)`（并对比 3-View），直接量化专业取证视觉编码器在 `Aligned-WRONG` 上的天花板优势。
3. **`4C-v2`（新版纯视觉 `832×832 × 3` L2 裁决器，五大硬性重构）**：
   - **重构 1 — 重建干净扩容多域训练集并与 `3A-v2` 彻底分家（解决小样本死锁与脏源污染）**：
     - **彻底剔除弱源/同源**：删除双上游盲猜的 `ultraedit_reg`、淘汰 `lorenzo_splicing` 歧义样本（仅保留严格白名单纯自然拼接子集），**严禁复用上游 `3A-v1 / 3A-v2` 已用过的 `MagicBrush / TGIF2_flux1dev / 本地 1024px SDXL-Inpaint`**，也严禁接触 MMFusion 五大预训练库与 9-bench；
     - **精选 HF 已核实可直拉且标签/mask 100% 确凿的独立干净多域源（基于定版 `3A-v2` 上游重刷缓存）**：
       - **训练池（3 源）**：① **`gokaygokay/object_removal`**（21,376 对，同尺寸原图+移除图+官方 mask/bbox，按独立底图 `1:1` 切分）；② **`COCO_Inpaint`**（`KhangTruong` 内 4,000 张带精确 mask，剔除与 `CocoGlide / TGIF2` 重叠的 COCO ID，独立底图 `1:1`）；③ 严格白名单清洗后的 **`lorenzo_splicing`** 纯拼接子集；
       - **独立 LOSO 跨源验证源（全程零训练接触）**：完整锁死留出 **`howlyu/autosplice_vlm`（`855:855` 严格 disjoint `base_id`，DALL-E 2 局部编辑）** 作为跨源验证集；
       - **放弃“两分支 AUROC 均 `>=0.65`”的一刀切过滤**，改为核验“标签/mask 100% 纯净 + 至少一支具备有效辨识力并产生真实可解分歧 + 独立源验证有效”；
     - **因采用纯视觉输入（不看 `a, b`），彻底打破“只能靠极稀缺 `1:1:1:1` 严格分歧图”的体量死锁**：
       - 不再为了迁就最小瓶颈象限（如 `Q2-FP`）白白截断扔掉其他象限好数据，改为在 Loss 中用 **`sample_weight`** 平衡四格权重（保证总体真:假 `1:1` 且 RGB 赢 : 物理赢 ≈ `1:1`）；
       - 训练集由 **真实分歧样本（主干）+ 上游高价值难例/边界错题（Hard Cases，覆盖 `RGB` 或 `Phys` 低置信边界与局部细节错题）** 共同构成，**干净样本量扩充至 `2,500–4,000` 条**，确保解冻视觉层吃得饱、不背诵单库纹理。
   - **重构 2 — 独立跨源验证集（彻底替代同源随机切分 `val_l2`）**：
     - 严禁再从训练源内部随机切 15% 作为晋级验证集（L2-v1 已实证同源 `val_AUROC` 虚涨而 OOD 零提升）；
     - 强制使用训练全程零接触的 **`AutoSplice`（`855:855`）** 作为 **Leave-One-Source-Out（LOSO）跨源验证集**，模型选型与早停只认跨源验证集的真实提升。
   - **重构 3 — 原生 PyTorch 单步训练 + 训练/推理 100% 同构公式（根除常数漂移与 Hard Cases 污染）**：
     - 废弃 `ms-swift` 8-token 文本模板 SFT，改写原生 PyTorch 训练脚本 `train_arbiter_l2_margin.py`（末尾拼 `<answer>`、`logits_to_keep=1, use_cache=False`，直取 `z_arb = float32(logit("fake") - logit("real"))`）；
     - **先跑纯视觉主基线（Direct-only BCE）**：$\mathcal{L}_{\text{direct}} = \text{BCEWithLogits}(z_{\text{arb}}, y_{\text{gt}})$（在去标量纯 3 图设定下，直接拉满独立视觉判别边界与 AUROC，零标量耦合风险）；
     - **同步做 100% 同构的 Residual-Aware 联合损失消融（去 `b_fixed / σ_fixed` + 掩码隔离非分歧难例）**：
       $$\mathcal{L}_{\text{joint}} = \text{BCEWithLogits}(z_{\text{arb}}, y_{\text{gt}}) + \lambda \cdot m_{\text{dis}} \cdot \text{BCEWithLogits}\!\left(z_{\text{sum}} + \gamma \cdot z_{\text{arb}},\; y_{\text{gt}}\right)$$
       其中 $m_{\text{dis}} \in \{0, 1\}$ 仅对真实分歧样本取 `1`（非分歧 Hard Cases 强制 `m_dis = 0` 只算 `Direct BCE`，避免用高 `|z_sum|` 非路由样本撑爆视觉梯度）；去掉会随训练漂移的冻结常数 `b_fixed / σ_fixed`，推理端直接采用同一公式 $z_{\text{final}} = z_{\text{sum}} + \gamma \cdot z_{\text{arb}}$（`Direct BCE` 天然将 `z_arb` 居中校准在无量纲区间），做到**训练与推理 100% 同构且零 transductive 后处理参数**，在 LOSO 跨源验证集上实测 `Direct-only` vs `Joint` 择优。
   - **重构 4 — 全程直上 `832×832 × 3` + 1–2 档稳健视觉解冻（砍掉盲扫三档）**：
     - 根据 `4B-Probe` 锁定最终底座后，先在 `832×832 × 3` 跑 2 分钟 **10-step 显存与梯度冒烟**（验证解冻 `Aligner + ViT 顶层 2 层 LoRA` 峰值显存 `<= 21.5 GiB` 及三组参数梯度量级）；
     - 仅跑 **1–2 档稳健配方**（如主推档：`LLM LoRA r=16 + 全解冻 Aligner + ViT 顶层 2 层 LoRA r=8/16`，分组稳健学习率 `LR_LLM ≈ 2e-5~3e-5 / LR_Vis ≈ 5e-6~1e-5`，余弦退火保留 `10%` 最小 LR，`weight_decay=0.05–0.1`，梯度裁剪 `1.0`，`2–3 epochs`），不在缺乏验证支撑下盲扫高 LR `1e-4` 多档组合。
   - **重构 5 — 真实纠错导向监控面板（替换虚荣指标）**：
     - 彻底弃用 `token_acc` 与单看整体 `val_AUROC` / `Spearman < 0.88`；
     - 每个 checkpoint 在**独立跨源验证集**上统一报告 5 项硬指标：① **`Aligned-WRONG` 条件 AUROC 与准确率（核心修错指标）**；② **`wrong→right` 救回数 vs `right→wrong` 误伤数及净翻转数**；③ **全流量 `W_ACC` 与 `AUROC` 相对 `Aligned` 净增**；④ **四格逐格 ACC 与 `follow_RGB`（`> 75%` 预警、`> 80%` 早停）**；⑤ **同步复查 `SID-500` 表现**。

---

### 4. `std` 归一化策略、反过度防御清单与 Gate 3 最终交付口径
1. **`std` 归一化策略（不额外建外部校准集 `C`）**：直接采用无标签 `std` 尺度对齐（Classic-7 冻结常数或评测集无监督，零标签参与），砍掉独立外部校准集 `C` 与多套 NLL 温度拟合；附录用 `audit_dual_branch_quadrants.py --std-presets` 同步输出 `Raw / Classic-7 / Full-9` 敏感度对照证明标尺稳健；训练与验证全程严格隔离，留从未触碰的 `20,640` 张 `NIST16 + SID-Set` 做一次性盲测。
2. **主动剥离的过度防御项（执行时勿回潮）**：不额外构建外部校准集 `C`；不做全 9 集 SHA-256/pHash/局部特征几何匹配跨源连通组去重；不去扒死链遍地的 `PS-Battles`；不强制跑 1,000 次 Bootstrap CI；不设复杂灰区 `G` 路由或多套 NLL 温度；**彻底删除 `512` 快筛双分辨率支线与三档高 LR 盲扫**；其余视图消融（去叠图二图 / 黑图留标量）留到模型定版后写论文消融表时补跑（去标量纯 3 图已前置为 `4B-Probe`）。
3. **Gate 3 全 9 集终局交付（先上游 `3A-v2` 拉齐大盘，再 `832` 纯视觉 `L2-v2` 终局增效）**：
   - 执行顺序锁定为：**① `4B-Probe`（10 分钟零训练双探针）与 `3A-v2`（上游高清局部扩散多域均衡重训，彻底解决 `SID-Set` 零点左偏）率先并行推进** -> **② 锁定通过双域验收的唯一上游权重（Classic-7 融合 `>=86%` 且 `SID-500` 默认 `0` 线 `>=84%`）** -> **③ 基于定版上游与重构后的纯视觉 `832` 大训练池完成 `4C-v2` 裁决器训练与跨源验证选型** -> **④ 完成原生全量 `NIST16 (1,440)` + `SID-Set (20,000)` 缓存并一次性盲测全 9 集（25,588 张）**；
   - 主表同时透明汇报：① **Classic-7（4,148 张）**、② **全 9 集汇总（25,588 张）**、③ **严格未查看的 `NIST16 + SID-Set` 新增盲测集（20,640 张，扣除 `Sentinel-800`）**，全过程不对 9-bench 回炉调参。
