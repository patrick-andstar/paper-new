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

**Step 3（Phase 2A）：上游 P0-1 收口与全 9 集原生缓存（待执行）**
- [ ] `3A` 新开独立目录运行多域均衡小样本 SFT（传统 PS + 500–800 对带真实局部框的零泄漏公开局部 Diffusion 编辑集），永久保留 Phase 1 `lora_step50/100/168`，横向择优锁定统一上游 `Agent-RGB`（红线：Classic-7 `>=82%` / 融合 `>=86%` 且 `Sentinel SID-Set` FNR `<=20%`, ACC `>=84%`）
- [ ] `3B` 压测原生 `NIST16` 超大真图（12–24MP）滑窗聚合口径，改造 `run_frozen_mmfusion_v1.py` 基于原生概率图 `M` 落盘 `peak_roi_xyxy` 与 **`832×832` 无损压缩 PNG 热力图**（全 9 集仅 ~1.5–2 GB，不做 `128` 放大；Classic-7 顺手 ~5 分钟重跑补齐统一格式），并完成全量原生 `NIST16 (1,440)` + `SID-Set (20,000)` 双路上游缓存

**Step 4（Phase 2B）：VLM 裁决器 `Agent-Arbiter` 与全 9 集终局盲测（待执行）**
- [ ] `4A` **L0 标量对照**（纯 CPU，L2 LR + 浅层 GBDT，仅用脱敏内生特征）摸清非视觉上限
- [ ] `4B` **L1 Zero-Shot 摸底**：基于裸 `Qwen3-VL-4B-Instruct` 优先实测三图统一 **`832×832`**（`2,028` tokens，与底座同尺对齐），同步保留三图统一 **`512×512`**（`768` tokens）降档备选；HF 1-step prefill (`z_arb`) 并列对比 Residual Logit Arbitration 与 Hard Override，若在 Classic-7 上净超 `Aligned` 与 L0 达标则直接锁死零训练版本
- [ ] `4C` **L2 轻 LoRA SFT（条件触发，仅当 L1 未达标）**：避开 `MMFusion` 五大训练集/9-bench/P0-1 已用源，从 HF 一键可拉干净源挖 100% 真实分歧做 2×2 四格均衡（`Q1=0%`），单卡 `bs=1, grad_accum=16, lr=1e-5` 轻训（先 10-step 冒烟实测 `832×832 × 3` 显存，扛得住就锁 `832`，爆 24GB 红线则一键切 `512×512 × 3`）并严控 `val_FPR` 与单边跟风率
- [ ] `Gate 3` 锁定最终上游权重、裁决模型与无标签 `std` 标尺后一次性盲测全 9 集（25,588 张），主表透明汇报 Classic-7、全 9 集与严格未见 20,640 张子集，并补跑 `Raw / Classic-7 / Full-9` `std` 敏感度与视觉消融表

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

## Phase 2 实施计划：上游收口、VLM `Agent-Arbiter` 与全 9 集大考（2026-12-31 审核定稿）

> 本章节整合 Neon 与 Astra 双盲独立设计精华，主动剥离重型去重/死链数据集/多余路由开关与多套 NLL 温度等过度防御项，仅保留会直接影响精度、泛化、显存安全与论文防线的硬核设计。

### 1. Phase 1 -> Phase 2 交接硬底线（前置已锁）
1. **上游权重只读保护**：永久保留 Phase 1 全部产出（`sft_data/`、`ckpt_lora/`、`lora_step50 / 100 / 168` 绝不删除或覆写），Phase 2 所有新训练与新数据均在独立目录展开，最终横向择优。
2. **双引擎与幽灵框清零**：上游继续沿用 `vLLM` 吐框 + `HF` 精确 `z_rgb` 主判；合并脚本已强制在 `hf_pred_fake == False` 时清空下游 `pred_boxes`。
3. **脚本预修完成态**：`build_sft_jsonl.py` 已补齐 `--fr-dir / --aigc-dir` 域内严格 1:1、832 缓存路径短哈希防同名覆盖及满屏框预警；`audit_dual_branch_quadrants.py` 已去重等权规则行、移除格式/分辨率分桶、支持多套 `std` 预设与全 9 集通用规模（无 `4148` 硬编码）。

---

### 2. Phase 2A：上游 P0-1 修复与全 9 集原生缓存（Step 3A / 3B）

#### Step 3A — 修复 P0-1（多域均衡小样本 SFT）
- **根因与补训约束**：纯传统 PS 域 SFT 将 `SID-Set` 零点左推致 `FNR 41.2%~44.0%`（尽管 `AUROC` 反升至 `0.9318~0.9344`）。实查 `SID-Set` 为**局部 Diffusion 编辑/重绘**（中位篡改框面积仅占全图 `5.2%–6.5%`），因此新目录 `step1_agent_rgb/sft_data_multidomain/` 中的 `--aigc-dir` 必须选用 **HF 一键可拉、带真实局部 mask/bbox 的公开局部 Diffusion 编辑集**（如剔除 `CocoGlide` 512 个 COCO ID 的 `MagicBrush` 或独立公开局部编辑源，并与下文 L2 备用源错开），**严禁塞入整图 AIGC 合成集或伪造满屏框**。
- **数据配比与训练**：保留原轻量传统 PS 集（`CASIA2 1,000:1,000 + IMD2020 414:414`）+ **500–800 对**严格域内 1:1 局部 Diffusion 编辑样本；沿用 Phase 1 单卡配置（`lr=1e-5 ~ 1.5e-5`, 1 epoch, 新目录 `ckpt_lora_multidomain`）。
- **验收与择优**：要求 **Classic-7 单分支守住 `~82%+`（双分支融合 `>= 86%`）且 `Sentinel sid_set_s500` FNR 压回 `<= 20%`（ACC `>= 84%`）**；与既有 `lora_step50 / 168` 横向对比后锁定唯一上游 `Agent-RGB` 权重。

#### Step 3B — 原生全量 `NIST16 (1,440)` 与 `SID-Set (20,000)` 双路缓存
- **大真图滑窗防爆压测**：全量跑原生 `NIST16` 前，先以 `--smoke-largest 20` 专测 12–24MP 超高清真图在 `max(tile_dets)` 下的极值误报风险，必要时对比 `max` 与保守聚合（如 `top-2 mean`）并锁定唯一物理聚合口径。
- **原生峰框 + `832×832` 无损热力图直存（零二次放大失真）**：改造 `run_frozen_mmfusion_v1.py`，在原生全分辨率概率图 `M` 上计算空间统计量与连通域积分能量 Top-1 框（4 个整数 `peak_roi_xyxy` 写入 JSON），同时直接将原生 `M` 按等比+灰边下采样存为 **`832×832 uint8` 无损压缩 PNG 热力图**（单张 ~40–80 KB，全 9 集 25,588 张仅约 `1.5–2 GB`，彻底放弃 `128×128` 放大方案；无论 View 3 跑 `832×832` 还是降档 `512×512` 均只缩不放）。对 Classic-7 全量 4,148 张顺手重跑一次 `MMFusion v1`（~5 分钟）补齐同样格式，一劳永逸、全流程 100% 统一渲染口径。
- **全量缓存**：串行跑完原生 `NIST16` + `SID-Set` 的冻结 `MMFusion v1` 与定版 `Agent-RGB` 缓存。

---

### 3. Phase 2B：VLM 裁决器 `Agent-Arbiter` 完整架构（Step 4A / 4B / 4C）

#### 3.1 底座锁定与唯一极简路由
- **底座**：锁死干净的**原版 `Qwen3-VL-4B-Instruct`**（不加载任何上游 adapter、不沿用 `ForgeryVCR/GRPO`、不扩 8B、不做 GRPO 裁决器消融），最大限度保留通用视觉先验并切断同源确认偏误。
- **单一干净路由**：仅对**双分支分歧样本 `D (pred_rgb != pred_phys)`** 触发裁决（Classic-7 约 `24.5%`，全 9 集预计 `21%–27%`）；所有一致样本（`Q1 / Q4`）直接旁路保留 `Aligned` 结果（彻底砍掉灰区 `G` 复杂分支，`SID-Set` 漏检靠上游 P0-1 治本）。

#### 3.2 3 图视觉证据协议与双向原生高清裁剪（优先实测 `832×832` 底座对齐档，保留 `512×512` 备选档）
按 `Qwen3-VL` `32×32 px/token` 精确画布预算，三张视图统一等比缩放+固定灰边（`G` 与 `H` 共用同一 letterbox 变换，确保与原图及框坐标 100% 像素对齐），**优先实测与上游 `Agent-RGB` 底座同尺度的三图统一 `832×832` 方案，若 24GB 显存（尤其 L2 训练）或速度/收益不划算则一键降档至三图统一 `512×512`**：

| 槽位 | 图像内容与纯净规则 | 主测档（底座对齐，`MAX_PIXELS=1003520`） | 备选安全档（`MAX_PIXELS=262144`） |
| :--- | :--- | :---: | :---: |
| **View 1 (`G`)** | 全局原图（**100% 纯净原图，不画人工框线**） | `832 × 832` (`676` tok) | `512 × 512` (`256` tok) |
| **View 2 (`L`)** | **100% 未缩放原图**双向高清裁剪（**纯净无框线**） | `832 × 832` (`676` tok) | `512 × 512` (`256` tok) |
| **View 3 (`H`)** | 原生物理热力图叠图（由 `832×832` 无损 PNG 直接叠绘，零放大失真）：**阈值渐进透明**（`pm < 0.20` 100% 透明，`>= 0.20` 线性渐进橙红 `max_alpha=0.50`），**仅在 H 上画 2px 青色细框**标出外扩 clamp 后实际裁剪区域 `crop_xyxy` | `832 × 832` (`676` tok) | `512 × 512` (`256` tok) |
| **总计** | **L1 Zero-Shot 推理两档均可在 24GB 上直接实测对比；L2 训练先跑 10-step 显存冒烟测 `832×832`，若逼近/触发 24GB OOM 则一键切 `512×512`** | **`2,028` visual tokens** | **`768` visual tokens** |

- **双向原生高清裁剪算法**：
  1. **`RGB=FAKE` 且存在合法非满屏框（面积 `< 0.95`）**：取面积最大有效单框映回未补边原图，外扩 **`1.5×`**（最小边长 `max(128, 0.20 * min(W, H))`，越界做边界 clamp）直接从原生原图裁剪，并将实际裁剪框 `crop_xyxy` 画回 View 3 (`H`) 的青色细框；
  2. **`RGB=REAL` 无框（`Q2-FN / Q3-FP`）及极少数判假无框/满屏兜底**：对原生物理概率图 `M` 做 `3×3` 高斯平滑，取 `thr = max(0.50, 0.60 * max(M_s))` 二值化，按 8-邻域**连通域积分能量** $\sum M_s$ 选 Top-1 连通域包围框（抗 1px 孤立热噪点），外扩 **`1.75×`**（最小边长 `max(128, 0.20 * min(W, H))`，越界 clamp 并记录 `crop_xyxy` 画回 `H`）从原生原图裁剪；若 `max(M_s) < 0.25` 或分量近满屏，退化为居中 `70%` 窗口；**物理反裁时 `delta` 必须强制置 `NA`（防热点自相关）**。

#### 3.3 脱敏结构化 Prompt 与零 Fallback 精确合流协议
- **严禁泄漏字段**：Prompt 中**零出现** `file_ext / is_jpeg`、绝对像素分辨率、`dataset_name`、`Q` 编号或文件名（`Columbia` 与 `SID-Set` 呈 180° 反向后缀-标签绑定）。
- **仅传 6 个纯内生字段**：冲突方向（`RGB=FAKE vs Phys=REAL` 或反向）、对齐分数 `a, b`（展示时截断至 `[-6, +6]`）、`m_max`、`area_gt05`、`delta (in_box_mean - out_box_mean 或 NA)`；配合 3 条直指 P0-2 主战场的视觉查验指引（区分自然高频纹理假红峰 vs 扩散弱响应局部伪影 vs 高清大图小面积 PS 拼接）。
- **零 Fallback 极速打分**：沿用 Phase 1 **HF 1-step prefill (`logits_to_keep=1, use_cache=False`)**，在模板末尾拼接 `<answer>` 直接提取全词表 `z_arb = float32(logit("fake") - logit("real"))`（批量推理前跑 50 张 `bs>1` vs `bs=1` 数值一致性断言；先按极简协议直跑 L1，若日志暴露裸 4B 词表格式异常再按需微调）。
- **合流机制（单次 prefill 零成本并列产出）**：
  - 统一定义对齐基础分 $z_{\text{aligned}} \equiv \tilde{z}_{\text{sum}} = \frac{z_{\text{rgb}}}{\sigma_{\text{rgb}}} + \frac{z_{\text{phys}}}{\sigma_{\text{phys}}}$（与下方保护带 $|\tilde{z}_{\text{sum}}| < 1.2$ 精确同尺度，无 2 倍系数歧义）。
  - **主推：Residual Logit Arbitration（残差视觉仲裁）**
    $$z_{\text{final}} = z_{\text{aligned}} + \gamma \cdot \frac{z_{\text{arb}} - b_{\text{arb}}}{\sigma_{\text{arb}}}$$
    VLM 拿不准时平滑退回强基线 `Aligned`，确凿看清伪影或自然纹理时果断翻盘，Zero-Shot 阶段极稳且保底 AUROC；
  - **对照：Hard Override**（路由样本直接判 `z_arb > 0`），并离线附报高悬殊分歧保护带 `$|\tilde{z}_{\text{sum}}| < 1.2$`（覆盖 `99.4%–99.7%` 残差，避开 `96%–100%` 已对高悬殊样本）对照；论文定性展示（Qualitative Figure）另跑短理由生成，不进主评测。

#### 3.4 三阶验证阶梯（L0 -> L1 -> 条件触发 L2）
1. **L0 — 纯标量轻量分类器对照（纯 CPU，3 秒）**：仅用脱敏内生特征（`a, b, m_max, m_p95, m_mean, area_gt05, log1p(peak_to_noise), delta, delta_na_flag`）在 Classic-7 上跑 5-fold / LODO 的 L2 LogisticRegression + 浅层 GBDT（`max_depth=2`），测出“不看图光靠数字”的上限基线。
2. **L1 — Zero-Shot 裸 `Qwen3-VL-4B-Instruct` 三图摸底（优先测 `832×832 × 3`，对比 `512×512 × 3`）**：零训练直接上阵 Classic-7 摸底。若全流量净超 `Aligned` 与 L0 标量基线 **`>= +1.0%`** 且宏 FPR 增量 `<= 1.0%`、编辑域 FNR 增量 `<= 2.0%`，**直接锁定零训练 VLM Arbiter 跳过 L2**（彻底零二阶泄漏、零过拟合，最干净顶会方案）。
3. **L2 — 条件触发：零二阶泄漏真实分歧轻 LoRA SFT（仅当 L1 未达标）**：
   - **唯一真红线（防二阶泄漏）**：严禁使用 `MMFusion v1` 预训练见过的五大库（`CASIA2`、`IMD2020`、`FantasticReality`、`TampCOCO`、`compRAISE`）、9-bench 测试集与 P0-1 已用源；按 **“HF 镜像一键可拉、零死链、自带真假对”** 原则选取 1–2 个干净双域源（如 `AutoSplice` + 易拉干净 PS/编辑源，不做重型局部特征去重，仅做明文官方 ID 排除与基础完整性校验）；
   - **100% 真实分歧 + 2×2 胜方均衡**：0% 人造反事实；跑冻结上游收集真实分歧，按 **`Q2-FP / Q2-FN / Q3-FP / Q3-FN` 各 25%** 严格均衡采样（总计 `~1,000–1,600` 条，`Q1=0%` 极简起步，按 `85/15` 切 `train / val`）；
   - **24GB 单卡 `ms-swift` 配方**：
     `--model <Qwen3-VL-4B-Instruct> --train_type lora --freeze_vit true --freeze_aligner true --freeze_llm false --target_modules all-linear --lora_rank 16 --lora_alpha 32 --lora_dropout 0.05 --torch_dtype bfloat16 --attn_impl sdpa --gradient_checkpointing true --per_device_train_batch_size 1 --gradient_accumulation_steps 16 --max_length <2560 for 832 / 1280 for 512> --learning_rate 1e-5 --warmup_ratio 0.05 --adam_beta1 0.9 --adam_beta2 0.95 --weight_decay 0.1 --num_train_epochs 1 --save_steps 25 --eval_steps 25 --save_only_model true`；
   - **显存档位实测与防 `E018–E023` 早停监控**：正式训前先用 `832×832 × 3` 跑 10-step 显存冒烟，若峰值显存稳定 `<= 22.5 GiB` 则直接锁死 `832×832 × 3`，若逼近/触发 24GB OOM 则一键切换为 `512×512 × 3`；每 25 步在验证集盯紧 `val_FPR` 与单边跟风率（单边跟风 `> 80%` 或 FPR 恶化超过参考基线立刻早停）。

---

### 4. `std` 归一化策略、反过度防御清单与 Gate 3 最终交付口径
1. **`std` 归一化策略（不额外建外部校准集 `C`）**：直接采用无标签 `std` 尺度对齐（Classic-7 冻结常数或评测集无监督，零标签参与），砍掉独立外部校准集 `C` 与多套 NLL 温度拟合；附录用 `audit_dual_branch_quadrants.py --std-presets` 同步输出 `Raw / Classic-7 / Full-9` 敏感度对照证明标尺稳健；L0/L1/L2 的所有验证与选型均在 Classic-7 上完成，留从未触碰的 `20,640` 张 `NIST16 + SID-Set` 做一次性盲测。
2. **主动剥离的过度防御项（执行时勿回潮）**：不额外构建外部校准集 `C`；不做全 9 集 SHA-256/pHash/局部特征几何匹配跨源连通组去重；不去扒死链遍地的 `PS-Battles`；不强制跑 1,000 次 Bootstrap CI；不设复杂灰区 `G` 路由或多套 NLL 温度；L1 不提前堆砌首 token 大小写兜底（实跑看日志按需微调）；视觉消融探针（去标量三图 / 去叠图二图 / 黑图留标量）留到模型定版后写论文消融表时再统一补跑。
3. **Gate 3 全 9 集终局交付**：锁定单一上游权重、裁决模型与分辨率档位后一次性盲测 **全 9 集（25,588 张）**，主表同时透明汇报：① **Classic-7（4,148 张）**、② **全 9 集汇总（25,588 张）**、③ **严格未查看的 `NIST16 + SID-Set` 新增盲测集（20,640 张，扣除 `Sentinel-800`）**，全过程不对 9-bench 回炉调参。
