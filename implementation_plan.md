# DR-FoAgent Phase 1 干净分支重建实施计划（v2 精简定稿）

> **版本说明**：本版（`v2` 定稿）整合了对 `youqiwong/ForgeryVCR` 官方源码与 HuggingFace 压缩包清单的实证核查及多轮审核意见，保留了全部会真实导致崩溃、算错、OOM 或爆盘的硬核防坑项，并主动剥离了过度防御条款。

## 执行进度清单（Checklist）

**Step 0：满血锚点对账（Gate 0 已通过）**
- [x] `0A` Classic-7（4,148 张）`832×832` 缓存、`Sentinel-800`（800 张）抽样及 12,444 张 ELA/NPP/FFT 工具图生成
- [x] `0B` 满血官方 `ForgeryVCR/GRPO` 全量 Classic-7 对账（实测 `81.77%` 对齐作者 Issue #2 同环境复测 `81.80%`，Macro FPR `25.40%`）
- [x] `0C` 冻结原版 `MMFusion v1` 原生图全量 Classic-7 评测（`79.77%`，Macro FPR `13.86%`，Macro AUROC `0.8799`，`0 OOM`，与 `e012` 100% 一致）
- [x] `Gate 0` 人工审核通过，已删除 `step0_anchors/tool_maps/` 回血 `10 GB`（当前余 `65 GB`）

**Step 1：裸考摸底与 `Agent-RGB` 单轮无工具 LoRA（待启动）**
- [ ] 备份旧实验 `*.json` 结果表并清理 `60 GB` 旧目录 `runs/multi-agent-forgery/`（可用空间扩至 `~125 GB`）
- [ ] `1-Base` Zero-Shot 单轮无工具裸考全量评测（Classic-7 + `Sentinel-800`，vLLM 加 `stop=["</answer>"]` + HF 精确 `z_rgb`）
- [ ] `1-Probe` **5 秒双分支摸底审计**（用 `1-Base` 与已落盘 `Step 0C MMFusion v1` 先跑一遍四象限：检验理论 Oracle 相对原论文 `85.05%` 的提升空间、校准对齐规则基线及 `CocoGlide` vs 传统集切片），**看完底牌再拍板 `1A/1B` 训练集配比**
- [ ] `1A` 按摸底结论拉取并构建**域内 1:1 且域间比例均衡**的训练集（**禁止用 `12.4:1` 老域 `CASIA2` 重洗 `GRPO` 底座**：若 `1-Base` 辨别力已够硬，将 `CASIA2` 下采样压低老域占比做轻量对齐；若陌生集偏弱，直接启用 `--fr_dir` 现代域均衡集；完成 `--verify-only` 往返核验）
- [ ] `1B` `ms-swift` 单轮 LoRA SFT（10-step 冒烟 -> 1 epoch 正式训练，`lr=1.5e-5, save_steps=50, --save_only_model true`）
- [ ] `1C` 调用 `swift export --merge_lora true` 合并并评测关键步数 ckpt（Classic-7 + `Sentinel-800`，含 `AUROC / FNR / 假图有框率`）
- [ ] `Gate 1` 交付三方对照表（官方满血 vs `1-Base` 裸考 vs `1C` 微调）待人工审核

**Step 2：双分支四象限与普通规则基线审计（待 Gate 1 通过后启动）**
- [ ] `2A` Classic-7 逐样本对齐精确 `z_rgb` 与 `z_mmf_v1`，输出拆 FP/FN 四象限、相对原论文 `85.05%` 的 Oracle 提升空间，以及**原始版 + Logit 尺度对齐版**普通规则基线（`Score Avg` / `Max-Confidence` / 固定权参考）
- [ ] `2B` 分歧样本双视角剖析：按数据集 + 内生特征（有框非满屏样本 `in_box_mean - out_box_mean`），**单独输出 `CocoGlide`（1,024 张原生 Diffusion 集）分歧切片表**与传统 PS 集分开对照
- [ ] `Gate 2` 交付双分支互补审计报告，共同拍板下一阶段 VLM `Agent-Arbiter` 方案

---

### v1 -> v2 核心修订对照

| 级别 | 修复项 | v1 隐患 | v2 定稿改法 |
| :--- | :--- | :--- | :--- |
| **P0-1** | `CASIA v2` 计数、域内平衡与域间占比控制 | 误写 `casia2_au.zip` 为 `5,123` 张；用老域 `CASIA2_au` 补现代域 `IMD2020_tp` 会诱发现代域 83% 假图捷径；全量 `CASIA2 (10,246)` 配 `IMD2020 (828)` 存在 `12.4:1` 老域体量压倒现代域、把 `GRPO` 底座洗回老域的风险 | 按实测校验 `7,491` 真 / `5,123` 假；**域内严格 1:1 且严控域间占比**：先跑 `1-Base` 全量 + 5 秒四象限摸底看牌，再决定训练集配比（若底座辨别力已强，将 `CASIA2` 下采样如 `1,000:1,000` 配 `IMD2020 414:414` 做轻量格式对齐；若陌生域偏弱，直接用 `--fr_dir` 混入现代域 `FantasticReality` 补平）；按数据集 × 真假分层随机切 5% `val`（不做 SHA-256 去重） |
| **P0-2** | Step 2 标尺对齐的规则基线与 `CocoGlide` 专项切片 | GRPO 后 RGB 分支 logits 极度过自信（`p_rgb≈0.0001/0.9999`），与温和的 `MMFusion v1` 直接做 `Score Avg / Max-Confidence` 会导致物理分支被一票否决、规则基线失效；Classic-7 传统 PS 占 75% 易掩盖物理分支在 Diffusion 假图上的漏检盲区 | 保留三张直白报表：① 拆开 FP/FN 的默认阈值四象限与相对原论文 `85.05%` 的 Oracle 提升空间；② 无学习规则基线同步汇报**原始版**与**Logit 尺度对齐版**（两路 logit 按各自全局 `std` 归一化 $\tilde{z}=z/\mathrm{std}(z)$ 后过 sigmoid 算 `Score Avg` 与 `Max-Confidence`，附固定权重扫表参考，不搞重型 LODO）；③ 分歧解剖在按数据集 + 内生特征（有框非满屏 `in_box_mean - out_box_mean`）基础上，**单独输出 `CocoGlide`（1,024 张原生 Diffusion 集）切片与传统 PS 集分开对照** |
| **P0-3** | Step 0A 工具图口径与 Step 0B 温度 | 默认 `temperature=0.0` 偏离官方多轮轨迹；统一存 PNG 可能改写原 `.jpg` 的 ELA 残差分布 | 严格复刻官方 `prepare_eval_dataset.py` + `generate_tool_maps.py`（先 `832x` 缩放、按原扩展名存盘、再算工具图）；Step 0B 仅按官方原版 **`temperature=1.0, seed=42`** 跑一遍对齐锚点（不重复烧卡跑 Greedy） |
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
>   - `1B` `ms-swift` 单轮 LoRA SFT（1 epoch，轻量均衡集 ~2,800 条约 `5–8 分钟`，或现代域完整均衡集约 `20–30 分钟`，`bf16 + gradient_checkpointing + --save_only_model true`，`save_steps=50`）：显存 `~16–19 GB`；
>   - `1C` 串行合并 LoRA（`swift export --merge_lora true`，每个 `~8.5 GB`，测完非优步数可清）+ vLLM 单轮生成 + HF 单步 prefill 精确 `z_rgb`：单次评测约 `8–10 分钟`。
> - **Step 2（双分支四象限与普通规则基线审计）**：纯 CPU 统计分析，耗时 `< 5 秒`，显存 `0 GB`。

> [!WARNING]
> **四项已锁定的核心技术设定（零歧义执行基准）**
> 1. **Step 0A 工具图与 Step 0B 锚点协议**：Step 0A 执行前核对官方 `datasets/test/832x` 实际后缀（官方 `prepare_eval_dataset.py` 按原扩展名存盘，不强转 PNG 以防改写 `.jpg` 的 ELA 残差分布）；Step 0B 严格沿用官方 **`temperature=1.0, seed=42`** 只跑一遍对齐锚点。
> 2. **Step 1 数据配比铁律（先摸底看牌、域内严格 1:1、严控老域占比）**：严禁用老域 `CASIA2_au`（7,491 张）去凑平现代域 `IMD2020_tp`（2,010 张），**同时严禁拿全量老域 `CASIA2 (10,246)` 配 `IMD2020 (828)` 形成 `12.4:1`（92.5% 老域）冲刷 `GRPO` 底座**。跑完 `1-Base` + 5 秒四象限摸底后二选一：
>    - **轻量格式/边界对齐模式（底座已强）**：将 `CASIA v2` 下采样（如 `1,000 真 + 1,000 假`）配 `IMD2020 (414 真 + 414 假)`（老域:现代域压至 `2.4:1`，约 2,800 条、~170 步，快速对齐单轮 `<answer>` 与画框，保住 GRPO 原生跨域泛化）；
>    - **现代域均衡扩充模式（陌生集偏弱）**：趁清出 125GB 空间直接启用 `--fr_dir` 拉取现代域 `FantasticReality` 补平 `IMD2020`（如 `FR + IMD2020` 现代域 1:1 搭配适量 `CASIA2` 1:1），不做 SHA-256 去重，支持 `--min-box-side 32` 过滤极小框假图。
> 3. **Step 1 训练配方（对照官方 `sft_notool.sh` 的照抄区 vs 禁抄区）**：
>    - **照抄**：`MAX_PIXELS=1003520`、`--system 'You are a helpful assistant in natural image tampering detection.'`、`experts/build_qa_dataset.py` 的 `<bbox>` + `objects` 原生坐标协议；
>    - **禁止照抄**：绝不照抄 `sft_notool.sh`（给裸底座训专家用）的 `--freeze_llm true / lr=1e-4 / epochs=10`！本任务起点为 `ForgeryVCR/GRPO`，锁定 **`--freeze_vit true --freeze_aligner true --freeze_llm false`**、`lora_rank=16, lora_alpha=32, target_modules=all-linear`、`lr=1.5e-5`、`adam_beta1=0.9, adam_beta2=0.95, weight_decay=0.1`、`num_train_epochs=1`、`eval_steps=100, save_steps=50, --save_only_model true`。
> 4. **Step 2 标尺对齐的规则基线与 `CocoGlide` 切片**：因 GRPO 后 RGB 分支 logits 极端过自信（“嘴硬”），普通规则基线必须**同步汇报原始版与 Logit 尺度对齐版**（两路 logit 各自除以全局 `std` 后再过 sigmoid 算 `Score Avg` 与 `Max-Confidence`，附固定权重 `w∈{0.3,0.5,0.7}` 扫表参考，不搞重型 LODO）；同时单独切出 **`CocoGlide`（1,024 张原生 Diffusion 集）**与传统 PS 集分开对照，重点观察 **`传统真图 Q2-FP` vs `Diffusion 假图 Q3-FN`** 在“物理热力图一片平 + RGB 画框”上的特征重叠度，避免后续拍脑袋写死伤及真图 FPR 或拖垮 Phase 2 占 `78.2%` 权重的 `SID-Set`。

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
- **严格对齐官方 `832×832` 预处理口径**：
  - 执行前核查 `/root/autodl-tmp/ForgeryVCR/` 或 HF 官方 `datasets/test/832x` 的文件扩展名规则（官方 `prepare_eval_dataset.py` 为 `Image.resize((832, 832), LANCZOS)` 并按原扩展名存盘）；
  - 生成与官方一致的 `832×832` 缓存（`img_832_path`），同时在 manifest 中保留 `native_path`（未缩放原图路径）、`orig_w`, `orig_h`, `pixel_area`, `file_ext`, `gt_fake`。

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
  - **Top-20 最大图烟雾压测（`--smoke-largest 20`）**：按 `orig_w * orig_h` 降序抽取 Classic-7 + Sentinel-800 中分辨率最大的 20 张原图（涵盖 DSO `2048×1536`、Korus `1920×1080`、In-the-Wild 2K+ 大图）实测峰值显存与单图耗时；若逼近 24GB 上限，启用确定性滑窗/分块兜底并标记 `tiled_flag`。
- **空间统计量计算顺序（严防下采样抹平小峰值）**：
  - 在**原生全分辨率预测概率图**上先计算图像级 `z_mmf_v1`、`p_mmf_v1 = sigmoid(z_mmf_v1)` 及空间特征（`m_max`, `m_p95`, `area_gt05`, `peak_to_noise`），**计算完毕后再下采样保存 `128×128 uint8` 压缩热力图**（供 Step 2 计算 RGB 框与物理热力图空间重合度）；
  - 输出 `frozen_mmfusion_v1_classic7.json`（并与历史 `e012_phys_summary.json` 做数值一致性核验）与 `frozen_mmfusion_v1_sentinel800.json`。

---

### Component 3: Step 1 — 裸考基线与 `Agent-RGB` 单轮无工具 LoRA (`step1_agent_rgb/`)

#### [NEW] [eval_agent_rgb_singleturn.py](file:///root/autodl-tmp/dr_foagent_clean/step1_agent_rgb/eval_agent_rgb_singleturn.py)
- 统一复用于 **Step 1-Base（Zero-Shot 单轮无工具裸考 `ForgeryVCR/GRPO`）** 与 **Step 1C（微调合并后的 `merged_agent_rgb` 评测）**，保证前后 100% 同口径对比：
  - 使用单轮无工具固定 System Prompt（对齐官方 `sft_notool.sh`：`"You are a helpful assistant in natural image tampering detection."`）与单轮 User Prompt（固定官方 `experts/build_qa_dataset.py` 的 `notool` 模板，**全程不注入任何工具 schema**）；
  - **阶段 1（vLLM 极速生成，6–8 分钟）**：`temperature=0.0, max_tokens=256, stop=["</answer>"]`（配 `include_stop_str_in_output=True`，根除实测在 `in_the_wild` 出现的 Greedy 死循环复读），拿到完整输出文本、`pred_fake`、`pred_boxes`、`format_valid`、`tool_call_leak`，并顺手统计**判假样本有框率（`valid_box_rate`）与满屏废框率（面积 `>= 0.95`）**防止 LoRA 把画框能力训偏；
  - **阶段 2（HF 单步 prefill，2–3 分钟）**：调用 `common/extract_exact_z_rgb.py` 拼 `<answer>` 前向一次拿全词表精确 `z_rgb_exact`（**0 fallback**）；
  - **主判口径**：分类主判与连续分数直接固定为与训练同源的 HF `transformers 4.57.6` 精确 `z_rgb_exact > 0`（不受 `vLLM` 复读或版本漂移影响），`vLLM` 负责假图定位 bbox；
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
     - **现代域均衡扩充模式（若 `1-Base` 摸底显示陌生集偏弱）**：启用 `--fr_dir` 拉取官方 `FantasticReality` 做现代域联合平衡（例如 `FR 3,596 真 + 2,000 假` + 全量 `IMD2020 414 真 + 2,010 假`，现代域合计 `4,010 真 : 4,010 假 = 1:1`，配等量级 `CASIA2` 1:1，确保老域与现代域体量均衡）。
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
  2. **论文消融表标准「普通规则裁决」基线（原始版 + Logit 尺度对齐版，零标签拟合）**：
     - **原始未对齐版**（作过自信现象参照）：直接用原始 `p_rgb` 与 `p_phys` 计算 `Score Avg (0.5/0.5)` 与 `Max-Confidence`；
     - **Logit 尺度对齐版（核心公平基线）**：针对 GRPO 后 RGB 分支 logits 极端过自信（“嘴硬”、`p_rgb≈0.0001/0.9999`）导致物理分支被一票否决的问题，不碰任何测试标签，将两路原始 logit 按各自全局标准差归一化 $\tilde{z}_{\text{rgb}} = z_{\text{rgb}} / \mathrm{std}(z_{\text{rgb}})$、$\tilde{z}_{\text{phys}} = z_{\text{phys}} / \mathrm{std}(z_{\text{phys}})$，再过 sigmoid 计算 **`Score Avg (Aligned)`**、**`Max-Confidence (Aligned)`** 及固定权重 `w ∈ {0.3, 0.5, 0.7}` 扫表参考，给后续 VLM `Agent-Arbiter` 立清楚公平的消融靶子。
  3. **分歧样本（Q2 / Q3）双视角剖析 + `CocoGlide` 原生 Diffusion 专项切片**：
     - **按数据集视角**：快速定位 Columbia、CocoGlide、Korus、DSO 等各自的优势分支与主要错误类型；
     - **`CocoGlide`（1,024 张原生 Diffusion 集）专项分歧切片 vs 传统 PS 集对照**：提前看清物理分支在现代 AI 局部重绘假图漏检（`Q3-FN`）时的真实表现，并**专门将 `传统真图 Q2-FP`（RGB 冤枉判假+画框、物理热力图一片平判真）与 `CocoGlide 假图 Q3-FN`（RGB 抓假+画框、物理热力图同样一片平判真）并排对比内生特征**，摸清两类同形冲突仅靠标量/热力图统计量的重叠度，避免后续设计 `Agent-Arbiter` 时既不会盲信“物理判真”拖垮 Phase 2 占 `78.2%` 权重的 `SID-Set`，也不会盲信“物理平+有框就判假”放爆传统真图 FPR；
     - **内生特征视角**（供下一步 Arbiter 设计使用，推理特征不用 `dataset_name`）：按原图分辨率、压缩格式、双分支分歧差 $|\tilde{p}_{\text{rgb}} - \tilde{p}_{\text{phys}}|$、物理热力图 `peak_to_noise` 统计规律；**仅对有合法 RGB 框且非满屏框（面积 `< 0.95`）的样本**计算框内减框外响应差 **`in_box_mean - out_box_mean`**（多框取并集，无框或满屏框显式跳过，彻底杜绝除零与 `NaN`）。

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
   # 跑 10 step 训练冒烟：确认有效序列长度零截断、Loss 正常下降且峰值显存 < 22 GB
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
| **Gate 1** | 三方逐集对照表（官方满血多轮 vs **1-Base Zero-Shot 单轮裸考** vs **1C 单轮 LoRA**），单独列出 **`CASIA1`**、**`Non-CASIA1 6 集均值`**、Classic-6 Macro FPR、AUROC、FNR、ECE、**假图有框率/满屏废框率**及 `Sentinel-800`（仅看 RGB） | ① 优于 `1-Base` 与官方实测（`Non-CASIA1 W_ACC 75.58%`），`Non-CASIA1 AUROC` 与各集 FNR 不塌；② `Classic-6 Macro FPR <= 15.0%`（较官方 `25.40%` 显著压降；`<= 8.0%` 留作 Step 2 + Arbiter 联合目标）；③ `format_valid >= 99.5%`、`tool_call_leak <= 0.5%`、**假图有框率 `>= 98%`（无满屏废框异常）**、`exact z_rgb fallback = 0%`；④ `Sentinel-800`（RGB 单分支）无崩塌 | 对比 `step-50/100/150/200` 早期 ckpt 排查是否过拟合或画框退化；若确属陌生域遗忘，启用预留 `--fr_dir` 开关混入现代域 `FantasticReality`（各库内部严格 1:1 且控老域占比）重训 |
| **Gate 2** | ① 拆开 FP/FN 的默认阈值四象限逐集表 + 相对原论文 **`85.05%`** 的事后 Oracle 提升空间；② **原始版 + Logit 尺度对齐版**普通规则融合基线表（`Score Avg` / `Max-Confidence` / 固定权参考）；③ 分歧样本双视角剖析 + **`CocoGlide`（原生 Diffusion 集）vs 传统 PS 集分歧切片**（并排对照 `传统真图 Q2-FP` 与 `Diffusion 假图 Q3-FN`） | ① 确认双分支理论 Oracle 显著高于原论文 Table 1 **`85.05%`**（具备充足提升空间）；② 明确尺度对齐后的公平规则融合基线、Q2-FP/Q2-FN 救援空间、Q3 保护空间与 `CocoGlide` 专项切片结论（`Sentinel-800` 832x 压缩图不混入物理结论） | 基于该诊断报告共同拍板下一阶段 VLM `Agent-Arbiter` 的输入特征、触发条件与训练数据集设计，并规划 Phase 2 完整 9-bench（25,588 张原生图）补齐 |
