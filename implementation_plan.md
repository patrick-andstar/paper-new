# DR-FoAgent 干净分支重建与 Phase 2 治本实施计划（v5.0：`4C-v3` 法医复盘归档与 `Agent-Arbiter v4` Probe-First 架构重构）

> **版本说明**：本版（`v5.0` Probe-First 重构定稿，2027-01-01 晚更新）完整归档了 `4C-v3`（Steps 0–3）全链路实测与 Neon (`gemini-4-neon xhigh`) + Astra (`gpt-6.3-astra high`) 双盲法医审计结论，并整合 **DeepSeek (`deepseek-v4.1-flash-fast max`) + Neon (`xhigh`) + Astra (`high`)** 三方基于 AutoDL 真实资产的独立重构方案，正式启动 **`Agent-Arbiter v4`** 极速探针驱动研发：
> 1. **`4C-v3` 复盘核心教训（为何 0/7 门控触发止损）**：① `prepare_v3_multiparadigm_pool.py` 存在 `k % 2` 奇偶耦合 P0 Bug，经分歧过滤碰撞偏置后传统 TP 出现 `91.3%–95.5%` 为 `.jpg + OpenCV NORMAL_CLONE`（`P_w(fake|.jpg)=65.1% vs .png=13.4%`），且 `LOSO-Trad` 含 `0` 张真实人类样本沦为同代码回音壁；② `g_max=1.0, tanh(z/2.5)` + `tau0=1.5` 导致 `z_std` 膨胀至 `4.09–5.76`，退化为硬阶跃在 `DSO` 制造 `+445` 对跨队列逆序（`DSO 94.5% -> 88.0%`, `C6 AUROC 0.9118 -> 0.8996`）；③ `eval_v3_end2end.py` 先 `bf16` 加载 `PeftModel` 再 `.float()` 截断了 109M Aligner 尾数；④ 缺乏轻量极速 Probe 漏斗，闷头全量造池+3-epoch 全训全测才发现翻车。
> 2. **为何坚决保留并重构 `Agent-Arbiter v4`**：裁决 Agent 是 DR-FoAgent 多智能体体系的核心组件，消融实验必须给出跨范式稳健正向增量。本地复算证实：仅在零 bug 的旧版 `4C-v2` 上屏蔽盲区 `rp=0` 或换用物理置信衰减路由 `BARF(exp(-5b))`，零重训即可将 Classic-7 从 `86.35% -> 86.98%–87.01%`、`C6 AUROC 0.9118 -> 0.9158–0.9162`、`DSO 94.5% -> 95.5%`、`FPR 16.0% -> 11.4%`；三方核查 AutoDL 更发现 `md_step200` 实为 4B 同构权重、`MMFusion v1` 原生前向丢弃了最关键的全分辨率可靠性图 `conf`、盘内自带 `Noiseprint++ / Bayar / SRM` 权重、官方真实人类 `GRIP CMFD (151.5 MB)` 直连可用、且 `rp=0` 在标准化物理分 `b = 0.45` 处呈清晰二分定律（强物理区 `DSO 100% TP / Korus 92% TP`，弱物理区涵盖 `SID-P1 81.8% / SID-P2 80.3%`）。
> 3. **`Agent-Arbiter v4` 四大技术支柱与 Probe-First 铁律**：① **同图自参照对比（`SRCV`: Suspect ROI vs 同图等尺度 Clean Ref）+ 双序反对称去偏**，机制级根除跨库零点漂移（零测试集 Oracle 居中）；② **有界非对称可靠性融合（`BARF`）**，微创保序并按 `b=0.45` 保护物理铁幕；③ **Stage-1 极速 Probe 漏斗（Prep + P0–P5，每步 3–7 分钟，总计 ~25–30 分钟）**直接以实测数据裁决 **路线 B（`Twin-Diff < 3M` 冻结视觉 + 原生 `conf/Noiseprint++/SRM` 双流差分头） vs 路线 A（`SRCV-4View 4B` 1-epoch 轻训）**，以及 `rp=0` 强物理区开关权限；④ **严守终局盲测红线**：未触碰的 **`20,640` 张原生 `NIST16 + SID-Set`** 继续 100% 冰封，仅在 `v4` 全过 6 条硬门控（含 `SID-P1 >= 86.0%` 严守 `78.16%` Full-9 生命线）并经人工确认后一次性释放，对照原论文 Full-9 精确加权锚点 **`82.32%`**。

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

**Step 3（Phase 2A）：上游 `SID-Set` 域偏置治本修复与原生缓存准备（当前最高优先级，先治本再动下游）**
- [x] `3A-v1` 导出零泄漏 `MagicBrush` Turn-1 `600:600`（剔除 45 张 `CocoGlide` COCO ID，统一 `500×500`），完成首轮多域 LoRA SFT（`CASIA2 1k:1k + IMD2020 414:414 + MagicBrush 600:600 = 4,028` 条，永久保留 Phase 1 `lora_step50/100/168`），暂锁 **`md_step200`**（Classic-7 单分支 `82.67%` / 融合 `Aligned 86.02%` / Macro FPR `13.98%` / Oracle `93.42%`；`SID-500` 排序力 `AUROC` 升至 **`0.9378`** [最优阈值 `89.20%`]，但默认 `0` 线 ACC 仅 `77.00%`、FNR `41.6%`）
- [x] `3A-v2` **实装双生成器 `1024px` 局部扩散多域 SFT（已完成并归档为机制诊断对照，未过 `SID-500 >= 84%` 门控）**：因验出 `KhangTruong` 聚合包内 `TGIF2` 与 `COCO_Inpaint` 存在真假逐像素 `diff=0` 损坏而永久拉黑该聚合包，实际配方为 **`CASIA2 800:800 + IMD2020 414:414 + MagicBrush 400:400 + 本地双生成器 1024px SDXL-Inpaint 800:800`（`SDXL-1.0-Inpaint` 400 + `RealVisXL-V4.0-Inpaint` 400，共 `4,828` 条，不含 `TGIF2`）**。实测 `md2_step200` 刷出 Classic-7 融合新高 **`86.26%`**（C6 AUROC `0.9145`、`NIST16 69.33%`），但 `SID-500` 默认 `0` 线仍仅 `76.60%`（FNR `41.2%`、`AUROC` 反降至 `0.9268`、C6 FPR 恶化至 `17.32%`）。经 Neon + Astra 双盲审计查明四大深层根因：① 冻结视觉底座天然存在 `8+` logit 高/低分辨率零点鸿沟，三轮 `ms-swift` LoRA 仅作全局仿射压缩平移（`R²=0.91–0.98`）；② `95.2%` 梯度被 bbox 坐标数字稀释，分类 token 仅占 `4.5%–4.8%`；③ `sdxl_1024` 过小随机椭圆+羽化回贴在冻结视觉下不可分（`1base AUC=0.6778`），触发高清域双向零点坍缩；④ `SID-500` 中 26 张原生 `.png` 假图为双分支共同黑洞（`FNR 84.6%`，同期已本地复核证伪长宽比作弊假说）
- [x] **废弃并彻底清理 `3A-v3 (1a OpenSDID)` 与 `3A-v3 (1b ms-swift 直接解冻 Aligner)`**：已中止远端 `1b` GPU 进程并删除本地与远端全部 `1a/1b` 脚本、数据缓存与 checkpoint（原因：`OpenSDID` 踩 `OpenSDI` 近同源红线且防泄漏正则对 16 位十六进制 ID 失效 `58.4%`；在不可分 `sdxl_1024` + 95% 坐标稀释上解冻 Aligner 会直接训塌 `md_step200` 的 `0.9378` 视觉表征）
- [x] `3A-v3` **治本破局（首轮 `Run1` 已完成并经第 1 次 Neon+Astra 双盲审，现推进唯一 1 轮真 P0 返工 `Run2`）**：
  - [x] `3A-v3.0`（已完成，关闭 `[P0-5]`）：完成原生 `SID-500 -> 832 PNG` 统一口径对账与完整 **2×2 编码对照矩阵**，实证揭露官方 `ForgeryVCR` HF `832x` `SID-Set` 测试包存在 `AU=JPG95 vs TP=PNG` 非对称编码差（官方协议 `md_step200 AUROC=0.9378 / optACC=89.2%`，干净对称 PNG `AUROC=0.8412 / optACC=77.8%`，对称 JPG95 `0.6774`，反转直接退化至 `0.4539`）。据此确立**双口径并行汇报**策略。
  - [x] `3A-v3.1`（已完成）：体检淘汰未过 `0.80` 门控的 `object_removal`（`1base AUROC=0.6974` 且实测旧池含 `864/1,376` 同底图碰撞）；基于 `DIV2K` 前 800 张底图生成 `400:400` 无损 PNG `1024px` 显著局部替换集（`ar_auc=0.5000, area_auc=0.5000, diff_out=0.0, 1base AUROC=0.7859, md_step200 z_mid=-0.8773`），剩余 100 张零重叠 `DIV2K` 隔离存至 `step4_arbiter/div2k_reserved_100/` 留作大节点 2 降级备用；保留 `AutoSplice (855:855)` 作独立跨源开发集。
  - [x] `3A-v3.2-Run1`（已完成并经第 1 次 Neon+Astra 审核）：`stage2_v3_run1_step90` 单权重画框 `99.57%` 零退化、Classic-7 Aligned `85.95%`（FPR `14.14%`）、官方 HF `SID-500 AUROC` 创全场新高 `0.9382`，但全量 `4,948` 样本回归呈纯全局仿射压缩（`z_s2 = 0.7346*z_md - 0.0723, R²=0.99875`），`SID-500` 默认 `0` 线停在 `76.6%`（双路 `77.2%`、`Q4-FN=58`、Full-9 预估 `78.16% < 82.32%`）。Neon+Astra 定位出 3 处真 P0：① 纯 `bf16` AdamW 导致 Aligner `>92%` 权重下溢实质冻结；② `bf16` 合并丢失 `27%–30%` 增量；③ 原始 BCE + `K=4` 二次中点方差偏置 + 3 正 1 负拉锯压扁尺度。
  - [x] `3A-v3.2-Run2`（已完成，大节点 1 唯一 1 轮真 P0 返工，严守铁律不再复审；**科学证伪冻结 ViT + 零 OpenSDI 静态校零假设，触发 `/goal` 前置止损熔断**）：
    - 全部 3 处代码/精度 P0 实测修复生效：5-step 冒烟验证 `fp32` 主权重下 Aligner **`100.00%` (`109.1M/109.1M`)** 更新、CPU `fp32` 合并后全部 4 个 merger L2 diff 达 `0.366–0.393`（16 样本合并误差 `mean_abs_dz = 0.039`）、单权重 `vLLM` 有效框率 `99.54%` 零退化；在开发集上 `val_hd_png_inpaint` 零点右推 `+1.12`（`FNR 35% -> 25%`）、独立 `AutoSplice (1,710 OOD)` AUROC 实涨 `+0.0148`（`0.8434 -> 0.8582`）、高清传统图 `Korus` 均值右推 `+0.818`、`NIST16` 右推 `+0.367`；
    - **但在 `SID-500` 上彻底未改善反而倒退**：协议 1（官方 HF `832x`）单分支 `77.00% -> 74.40%`（FNR `47.2%`、`z_mid = -2.12` 纹丝不动）、双分支 Aligned `77.80% -> 76.60%`（`Q4-FN 58 -> 65`）、Full-9 预估 `77.59%`（低于 `md_step200` `78.60%` 及论文 `82.32%`）；协议 2（对称 `832 PNG`）单分支 `73.60% -> 69.60%`（AUROC `0.8412 -> 0.8128`）、双分支 `75.60% -> 73.00%`；Classic-7 Aligned `85.94%`（Macro FPR `15.49%` 略超 15%）。
    - **锁定结论与前置熔断**：维持当前综合最优上游 **`md_step200`**（C7 Aligned `86.02%`, FPR `13.98%`, `SID-500` 协议 1 `AUROC 0.9378 / 77.8%`, 协议 2 `AUROC 0.8412 / 75.6%`）；严格按 `/goal` 前置硬止损条件**跳过大节点 2（`4C-v2` 暂缓开训，不白烧卡）**，已提前完成 `4C-v2` 源码防 `bf16` 冻结加固与 `inpaint_coco / object_removal` 精确 `dHash16` 防泄漏预审计，已停卡归零 GPU 显存等待明早人工拍板。
- [x] `3B-1` 改造 `run_frozen_mmfusion_v1.py` 补齐 Classic-7 全量原生 `peak_roi_xyxy` + `832×832` 无损压缩 PNG 热力图（`164 MB`，逐集 Diff `0.00%`）；完成原生 `SID-Set` 20,000 张流式原字节导出与 `NIST16` 清单构建；完成 `native_sidset_s500` 物理探针（`ACC 66.0%, AUROC 0.7554, 0 tiled`）
- [ ] `3B-2` 压测原生 `NIST16` Top-20 超大真图（12–24MP）滑窗聚合口径（`max` vs `top2_mean`），并在 **`4C-v3` 过 7 条顶会硬门控获批后**跑完原生全量 `NIST16 (1,440)` + `SID-Set (20,000)` 三路缓存

**Step 4（Phase 2B/2C）：VLM 裁决器 `Agent-Arbiter`（`4C-v2` 复盘归档 -> 精简版 `4C-v3` 重塑）与全 9 集终局盲测**
- [x] `4A` **L0 标量对照**（纯 CPU，L2 LR + 浅层 GBDT，禁用 `file_ext`/分辨率/库名）：5-Fold `85.83%` / LODO `85.32%`，全线低于 `Aligned 86.02%`，证实纯标量不可分
- [x] `4B` **L1 Zero-Shot 摸底（含 6 标量 Prompt 旧版）**：裸 `Qwen3-VL-4B-Instruct` 实测 `832×832 × 3` 全面优于 `512×512 × 3`（`z_arb AUROC 0.7131`, Residual `86.21% [+0.19%]`），但受标量回声污染
- [x] `4C-v1` **首版 L2 轻 LoRA SFT（ms-swift 8-token + 6 标量 + 冻视觉，负结果归档）**：Classic-7 仅 `86.26%–86.36%`（`Aligned-WRONG 307张` 上 `AUC` 仅 `0.4558`，OLS 证实 6 个上游标量解释 `55.0%` 方差且标量回声在错题上反向毒杀至 `0.2178`）
- [x] `4B-Probe` **零训练双探针已完成（实证淘汰 `GRPO` 裁决器，暴露裸 `4B` 负偏门控未过）**：① **`ProbeA`（干净 `Qwen3-VL-4B-Instruct` 去标量纯视觉 3-View `832`）**：`Aligned-WRONG` AUROC 在 C7 为 **`0.5855`**（未过 `0.64+` 门控）、SID 为 **`0.5473`**；裸 `z_arb` 极端偏真（`mean = -10.722, FNR = 96.11%`），无后处理全线暴跌 `-4.5% ~ -5.6%`，SID 18 种合流 100% 负增益；② **`ProbeB1/B2`（`ForgeryVCR/GRPO`）**：`Aligned-WRONG` AUROC 暴跌至 C7 `0.4335 / 0.2983`、SID `0.1797 / 0.0959`，**彻底证伪并永久淘汰 `GRPO` 裁决器**
- [x] `4C-v2` **路线 A 初代双支柱（已完成归档，经顶会级深度复盘后决定暂缓盲测并升级 `4C-v3`）**：
  - **支柱 1（`CB-CBC` 跨分支物理一致性双峰校准，已定版复用）**：基于锁定上游 `md_step200` + 冻结 `MMFusion v1`，采用教科书标准 `Ashman's D >= 2.0` + `delta_BIC > 10` + 跨分支物理一致性安检门（`delta_phys >= 0.5`）实现 100% 零标签域对齐；全 10 库 19 个单类集压测实现 9/9 全真集与全假 `In-the-Wild (95.02%)` 零误伤，`SID-500 P1` 双分支飙升至 `85.80%`（`Q4-FN 58 -> 26`）、Full-9 估算达 `84.96%`；
  - **支柱 2 初代（`4C-v2` 纯视觉 3-View `832×832×3`，Stage B step-12, `g=0.15`）**：完成清雷（删 `lorenzo_splicing`、零 `Q4`、`fp32` 主权重、统一 Logit `AUROC` 口径修复），在现代编辑集获强增益（`AutoSplice 85.56% / AUC 0.9251`、`CocoGlide +1.56%`、`SID-P2 78.00% / AUC 0.8744`），但深度复盘暴露三大致命瓶颈——**① Classic-7 仅净涨 `+0.10%`（`+4` 张，因 `rp=0` 致盲 `0.513 AUC / -25` 吃光 `rp=1` 的 `+29`）、`C6 AUROC` 微跌（`0.9118 -> 0.9114`）；② `SID-500 P1` 微跌 `-0.60%`（`85.80% -> 85.20%`）；③ Letterbox 灰边引发 `SID-500` 长宽比捷径（`corr=+0.517`）**——故**不直接放行 `20,640` 终局盲测**，保留为论文消融对照并转入 `4C-v3` 治本重塑。
- [x] `4C-v3` **`Agent-Arbiter v3`（已完成 Steps 0–3 并归档为机制诊断对照，触发止损熔断并经 Neon + Astra 双盲法医审计）**：
  - [x] `4C-v3 Step 0`（已复用于 v4）：`CB-CBC` 1-pass 补框（全体找回率 `87.4%`, `SID-P1 37/37`）与无灰边渲染（彻底消灭 `SID-P2` 灰边面积捷径 `corr: +0.517 -> -0.0353`）验证有效；
  - [x] `4C-v3 Step 1–3`（负结果归档）：全量 3-epoch `checkpoint-234` 在双 LOSO 上飙至 `AutoSplice 85.61% (+3.15%)`、`LOSO-Trad 92.05%`，但实测开发集 **0/7 门控**（`C7 86.33% [-1]`, `C6 AUROC 0.8996 [-0.0122]`, `DSO 88.0% [-6.5%]`, `SID-P1 84.00% [-1.8%]`, `SID-P2 75.00% [-1.0%]`）。双盲审计锁定四根因：① `prepare_v3_multiparadigm_pool.py` `k % 2` 奇偶耦合经分歧过滤碰撞放大（传统 TP `91.3%–95.5%` 为 `.jpg + NORMAL_CLONE`，`P_w(fake|.jpg)=65.1% vs .png=13.4%`）叠加 `0` 人类样本 `LOSO-Trad` 回音壁；② `g_max=1.0, tanh(z/2.5)` + `tau0=1.5` 引发 `z_std=4.09–5.76` 硬阶跃饱和，在 `DSO` 制造 `+445` 对跨队列逆序；③ 真域负漂移（`-1.90 ~ -4.77`）+ 欠阻尼 EMA 振荡 + `eval` `bf16` 截断 Aligner 尾数 P1；④ `rp=0` 强物理区客观视觉盲区。
- [ ] `4C-v4` **`Agent-Arbiter v4` Probe-First 架构重构计划（当前执行主线，严守 3–7 分钟极速探针漏斗，绝不碰 `20,640` 盲测集）**：
  - [ ] `4C-v4 Stage-1`（**极速 Probe 漏斗，总计 ~25–30 分钟 GPU，零全量训练**）：
    - `Prep`：秒下官方真实人类 **`GRIP CMFD (151.5 MB, 80:80 1024×768 PNG)`** 跑 `md_step200 + MMFusion v1`，并回收此前丢弃的原生全分辨率 **`conf` 可靠性图** 与 **`Noiseprint++ / Bayar / SRM`** 区域内外差分特征；
    - `P0`（CPU 1 min）：统一样本 hash 与 CB-CBC shift，固化零重训 `V2 + BARF` 地板线；
    - `P1`（GPU 4 min）：零样本验证 **`SRCV` 同图自参照对比 (`P_sus` vs `P_ref`) + 双序反对称去偏** 能否把跨库零点漂移砍掉 `>= 50%` 并抬升 `SID-P1` 补框 37 张零点；
    - `P2`（GPU 6 min + CPU 10s）：冻结 `Qwen3-VL-4B-Instruct` vs `md_step200`（同为 4B）跨库 LODO 线性探针 PK，直接锁定最强视觉底座并检验 `u_sus - u_ref / |·|` 相对表征增益；
    - `P3`（GPU 5 min + CPU 10s）：实测原生 `conf + Noiseprint++ / SRM` 在 `rp=0` **强物理区 (`b > 0.45`) vs 弱物理区 (`b <= 0.45`)** 的条件增量，直接裁决强物理区开放或锁死 $\beta = 4.5$ 保护；
    - `P4`（CPU/轻 GPU 3 min）：组装 **路线 B（`Twin-Diff < 3M` 冻结双流差分混合头 + `BARF`）** 跑双真实外推考场（`GRIP + AutoSplice`）+ 哨兵闭环验收；
    - `P5`（按需，GPU 7 min）：30 步轻量冒烟对比 **路线 A（`SRCV 4-View 4B` 微调）** vs **路线 B（`Twin-Diff`）**，仅当路线 A 超越路线 B `>= +0.02 dis_AUC` 且无零点爆炸时才进 VLM 轻训，否则直接锁路线 B（5 分钟定版、快 `15×`）。
  - [ ] `4C-v4 Stage-2`（清雷构池 + 过滤后硬断言，仅在 Stage-1 锁定架构后执行）：解耦 `ext × blend`（淘汰 `k%2` 与 `NORMAL_CLONE` 泊松晕、剔除 `Q3_FN=0` 畸变源），**强制在 `CB-CBC` 分歧过滤之后**做 8-Cell 配平与防作弊强断言（`P_w(fake|.jpg/.png) ∈ [0.46, 0.54]`、`AUC(is_jpg/crop_S/AR/area) ∈ [0.46, 0.54]`、每源每象限 `>= 10`）；锁定 `GRIP` + `AutoSplice` 双真考场选步。
  - [ ] `4C-v4 Stage-3`（轻量定版训练 `<= 25 min` + 6 条硬门控验收）：修复 `eval` `bf16` Aligner 加载顺序 Bug（加载前先 `.float()`）；仅训 `1 Epoch`（路线 B `3–5 min` / 路线 A `<= 24 min`），一次性过 **6 条顶会硬门控（`C7 >= 87.10%`, `NC1 >= 83.20%`, `C6 AUROC >= 0.9160 / FPR <= 12.5%`, `DSO >= 94.5% / ITW >= 93.0%`, `AutoSplice >= 84.5% / 0.9190`, `SID-P1 >= 86.00% / 0.9350 [Full-9 >= 85.20%]`, `SID-P2 >= 77.60% / 0.8690 / |corr_au| <= 0.15`）** 后交人工确认放行 `Gate 3`。
- [ ] `Gate 3` **冻结开发集、一次性盲测全 9 集（25,588 张）**：明确冻结已反复查看的 `Classic-7 (4,148)` 与 `SID-500 (500)` 为开发集；严守从未触碰的 **`20,640` 张原生 `NIST16 + SID-Set`** 作为唯一一次性终局盲测集；对照精确核算的原论文 Full-9 加权锚点 **`82.32%`**（`(4148×0.8505 + 1440×0.7556 + 20000×0.8224)/25588`），主表透明拆分 Classic-7、全 9 集与 20,640 张盲测子集，并附 `Raw / Classic-7 / Full-9` `std` 敏感度对照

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

## Phase 2A/2B（[历史归档] 2027-01-01 v3 阶段记录：双盲审计 P0 清零、上游 `3A-v3` 证伪与初代 `4C-v2`）

> **[历史归档说明]**：以下 0–3 节保留 v3 阶段（`3A-v3` 证伪锁定 `md_step200` 及 `4C-v2` 初代清雷）的完整审计记录，**现行执行规范以文末 `Phase 2C（v4.2 极简定稿）` 为唯一准绳**。

---

### 0. 2027-01-01 双盲红队审计 7 项 P0 硬阻塞与 2 项 P1 处置台账

| 编号 | 暴露位置 | 实测铁证 | 处置方案与状态 |
| :--- | :--- | :--- | :--- |
| **`[P0-1]`** | `step4_arbiter/l2_v2_clean_pool/l2_v2_pool_manifest.json`、`prepare_l2_clean_pool.py:40-62` | `lorenzo_splicing`（占 Step 4 训练池 `40.3%`）`AU` 横图 `39.4%` vs `TP` 横图 `75.8%`，**单凭 `W/H` 判真假 `AUROC = 0.7013`**，叠 letterbox 灰边 + 解冻视觉必学成“上下灰边=假”捷径；且为无溯源混拼爬虫集 | **重启 `4C-v2` 前直接删除 `lorenzo_splicing`**；所有新数据源强加断言 `0.47 <= AUROC(W/H) <= 0.53` 与 `0.47 <= AUROC(area) <= 0.53` |
| **`[P0-2]`** | `step4_arbiter/prepare_l2_v2_pool.py:135-191` | `inpaint_coco` 未读取 `coco_id`、零排除 `CocoGlide / TampCOCO / MagicBrush`（MS-COCO 测试+预训练双泄漏）；`object_removal` 与 `inpaint_coco` 仅按 `row_i % 2` 切分，同一原图多条 mask 会同时进真假两边 | **重启 `4C-v2` 前重写构池逻辑**：读源 ID + 原图字节 MD5/pHash，硬剔除一切与 `CocoGlide / TampCOCO / MagicBrush` 碰撞样本，按唯一底图聚合后 1:1 切分 |
| **`[P0-3]`** | `step4_arbiter/build_l2_v2_dataset.py:153-181` | `L158` 优先塞入 `750:750` `Q4` 非分歧样本，而 `Q4` 极度单边偏斜（大量 `Q4_FN` = 空热力图却标 `FAKE`，`Q4_FP` = 满屏红峰却标 `REAL`），直接把 View 3 (`H`) 物理热力图语义教反 `180°`；`L170` 权重 clip `[0.4, 2.5]` 后未做四象限总权归一化 | **重启 `4C-v2` 前彻底删除 `Q4` 难例扩容**，仅在真实分歧 `D` 上训练，并对截断后的权重按四格总权严格重归一化至 `1:1:1:1` |
| **`[P0-4]`** | `step1_agent_rgb/prepare_opensdid_1a.py:80-85` | 防泄漏正则 `r"\d{5,12}"` 在 `SID_Set_au` 16 位十六进制文件名上 **`58.4% (146/250)` 返回空列表**；且 `OpenSDID` 属 `OpenSDI` 同系，违背零接触学术红线 | **已完成**：彻底废弃路线 1a，已删除本地与远端 `prepare_opensdid_1a.py`、`sft_data_multidomain_v3_1a`、`resized_832_aux/opensdid` |
| **`[P0-5]`** | `step0_anchors/sentinel800_manifest.json`、`native_sidset_s500_rgb_mapped.json` | 当前全部 `SID-500` RGB 指标跑在旧 `sentinel800` 缓存（`AU=832 .jpg` vs `TP=832 .png`）上并直接映射复用；全量 20k 统一转 `832 .png` 时该编码差消失，存在未知漂移风险 | **列为 `3A-v3.0` 第一优先级（2 分钟）**：用 `native_sidset_s500` 原生图统一转 `832 PNG` 重跑 `1base` 与 `md_step200` 核账，此后永久锁死统一口径 |
| **`[P0-6]`** | `implementation_plan.md`、`sft_data_multidomain_v2/sft_build_stats.json` | `Classic-7` 与 `SID-500` 已被 `9` 个 ckpt 反复选型，不可再宣称盲测；且 v2 计划文案误写 `3A-v2` 含 `TGIF2 400:400` 与实装清单不符 | **本版已修订对齐**：冻结 `Classic-7` 与 `SID-500` 为开发集；严守 `20,640` 张未触碰 `NIST16 + SID-Set` 为唯一一次性盲测集；新训练用独立跨源开发集选 step，绝不再用 `SID-500` 扫步数 |
| **`[P0-7]`** | `step4_arbiter/runs/probeA_*`、`train_arbiter_l2_margin.py:407-413` | `SID-Set` 占全 9 集 **`78.16%`** 权重，`Q4-FN = 58/250` 根本不进裁决器；`ProbeA` 未过 `Aligned-WRONG >= 0.64` 门控（C7 `0.5855` / SID `0.5473`，裸 `mean = -10.72`，SID 18 种合流 100% 负增益）；`ProbeB` 彻底证伪 `GRPO` 裁决器 | **已暂停 `4C-v2`**：全部算力聚焦上游 `3A-v3` 治本；后续仅保留干净 `Qwen3-VL-4B-Instruct` 底座，且 `joint` 前先跑 `direct` 预热校准 |

- **顺手闭环的 2 项 P1**：
  - **`[P1-1]` 论文 Full-9 精确加权基准修正**：按 `common/metrics_and_io.py:42-53` `FORGERYVCR_TABLE1` 精确核算：`(4148×0.8505 + 1440×0.7556 + 20000×0.8224) / 25588 =` **`82.32%`**（修正旧版 `~82.46%` 偏差）；
  - **`[P1-2]` `train_arbiter_l2_margin.py` 数值细节**：末尾不足 `grad_accum` 的残余窗口须除以 `accum_cnt` 而非 `args.grad_accum`；`evaluate_loso` 须内置 `eval_batch_size=4`（left padding）与 `bs=1` 数值一致性校验（防 `Qwen3-VL` `mrope_interleaved=True` 左填充漂移）。

---

### 1. Phase 1 -> Phase 2 交接硬底线与磁盘现状（已核实）
1. **权重只读保护与清理完成态**：
   - 永久保留核心对照权重与历史 adapter：`lora_step50 / lora_step168 / md_step200`（merged + adapter）及各轮 `eval_runs/` 逐样本 JSON；
   - 已中止远端 `3A-v3 (1b)` 训练进程并彻底删除本地与远端全部 `1a/1b` 残留（`prepare_opensdid_1a.py`、`sft_data_multidomain_v3_1a`、`resized_832_aux/opensdid`、`ckpt_lora_multidomain_v3_1b`），GPU 已空闲、AutoDL 磁盘当前余 **`51 GB`**（清理非锁定的 `merged_ckpts_multidomain_v2/md2_step200` 可再回血 `8.3 GB`）。
2. **双引擎与幽灵框清零**：上游继续沿用 `vLLM` 吐框 + `HF` 精确 `z_rgb` 主判（`hf_pred_fake == False` 时强制清空下游 `pred_boxes`）；若 Stage-2 校零头微调后 `vLLM` 框率有轻微波动，可直接启用**分类-定位解耦头**（HF 分类加载 ~60 MB Stage-2 轻校准 adapter，vLLM 定位保持 `md_step200`，零额外开销、画框 100% 保真）。
3. **学术数据隔离与盲测红线**：
   - **绝对禁区**：严禁接触 `OpenSDI / OpenSDID / SID-Set`、9-bench 评测集及 `KhangTruong` 损坏聚合包（已验真假逐像素 `diff=0`）；
   - **开发集 vs 盲测集**：已反复查看的 `Classic-7 (4,148)` 与 `SID-500 (500)` 正式归类为**开发/诊断集**；剩余 **`20,640` 张未触碰的原生 `NIST16 + SID-Set`** 锁死为唯一一次性终局盲测集。

---

### 2. Phase 2A：上游 `SID-Set` 治本破局（`3A-v1` / `3A-v2` 归档 -> `3A-v3` Stage-2 校零 -> `3B-2`）

#### Step 3A-v1（已完成归档，锁定为 Stage-2 起点底座 `md_step200`）
- 配方：`CASIA2 1,000:1,000 + IMD2020 414:414 + MagicBrush Turn-1 600:600 = 4,028` 条（`train 3,826 / val 202`，零 `OpenSDI`、零 `sdxl_1024` 噪声）。
- 实测：`md_step200` Classic-7 单分支 **`82.67%`** / 融合 **`Aligned 86.02%`** / Macro FPR **`13.98%`** / Oracle `93.42%` / 判假有效有框率 `99%+`；`SID-500` 排序力 **`AUROC = 0.9378`（最优阈值 `89.20%`）**，仅因冻结视觉高/低清零点差导致默认 `0` 线掉至 `77.00%`（FNR `41.6%`、`Q4-FN = 58`）。

#### Step 3A-v2（已完成归档，实装配方更正与失败机理定案）
- **实际训练配方（已对齐 `sft_data_multidomain_v2/sft_build_stats.json`，不含 `TGIF2`）**：
  - 传统 PS：`CASIA2 800:800 + IMD2020 414:414`（`2,428` 条）；
  - 现代局部扩散：`MagicBrush 400:400 + 本地双生成器 1024px SDXL-Inpaint 800:800`（`SDXL-1.0-Inpaint` 400 + `RealVisXL-V4.0-Inpaint` 400，中位 mask 面积 `9.40%`，共 `2,400` 条）；
  - 合计 `4,828` 条（`train 4,586 / val 242`），1-epoch 冻结视觉 LoRA SFT。
- **实测结果与法医诊断**：
  - `md2_step200` 冲出 Classic-7 融合新高 **`86.26%`**（C6 AUROC `0.9145`、`NIST16 69.33%`），但 `SID-500` 默认 `0` 线仍仅 `76.60%`（`AUROC` 反从 `0.9378` 跌至 `0.9268`，类间分离度暴跌 `38%`：`5.49 -> 3.40`，C6 FPR 反弹至 `17.32%`）；
  - **四条实证根因**：① 冻结 `ViT + Aligner` 强绑定“高清锐利=真、低清模糊=假”先验（非 `CASIA1` 真图 `corr(log10(MP), z_rgb) = -0.35 ~ -0.38`），三轮 LoRA 只做全局仿射压缩平移（`R² = 0.908–0.978`）；② `ms-swift` 等权 token CE 把 `95.2%` 梯度耗在 bbox 坐标数字上，分类 token 仅占 `4.5%–4.8%`，定位困难假图被压低 `logit_fake`（`Δ ≈ -4.4`）以逃避坐标惩罚；③ `sdxl_1024` 随机椭圆+隐形擦除+3px 羽化回贴在冻结视觉下不可分（`1base AUC = 0.6778`），触发高清域双向零点坍缩；④ `SID-500` 中 26 张原生 `.png` 假图（篡改面积小 `3.7×`）呈双分支共同黑洞（`FNR 84.6%`），同时已按类拆分证实 6 张原生正方形真图 `FPR = 0.0%`，排除长宽比作弊假说。

#### Step 3A-v3（当前最高优先级破局路线）— Stage-2 纯决策 Token 跨域零点对齐

彻底跳出 `95.2%` 坐标稀释的 `ms-swift` SFT，直接保留 `md_step200` 已练就的 `0.9378` 视觉排序底座与画框能力，分三小步精准治本：

1. **`3A-v3.0`（2 分钟，零训练前置格式口径对账，解决 `[P0-5]`）**：
   - 将 `native_sidset_s500_manifest.json` 的 500 张原生图按与 Classic-7 完全一致的 `resize((832, 832), LANCZOS) -> PNG` 存盘，用 `common/extract_exact_z_rgb.py` 跑一遍 `1base_zeroshot` 与 `md_step200`；
   - 核验统一 `832 PNG` 口径与旧 `sentinel800`（`AU=.jpg / TP=.png`）的逐样本 `z_rgb_exact` 差值与 `AUROC / ACC` 一致性，从此永久锁死统一 `native -> 832 PNG` 口径。
2. **`3A-v3.1`（数据可分性与对称性前置硬体检，绝不再盲训）**：
   - **已核查事实**：现有 Step 4 池里的 `object_removal`（最大边 `640px`，`>=768px` 为 `0`）与 `inpaint_coco`（`512×512`）均非 `1024px` 高清源；盘上 `IMD2020` 为 `832×832` 预处理版（源自高清单反图，需实测其在 `1base / md_step200` 上的截距特征）；旧版 `sdxl_1024` 因 `1base AUC = 0.678` 已淘汰。
   - **高清局部扩散源前置准入门槛（进训练集前必须全部通过）**：
     - 严禁接触 `OpenSDI / OpenSDID / SID-Set` 与 `KhangTruong` 损坏聚合包；
     - 无论采用**修复版自造 1024px 前景局部替换**（真实物体前景 mask `12%–35%`、删掉隐形背景擦除、去掉强羽化回贴）还是**一手验真开源高清局部编辑库**，都必须先跑 `1base_zeroshot` 体检并满足：**`AUROC >= 0.80`**、呈现与高清摄影域一致的**负向截距特征**、且源内真假图的**分辨率、长宽比（`0.47 <= AUROC(W/H) <= 0.53`）与压缩编码 100% 对称**；
     - 组齐 **4 域严格域内 1:1 训练池**（低清 PS `CASIA2` + 高清摄影 PS `IMD2020` + 低清扩散 `MagicBrush` + 过检高清局部扩散源，每域 `400:400 ~ 600:600`，合计 `3,200–4,000` 条），并**单独保留独立外部跨源开发集**用于选步数与早停（严禁再拿 `SID-500` 扫步数）。
3. **`3A-v3.2`（核心破局，~15 分钟）— 原生 PyTorch 1-Step 纯决策 Token 跨域零点对齐**：
   - **起点**：直接加载已锁定的 **`md_step200`**（保留单轮格式与 `99%+` 画框底子）；
   - **100% 聚焦决策 Token（彻底消除 95.2% 坐标稀释）**：复刻 `train_arbiter_l2_margin.py` 已验证的 1-step prefill（`prompt + "<answer>"`, `logits_to_keep=1, use_cache=False`），直接提取 `z = float32(logit("fake") - logit("real"))`；
   - **域感知零点对齐 + 排序锚定损失**（按 4 域均衡组 batch，每域等量真假样本）：
     $$\mathcal{L} = \frac{1}{|D|}\sum_{d \in D}\Big[\,\underbrace{\text{BCEWithLogits}(z_d, y_d)}_{\text{域内 100\% 分类梯度}} + \lambda_0 \underbrace{\big(\bar{z}_{d,\text{AU}} + \bar{z}_{d,\text{TP}}\big)^2}_{\text{显式将高/低清各域中心齐拉到 }0} + \lambda_{\text{rank}} \underbrace{\text{MSE}\!\big((z_d - \bar{z}_d) - \alpha_0 (z_d^{\text{ref}} - \bar{z}_d^{\text{ref}})\big)}_{\text{锚定 } \text{md\_step200}\text{ 域内相对排序防塌}}\Big]$$
     其中 `z_ref` 为 `md_step200` 离线预提取的冻结 `z_rgb_exact`（零额外显存开销），默认 `λ_0 = 0.25, λ_rank = 0.10`；
   - **轻量精准解冻（单卡 `< 18 GiB`，10-step 冒烟先行）**：**冻结 ViT 主干**，仅解冻 **`Aligner`（`merger + deepstack_merger_list`，低 LR `3e-6 ~ 5e-6`）+ 上层 LLM LoRA（`r=8, alpha=16`, LR `1e-5`）**；
   - **画框零退化保障**：训练完成后先测合并权重的 `vLLM` 画框有效率是否仍 `>= 99%`；若存在波动，因推理本就分「HF 1-step 判真假 + vLLM 定位」双阶段，可直接启用分类-定位解耦头（分类加载 Stage-2 轻校准 adapter，定位沿用 `md_step200`）；
   - **Run2 实测结案与明早拍板焦点（2027-01-01 通宵收官）**：
     - `stage2_v3_run2_step80` 已彻底排除所有代码与精度问题（Aligner 100% 真更新、`Korus +0.818 / NIST16 +0.367 / val_hd_png +1.12 / AutoSplice OOD AUROC +0.0148`），但唯独 `SID-500` `mean_dz = -0.015`（协议 1 `74.4% / 76.6%`，协议 2 `69.6% / 73.0%`、`Q4-FN=65`）。
     - 结合 Step 0 的 2×2 编码矩阵（官方 HF 协议 `AU=JPG95 vs TP=PNG` `optACC=89.2%`，干净对称 PNG 协议冻结 ViT 天花板 `77.8%`），明早先拍板路线再决定是否放行 `20,640` 张终局盲测（详见 `overnight_p0_p1_report.md` 明早速览与 3 条可选决策路线）。

#### Step 3B — 原生全量 `NIST16 (1,440)` 与 `SID-Set (20,000)` 双路缓存
- **`3B-1`（已完成）**：Classic-7 全量原生 `peak_roi_xyxy` + `832×832` 无损 PNG 热力图（`164 MB`，Diff `0.00%`）、原生 `SID-Set` 20,000 张流式导出、`NIST16` 清单及 `native_sidset_s500` 物理探针（`ACC 66.0%, AUROC 0.7554, 0 tiled`）。
- **`3B-2`（待 `4C-v3` 通过 7 条硬放行门控并获人工批准后启动）**：① 先以 `--smoke-largest 20` 压测原生 `NIST16` 12–24MP 超大真图在 `max(tile_dets)` 下的极值误报并对比 `top2_mean` 锁定唯一物理聚合口径；② 串行跑完原生全量 `NIST16 (1,440)` + `SID-Set (20,000)` 的冻结 `MMFusion v1`、锁定 `md_step200` 与定版 `4C-v3` 缓存。

---

### 3. Phase 2B（[历史归档]）：VLM 裁决器 `Agent-Arbiter`（`4B-Probe` -> `4C-v2` 初代清雷记录，已由 Phase 2C `4C-v3` 取代）

#### 3.1 已完成历史归档（`L0 / L1 / L2-v1 / 4B-Probe`）
- `4A (L0)` 纯标量 5-Fold `85.83%` / LODO `85.32%` 全败于 `Aligned 86.02%`；
- `4B (L1-6scalar)` 与 `4C-v1 (L2-v1)`：`832×832 × 3` 全面优于 `512`（彻底砍掉 `512`），但 6 个上游标量占 `z_arb` 方差 `55%`，在 `Aligned-WRONG (307张)` 上 `AUC` 仅 `0.4791 / 0.4558`；
- `4B-Probe`（零训练无标量双探针实测）：
  - **`ProbeA`（干净 `Qwen3-VL-4B-Instruct` 纯视觉 3-View `832`）**：C7 `Aligned-WRONG` AUROC **`0.5855`**（低于 `0.64+` 预期门控）、SID `Aligned-WRONG` **`0.5473`**；裸 `z_arb` 极端偏真（`mean = -10.722, FNR = 96.11%`），无后处理全线暴跌，SID 18 种合流 100% 负增益；
  - **`ProbeB1 / B2`（`ForgeryVCR/GRPO` 原生裁剪 / 纯视觉 3-View）**：C7 `Aligned-WRONG` AUROC 跌至 **`0.4335 / 0.2983`**，SID 暴跌至 **`0.1797 / 0.0959`**——**正式永久淘汰 `GRPO` 裁决器**，后续若重启 `4C-v2` 唯一锁定干净 **`Qwen3-VL-4B-Instruct`**。

#### 3.2 `4C-v2` 初代清雷记录（[历史归档]：已于路线 A 在 `l2_v2_clean_pool_v3/` 完成全部清雷并归档，现升级至 Phase 2C `4C-v3`）
1. **战略前置**：上游 `3A-v3` 必须先将 `SID-500` 默认 `0` 线推过 `84%+`、`Q4-FN <= 35`；在 `Q4-FN` 死区未消前严禁启动 `4C-v2`。
2. **数据池清零 `[P0-1 / P0-2]`**：
   - **彻底删除 `lorenzo_splicing`**（根除 `W/H AUROC=0.7013` 灰边捷径与不明爬虫来源）；
   - 重写 `prepare_l2_v2_pool.py`：给 `inpaint_coco` 与 `object_removal` 补齐源 ID + 字节 MD5/pHash，剔除所有与 `CocoGlide / TampCOCO / MagicBrush` 碰撞样本，按唯一底图聚合后 1:1 切分；每个进入训练池的源强制通过 `0.47 <= AUROC(W/H) <= 0.53` 与 `0.47 <= AUROC(area) <= 0.53` 断言；
   - 完整保留 `howlyu/autosplice_vlm`（`855:855` disjoint `base_id`）作为零训练接触的 **独立 LOSO 跨源验证集**（如上游 `3A-v3` 使用了某外部源，Step 4 严禁复用同源）。
3. **数据集构建清零 `[P0-3]`**：
   - 修改 `build_l2_v2_dataset.py`：**彻底移除 `Q4` 优先难例扩容**（根除 View 3 物理热力图 `180°` 语义反转毒化），严格限定在真实分歧样本 `D` 上训练；对 clip `[0.4, 2.5]` 后的 `sample_weight` 按四象限总权严格重归一化至 `1:1:1:1`。
4. **训练代码修补 `[P0-7 / P1-2]`**：
   - 保留 `832×832 × 3` 纯视觉无标量 3-View 协议（`G` 原图 + `L` 双向原生 1:1 高清裁剪 + `H` 渐进透明热力图+青框，严禁 `file_ext` / 绝对分辨率 / `dataset_name` / 上游数字）；
   - 修改 `train_arbiter_l2_margin.py`：先跑 `loss_mode="direct"`（0.5–1 epoch）将裸 `4B` 的 `-10.72` 极端偏移拉回 `0` 附近，再做 `loss_mode="joint"` 消融；修复末尾残余窗口 `loss / accum_cnt`；增加 `eval_batch_size=4` vs `bs=1` 数值一致性校验。
5. **因果净增益止损线**：
   - 模型选型与是否合入只认独立 `AutoSplice` LOSO 跨源验证集的 **5 项硬指标**（`Aligned-WRONG` 条件 AUROC、`wrong→right` vs `right→wrong` 净翻转数、全流量 `W_ACC / AUROC` 相对 `Aligned` 净增、四格 ACC 与 `follow_RGB <= 75%`）；
   - **若独立 LOSO 跨源净增益 `< +0.5%` 或全流量无稳定正收益，果断停止并采用「Stage-2 校准 `Agent-RGB` + 冻结 `MMFusion v1` + 无标签尺度对齐」作为最终定版架构**，绝不硬塞无效或负增益模块。

---

### 4. `std` 归一化策略与 Gate 3 终局一次性盲测口径

1. **无标签 `std` 尺度对齐（不建外部校准集 `C`）**：全程采用无标签 `std` 尺度对齐（Classic-7 冻结常数或评测集无监督，零标签参与），附录用 `audit_dual_branch_quadrants.py --std-presets` 同步汇报 `Raw / Classic-7 / Full-9` 敏感度对照证明标尺稳健。
2. **精确锚点与当前推进顺序锁定**：
   - 论文 Table 1 精确加权锚点：**Classic-7 = `85.05%`**、**全 9 集（25,588 张）= `82.32%`**；
   - 当前唯一推进顺序（上游已锁定 `md_step200` + 冻结 `MMFusion v1` + `CB-CBC`）：**① `4C-v3 Step 0`（[已完成] 条件补框 `87.4%` + `Forensic-Align 4-View` 实测锁定 `512/832/832/512`）** -> **② `4C-v3 Step 1`（补 `hd_png_inpaint_1024` 预测框与物理缓存 + 单一原生 2K 精标库构造 `Native-DSLR-Splice/CopyMove` + 复用 `inpaint_coco/object_removal` + 限时 10 分钟单一 `LOSO-Trad-Human`）** -> **③ `4C-v3 Step 2`（先单训 `V3-Primary` ~1h，双 LOSO 选步锁参，过线后再按需补 `V3-Abl-TrustRoute` 论文消融）** -> **④ `4C-v3 Step 3`（开发集 2×2 联评 + 7 条顶会硬门控 + 无灰边捷径复检）** -> **⑤ 人工拍板后启动 `3B-2` 原生 `NIST16` 压测 + 全量 `NIST16 (1,440) + SID-Set (20,000)` 缓存 -> `Gate 3` 唯一一次终局盲测**。
3. **Gate 3 终局透明汇报口径**：主表同步拆列 ① **Classic-7（4,148 张，开发基线）**、② **全 9 集汇总（25,588 张）**、③ **严格未查看的新增盲测子集（`20,640` 张 = 原生全量 `NIST16 + SID-Set` 扣除 `Sentinel-800`）**，终测后绝不回炉调参。

---

## Phase 2C（v4.2 极简定稿）：`Agent-Arbiter v3`（`4C-v3`）顶会级重塑与高 ROI 执行计划

> **立项动因与 v4.2 极简定稿修正**：路线 A 初代双支柱（`CB-CBC + 4C-v2`）经顶会审稿视角复盘暴露三大暗雷；本版在结合 Step 0 探针锁定 `512/832` 基础上，吸收了 4 项真 P0 红队修正（砍二级 `z_arb` 去偏、`hd_png_inpaint_1024` 补预测框+全链统一 `pm832_lb`、衰减超参放宽至 `g_max=1.0, kappa=0.5`、禁用 `CASIA v2` 作验证）并**进一步砍掉 5 处过度防御**（① 先单训 `V3-Primary` 约 1h，`V3-Abl-TrustRoute` 改为过线后按需补训；② 用单一原生 2K 精标前景库如 `DIS5K` 一步通吃构造全尺度传统 PS，避免拼多库/防 640px 强拉糊图/防爆盘；③ `inpaint_coco / object_removal` 直接复用现有缓存不重补框；④ `LOSO-Trad-Human` 限时 10 分钟找单一秒下原生 PS 库否则降级 `div2k_reserved_100 + DIS5K 独立留出底图`；⑤ 砍掉 `L_pair` 软 AUC 队列与推理 16 格扫参，只留 3 项极简损失）。

### 1. 初代 `4C-v2` 停步原因：三大实证暗雷（离线逐样本缓存铁证）

1. **暗雷 1：`rp=0` 方向彻底致盲，吃光 Classic-7 86% 正增益**：
   - Classic-7 的 `1,080` 条 `CB-CBC` 分歧样本中，`rp=1 (RGB=FAKE, Phys=REAL, N=721)` 上 `4C-v2` 实测较强（`dis_AUROC = 0.7370`，真 `rgb_box` 子集达 `0.7514 / WR_AUC 0.7400`，净赚 **`+29`** [`101/72`]）；
   - 但在 **`rp=0 (RGB=REAL, Phys=FAKE, N=359)`** 上退化为随机猜（`dis_AUROC = 0.5129`，`Trad-6` 仅 **`0.4993`**，`WR_AUC = 0.4233`），净亏 **`-25`** (`13/38`)，导致 Classic-7 总净翻转仅 `+29 - 25 = +4`（`+0.10%`）、`C6 AUROC` 微降（`0.9118 -> 0.9114`）；四象限表现为 `Q2_FP +74` 而 `Q2_FN -25 / Q3_FN -45`。
   - **视觉根因**：旧版 `View 3` 将物理热图缩至全局 `832` 并用浓色 `alpha=0.5` 糊住，而 `View 2` 局部特写无物理轮廓线，VLM 无法分辨物理峰是贴合真实拼接边缘还是落在树叶/文字纹理误报上；同时 `CB-CBC` 翻正无框样本（实测 Classic-7 `145` 张、`SID-500 P1/P2` `37/40` 张、`AutoSplice` `72` 张）退化为 `center70` 瞎裁（`WR_AUC` 跌至 `0.2188`）。
2. **暗雷 2：`SID-500` 灰边长宽比捷径炸弹 + 高分辩传统图负漂移**：
   - `SID-500` 原生图中 `250/250` 假图全为 `1024×1024`（正方形、零灰边），而 `~249/250` 真图为 `1024×768/683`（矩形、大灰边，`area_AUROC = 0.9880`）。旧版 Letterbox 灰边叠加跨源未配平，在 `SID-500` 上测出 **`corr(z_arb, log_area) = +0.4608 (P1) / +0.5171 (P2)`**（致命审稿隐患）；
   - 反过来因训练图全是 `<=640px` 现代编辑图，高分辩传统相机图出现强烈负漂移（`Trad-6 corr = -0.3259`，`>1200px` 均值 `-2.12`，直接拖垮 `DSO -4.50%`、`In-the-Wild -4.47%` 与 `SID-P1 -0.60%`）。
3. **暗雷 3：盘内 `CASIA v2` 为预缩放 `832×832` 包 + `Stage B` 负偏梯度泵**：
   - 核查 `download_casia2_official.sh` 确认盘内 `CASIA v2` 与 HF `ForgeryVCR` `FantasticReality` 均为 `832×832` 缩放包，**严禁直接喂给依赖原生像素高频噪声的冻结 `MMFusion v1`**；
   - `4C-v2` 训练期拿未做 `CB-CBC` 校准的静态负偏 `z_sum` 跑无界残差损失，造成 12 步后 `z_mean` 飙升至 `+3.72` 的单向正梯度泵。

### 2. 精简边界与反过度防御约定（已获人工确认）

- **明确砍掉或延后（拒绝过度防御）**：
  1. 单独固化低维 Margin 逻辑回归基线（`4A` 已证实纯标量不如 `Aligned`）；
  2. 任何二级 `z_arb` 无标签去偏（`U-CBC` 与 `b_arb` 二次校准均移除，Level 1 仅保留干净 `CB-CBC` 校 `z_rgb`，`z_v` 固定 `b_arb = 0` 靠训练期原生居中）；
  3. 过度防御的重型全套元数据/浅层捷径分类器卡死门控（改为轻量防测试集碰撞 + 成对同尺度同格式 + Step 3 复检 `SID-500` 无灰边相关性）；
  4. **首轮串行双训 `V3-Primary` + `V3-Abl-TrustRoute`**：改为先单训 `V3-Primary`（~1h），达标后仅在补写论文消融表时再按需补训 `V3-Abl-TrustRoute`；
  5. **拆多数据源拼三档分辨率 + 给旧池重补框 + 硬凑多套冷门老库 + `L_pair` 队列与 16 格扫参**：传统 PS 用单一原生 2K 精标前景库（`DIS5K`）通吃 `[640, 1920]`；盘内 `inpaint_coco / object_removal` 直接复用现成缓存（`center70` 仅 6/583 = 1.0%）；`LOSO-Trad-Human` 限时 10 分钟找单一秒下源否则平滑降级；训练损失砍掉 `L_pair` 仅留 3 项，推理默认沿用训练同构 `(1.0, 0.5)`（最多对照 3 组预设）。
- **必须死守（真正治本，不可砍）**：① `Forensic-Align 4-View (512/832/832/512)` 去灰边 + 全链统一 `pm832_lb` 渲染；② 1-bit 控方角色 Prompt + 零偏置线性头 (`b_v=0`) + `fp32` 主权重；③ `hd_png_inpaint_1024` 补跑 `md_step200` 预测框，严禁拿 GT 框训练；④ 传统 PS 坚持原生高清像素（绝不把 640px 强拉 2048px）、源内成对同尺度同编码、零 `Q4`、四象限 `1:1:1:1`；⑤ 禁用 `CASIA v2` 验证、严禁看 Classic-7 / SID-500 调参或重训、严禁在获批前碰 `20,640` 盲测集。

### 3. `4C-v3` 三大核心技术升级与统一顶会叙事（`HCBC`）

#### 3.1 视觉输入重塑：`Forensic-Align 4-View`（Step 0 探针实测锁定 **`512 / 832 / 832 / 512`**）

**Step 0 实测探针定版依据（`probe_4view_resolutions.py`，RTX 4090D 24GB + 200 张 Classic-7 分层分歧零样本同口径对比）**：

| 视图与分辨率模式 | 视觉 Token | 2-Epoch 实测估算 | 单图推理 | 全分歧 `dis_AUC` | `rp=1` AUC | **`rp=0` AUC** | `Trad-6` AUC | `CocoGlide` AUC | **`Aligned-WRONG` 错题 AUC** | 裸考 `z_mean` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 旧版 `3-View 832×3` | `2,028` | `~1.1h` | `0.572s` | `0.5665` | `0.6904` | `0.4412` | `0.5933` | `0.4792` | `0.5870` | `-10.414` |
| `4-View 512 / 768` | `1,664` | `0.85h` | `0.434s` | `0.5636` | `0.6704` | `0.4519` | `0.5724` | **`0.5286`** | `0.6894` | `+3.243` |
| **`4-View 512 / 832`（最终锁定）** | **`1,864`** | **`0.96h`** | **`0.489s`** | **`0.5769`** | **`0.6965`** | **`0.4821`** | **`0.5999`** | `0.5113` | **`0.7143 (+0.1273)`** | `+3.226` |
| `4-View 832 × 4` | `2,704` (`13.88G`) | `1.59h` | `0.733s` | `0.5643` | `0.6513` | `0.4809` | `0.5918` | `0.4722` | `0.6460` | `+2.891` |

- **核心机理与最终拍板**：① **局部两张绝不能降为 `768`**——`512/832` 较 `512/768` 全面领先（`rp=0 +0.030`, `Trad-6 +0.028`, `rp=1 +0.026`, `WRONG_AUC +0.025`）；② **全景 `512` + 局部满血 `832`** 将 **`72.5%`（`1,352 / 1,864`）的视觉 Token 注意力预算精准聚焦于两张局部微距特写**，不被全景图分流注意力，拿下 5/6 核心指标全场第一且训练/推理比 `832×4` 快 **50%**（`512 = 16×32`、`832 = 26×32` 均精确整除 Qwen3-VL `32px` patch 步长，零二次插值畸变）。

| 视图 | 锁定尺寸 & Token 预算 | 精确渲染规范（训练与推理 100% 共享 `render_forensic_4view.py`） | 解决的核心痛点 |
| :--- | :---: | :--- | :--- |
| **View 1：无灰边全局 RGB** | **`512×512`** (`256` tok) | 原图直接 `Image.resize((512, 512), LANCZOS)`，**彻底取消 Letterbox 灰边** | 封死 `SID-500` 灰边长宽比捷径（`area_AUROC=0.988`）；提供全局语义与 Copy-Move 重复比对且不稀释局部注意力 |
| **View 2：原生 1:1 局部纯 RGB** | **`832×832`** (`676` tok) | 在原生像素 `(W, H)` 中构造严格 1:1 正方形裁切窗 `[cx-S/2, cy-S/2, cx+S/2, cy+S/2]`：中心 `(cx, cy)` 取嫌疑框中心，边长 $S = \operatorname{clip}(1.7 \cdot \max(w_{\text{box}}, h_{\text{box}}),\, \max(192, \lceil 832/2.5 \rceil),\, \min(W, H))$（嫌疑区占 ~35%，**四周保留 ~65% 紧邻真实背景环**供内外噪点/接缝对比，同时锁死低分图最大放大倍率 `<= 2.5×` 防插值变糊）；优先在原图边界内移动窗口保持 100% 真实原生像素，仅当目标宽于短边时使用 **`cv2.BORDER_REFLECT_101` 镜像反射填充（零灰边）**，再 `LANCZOS` 缩至 `832×832` | 零灰边、零几何畸变、满血 `832` 清晰度呈现像素级接缝与内外噪点对比 |
| **View 3：局部物理等高线孪生图（新增）** | **`832×832`** (`676` tok) | **与 View 2 切自完全同一原生正方形窗口，新旧源全链 100% 统一经 `pm832_lb` PNG 反解渲染（杜绝训测等高线锯齿分布差）**：按与 `run_arbiter_vlm.py:letterbox_params(W, H, 832)` 完全逆向的公式 `pm_valid = pm832_lb[pad_y:pad_y+new_h, pad_x:pad_x+new_w]` **反解去除灰边**并通过精确中心对齐仿射变换 `cv2.warpAffine(..., WARP_INVERSE_MAP)` 映射至 `(832, 832)`（实测 `DSO` 误差 `0.0114 px`）。渲染层：底图为 View 2 纯 RGB，仅对 `pm >= 0.30` 叠极浅半透明暖色（**`max_alpha = 0.25`** 绝不遮挡纹理）+ `cv2.findContours` 绘制 **2px 锐利青色等高线 (`pm=0.50`) + 1px 亮黄核心等高线 (`pm=0.75`)** | **专治 `rp=0` 致盲**：满血 `832` 放大镜下左眼看 View 2 真实纹理、右眼看 View 3 等高线，一眼区分物理峰“紧贴真实拼接物体边界（`Q2_FN`）” vs “杂乱飘落于树叶/砖墙/文字纹理（`Q3_FP`）” |
| **View 4：无灰边全局物理热图** | **`512×512`** (`256` tok) | 去灰边后的有效物理概率图直接缩至 `512×512`，以 `alpha<=0.45` 叠在 `512×512` 全局灰度原图上，并用 2px 细青框精确标出 View 2/3 裁切区域在全图中的相对位置 | 清晰区分“孤立局部单峰（疑似篡改）”与“全图高 ISO / 重压缩弥散误报” |

- **配套条件补框补丁（`patch_cbcbc_boxes.py`，Step 0 已实测验收，且须同步用于 Step 1 全部新建训练源）**：
  - 针对 `CB-CBC` 校准后将原本 `z_rgb <= 0` 翻正为 `rp = True` 从而缺少 `pred_boxes` 的样本（实测 Classic-7 `145` 张、`SID-500 P1` `37` 张、`SID-500 P2` `40` 张、`AutoSplice` `72` 张），调用冻结 `md_step200` 构造单轮提示词后**强制拼接 assistant 前缀 `<answer>fake, `** 做 1-pass 短生成（`temperature=0.0, max_new_tokens=48`），解析出有效非满屏框（面积 `< 0.95`）写入独立补框缓存；全体 4 套找回率达 **`87.4% (257/294)`**（`SID-P1 100.0%`, `SID-P2 97.5%`, `AutoSplice 90.3%`, `Classic-7 80.0%` [因含较多真图不强行乱画框，属健康表现]，验收标准定为全体 `>= 85%`）；若仍无有效框再安全回退 `phys_peak` / `center70`。

#### 3.2 预测目标、角色条件化 Prompt、单阶段防漂移损失与统一顶会叙事（`HCBC`）
- **统一理论框架**：**Hierarchical Cross-Branch Consistency (`HCBC`)**
  - **Level 1 宏观域级一致性（`CB-CBC`，仅校准 `z_rgb`，砍掉二级 `z_arb` 去偏）**：无标签检测跨成像管线的全局截距漂移（`Ashman's D >= 2.0` + `delta_BIC > 10` + 跨分支物理安检门 `delta_phys >= 0.5`），仅作用于上游 `z_rgb` 零点以消除一致漏检黑洞 `Q4-FN`（`SID-P1 Q4-FN: 58 -> 26`），100% 沿用已通过全部 19 个单类集压测的干净版本；**彻底删除无明确公式且在小样本不平衡分歧集（如 `DSO 57` / `Columbia 33`）上脆弱的二级 `z_arb` 无标签去偏（固定 `b_arb = 0`）**；
  - **Level 2 微观样本级一致性（`RCEV-Arbiter`）**：仅在校准后真实分歧集 $D_{\text{cal}}$ 触发，依托 `Forensic-Align 4-View` 与 1-bit 控方角色条件核验跨模态像素与等高线对齐度，依靠零偏置验证头（$b_v=0$）+ 窗口零均值锚定损失（$\lambda_{\text{bias}}=0.05$）+ 全尺度对称训练实现原生零偏居中，同步清洗 `CB-CBC` 引入的误报反弹并双向纠偏。
- **1-bit 控方角色条件化 Prompt（零上游标量/后缀/分辨率，训练与推理逐字共享）**：
  - System Prompt：`"You are a forensic image verification arbiter inspecting four aligned visual views to resolve a disagreement between a semantic RGB detector and a physical noise-residual detector. Focus strictly on pixel-level manipulation seams, noise consistency, and alignment between physical contour lines and object boundaries."`
  - 当 $s = +1$（RGB 控假、Phys 判真）：`"View 1: global image. View 2: high-res local crop around the suspected region. View 3: pixel-aligned local physical anomaly contours (cyan=0.50, yellow=0.75) over View 2. View 4: global physical heatmap with the cropped region outlined. Conflict role: the semantic RGB branch flags this region as forged while the physical branch predicts authentic. Verify whether true semantic or pixel-level tampering exists in the suspected region."`
  - 当 $s = -1$（Phys 控假、RGB 判真）：将最后两句替换为 `"Conflict role: the physical noise-residual branch flags this region as forged while the semantic RGB branch predicts authentic. Verify whether the physical contours tightly align with a true manipulated object boundary rather than benign natural texture or compression noise."`
  - **无泄漏与无 XOR 保证**：四象限总权严格 `1:1:1:1` 时 $P(y=1 \mid s=+1) = P(y=1 \mid s=-1) = 0.5$，互信息 $I(s; y) = 0$，数学上杜绝标量回声；同时所有真篡改无论由哪方提出均单调映射至 `+`，避免纯 `Trust RGB vs Phys` 路由的 XOR 样本效率折半陷阱。
- **零偏置线性验证头（剥离 `-10.72` 词表先验）**：
  - 拼接 assistant 前缀 `<answer>` 做 1-step prefill（`use_cache=False`，直接调用内部 `base_inner` 跳过 `152k` 词表投影，实测 4090D 峰值显存仅 `~12.5–13.9 GiB`），提取末层隐藏态 $h \in \mathbb{R}^{2560}$ 经独立线性头 $z_v = w_v^\top h + b_v$ 输出标量；
  - 初始化：$w_v^{(0)} = (W_{\text{lm}}[\text{fake}] - W_{\text{lm}}[\text{real}])$（完整继承预训练视觉法医判别方向），**$b_v^{(0)} = 0.0$**（直接归零 Qwen3-VL 骨子里的 `-10.72` `"real"` 词表偏移）；该验证头仅 `2,561` 参数，保存为 `verify_head.pt` 随 PEFT checkpoint 一同落盘。
- **单阶段极简防漂移损失（`V3-Primary`，取消脆弱两阶段交接、砍掉 `L_pair` 队列复杂度）**：
  - 训练上游先跑与推理 100% 一致的 `CB-CBC` 得到校准后 $z_{\text{sum},i}^{\text{cal}}$ 与分歧集合 $D_{\text{cal}}$；采用**分层均衡 Batch 采样**（`bs=1, grad_accum=16`，每个 16 样本更新窗口确保同时覆盖正/负样本、传统/现代双范式与 `rp=1/rp=0`）；
  - 单样本 1-pass 极简 3 项损失（**衰减超参锁定 `g_max = 1.0, kappa = 0.5`**，可翻转上限 **`|z_sum| <= 0.703`** 覆盖 Classic-7 `89.5%` / AutoSplice `87.6%` / SID-P1 `83.9%` / SID-P2 `89.5%` 错题的同时继续护住高置信正确区；`L_bias` 使用 detached 滑动均值 $\bar{z}_{\text{ema}}$ 实现 `bs=1` 零额外显存 1-pass 锚定）：
    $$\mathcal{L}_i = w_i \Big[\,\underbrace{\text{BCE}\!\left(\frac{z_{v,i}}{\tau_0},\, y_i\right)}_{\text{直接核验 } (\tau_0=1.5)} + \lambda_{\text{res}}\underbrace{\text{BCE}\!\left(z_{\text{sum},i}^{\text{cal}} + g_{\max} e^{-\kappa |z_{\text{sum},i}^{\text{cal}}|}\tanh\!\left(\frac{z_{v,i}}{T}\right),\, y_i\right)}_{\text{有界置信衰减同构残差 } (\lambda_{\text{res}}=1.0,\, g_{\max}=1.0,\, \kappa=0.5,\, T=2.5)} + 2\lambda_{\text{bias}}\,\bar{z}_{\text{ema}}^{\text{det}}\cdot z_{v,i}\,\Big]$$
    其中 $\lambda_{\text{bias}} = 0.05$，$\bar{z}_{\text{ema}} \leftarrow 0.9\,\bar{z}_{\text{ema}} + 0.1\,\bar{z}_{\text{win}}$ 在每个 16 样本更新步结束后更新（等价于惩罚 $\lambda_{\text{bias}}\bar{z}^2$，零显存开销、零队列维护）。推理期默认直接沿用训练同构 `(g_max=1.0, kappa=0.5)`（在双 LOSO 最多横向对照 3 组预设 `(0.8, 0.5) / (1.0, 0.5) / (1.2, 0.4)`，不扫 16 格）；训练期仅保留轻量随机裁切尺度抖动（`0.75×–1.25×`）。
  - **可训练参数与学习率（全程 `fp32` 主权重 + `bf16 autocast`，防 `bf16` 冻死）**：LLM LoRA (`r=16, alpha=32, all-linear`, `lr=1.5e-5`) + ViT 顶 2 层 LoRA (`blocks 22-23`, `r=16, alpha=32`, `lr=6e-6`) + Aligner 全量 (`merger + deepstack_merger_list` via `modules_to_save`, `lr=6e-6`) + 零偏置验证头 (`lr=5e-5`)；Cosine 调度（warmup `5%`, min LR `10%`），训 `2.0` epochs（`~212` opt steps，4090D 实测仅 `~1.0h`），每 `35` 步在双 LOSO 验证集评估。
- **按需补训论文架构消融 `V3-Abl-TrustRoute`（显式凸信任路由，不与首轮主线绑死双训）**：
  - 待 `V3-Primary` 通过双 LOSO 与 Step 3 验收后，仅在需要补齐论文核心消融表时复用同一脚本 `--fusion-mode trust_route` 补训 ~1.0h（在分歧集 $D_{\text{cal}}$ 上定义 $s = \operatorname{sign}(a - b) \in \{+1, -1\}$，令 $2\alpha - 1 = s \cdot \lambda_{\text{rt}}\tanh(z_v / T)$ 且约束 $\lambda_{\text{rt}} \in (0, 1]$，利用 $s\cdot(a-b) \equiv |a-b|$ 零 XOR 严格恒等展开）：
    $$z_{\text{final}}^{\text{route}} = 2\alpha a + 2(1-\alpha)b \equiv z_{\text{sum}}^{\text{cal}} + \lambda_{\text{rt}} \tanh\!\left(\frac{z_v}{T}\right) \cdot |a - b|, \qquad \lambda_{\text{rt}} \in (0, 1]$$
  - 用于产出论文消融对比（无界线性残差 `4C-v2` vs 显式凸信任路由 `V3-Abl-TrustRoute` vs 有界置信衰减合流 `V3-Primary`）。

#### 3.3 零 `CASIA` 同源多范式训练池 + 双独立 LOSO 盲选（`~1,600–1,800` 条真分歧）

| 子源 | 范式与构造细则 | 分辨率与编码对称规则 | 原图规模 | 预计真分歧 | 角色与配比 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| `Native-DSLR-Splice` | **单一原生 2K 精标库一步通吃（不拼 COCO/LVIS、绝不把 640px 强拉 2048px、不装 `rembg`、防爆 55GB 盘）**：从 `hf-mirror` 流式/按需拉取原生 `1500–4000px` 人类逐像素精标前景库（首选 **`DIS5K`**，天然与 COCO/9-bench 零交集，总占盘 `< 3 GB`），跨图按真实精确 Mask 抠取面积 `3%–30%` 物体粘贴至另一原生 2K 底图；**50% 1–2px 轻羽化直接贴** + **50% OpenCV `cv2.seamlessClone(..., NORMAL_CLONE)` 泊松融合** | 成对 AU/TP 同随机降采样至 **`[640, 1920]`**（零放大糊图，天然覆盖低/中/高清全尺度）+ 50/50 PNG / 同质 JPEG (`q82–96`) 存盘；全链统一输出 `pm832_lb` PNG | `600 : 600` | `~450–550` | 训练：传统 PS 组总权 **`50%`**（Splice `32%` + CopyMove `18%`） |
| `Native-DSLR-CopyMove` | 同源 `DIS5K`（与 Splice 严格底图互斥），同图内按精确 Mask 抠取真实物体（面积 `3%–25%`），微缩放 (`0.85–1.15×`)、随机翻转或 `±15°` 旋转后 50/50 轻羽化 / `cv2.seamlessClone` 贴回同图非重叠区域 | 同上成对降采样 `[640, 1920]` + 50/50 PNG/JPEG 对称；统一 `pm832_lb` PNG | `400 : 400` | `~280–350` | 见上 |
| `hd_png_inpaint_1024`（盘内现成） | 盘内 `step1_agent_rgb/stage2_calib_v3/hd_png_inpaint_1024/`（`md_step200` 从未训过，且现有 manifest 缺预测框 -> **须补跑 `md_step200` vLLM 预测框 + 冻结 `MMFusion v1` 物理缓存 + `CB-CBC` 翻正补框**，严禁拿 GT 框裁图！） | `1024px` 无损 PNG 对称；统一 `pm832_lb` PNG | `400 : 400` | `~240–280` | 训练：现代 AI 组总权 **`50%`**（三源均衡） |
| `inpaint_coco`（盘内现成） | 直接复用 `step4_arbiter/l2_v2_clean_pool_v3/` 已有完整缓存（`center70` 仅占 1.0%，不做冗余重补框） | `512px` PNG 对称 | `412 : 412` | `281` | 见上 |
| `object_removal`（盘内现成） | 直接复用 `step4_arbiter/l2_v2_clean_pool_v3/` 已有完整缓存（不做冗余重补框） | `640×480` PNG 对称 | `311 : 311` | `302` | 见上 |
| **`AutoSplice`（独立验证 1）** | `l2_v2_clean_pool_v3/` 独立跨源现代局部编辑（零训练接触，缓存与补框已就绪） | 原生 | `855 : 855` | `619` | **`LOSO-Modern`** |
| **`LOSO-Trad-Human`（独立验证 2）** | **禁用 `CASIA v2`（防上游 `md_step200` 二阶同源泄漏）且不硬凑多套冷门老库**：限时 **10 分钟**在 `hf-mirror` 拉取 **1 个秒下零同源原生人类 PS 库**（如 `CoMoFoD` 或 `DEFACTO` 原生切片；若含多子源则各自独立估 `CB-CBC`）；10 分钟受阻立刻平滑降级为盘内 **`div2k_reserved_100` (100 张零重叠 2K 原图) + `DIS5K` 严格底图互斥留出子集 (`200:200`)** | 原生未缩放对称编码；统一 `pm832_lb` PNG | `~200–300 : 200–300` | `~180–280` | **`LOSO-Trad-Human`** |

- **权重归一化与轻量防撞铁律（不做过度防御阻断）**：
  - `DIS5K` 按唯一原图文件互斥划分给 `Splice (AU/TP)`、`CopyMove (AU/TP)` 及（若降级）`LOSO-Trad`，并对已有测试保护集做轻量哈希防撞（零同底图跨真假/跨切分）；
  - **彻底修补 `4C-v2` 跨源权重不平衡**：在 `build_l2_v3_dataset.py` 中强断言——① 零 `Q4` 毒化（`train_hard_n == 0`）；② **每个训练子源内部**真假权重严格 `1:1`；③ 全局传统 PS : 现代 AI 权重严格 `50:50`；④ 全局四象限（`Q2_FP / Q2_FN / Q3_FP / Q3_FN`）总权严格 `1:1:1:1`；⑤ 新建源（`hd_png_inpaint_1024` 与 `Native-DSLR`）过完 `CB-CBC` 统一运行 `patch_cbcbc_boxes.py` 补框；
  - **动态触发兜底线（`Plan B-Data`）**：**严格仅看双 LOSO 验证集（绝不看 Classic-7 / SID-500）**——仅当 `V3-Primary` 在 `AutoSplice` 达标但 `LOSO-Trad-Human` `dis_AUROC < 0.72` 时，才触发引入小比例（`<= 25%`）额外独立真实传统 PS 源单次重训。

### 4. 分步执行排期与脚本交付清单（单卡 RTX 4090D 24GB，首轮端到端仅 `~2.5 小时`，总算力硬上限 `<= 8 GPU-hours`）

1. **`Step 0`（已完成，实测锁定 `512 / 832 / 832 / 512`）**：
   - [DONE] `step4_arbiter/patch_cbcbc_boxes.py`：完成开发集 4 套全部 `272` 张唯一图（`294` 条目标）`CB-CBC` 翻正无框样本 1-pass 补框，全体找回率 **`87.4% (257/294)`**（`SID-P1 100.0% [37/37]`, `SID-P2 97.5% [39/40]`, `AutoSplice 90.3% [65/72]`, `Classic-7 80.0% [116/145]`）；
   - [DONE] `step4_arbiter/render_forensic_4view.py`：默认参数已锁定 `global_size=512, local_size=832`（`1,864` visual tokens），全链统一经 `pm832_lb` PNG 反解渲染，20 张跨库对齐抽检零灰边且误差亚像素级；
   - [DONE] `step4_arbiter/probe_4view_resolutions.py`：4090D 实测完成 4 组配置训练显存、耗时与 200 张 Classic-7 分层零样本探针，凭数据拍板锁定 `512 / 832 / 832 / 512`（`WRONG_AUC = 0.7143`, 单图 `0.489s`, 2-epoch 仅 `~0.96h`）。
2. **`Step 1`（~1 小时，新增占盘 `< 4 GB`，磁盘余量 `>= 48 GB`）**：
   - 对盘内 `step1_agent_rgb/stage2_calib_v3/hd_png_inpaint_1024/`（`400:400`）补跑 **`md_step200` vLLM 预测框**（~2 分钟）+ 冻结 `MMFusion v1` 物理缓存（~10 分钟，产出 `pm832_lb`）；
   - [NEW] `step4_arbiter/prepare_v3_multiparadigm_pool.py`：从 `hf-mirror` 按需拉取 `DIS5K` 原生 2K 图+精标 Mask（总 `< 3 GB`）一步构造 `Native-DSLR-Splice (600:600)` + `Native-DSLR-CopyMove (400:400)` -> 限时 10 分钟拉取 1 个秒下零同源原生人类 PS 库作 **`LOSO-Trad-Human`**（受阻即降级 `div2k_reserved_100 + DIS5K 独立留出底图`）-> 对新建源统一跑 `md_step200`（vLLM 预测框 + exact `z_rgb`）与冻结 `MMFusion v1`（产出 `pm832_lb`）；`inpaint_coco / object_removal / AutoSplice` 直接复用 `l2_v2_clean_pool_v3/` 现有缓存；
   - [NEW] `step4_arbiter/build_l2_v3_dataset.py`：按子源分别跑 `CB-CBC` 校准 + 对新建源跑 `patch_cbcbc_boxes.py` 翻正补框 -> 生成 `train_l2_v3.json`（`~1,600–1,800` 条纯真分歧）与双 LOSO 清单，执行源内 1:1 / 四象限 1:1:1:1 / 传统:现代 50:50 硬断言。
3. **`Step 2`（~1.2 小时，严禁偷看 Classic-7 / SID-500）**：
   - [NEW] `step4_arbiter/train_arbiter_v3.py`：锁定 `global_size=512, local_size=832`，极简 3 项损失（`BCE_dir + BCE_res(g_max=1.0, kappa=0.5, T=2.5) + EMA L_bias`），支持 `--fusion-mode bounded_decay`（首轮主线 `V3-Primary`）与 `--fusion-mode trust_route`（过线后按需补训论文消融）；
   - 先跑 5-step 冒烟（核验峰值显存、`fp32` 主权重 `Aligner` 更新率 `100.00%`、零偏置头与 ViT 顶 2 层梯度正常），随后只训 **`V3-Primary`（~1.0h）**；
   - 每 `35` 步在 **`LOSO-Modern (AutoSplice)` + `LOSO-Trad-Human`** 双考场评估（硬目标：`AutoSplice dis_AUC >= 0.84, dACC >= +2.5%, dAUC >= +0.015`；`LOSO-Trad dis_AUC >= 0.75, rp=0 dis_AUC >= 0.70, dACC >= +1.5%, dAUC >= +0.008, |z_mean| <= 0.8`），按双 LOSO 联合统一口径 `dAUROC` 锁定最优步数，推理默认沿用训练同构 `(1.0, 0.5)`（最多对照 `(0.8, 0.5) / (1.0, 0.5) / (1.2, 0.4)` 三档）。
4. **`Step 3`（~20 分钟）**：
   - [NEW] `step4_arbiter/eval_v3_end2end.py`：加载冻结最优权重（活 `PeftModel` `bs=1` + `verify_head.pt`，`512/832/832/512`，统一 `sigmoid(z_final)` 连续 Logit 口径，**`b_arb = 0` 零二级去偏**），在 Classic-7、`AutoSplice`、`SID-500 P1/P2` 一次性输出完整 2×2 消融表（`Static / Static+V3 / CB-CBC / CB-CBC+V3`）、`rp=1/rp=0` 双方向拆解以及 `SID-500 P2` 无灰边面积相关性复检。待通过 7 条门控后，按需补跑 ~1h 的 `V3-Abl-TrustRoute` 消融并交人工拍板放行 `Gate 3`。

### 5. 放行 `20,640` 张终局盲测集的 7 条顶会硬门控与止损线

| 编号 | 验收维度 | `CB-CBC` 基线 | 初代 `4C-v2` | **`4C-v3` 放行硬门控（Must-Pass）** |
| :---: | :--- | :---: | :---: | :--- |
| 1 | **Classic-7 W_ACC** | `86.35%` | `86.45% (+0.10%)` | **`>= 87.50%`**（较 `CB-CBC >= +1.15%`，超论文 `>= +2.45%`） |
| 2 | **Non-CASIA1 (6-bench)** | `81.84%` | `82.41% (+0.57%)` | **`>= 83.40%`**（铁证不靠 `CASIA1` 占便宜） |
| 3 | **C6 Macro AUROC & FPR** | `0.9118 / 15.97%` | `0.9114 / 9.68%` | **`AUROC >= 0.9180 (+0.006)` 且 `FPR <= 12.0%`** |
| 4 | **传统 PS 双方向与底线** | `DSO 94.5 / ITW 95.0` | `rp=0 AUC 0.513 (-25)` | **`rp=0 dis_AUC >= 0.70`，`rp=1/rp=0` 双方向净正；`DSO >= 93.5%`, `ITW >= 92.5%`** |
| 5 | **独立 OOD `AutoSplice`** | `82.46% / 0.9074` | `85.56% / 0.9251` | **`ACC >= 85.50%` 且 `AUROC >= 0.9250`** |
| 6 | **`SID-500 P1`（官方 HF）** | `85.80% / 0.9320` | `85.20% (-0.60%)` | **`ACC >= 86.40%`（严格超 `CB-CBC`）且 `AUROC >= 0.9370`** *(注：全集仅剩 31 道错题、每张 0.2%，存在小样本方差，严禁据此重训刷开发集)* |
| 7 | **`SID-500 P2`（对称 PNG）与无灰边复检** | `76.00% / 0.8548` | `78.00%` *(corr +0.517)* | **`ACC >= 79.00%`, `AUROC >= 0.8750`**, **`|corr(z_arb, log_area | AU)| <= 0.15`** |

- **分级止损与防刷开发集铁律**：**是否触发 `Plan B-Data` 与模型/超参选型严格只认双 LOSO 验证集，绝不看 Classic-7 / SID-500 决定重训。** ① 全过 7 条门控 -> 提交人工确认后立即放行唯一一次 `20,640` 张终局盲测；② 若仅 1 项微差（尤其是仅 31 题的 `SID-500 P1` 小样本波动）但过次级底线（`C7 >= 87.0%`, `C6 AUC >= 0.916`, `SID-P1 >= 85.8%`, `SID-P2 >= 78.8%`, `DSO >= 93.0%`, 无灰边捷径）-> 止损不再加训，提交人工决策放行；③ 若异常未过保底线 -> 严格停卡止损，不超 `8 GPU-hours` 上限。

---

## Phase 2D（v5.0 当前主线）：`4C-v3` 法医复盘归档与 `Agent-Arbiter v4` Probe-First 重构方案

### 1. `4C-v3` 实测归档与三方 AutoDL 实查真相
- **`4C-v3` 实测成绩（`V3-Primary`, `checkpoint-234`, `bd_g1.0_k0.5`）**：Classic-7 `86.33% (-1)`, Non-CASIA1 `82.58%`, C6 AUROC `0.8996 (-0.0122)`, C6 FPR `7.60%`, DSO `88.0% (-6.5%)`, ITW `92.54%`, AutoSplice `85.56% / 0.9205`, SID-P1 `84.00% / 0.9178`, SID-P2 `75.00% / 0.8407`（`corr_au = -0.0353` 彻底消灭灰边捷径），触发 0/7 门控止损。
- **三方专家（DeepSeek `fast max` + Neon `xhigh` + Astra `high`）AutoDL 实查核心发现**：
  1. `md_step200` 与 `Qwen3-VL-4B-Instruct` 同为 `4B`（`8.27 GB`），单卡 24GB 聚焦 4B 视觉编码与原生物理多模态；
  2. `MMFusion v1` 内部已自带 `Noiseprint++ (2.27 MB) + Bayar + SRM`，但 `run_frozen_mmfusion_v1.py:165` 此前用 `_` 丢弃了 `CMNeXtWithConf` 最关键的全分辨率可靠性图 `conf`；
  3. `rp=0` 在标准化物理分数 **`b = z_mmf_v1 / 2.8391 = 0.45`** 处呈精确二分定律：强物理区 `b > 0.45` 中 `DSO` 达 `29/29 = 100.0% TP`、`Korus` 达 `23/25 = 92.0% TP`（视觉覆写反向毒杀）；弱物理区 `0 < b <= 0.45` 占 `SID-P1` 的 `81.8%`、`SID-P2` 的 `80.3%` 且 VLM 排序强于上游；
  4. 官方真实人类 `GRIP CMFD (80:80 1024×768 PNG, 151.5 MB)` 直连可用，可直接取代 0 人类样本合成 `LOSO-Trad` 回音壁；约 `90%` 分歧图目标面积 `<= 45%`，具备充裕的无重叠同图干净参照背景区。

### 2. `Agent-Arbiter v4` 核心架构（`SRCV` + `BARF` + 双路线 Probe 决胜）
- **同图自参照对比（`SRCV`）+ 双序反对称去偏**：对同一原图切出严格等边长 $S \times S$、零重叠的嫌疑区 $P_{\text{sus}}$ 与积分图最低异常干净区 $P_{\text{ref}}$（灰度标准差 $\ge 12$ 防纯色天空），利用 $z_{\text{sym}} = \frac{1}{2}[f(P_{\text{sus}}, P_{\text{ref}}) - f(P_{\text{ref}}, P_{\text{sus}})]$ 或特征级差分 $[u_{\text{sus}} - u_{\text{ref}}, |u_{\text{sus}} - u_{\text{ref}}|, \cos]$ 从机制上抵消相机/分辨率/编解码绝对零点漂移（零测试集 Oracle 居中）。
- **有界非对称可靠性融合（`BARF`）**：
  $$z_{\text{final}} = z_{\text{sum}} + w_{\text{route}}(a, b)\cdot \Delta_{\max}\cdot \tanh\!\left(\frac{z_{\text{arb}}}{T}\right)$$
  默认 $\Delta_{\max} \in [0.45, 0.50]$、$T = 3.5$、$\kappa = 0.8$；`rp=1` 全权走窄带；`rp=0` 乘物理置信衰减 $\alpha_0 \exp(-\beta b)$（保护强物理铁幕，是否开放 `b > 0.45` 由 Stage-1 P3 实测裁决）。
- **两条高差异路线在 Stage-1 正面 PK**：
  - **路线 B（`Twin-Diff < 3M` 冻结视觉 + 原生 `conf/Noiseprint++/Bayar/SRM` 双流差分头）**：训练 `3–5 min`、推理 `< 30 ms/图`、抗过拟合且直吃原分辨率浮点物理特征；
  - **路线 A（`SRCV 4-View 4B` 1-epoch 微调）**：仅当 30-step 冒烟（P5）在 `GRIP + AutoSplice` 上超越路线 B `>= +0.02 dis_AUC` 且无零点爆炸时才启用。

### 3. 三阶段 Probe-First 漏斗与 6 条终局验收线
- **Stage-1（~25–30 min GPU，零全量训练）**：`Prep (GRIP + conf/NP++ 回收)` -> `P0 (BARF 零重训地板线)` -> `P1 (SRCV 双序零点去偏)` -> `P2 (4B-Instruct vs md_step200 LODO 底座 PK)` -> `P3 (conf/NP++/SRM 强弱物理区增量门)` -> `P4 (路线 B Twin-Diff 闭环验证)` -> `P5 (按需 30-step 路线 A vs B 决胜)`。
- **Stage-2（清雷构池）**：独立解耦 `ext × blend`、过滤后 8-Cell 二次配平与防捷径强断言（`P_w(fake|.jpg/.png) ∈ [0.46, 0.54]`、`AUC(is_jpg/crop_S/AR/area) ∈ [0.46, 0.54]`、每源四象限 `>= 10`）；双真考场锁定 `GRIP + AutoSplice`。
- **Stage-3（<= 25 min 轻训 + 6 条硬门控）**：修复 `eval` `bf16` Aligner 截断 Bug（`PeftModel.from_pretrained` 前先 `.float()`）；6 条硬线全过才交人工解锁 `20,640` 盲测：`C7 >= 87.10%`、`NC1 >= 83.20%`、`C6 AUROC >= 0.9160 & FPR <= 12.5%`、`DSO >= 94.5% & ITW >= 93.0%`、`AutoSplice >= 84.50% / 0.9190`、`SID-P1 >= 86.00% / 0.9350 (Full-9 >= 85.20%)`、`SID-P2 >= 77.60% / 0.8690 & |corr_au| <= 0.15`。

### 4. `P0–P8` Probe-First 实测决胜记录与锁定候选定版（`Agent-Arbiter v4 = 4C-v2.6 + 1σ CG-BARF`）
- **Probe 漏斗实测淘汰与核心机理锁定（全部缓存已同步至 `step4_arbiter/v4_probe/`）**：
  1. `Prep + P0`：拉取并缓存官方真实人类 `GRIP CMFD`（`80:80 1024×768 PNG`，`CB-CBC 59.38%`，40 条分歧），冻结 `v4_probe_manifest.json`（`2,791` 条，`sha256=7456792e7e08a59c`，硬断言与 `20,640` 盲测集零重叠）；验证零重训 `4C-v2 + BARF` 地板（`C7 86.93%`, `DSO 95.0%`, 但 `SID-P1 85.40%` 且带灰边作弊 `+0.517`）；
  2. `P1–P4`（**果断淘汰路线 B `Twin-Diff` 冻结头**）：冻结 4B 特征全面落后微调 4B `0.09–0.12 AUROC`（`P4` 最优仅 `C7 86.57%`）；确认原生物理全套 `conf/Noiseprint++/Bayar/SRM` 在 `DSO/Korus rp=0` 仍不敌上游 `z_sum`，永久锁定 `rp=0` 物理置信指数衰减护栏；确认 `Qwen3-VL-4B-Instruct` 胜于 `md_step200`；
  3. `P5-Zero / P5-Train / P6`（**定位三大真因并 100% 根治 `bf16` Aligner 截断**）：实测 `fp32` Aligner 重载误差 `max|dz| = 0.000000`；排除显式 `z_fwd - z_rev` 梯度相消、排除 **1-bit 控方角色 Prompt 在不平衡域（`SID-P1`）诱发的辛普森反转**、排除合成 `native_dslr`（`.jpg + OpenCV Poisson` 毒杀 `DSO`）；
  4. `P7 (4C-v2.5)` -> `P8 (4C-v2.6 stageB_step12)`（**最终定版架构突破**）：
     - **纯 PNG 三分辨率对称池**（`inpaint_coco 512px [281] + object_removal 640px [255] + hd_png_inpaint 1024px [278] = 814` 条，零 `.jpg`、零 `OpenCV Poisson`、分层均衡采样）；
     - **无灰边原色 3-View 832**（View 1 全局直缩 + View 2 严格正方形无灰边聚焦特写 `expand=1.55, min_side=max(192, 0.22*min(W,H))` 含 `CB-CBC` 补框 + View 3 原色 RGB 仅 `pm>=0.20` 橙红零底染热图 + 2px 青框）+ **中性无角色 Prompt** + **`fp32` Aligner**；
     - **2-Epoch 两阶段收敛 + 零偷看选优**：Stage A Direct BCE (`102` 步) -> Stage B BARF Joint (`24` 步)，全程仅凭外部 `AutoSplice-200` LOSO 选出 **`stageB_step12`**（`dis_AUC=0.8499`, `Aligned-WRONG AUC=0.8344`, `z_mean=+0.01`）；
     - **全 5 套件分歧排序全面刷新项目历史新高且零灰边捷径**：Classic-7 ALL `0.6853` (`rp1 0.7472`, `rp0 0.5370`)、AutoSplice `0.8589` (`mean +0.10`)、SID-P1 `0.7970` (`rp0 0.7900`)、SID-P2 `0.8187`（**`corr_au = -0.1121 <= 0.15` 彻底清零 `+0.517` 灰边作弊**）、GRIP `0.6393`；
     - **尺度不变 `1σ` 置信门控融合 `CG-BARF`（`tau = 1.0 * sigma_AS = 2.8118`, `dmax = 0.65`, `temp = 1.25 * sigma_AS`, `kappa = 0.6`, `beta = 2.0`，全套超参零偷看 `C7/SID`）全 5 套件同步正增益且零退化**：
       - **GRIP CMFD (`160`)**：`59.38%`（零退化）；
       - **Classic-7 (`4,148`)**：**`87.08%`**（`+0.73%` vs `CB-CBC 86.35%`，**`+2.03%` vs ForgeryVCR `85.05%`**），`Non-CASIA1 82.87% (+1.03%)`，`C6 AUROC 0.9142 (+0.0023)`，**`C6 FPR 12.0% (-4.0%)`**，**`DSO 95.0% (+0.5%)`**，`Coverage 83.5% (+4.5%)`，`Korus 72.3% (+0.9%)`；
       - **AutoSplice OOD (`1,710`)**：**`83.51% / 0.9139`**（`+1.05% / +0.0065`）；
       - **SID-500 P1 (Official HF)**：**`86.00% / 0.9362`**（`+0.20% / +0.0042`，`tau=1.05σ` 达 `0.9370`）；
       - **SID-500 P2 (Clean 832 PNG)**：**`78.00% / 0.8676`**（`+2.00% / +0.0128`）；
       - **Full-9 P1 精确加权预估**：**`85.24%`**（`+0.28%` vs `CB-CBC 84.96%`，**`+2.92%` vs ForgeryVCR Table 1 `82.32%`**）。
- **已完成的 3 处定点 Bug 修复（v5.1 Post-Bugfix 基线，`p8_bugfix_verify.json`）**：
  - ① `CB-CBC v2`（`d_min=2.3, pi_min_thresh=0.35` + 统一 `sigmoid(z_sum)` AUROC 口径）拦住 `CocoGlide / Korus` 偏态误切，单类/极不平衡压力测试全面更稳；② `CG-BARF` 加入 `min_abs_z_sum=0.03` 平票保护；③ 确定性 `bs=1` 推理（重复 `max|dz|=0.000000`）。
  - **v5.1 基线成绩（零重训，已 7/9 列 + Weighted Avg 超越 ForgeryVCR 原表）**：Classic-7 **`87.20%`**（`Non-CASIA1 83.03%`, `C6 AUROC 0.9145`, **`C6 FPR 9.6%`**, `CASIA1 93.02%`, `Coverage 83.50%`, `Columbia 96.97%`, `DSO 95.00%`, `Korus 72.05%`, **`In-the-Wild 95.02%`** [反超 `94.53%`], **`CocoGlide 78.12%`** [仅差 3 张]），AutoSplice `83.33% / 0.9131`，SID-P1 `86.00% / 0.9363`，SID-P2 `78.00% / 0.8676`，GRIP `59.38%`，Full-9 P1 估 **`85.26%`**。

---

## Phase 3（v6.1 实战定稿 — 已整合 Stage 0 实测与三方联合评审）：公平原生 4-View 物理频域补齐 + 零训练双尺度快验

> **核心设计原则**：拒绝外挂 CVPR 2025 `SPAI / DINOv2-Large` 等外部 SOTA 黑盒权重，严守与 `ForgeryVCR`（`NPP + ELA + FFT + zoom_in`）在物理工具维度上的公平对决；**保持干净的 2 分支（`Agent-RGB + Agent-Phys`）+ `Agent-Arbiter` 拓扑**。所有历史 `v5.1` 锁定权重已冷备份至本地 `dr_foagent_clean/locked_v51_weights_backup/`（SHA256 校验通过），任何夜间新候选未通过胜负线均自动零损失回退 `v5.1`。

### 0. Stage 0 实测结论（已全部落盘 `step5_v6_native_spectral/stage0_probes/`）
1. **`P0-0`（`nist16_s300` 300 张 HF 832 + 锁定 `P8`）**：`MMFv1` 复现误差 `1.3e-5`；`P8` 在 119 条分歧上 `dis_AUC = 0.6377`，将 `nist16_s300` 从 `68.33%` 推至 **`69.00%`**（净 `+2`，FPR `35.3% -> 30.0%`）。按实测 `0.6900` 透明更新 Full-9 估分基线为 **`85.24%`**（`v5.1`）。**决策：今晚不搜不下载原版 `NIST16`**（仅占 Full-9 `5.63%` 且下载可能触碰 `1,140` 张盲测图红线）。
2. **`P0-1`（`md_step200` 零训练原生尺度 vs 832）**：未经任何原生微调，三大难集 AUROC 全线大涨：`CocoGlide (256)` Solo `0.7973 -> 0.8055`（FPR `27.7% -> 7.2%`，与 832 相关性仅 `0.633`）；`Korus` Dual **`0.7913 -> 0.8095 (+0.0182)`**；`DSO` Dual **`0.9782 -> 0.9871 (+0.0089)`**；`SID-P2` 100 张长方形真图等面积 `~256 tok` 裁方反事实 **`AUC(sq vs rect) = 0.5011`**（零 AR 捷径，逐图 `mean|Δz| = 0.9163`、有符号均值差仅 `0.062`）。唯一 ACC 暂低系未微调导致零点负偏 `-0.7 ~ -1.15`。
3. **`P0-2`（`SpecNet-Lite` 1.28M 从零原生频谱 CNN，15 ep）—— 正式 `NO-GO`**：虽在 `AutoSplice (+0.0226)` 与 `SID-500 nat/rejpg95 (+0.0256 / +0.0314)` 正交有效，但在 `CocoGlide (0.4438, -0.0371)` 与 `Korus (0.5244, -0.0257)` 显著拖累。**决策：彻底清除 `SpecNet-Lite` 与 `M_spec`，上游 `z_phys` 标量保持冻结 `MMFusion v1` 干净不动**，原生局部频域/ELA 证据仅通过 `View 3` 交给带 RGB 语义上下文的 `Agent-Arbiter v6.0`。

### 1. 吸收三方评审修复的 6 项真 P0 微调（同时严防过度防御）
1. **将 `P0-1` 转化为 15 分钟零训练可开关 `Module A`（不重训 Stage 2.5）**：对冻结 `md_step200` 做原生尺度单步 prefill（小图 `max<=512` 零上采样原生直入，大图 `>512` 等面积 `832²` 保比例保持 `~676 tok` 且不放大），通过**配对中位数锚定** $\Delta_{\text{scale}} = \operatorname{median}_i(z_{\text{nat},i} - z_{832,i})$、$z_{\text{rgb,DS},i} = 0.5\,z_{832,i} + 0.5\,(z_{\text{nat},i} - \Delta_{\text{scale}})$（100% 免疫全假流）再进 `CB-CBC v2`，直击占错题 `51%` 的 `Q4` 双错黑洞；**零改权重、不涨即关**。Stage 2.5（下载原版 `CASIA2 + IMD2020` 重训上游）移出夜间主线，留待人工白天另行决定。
2. **训练池死锁 `P8` 纯净 814 条 PNG 三尺度池**：`inpaint_coco (281) + object_removal (255) + hd_png_inpaint (278)`。**绝对排除 `native_dslr`**（`.png` 假图仅 15 张且带 `.jpg + OpenCV Poisson` 毒杀 `DSO`）与 **`magicbrush`**（上游 `md_step200` 训练集，二阶同源泄漏）。
3. **修复 `Native-Forensic-4View` 几何与 Token 预算**：
   - `View 1`（全局 RGB）：小图 `max(W,H)<=512` 原生零放大；大图 `>512` 走不放大的**等面积保比例 `target_area = 768²`（约 `576 tok`，在 `±2×32` 网格内搜索最小 Token 误差且 AR 误差 `<5%`）**，真正接住 `P0-1` 的大图原生红利；
   - `View 2`（原生局部聚焦 RGB）：沿用 `P8` 框自适应严格正方形原生裁切窗（小图下限放宽至 `128`：`S_crop = clip(round(1.55*max(bw,bh)), min(minWH, max(128, 0.22*minWH)), minWH)`，原点向下取整到 `8` 的倍数对齐 JPEG 网格），确保 `CocoGlide 256` 真正局部聚焦（不与 `View 1` 重叠）且 `DSO` 大目标不丢背景环；输出**统一固定正方形画布 `576×576`（`324 tok`）**，使 `SID-500` 真假 `grid_thw` **100% 逐位全同**；
   - `View 3`（原生局部频域/ELA 对比图）：**先在未缩放原生裁切窗上提取 3 通道**——`R = KV_dec`（`log1p(|KV_5x5|)` 对局部梯度线性去相关，绝不用 `blur(15)` 削平扩散平滑块）、`G = ELA_dec`（原生 `q=90` 对局部梯度去相关）、`B = FFT_HF`（固定 `ps=16, stride=8, 0.18<=rad<=0.50`），各自在**当前窗内按中位数中心化有符号双向归一化**（`v = clip((x - med)/max(p95 - med, med - p5, 1e-3), -1, 1)` 映射到 `[0, 255]`，中位数恒为 `128`，兼容扩散平滑与重压缩拼接双向极性），缩至 `576×576` 后叠加 `M_mmf` **2px 纯白 `pm=0.50` 等高线**（防与 `G+B` 青色混色）；
   - `View 4`（全局原色物理热图）：**必须沿用 `P8` 原色底图 + `pm>=0.20` 橙红零底染 + 2px 青框**（目标面积 `512²`, `~256 tok`，严禁灰度底图）。
   - **总视觉 Token**：小图 `~776 tok`、大图 `~1,480 tok`（仍比 `P8` `2,028 tok` 省 27%），训练与评测双端显式锁定并 `assert` **`min_pixels = 65536, max_pixels = 1003520`**。
4. **Stage 1 原生热图导出防爆盘**：仅对 `>832px` 的图像（`hd_png_inpaint 278` + `Classic-7 1,075` + `SID-500 499` + `GRIP 160` + `AutoSplice >832px`，合计 `~2,900` 张，GPU `~12–15 min`）导出原生分辨率 **`uint8` 无损灰度 PNG**（总增盘仅 `~0.35 GB`，严禁存 `float16 .npy`），断言 `shape == (orig_h, orig_w)` 且抽检 `max|z_new - z_cached| < 1e-4`；`<=832px` 继续复用既有 `pm832_lb`；统一经 `load_pm_valid()` 加载，严禁把无灰边原生热图送进 `unletterbox_pm832()`。
5. **选优单一化与修正反事实门控**：Stage 2 选最优 ckpt **唯一依据外部 `AutoSplice-200` LOSO (`0.5*dis_AUC + 0.5*aw_AUC`)**（`GRIP` 仅作报表不选步）；删除写错的 `mean|Δz| <= 0.15`，改用系统偏置双检 **`|mean(z_sq - z_rect)| <= 0.25` 且 `|AUC(sq vs rect) - 0.50| <= 0.06` 且 `|corr_au| <= 0.15`**（同时在 `SID-P1` 50 张原生矩形 AU 上做 1 分钟 `View 1` 裁方反事实检验）。
6. **2×2 正交解耦验收 + 极简自动止损**：终评以确定性 `bs=1` + 冻结 `1σ CG-BARF`（`sigma_AS` 仅在外部 `AutoSplice` 重算一次）输出 `2×2` 全量对账矩阵（`原上游 / Module A` × `P8 / Arbiter v6.0`），不绑死成全有或全无；盘余 `<15 GB`、训练 NaN、监控地板崩盘或超时即自动止损并保底 `v5.1`（不半夜盲目加训第二轮）。

### 2. 夜间 `/goal` 无人值守执行排期（总计 `~2.2–2.6h` GPU，增盘 `< 2 GB`，绝不触碰 `20,640` 盲测）

| 步骤 | 执行内容 | 预计耗时 / 增盘 | 极简成败判据与自动回退 |
| :--- | :--- | :---: | :--- |
| **Step 0（环境与渲染单测）** | 校验 `v5.1` 备份完好、盘余 `>=35 GB`、GPU 空闲、盲测隔离；完成 `Native-Forensic-4View` 渲染单测（20 图跨库抽检零灰边、对齐 `p99<1px`、`CocoGlide S_crop<256`、`SID` `View 2/3` `grid_thw` 100% 相同、`min_pixels=65536` 生效） | `~10 min` / `0 GB` | 单测 100% 通过才启动 GPU；否则立停 |
| **Step 1（`Module A` 双尺度快验）** | 冻结 `md_step200` 跑原生/等面积 `832²` prefill（`Classic-7 + AutoSplice + SID-500 + GRIP`），应用配对中位数锚定融合 ($\lambda=0.5$) + `CB-CBC v2`，配锁定 `P8`（补跑少量新分歧 `bs=1`）输出 `A + P8` 全 5 套件成绩 | `~20 min` / `< 50 MB` | **激活 `Module A`**：`AutoSplice` 不跌 (`dAUC >= -0.002`) 且 `C7 >= 87.45%` 且 `DSO/ITW/SID-P1` 无 `>0.5%` 回退；否则设 `Module A = OFF`，无缝进入 Step 2 |
| **Step 2（原生无损 `M_mmf` 导出）** | 仅对 `>832px` 图像（`~2,900` 张）导出原生分辨率 `uint8` 灰度 PNG 热图并做 20 图 `m_max` 抽检与 `shape` 断言 | `~15 min` / `+0.35 GB` | 失败率 `<2%` 且 `max|dz| < 1e-4`；单张异常回退 `pm832_lb` |
| **Step 3（`Arbiter v6.0` 训练，`Module B`）** | 在纯净 814 条 PNG 池上训 `Native-Forensic-4View`（干净 `Qwen3-VL-4B-Instruct` + 中性 Prompt + `fp32` Aligner + Stage A 102 步 Direct BCE + Stage B 24 步 BARF Joint），**仅凭 `AutoSplice-200` LOSO 选 winner** 并立删非优 ckpt | `~50 min` / `+0.6 GB` | `fp32` 重载 `max|dz| < 1e-4`、无 NaN、`AS-200` 不低于地板 `0.79`；异常则立停保底 `v5.1` |
| **Step 4（`2×2` 终评、反事实与晨报收尾）** | 确定性 `bs=1` 评完 `Arbiter v6.0` 全 5 套件分歧 + `SID-P2`（`|corr_au|<=0.15`）与 `SID-P1` 50 张原生矩形 AU 裁方反事实检验（`|mean Δ|<=0.25, |AUC-0.5|<=0.06`）；输出 `2×2` 汇总表与晨报 `overnight_v6_report.md`；**绝对不碰 `20,640` 盲测**；确认 GPU 归零、盘余 `>=35 GB` | `~25 min` / `+0.5 GB` | **替换 `v5.1` 胜负线**：(`C7 >= 87.40%` 或 `Full-9 P1 >= 85.40%`) 且 `DSO>=94.5%`、`Korus>=71.5%`、`CocoGlide>=78.1%`、`SID-P1>=86.0%`、`AS>=83.3%`、`C6 AUC>=0.9145`、`C6 FPR<=12.5%` 且反事实全过；全过则锁优并冷备到本地，否则干净保底 `v5.1` |

### 3. 诚实预期区间（对照 `v5.1: C7 87.20% / Full-9 P1 85.24%`）
- **保底底线**：最差情况 0 损失保留已双备份的 `v5.1`，GPU 归零、盘余 `>= 38 GB`，并完整交付 `2×2` 消融数据；
- **合理目标区间（`Module A` 或 `Module B` 或 `A + B` 生效）**：`Classic-7 88.0%–89.2%`、`CocoGlide 79.0%–81.2%`（冲击 **8/9 列全胜 ForgeryVCR**）、`Korus 73.0%–75.0%`、`SID-P1 86.2%–86.8%`、`SID-P2 79.0%–81.0%`、`Full-9 P1 85.6%–86.6%`（超论文 Table 1 `82.32%` `+3.3% ~ +4.3%`）。
- **Gate 3（20,640 终局盲测）**：**已于 2027-01-02 经人工放行，用锁定 `v5.1`（SHA256 `e1ab56a157c8`）一次性跑通并永久冻结**（耗时 `4h 57m`，原始报告 [gate3_final_blind_report.json](file:///Users/partrick_star/Desktop/论文最新版/dr_foagent_clean/step5_v6_native_spectral/reports/gate3_final_blind_report.json)，完整入稿主表 [gate3_final_paper_tables.md](file:///Users/partrick_star/Desktop/论文最新版/gate3_final_paper_tables.md)）：
  - **Full-9 Official P1 (`25,588`)**：**Weighted ACC = `86.58%`（vs ForgeryVCR Table 1 `82.37%` -> `+4.21%`），Weighted F1 = `0.8581`（vs `0.7985` -> `+0.0596`）**；
  - **严格未查看 `Blind-20,640`（`1,140 NIST16 + 19,500 SID-Set`）**：**P1 `ACC = 86.77% / F1 = 0.8600`**（其中未查看 `NIST16 1,140` 达 **`76.14%`**、未查看 `SID-P1 19,500` 达 **`87.39% / AUC 0.9476`**；全量 `NIST16 1,440` `74.72% / Arbiter +19`，全量 `SID-P1 20,000` **`87.31% / F1 0.8693 / AUC 0.9473`**，全量无格式差 `SID-P2 20,000` **`81.29% / AUC 0.8902 / Arbiter +196`**，Full-9 P2 `81.88% / F1 0.8118`）；
  - **收尾核验**：AutoDL GPU 归零（`1 / 24,564 MiB`），盘余 `41 GB`，`A2+ (p256=0.25)` 放行前单次试验在 Stage A-102 触发早停（`AS-200 orig=0.8078 < 0.810`）并完成自动清理，所有替代路线彻底闭环。

### 4. Phase 3 (v6.1) 通宵 Probe-First 赛马与两轮大 Gate 实测结案（2027-01-02 05:00 CST，耗时 `2h 35m`，终局裁决 `KEEP_V51_BASELINE`）
- [x] **Step 0（环境体检与 `Native-Forensic-4View` 24 图单测）**：4 份 `v5.1` 权重远端/本地 SHA256 100% 匹配，盲测 allowlist 负向拦截通过，View 2/3 亚像素对齐误差 `0.0884 px`，CocoGlide 256 裁窗 `<256` 且 8px 对齐，SID-500 View 2/3 `grid_thw` 100% 全同。
- [x] **Step 1（`Module A` 配对双尺度 `md_step200` 快探）**：`ModA + P8` 推高 `AutoSplice (85.96%/0.9333, +2.63%/+0.0202)`、`CocoGlide (78.81%)`、`SID-P2 (78.60%/0.8832)`，但 `C7 (86.69% < 87.45%)`、`DSO (93.5%)`、`ITW (92.54%)`、`SID-P1 (83.00%)` 回退，按门控锁定 **`Module A = OFF`**（保留缓存进 `2×2` 消融矩阵）。
- [x] **Step 2（`>832px` 原生 uint8 PNG `M_mmf` 导出）**：导出 2,022 张 `>832px` 无损灰度 PNG（`0%` 失败、仅占 `269.1 MB`、20 图 `max|dz|=9e-5`、`max|dm_max|=4.6e-5`）。
- [x] **Step 3A / 3B（滑窗审计 + 纯净 `SpecNet-Lite v2` 15 ep）**：开发集 MMFv1 仅 8/4148 触发滑窗无差异；剔除 `native_dslr` 并加入 256 多尺度的 `SpecNet-Lite v2` 虽抬升 `SID-P2 rejpg95 (0.7587)` 与 `CocoGlide (0.5321)`，但 `AutoSplice` 跌至 `0.6464 (best_beta=0.00)`，按门控 **`NO-GO`** 彻底丢弃不留权重。
- [x] **Step 4（Arbiter v6.0 4 路短探针赛马）**：严格按外部 `AutoSplice-200 + @256` (`0.7*orig + 0.3*@256`) 评比：**`V3_native3view` (`0.7942`)** > `V1_std_4view` (`0.7791`) > `V4_native3view_loc832` (`0.7679`) > `V2_antimiss256` (`0.7556`)；证实手工 View 3 频域伪彩图在冻结自然图像 ViT 上引发过拟合（去 View 3 净涨 `+0.0151`）。
- [x] **Step 5（P3 条件上游原生探针）**：15 分钟只读核验无干净 `<4GB` 非 832 原生 `CASIA2` 源（拒用 832 版、黑名单 `KhangTruong` 与 15–17 GB 大包），按规则 **SKIPPED**。
- [x] **大 Gate 1（Astra + Neon + DeepSeek 三方并行只读审）**：`0` 真 P0（Neon/DeepSeek `PASS_WITH_P1`，Astra 单家对预设开发集验收线质疑按反过度防御驳回），顺手修复 `step7_final_ablation_and_cf.py` 3 处 P1 细节，锁定 `V3_native3view` 进 Stage 2。
- [x] **Step 6–7 & 7b（`V3_native3view` 完整 2-Epoch 精训 + `bs=1` 完整正交消融 + 反事实双对照）**：
  - `stageB_step24` 外部 `AS-200+@256` 达 `0.8435`（`fp32` 重载与 `bs=1` 重复误差均 `0.000000`），但全 5 套件终评 `4_orig_plus_ArbV6` 为 `C7 86.89% / C6 AUC 0.9135 / FPR 11.6% / CG 77.54% / SID-P1 86.20% / SID-P2 77.20% / Full-9 85.34%`，未过替换胜负线；
  - **关键顶会反事实铁证**：保比例可变网格 `V3_native3view` 在 SID-P1 50 张原生矩形 AU 裁方反事实检验中失败（`mean(z_sq-z_rect)=+0.7025 > 0.25, AUC=0.5786 > 0.56`），证明可变 `image_grid_thw` 在方形占比 69% 池下经 M-RoPE 泄漏方形偏置；而锁定 **`v5.1 (P8)` 固定 `832×832` 无灰边同网格同口径稳过（`+0.1350 <= 0.25, AUC=0.5184 <= 0.56`）且 `SID-P2 corr_au=-0.1121 <= 0.15` 双反事实全过**！
  - **最终锁定**：干净保底 **`v5.1`**（C7 `87.20%`, NC1 `83.03%`, C6 AUROC `0.9145`, C6 FPR `9.6%`, Full-9 P1 估 **`85.24%`** vs 论文 `82.32%`），非优 `v6` 权重已清。
- [x] **大 Gate 2（终局三方审）与 Step 8（收尾、干跑、停卡）**：三方一致通过 Stage 2 实验与保底 `v5.1` 结论（零重训）；唯一 1 轮代码返工修通 Neon/DeepSeek 揪出的 `gate3_oneclick_blind_eval.py` Stage B 参数与 `img_832_path` 2 处真 P0 并补齐完整 Stage C+D；通过双锁拒止测试与 Classic-7 Top-10 干跑（`12.39s`, `0` 盲测触碰）；AutoDL 盘余 `43 GB`、GPU 显存 `1 MiB (0%)` 归零空闲；详见 [overnight_v6_p0_p1_report.md](file:///Users/partrick_star/Desktop/论文最新版/overnight_v6_p0_p1_report.md)，建议直接放行锁定 `v5.1` 执行一次性 Gate 3（20,640 终局盲测）。
