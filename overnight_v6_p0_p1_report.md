# DR-FoAgent Phase 3 v6.1 通宵 Probe-First 赛马与两轮大 Gate 审查晨报

> **执行纪律核验（总耗时 `2h 35m`，远低于 `6.0h` Gate 2 红线与 `7.0h` 硬上限）**：
> - 全程严格执行「仅设 2 个大 Gate、每 Gate 并行派发 Astra + Neon + DeepSeek 三方独立只读审 1 次、仅对实锤真 P0 最多返工 1 轮且返工完绝不复审、反过度防御不吃单家理论洁癖、绝不触碰 `20,640` 张未查看终局盲测集」铁律；
> - **AutoDL 最终停卡状态（2027-01-02 05:00 CST 实测）**：GPU 显存 **`1 / 24,564 MiB`（`0%` 利用率，`0` 计算进程，已完全停卡归零）**；`/root/autodl-tmp` 盘余 **`43 GB`**（远高于 `15 GB` 红线）；4 份 `v5.1` 锁定权重远端与本地 SHA256 100% 完好一致；非优临时权重已清空；**`20,640` 张盲测集零触碰**。

---

## 明早 2 分钟速览总表

### 1. 一句话终局结论与明早 Gate 3 放行建议
- **终局裁决：`KEEP_V51_BASELINE`（干净保底已双备份的锁定 `v5.1`，不强行替换！）**
- **明早是否建议直接放行 Gate 3（20,640 终局盲测）？**
  - **明确建议：直接放行锁定 `v5.1`（`md_step200 + 冻结 MMFv1 + CB-CBC v2 + P8 stageB_step12 固定 832×832 无灰边三视图 + 1σ CG-BARF`）执行一次性 Gate 3 盲测！**
  - **三大硬核理由**：
    1. **多路赛马彻底排清替代路线，无任何遗憾**：通宵对 `Module A` 配对双尺度、纯净 `SpecNet-Lite v2`、以及 `Arbiter v6.0` 4 路变体（4-View 频域伪彩 / 256 小图 replay / 原生 3-View 576 / 原生 3-View 832）做了完整对照与 2-Epoch 精训，`v5.1` 仍是唯一在 **Classic-7 (`87.20%`)、C6 AUROC (`0.9145`)、C6 FPR (`9.6%`)、DSO (`95.0%`)、ITW (`95.02%`)、CocoGlide (`78.12%`)、SID-P2 (`78.00%`)** 上综合最强且 `Full-9 P1` 预估 **`85.24%`（超 ForgeryVCR 原论文 `82.32%` 整整 `+2.92%`）** 的冠军；
    2. **新增两条极具论文价值的顶会级消融与反事实铁证**：① 砍掉手工频域伪彩 View 3 后外部 `AutoSplice` 反而净涨 `+0.0151`，证明自然图像预训练 ViT 不宜直接塞噪点伪彩；② 同批 50 张 SID-P1 原生矩形真图裁方反事实检验中，保比例可变网格 `Arbiter v6.0` 暴露了 **`+0.7025 / AUC=0.5786`（FAIL）** 的 M-RoPE 方形偏好泄漏，而锁定 **`v5.1 (P8)` 固定 `832×832` 无灰边同网格实现 `+0.1350 / AUC=0.5184`（PASS）+ `SID-P2 corr_au = -0.1121`（PASS）双反事实全过**；
    3. **Gate 3 一键脚本已修通全部真 P0 并完成干跑验真**：[gate3_oneclick_blind_eval.py](file:///Users/partrick_star/Desktop/论文最新版/dr_foagent_clean/step5_v6_native_spectral/gate3_oneclick_blind_eval.py) 已修复 Gate 2 揪出的 Stage B 参数与 832 缓存两处真 P0、补齐完整 Stage A–D 与双锁隔离，并在允许的 Classic-7 前 10 张图上干跑通过（`12.39s`, `0` 盲测触碰, `v5.1` SHA256 自动校验通过）。

### 2. 各路 Probe 赛马战绩总览

| 阶段 / 探针分支 | 核心方案与实验设置 | 关键实测战绩 | 判定与处置 |
| :--- | :--- | :--- | :--- |
| **Step 0 单测** | `Native-Forensic-4View` 24 图跨库单测 | 亚像素对齐 `0.0884 px (<1px)`、CocoGlide `S=128..172<256`、SID View2/3 `grid_thw` 全同、allowlist 负测通过 | **PASS** |
| **Step 1 (`Module A`)** | 冻结 `md_step200` 配对双尺度中位锚定 + `P8` | `AutoSplice 85.96%/0.9333 (+2.63%/+0.0202)`、`CocoGlide 78.81%`、`SID-P2 78.60%/0.8832`，但 `C7 86.69%`、`DSO 93.5%`、`ITW 92.54%`、`SID-P1 83.00% (-3.0%)` | **`Module A = OFF`**（保底原上游，保留消融缓存） |
| **Step 2 原生 `M_mmf`** | 导出 2,022 张 `>832px` 原生 uint8 PNG | `0/2022` 失败，仅占 `269.1 MB`，20 图 `max|dz|=9e-5`, `max|dm_max|=4.6e-5` | **PASS** |
| **Step 3A / 3B 物理探针** | CPU 滑窗/门控 + 纯净 PNG `SpecNet-Lite v2` (15 ep) | `MMFv1` 开发集仅 8/4148 滑窗无差异；`SpecNet v2` 抬升 `SID-P2 rejpg95 (0.7587)` 与 `CocoGlide (0.5321)`，但 `AutoSplice` 跌至 `0.6464 (best_beta=0.00)` | **`NO-GO`**（彻底丢弃，不留权重不污染） |
| **Step 4 赛马 `V3_native3view`** | 原生 3-View（去 View 3 伪彩，V2=`576²`，452–1,156 tok） | 68 步外部 `AS-200+@256` **`RACE = 0.7942`**（orig `0.8017` / @256 `0.7768`），全场第一 | **胜出进 Step 6 精训** |
| **Step 4 赛马 `V1_std_4view`** | 标准 4-View（含 View 3 `[KV, ELA, FFT]` 伪彩） | 51 步 `RACE = 0.7791 (-0.0151)`（orig `0.7935` / @256 `0.7454`），68 步过拟合回落 | 淘汰（已删 ckpt） |
| **Step 4 赛马 `V4_native3view_loc832`** | 原生 3-View + V2 强拉至 `832²` | 68 步 `RACE = 0.7679 (-0.0263)`（小裁窗 `4.5×` 放大致糊，`@256` 跌至 `0.7387`） | 淘汰（已删 ckpt） |
| **Step 4 赛马 `V2_antimiss256`** | V1 + >60% 框 peak 细化 + 20% 256 replay | 51 步 `RACE = 0.7556 (-0.0386)` | 淘汰（已删 ckpt） |
| **Step 5 上游原生 Probe** | 限时 15 分钟探测干净原生 `CASIA2 + IMD2020` | 仅官方 `IMD2020.zip` 直连可用；无干净 `<4GB` 非 832 原生 `CASIA2`（拒用 832 版与黑名单 `KhangTruong`，不碰 15–17 GB 爆盘大包） | **SKIPPED**（按规则止损） |
| **Step 6 `V3_native3view` 精训** | Stage A 102 步 + Stage B 24 步（`fp32` Aligner） | 外部 `AS-200+@256` 飙至 `stageB_step24` **`RACE = 0.8435`**（orig `0.8499` / @256 `0.8285`），`fp32` 重载与 `bs=1` 重复误差均为 **`0.000000`** | 完成精训入 Step 7 终评（赛后未过胜负线，已清理非优权重） |

### 3. 最终正交消融矩阵与冠军 `v5.1` 逐集对账表（确定性 `bs=1`，`1σ CG-BARF`，`NIST16=69.00%`）

| 系统配置 | GRIP | **Classic-7** | Non-CASIA1 | C6 AUROC | C6 FPR | CASIA1 | Coverage | Columbia | CocoGlide | Korus | DSO | ITW | AutoSplice (ACC/AUC) | **SID-P1** (ACC/AUC) | **SID-P2** (ACC/AUC) | **Full-9 P1 估** | 反事实 (`corr_au` / `50-AU rect->sq`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 原论文 ForgeryVCR Table 1 | — | `85.05%` | `80.27%` | — | `19.63%` | `91.86%` | `78.50%` | `95.04%` | `78.42%` | `66.14%` | `87.50%` | `94.53%` | — | `82.24%` *(20k)* | — | **`82.32%`** | — |
| `0_orig_cbcbc_only`（无裁决） | `59.38%` | `86.64%` | `82.33%` | `0.9119` | `12.6%` | `92.73%` | `79.00%` | `97.25%` | `76.95%` | `72.73%` | `94.5%` | `95.02%` | `82.46% / 0.9074` | `85.80% / 0.9320` | `76.00% / 0.8548` | `84.99%` | — |
| `1_modA_cbcbc_only`（单 ModA） | `58.13%` | `86.07%` | `81.96%` | `0.9133` | `11.5%` | `91.86%` | `79.00%` | `97.25%` | `77.54%` | `72.05%` | `94.0%` | `92.04%` | `84.74% / 0.9287` | `83.60% / 0.9166` | `78.60% / 0.8754` | `83.18%` | — |
| **`2_v51_orig_plus_P8`（终局冠军）** | **`59.38%`** | **`87.20%`** | **`83.03%`** | **`0.9145`** | **`9.6%`** | **`93.08%`** | **`83.00%`** | **`96.97%`** | **`78.12%`** | `72.05%` | **`95.0%`** | **`95.02%`** | `83.33% / 0.9131` | **`86.00% / 0.9363`** | **`78.00% / 0.8676`** | **`85.24% (+2.92%)`** | **`-0.1121` / `+0.1350, 0.5184` (全过)** |
| `3_modA_plus_P8`（ModA+P8） | `58.13%` | `86.69%` | `82.87%` | `0.9161` | `8.6%` | `92.09%` | `83.00%` | `97.25%` | `78.81%` | `71.59%` | `93.5%` | `92.54%` | `85.96% / 0.9333` | `83.00% / 0.9183` | `78.60% / 0.8832` | `82.81%` | *(ModA OFF)* |
| `4_orig_plus_ArbV6`（单 ArbV6） | `59.38%` | `86.89%` | `82.66%` | `0.9135` | `11.6%` | `92.85%` | `82.00%` | `96.97%` | `77.54%` | `72.50%` | `94.5%` | `95.02%` | `83.74% / 0.9158` | `86.20% / 0.9348` | `77.20% / 0.8661` | `85.34%` | `+0.1075` / **`+0.7025, 0.5786` (FAIL)** |
| `5_modA_plus_ArbV6`（双开） | `58.75%` | `86.43%` | `82.41%` | `0.9135` | `10.7%` | `92.09%` | `81.00%` | `97.25%` | `78.52%` | `71.82%` | `93.5%` | `92.54%` | `85.79% / 0.9327` | `83.20% / 0.9203` | `79.00% / 0.8837` | `82.92%` | `+0.1009` / **`+0.7025, 0.5786` (FAIL)** |

### 4. 两轮大 Gate 大白话 P0 / P1 处置速查
- **大 Gate 1（3 家只读审：Neon/DeepSeek `PASS_WITH_P1`、Astra 单家阻断按反过度防御驳回）**：**`0` 真 P0**；顺手 30 秒修补了 `step7_final_ablation_and_cf.py` 的 3 个 P1 小细节（解耦 `orig/modA` 相关性断言、加 `--module-a-on` 限定冠军竞争集合、原浮点算重复差）。
- **大 Gate 2（3 家只读审：Astra/DeepSeek `PASS_WITH_P1`、Neon 揪出尚未运行的 Gate 3 启动器 2 处真 P0）**：**Stage 2 全部实验、指标复算、反事实检验与「保底 `v5.1`」结论 0 真 P0、零重训**；在预备脚本 [gate3_oneclick_blind_eval.py](file:///Users/partrick_star/Desktop/论文最新版/dr_foagent_clean/step5_v6_native_spectral/gate3_oneclick_blind_eval.py) 全量盲测分支实锤 2 处真 P0（Stage B 传错 CLI 参数名、原生盲测 manifest 缺 `img_832_path`），已执行唯一 1 轮代码返工全部修通并补齐完整 Stage C+D 融合与三口径出表，完成 Classic-7 前 10 图干跑验真（返工完按铁律不复审）。

### 5. 明早一键放行 Gate 3 命令（仅在主人审阅本晨报拍板后手动执行）
```bash
# AutoDL (port 42014) 一次性放行锁定 v5.1 执行 20,640 终局盲测（默认已双锁防误触）
/root/autodl-tmp/envs/forgeryvcr/bin/python -u \
  /root/autodl-tmp/dr_foagent_clean/step5_v6_native_spectral/gate3_oneclick_blind_eval.py \
  --champion v51 --tile-agg top2_mean \
  --execute-full-blind --i-confirm-unlock-gate3-blind-20640
```

---

## 一、阶段一（Step 0–5）多路 Probe-First 赛马详细记录

1. **Step 0（环境体检与共享 `Native-Forensic-4View` 单测）**：
   - 本地 `locked_v51_weights_backup` 与 AutoDL 上 4 份 v5.1 锁定权重 SHA256 100% 匹配；AutoDL `/root/autodl-tmp` 盘余 `42.94 GB`，RTX 4090D 显存 `1 MiB` 空闲；20,640 盲测 allowlist 负向拦截测试通过。
   - 24 图跨库单测全过：零灰边、View 2/3 亚像素对齐最大误差 **`0.0884 px (< 1.0 px)`**、CocoGlide 256 裁窗 `S=128..172 < 256` 且原点 8px 对齐、SID-500 矩形 AU 与方形 TP 的 View 2/3 `image_grid_thw` 100% 全同 (`[1, 36, 36]`)、`min_pixels=65536` & `max_pixels=1003520` 显式锁死。
2. **Step 1（P1 主线 — Module A 零训练配对双尺度 `md_step200` 快探）**：
   - 实测 `ModA + P8` 虽推高独立 `AutoSplice`（`83.33%/0.9131 -> 85.96%/0.9333`, **`+2.63% / +0.0202`**）、`CocoGlide`（`78.12% -> 78.81%`）、`SID-P2`（`78.00%/0.8676 -> 78.60%/0.8832`）与 `C6 AUROC`（`0.9145 -> 0.9161`, FPR `9.6% -> 8.6%`），但因冻结 `md_step200` 未做原生尺度微调且 `SID-P1` 官方 HF 协议存在 832 编码差，导致 `Classic-7` 降为 `86.69% (< 87.45%)`、`DSO 93.5% (-1.5%)`、`ITW 92.54% (-2.48%)`、`SID-P1 83.00% (-3.00%)`。
   - **判定**：按门控设 **`Module A = OFF`**，无缝保底原锁定上游（全部缓存保留供 Step 7 完整 2×2 正交消融表汇报）。
3. **Step 2（P1 主线 — `>832px` 原生 uint8 PNG `M_mmf` 导出）**：
   - 导出 2,022 张 `>832px` 原生分辨率无损灰度 uint8 PNG（`hd_png 278 + Classic-7 1,075 + SID-500 499 + GRIP 160 + AutoSplice 10`），失败 `0/2022 (0.00%)`，仅增盘 **`269.1 MB`**，20 图校验 `max|dz|=0.000090 (<1e-4)`、`max|dm_max|=0.000046 (<1e-4)`、`max_u8_rt=0.00196 (<=1/255)`。
4. **Step 3A / 3B（P2 支线 — 物理端滑窗与纯净 `SpecNet-Lite v2` 快探）**：
   - 3A 纯 CPU 核查：开发集 `MMFv1` 仅 `8/4148` 触发滑窗，`max` 与 `top2_mean` 无差异；旧 `SpecNet P0-2` 即使加高置信门控仍损 `CocoGlide/Korus`；
   - 3B 纯净 PNG 多尺度 `SpecNet-Lite v2`（15 ep，耗时 7 分钟，彻底剔除 `native_dslr` 并加 30% 256px 多尺度）在 `CocoGlide (0.4438 -> 0.5321)` 与 `SID-P2 rejpg95 (0.7587)` 上有改善，但 `AutoSplice` 跌至 `0.6464`（`best_beta=0.00, dAUC=+0.0000 < +0.015`），按门控 **`NO-GO`** 彻底丢弃、不留权重、不污染 `z_phys` 与 View 3。
5. **Step 4（P1 核心 — `Agent-Arbiter v6.0` 4 路短探针赛马，纯 814 PNG 池，Stage A 68 步，唯一选优口径：外部 `AutoSplice-200 + @256`）**：
   - `V3_native3view` (`0.7942`) > `V1_std_4view` (`0.7791`) > `V4_native3view_loc832` (`0.7679`) > `V2_antimiss256` (`0.7556`)；
   - 实证规律：手工三通道频域伪彩图（View 3）脱离预训练 ViT 自然图像分布，在 814 小样本池上 51 步后即过拟合；将 128px 小裁窗强拉至 `832²`（`V4`）造成 `4.5×–6.5×` 过度放大模糊；纯原生 3-View + `576²`（`V3`）最稳最快。
6. **Step 5（P3 条件上游原生 `Agent-RGB` 探针）**：
   - 只读探测证实盘内 `CASIA2/IMD2020` 与 `ThaneJoss/IMD2020` 均为 `832×832` 预处理版、`KhangTruong/*` 属永久黑名单、`AMG_CASIAv2 (14.8 GB)` / `RyuMasamichi (16.9 GB)` 超出 43 GB 盘余安全上限；15 分钟内无干净原生非 832 小体积 `CASIA2` 源，按止损铁律直接 **SKIPPED**。

---

## 二、大 Gate 1（阶段一赛马选型）三方独立审核与实证仲裁台账

> 参与审查员：`codex`（`gpt-6.3-astra high`）、`antigravity`（`gemini-4-neon xhigh`）、`opencode`（`opencode-go/deepseek-v4.1-flash-fast max`）。
> **汇总裁决**：**`0` 项真 P0**（Neon 与 DeepSeek 均判 `PASS_WITH_P1`；Astra 单家质疑按反过度防御铁律驳回）。锁定 **`Module A = OFF + SpecNet = OFF + V3_native3view`** 直接进入 Stage 2（Step 6–7），零返工复审。

| 编号 | 提出者 | 大白话说明问题是什么 | 实证仲裁判定 | 具体处置方式 |
| :--- | :---: | :--- | :---: | :--- |
| **`[G1-OD-1]`** | Astra (`gpt-6.3-astra`) | 认为 Step 1 用 `Classic-7 / SID-P1` 门槛定 Module A 开关、Step 7 用 `Classic-7 / SID-P1` 胜负线决定是否替换 `v5.1` 构成“验证集选优泄题”，建议 `BLOCK_TRUE_P0`。 | **过度防御驳回** | ① Astra 本身已确认代码零必崩、指标零算错、盲测零触碰，且 Step 4 赛马严格仅用外部 `AutoSplice-200 + @256` 零泄题；② `Classic-7` 与 `SID-500` 在计划书 `[P0-6]` 已明确声明为冻结开发/验收集，真正的终局盲测是 100% 冰封的 20,640 张 `NIST16 + SID-Set`；③ Step 1 开关门槛与 Step 7 替换胜负线均为主人事先明文指定的验收协议。单家理论洁癖不触发阻断。 |
| **`[G1-P1-1]`** | Neon (`gemini-4-neon`) | `step7_final_ablation_and_cf.py` 原来把 `orig` 和 `ModA` 两条线的 `SID-P2` 面积相关性用 `and` 绑在一起，如果已关闭的 `ModA` 线微超 0.15 会误伤正常的 `orig + ArbV6` 线。 | **P1**（30 秒顺手修） | **已修复**：在 [step7_final_ablation_and_cf.py](file:///Users/partrick_star/Desktop/论文最新版/dr_foagent_clean/step5_v6_native_spectral/step7_final_ablation_and_cf.py) 中将 `corr_pass_orig` 与 `corr_pass_moda` 解耦，各自按对应上游判定。 |
| **`[G1-P1-2]`** | DeepSeek (`deepseek-v4.1-flash-fast`) | `step7_final_ablation_and_cf.py` 原来让 `ModA` 组合也能参与新冠军评比，但 Gate 1 已锁 `Module A = OFF`，应该只让激活路线参与新冠军竞争（消融表仍照常全打出来）。 | **P1**（30 秒顺手修） | **已修复**：新增 `--module-a-on` 开关（默认 `False`），完整 `2×2` 消融矩阵仍全量打印，但新冠军仅在 Gate 1 放行路线（`4_orig_plus_ArbV6`）中与 `v5.1` 比胜负。 |
| **`[G1-P1-3]`** | Neon (`gemini-4-neon`) | `step7_final_ablation_and_cf.py` 算 `bs=1` 重复推理误差时，把原始浮点数跟四舍五入到 5 位小数的数做差，会产生最大 `5e-6` 的假舍入误差。 | **P1**（10 秒顺手修） | **已修复**：改为保留未舍入的 `z_v6_raw` 做重复性断言，实测 `0.000000`。 |
| **`[G1-P1-4]`** | Neon + DeepSeek | 已淘汰的 Step 3B `SpecNet-Lite v2` 探针曾包含 `magicbrush_aigc`（但已 `NO-GO` 彻底丢弃且零下游污染）；另 Step 2 的 20 图 `m_max` 抽检跳过了无缓存 `m_max` 的 `hd_png`（278 张均已过 `shape` 断言）。 | **P1**（仅记录披露） | 零下游影响，不触发重跑；论文中透明写清 `SpecNet v2` 仅作废案探针，Arbiter 正式训练池严格 814 纯 PNG 零 `magicbrush`。 |
| **`[G1-P1-5]`** | Neon + DeepSeek | `V3_native3view` 在 68 步时 `z_mean = -0.422` 略偏真（真假分离已很清晰），且 Stage B 训练期平滑 BARF 与推理期冻结 `1σ CG-BARF` 形式不完全一致（沿用已验证的 P8 设计）。 | **P1**（仅记录观察） | Step 6 精训实测 Stage B step-24 已将 `z_mean` 精准拉回 `-0.025`（`@256: -0.058`）。 |

---

## 三、阶段二（Step 6–7）全量精训、完整正交消融与反事实铁证

1. **Step 6（`V3_native3view` 完整 2-Epoch 精训）**：
   - Stage A (102 步 Direct BCE) + Stage B (24 步 BARF Joint)，耗时 `24.0 min`；
   - 外部 `AutoSplice-200 + @256` 单调上升：`A-51 (0.8031)` -> `A-76 (0.8281)` -> `A-102 (0.8398)` -> `B-12 (0.8402)` -> **`B-24 (0.8435)`**（orig: `dis_AUC=0.8510, aw_AUC=0.8489, sc=0.8499, z_mean=-0.025`；@256: `dis_AUC=0.8381, aw_AUC=0.8188, sc=0.8285, z_mean=-0.058`）；
   - 硬件与精度断言：`fp32_reload_max_dz = 0.000000 (< 1e-4)`、`bs1_det_max_dz = 0.000000`。
2. **Step 7 & 7b（确定性 `bs=1` 正交消融终评 + 反事实双对照）**：
   - `4_orig_plus_ArbV6` 在 9 项替换胜负线中未过 4 项（`C7 86.89% < 87.40%` 且 `Full-9 85.34% < 85.40%`、`CocoGlide 77.54% < 78.1%`、`C6 AUROC 0.9135 < 0.9145`、以及最关键的 **`SID-P1 50-AU 裁方反事实 FAIL`**），故系统干净判定 **`KEEP_V51_BASELINE`**；
   - **极具顶会价值的反事实对比机制**（`step7b_v51_cf_control.py` 60 秒同口径实测）：
     - **`Arbiter v6.0`（保比例可变 `image_grid_thw`）**：`mean(z_sq - z_rect) = +0.7025 (> 0.25 FAIL)`、`AUC(sq vs rect) = 0.5786 (|AUC-0.50| = 0.0786 > 0.06 FAIL)`——证明在方形占 69% 的训练池下，允许 VLM 看到可变网格尺寸仍会经 M-RoPE 泄漏方形偏置；
     - **锁定 `v5.1 (P8)`（固定 `832×832` 无灰边同网格）**：`mean(z_sq - z_rect) = +0.1350 (<= 0.25 PASS)`、`AUC(sq vs rect) = 0.5184 (|AUC-0.50| = 0.0184 <= 0.06 PASS)`，叠加 `SID-P2 corr_au = -0.1121 (<= 0.15 PASS)`，**从反事实因果上彻底洗清了任何长宽比/网格作弊嫌疑**！

---

## 四、大 Gate 2（终局三方审核）实证仲裁台账与 Step 8 收尾核验

> 参与审查员：`codex`（`gpt-6.3-astra high`）、`antigravity`（`gemini-4-neon xhigh`）、`opencode`（`opencode-go/deepseek-v4.1-flash-fast max`）。
> **汇总裁决**：**Stage 2 全部实验、指标复算、反事实检验与「保底 `v5.1`」结论 3/3 一致通过（`0` 重训）**；仅在尚未运行的预备脚本 `gate3_oneclick_blind_eval.py` 全量盲测分支实锤 2 处代码必崩真 P0，已执行唯一 1 轮代码返工全部修通并通过 Classic-7 前 10 图干跑验证（返工完按铁律绝不复审）。

| 编号 | 提出者 | 大白话说明问题是什么 | 实证仲裁判定 | 具体处置方式 |
| :--- | :---: | :--- | :---: | :--- |
| **`[G2-P0-1]`** | Neon + DeepSeek | 预备脚本 `gate3_oneclick_blind_eval.py` 全量盲测分支（Stage B）调 `eval_agent_rgb_singleturn.py` 时，把参数名错写成了 `--model` 和 `--suite-tag`，还漏传了必填的 `--tag`，真到明早解锁跑全量盲测时会直接报 `argparse` 崩溃。 | **真 P0**（仅脚本层，零重训） | **唯一 1 轮返工已修复**：核对 `eval_agent_rgb_singleturn.py:361-366` 后，已将 [gate3_oneclick_blind_eval.py](file:///Users/partrick_star/Desktop/论文最新版/dr_foagent_clean/step5_v6_native_spectral/gate3_oneclick_blind_eval.py) Stage B 修正为精确参数 `--model-path`、`--tag md_step200_gate3_<sname>`、`--manifest`、`--suite-name`、`--out-dir`。 |
| **`[G2-P0-2]`** | Neon (`gemini-4-neon`) | `native_sidset_manifest.json`（及 `nist16_manifest.json`）里只有 `native_path` 原图路径，没有 `img_832_path` 字段，直接传进 `eval_agent_rgb_singleturn.py` 会在读 `832` 缓存图时触发 `KeyError`。 | **真 P0**（仅脚本层，零重训） | **唯一 1 轮返工已修复**：在 [gate3_oneclick_blind_eval.py](file:///Users/partrick_star/Desktop/论文最新版/dr_foagent_clean/step5_v6_native_spectral/gate3_oneclick_blind_eval.py) 中新增 `build_832_manifest()`（Stage B0），解锁全量运行时自动生成 `832×832 LANCZOS` 缓存并补齐 `img_832_path`（同时兼容官方 HF `SID-P1` 与对称 PNG `SID-P2` 双协议）。 |
| **`[G2-P1-1]`** | Neon + DeepSeek | `gate3_oneclick_blind_eval.py` 初版只编排到 Stage A+B，还没把后面的 Stage C（`CB-CBC v2` + 翻正 1-pass 补框）与 Stage D（`bs=1` 裁决 + 三口径出表）串成闭环。 | **P1**（返工时顺手补全） | **已一并补全**：已在 [gate3_oneclick_blind_eval.py](file:///Users/partrick_star/Desktop/论文最新版/dr_foagent_clean/step5_v6_native_spectral/gate3_oneclick_blind_eval.py) 完整串通 Stage C（先跑 1-pass 补框控显存峰值 ~9 GiB）与 Stage D（确定性 `bs=1` + `1σ CG-BARF` + Classic-7 / Full-9 / Blind-20,640 三口径与 `Raw std` 敏感度出表），并内置 `v5.1` adapter SHA256 启动前硬校验。 |
| **`[G2-P1-2]`** | Astra + DeepSeek | 预备脚本的 Classic-7 前 10 图干跑当时尚未实跑，且 `n=10 < 24` 时 `estimate_b_cb_cbc` 会安全回退 `b_hat=0`（属预期保护，不演练大样本双峰）。 | **P1**（Step 8 已实跑验证） | **已完成实跑**：在 AutoDL 上通过 `py_compile`、未授权 `--execute-full-blind` 双锁拒止测试、以及 `--champion v51 --dry-run-c7-10` 10 图全链路干跑（`12.39s`, `0` 盲测触碰, 报告已同步至 [gate3_dry_run_c7_top10.json](file:///Users/partrick_star/Desktop/论文最新版/dr_foagent_clean/step5_v6_native_spectral/reports/gate3_dry_run_c7_top10.json)）。 |
| **`[G2-P1-3]`** | Neon + DeepSeek | `step7_final_ablation_and_cf.py:394` 对已关闭的 `3_modA_plus_P8` 硬编码了 `cf_ok=True`（不影响 `Module A=OFF` 下的终局判定）；另论文/晨报须透明写明 `Full-9 = 85.24%` 暂基于 `SID-500` 与 `nist16_s300` 估算，放行依据为 v6.1 保底协议。 | **P1**（仅记录披露） | 已在本晨报与 [implementation_plan.md](file:///Users/partrick_star/Desktop/论文最新版/implementation_plan.md) 明确披露，并建议论文重点突出 `v5.1` 双反事实全过 vs `v6.0` 可变网格偏置的对照实验。 |

### Step 8 最终停卡与安全红线核验清单（2027-01-02 05:00 CST 实测全绿）
- [x] **GPU 显存归零**：RTX 4090D **`1 / 24,564 MiB`（`0%` 利用率，`0` 计算进程）**；
- [x] **磁盘安全充裕**：AutoDL `/root/autodl-tmp` 盘余 **`43 GB`**（远高于 `15 GB` 红线），非优 `step6_champion_v3/stageB_step24` 与全部 `step4_race` 中间权重已清理；
- [x] **`v5.1` 锁定权重完好**：4 份锁定权重远端 SHA256 与本地 [MANIFEST_SHA256.txt](file:///Users/partrick_star/Desktop/论文最新版/dr_foagent_clean/locked_v51_weights_backup/MANIFEST_SHA256.txt) 100% 一致；
- [x] **`20,640` 盲测集零触碰**：全夜未读取、未枚举、未评估任何一张盲测图；[gate3_oneclick_blind_eval.py](file:///Users/partrick_star/Desktop/论文最新版/dr_foagent_clean/step5_v6_native_spectral/gate3_oneclick_blind_eval.py) 双锁拒止 + Classic-7 Top-10 干跑实测通过。
