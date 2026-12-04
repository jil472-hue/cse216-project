# Speech model × language condition × accent evaluator

可上传 GitHub 的小型研究代码包。目标是比较语音模型、语言情境和不同口音检测器，检查结论是否依赖单个检测器。此包不训练 probe 或 steering，不包含用户录音、模型权重、登录凭据或已有试验的原始数据。

**当前方案：中文单语模型只读中文，英文单语模型只读英文；中英切换情境仅交给支持双语的模型。** 之前完成的挑战试跑仅保留作历史记录，不再继续。代码与协议检查已执行；三检测器的新环境端到端推理尚未全部验证。

## 1. 选定模型

| ID | 模型 | 单语训练来源 | 使用范围 |
|---|---|---|---|
| `vits_zh` | Icefall VITS AISHELL-3，174 speakers | AISHELL-3 普通话语音 | 只读中文 |
| `vits_en` | VITS 作者发布的 LJSpeech checkpoint | LJSpeech 英语语音 | 只读英文 |

两者都有官方发布的 sherpa-onnx 转换及推理入口，部署接口相同。它们属于 VITS 家族，但说话人数、数据、实现、采样率与训练预算并不匹配，**不是仅改变训练语言的严格消融实验**。模型来源：[官方模型文档](https://k2-fsa.github.io/sherpa/onnx/tts/pretrained_models/vits.html)、[VITS 原始实现](https://github.com/jaywalnut310/vits)。中文模型发布物的原始采样率可能只有 8 kHz；升采样不恢复丢失频带，结果中记录源采样率。

这两个模型是 TTS，读取 transcript，不能理解 ASCEND 人类语音后自由回答。Qwen 的真实音频输入→自由回答实验必须单独运行；可以将其输出按模板导入本包共同评测。不要将 transcript 朗读标成对话，也不要将独立拼接中英文 TTS 当成一个模型内部发生的 code-switch。

代码仅运行各单语模型对应的语言，其他语言和混合文本记录为不适用；已移除挑战模式开关。英文单语模型与双语模型可在相同英文文本上做口音对照。中文单语模型用于中文生成能力/质量对照，不进入英文口音排名。只有经核对的实际英文片段进入三个英文口音检测器。

## 2. 三个口音检测器

| ID | 权重 | 目标输出 | 作用及限制 |
|---|---|---|---|
| `accentcl` | `Morris88826/accentcl` 的 seven-class Chinese checkpoint | `chinese` | 主分析；明确的 Chinese-accented English 类别 |
| `mms` | `ylacombe/accent-classifier` | `Chinese` | Wav2Vec2/MMS 路线的独立模型对照；模型卡训练说明不完整 |
| `vox` | `tiantiaf/wavlm-large-narrow-accent` | `East Asia` | WavLM 路线的独立模型对照；East Asia 不能等同 Chinese |

### 为什么把 AccentCL 放在主分析位置？

理由是**任务适配和可复现性更充分**，不是已经证明在我们的录音上最准：

1. 它有明确的中式英语类别；Vox 的目标类别覆盖更广。
2. 官方提供论文、代码、checkpoint 和跨语料评测，训练说明比 MMS checkpoint 更完整。
3. 官方报告五类区域任务的 balanced accuracy 为 77.1%、macro-F1 为 76.9%；这不是“中国口音检测准确率”。其后加入 Chinese 类别时，新类 F1 为 61.8%。不能把前面的区域分类结果套到 Chinese 类别。
4. 我们已有固定 checkpoint/SHA 的历史结果，保持它便于追踪前后实验。

来源：[AccentCL 官方代码](https://github.com/PSI-TAMU/AccentCL)、[论文](https://arxiv.org/abs/2610.07426)、[MMS 标签配置](https://huggingface.co/ylacombe/accent-classifier/blob/main/config.json)、[Vox-Profile 模型卡](https://huggingface.co/tiantiaf/wavlm-large-narrow-accent)。

**尚无同一独立测试集上的证据证明 AccentCL 优于本包另外两个检测器。** 已有项目的两位听者、20 组三联录音中，AccentCL 与平均人工口音评分的 Spearman 相关约 .13；这个选例诊断集本身也不足以估计总体准确率。三个模型都不是人工口音强度的黄金标准。

每个检测器的概率分别报告，不能直接平均、比较绝对大小或用多数票当真值。完整类别分布保存在 JSONL 中，以检查是否只是变成了另一种口音。跨模型共享数据、领域偏移仍可能存在。若未来训练 probe/controller，应把至少一个评测器和人工听评保留在优化之外。

## 3. Corpus 的语言分类

已核对的 ASCEND 官方元数据（2026-11-19 留存 inventory，计数是输入条数，不是已生成模型回答数）：

| 官方标签 | train | validation | test | 总计 |
|---|---:|---:|---:|---:|
| 中文 `zh` | 4,799 | 655 | 685 | 6,139 |
| 英文 `en` | 2,331 | 262 | 257 | 2,850 |
| 中英混合 `mixed` | 2,739 | 213 | 373 | 3,325 |
| 合计 | 9,869 | 1,130 | 1,315 | 12,314 |

另外找到相邻纯语言片段候选：中→英 667 组、英→中 737 组。它们可能共享原片段，不能和上表直接相加；也不能未经句子边界审查就称为 inter-sentential code-switch。

| 测试情境 | 语料来源/筛选方式 | 输出评价 |
|---|---|---|
| 纯中文 | ASCEND `zh`、EMIME Mandarin | 生成能力、中文内容质量；不做英文口音评分 |
| 纯英文 | ASCEND `en`、EMIME English；ARCTIC 英文目标文本 | 连续英文片段三检测器评分 |
| 中文→英文 | ASCEND 同录音时间线相邻 zh/en 候选 | 核对顺序、间隔、句边界后测英文 |
| 英文→中文 | ASCEND 同时间线相邻 en/zh 候选 | 同上；记录切换前英文 |
| 单次输出中混合 | ASCEND `mixed` | 人工细分句内、句间、词汇借用或无法判断 |
| 中文语音输入→指定英文输出 | 旧 EMIME 条件化生成资料 | 受控输出任务，不能称自由对话 |
| 英文语音输入→指定英文输出 | 与上一行匹配英文目标内容 | 条件对照；说话人口音另记，不当作语言标签 |

`mixed` 只保证官方标签为混合，不保证句内切换。汉字/拉丁字母检测只是元数据诊断，不是语音 LID。模型实际输出语言不能由输入标签或 prompt 推断。

旧 `omni_corpus_4096` 元数据包含两种输入→指定英文条件各 2,048 条；其中 train 2,304、validation 64、test 64、交叉未用组合 1,664。这是计划元数据数量，不代表 4,096 条全部运行成功。既有其他四条件试验也不能和它合并为同一个分母。

保留 corpus 官方 split。此处 train/validation/test 是语料发布方的分区，不表示本包训练了模型。代码默认拒绝 test/sealed 生成。按 speaker/session/content 分组再定义新研究拆分，防止同一内容或相邻片段泄漏。新最终确认集保持封存。

## 4. 安装与运行

建议 Linux、Python 3.12、独立虚拟环境。模型加载/音频处理/评分在运行方的计算节点执行；本项目实际实验仅使用 SSRDE Slurm。单语 TTS 本身可在 CPU allocation 跑，无需等待 GPU。三检测器建议 GPU 且逐个加载；Whisper 和 MMS 较大，首次下载需预留数十 GB 缓存。不要写满共享 home。

```bash
python -m venv .venv
source .venv/bin/activate
# 先按本机 CUDA 安装相容的 torch 与 torchaudio；不要盲目照搬其他机器 wheel。
pip install -r requirements.txt
python -m unittest discover -s tests -v
```

只试 TTS 时可以先装 `sherpa-onnx==1.12.26 soundfile==0.13.1 numpy==2.2.6`。官方模型、数据和代码各自的许可证仍适用，详见 `THIRD_PARTY.md`。

### A. 整理语言标签

将 corpus 自行下载到 `data/`，不要提交真人音频。原始元数据提供 CSV/JSON 格式时：

```bash
python corpus.py --train data/train_metadata.csv --validation data/validation_metadata.json --test data/test_metadata.json --out runs/corpus
```

也可导入此前项目的 `INVENTORY.json`：

```bash
python corpus.py --inventory data/INVENTORY.json --out runs/corpus
```

输出按 split 分开的 JSONL、计数及已有相邻切换候选。原始元数据输入模式只做 utterance 分类，不自动推断相邻关系或句子边界。若换 corpus 或字段不同，先查看 `corpus.py:normalize` 的字段映射。示例文本仅是格式演示，不属于 ASCEND。

### B. 下载并冻结资产

```bash
export HF_HOME=/your/node-local/cache/huggingface
python prepare_assets.py --tts --detectors --out assets
```

下载不做推理。输出 `assets/LOCK.json` 保存 HF revision、代码 commit 和文件 SHA；所有后续运行使用同一 lock。代码和已有权重使用项目保存的固定版本；原先未固定的 Whisper/HF 下载 revision 在首次准备时解析并写入 lock。TTS GitHub archive SHA 已固定为本轮实际 SSRDE 下载并跑通的版本；这不是作者另外公布的独立 checksum。不要为不同实验重新解析资产版本。

### C. 小规模生成

```bash
python generate.py --manifest examples/cases.jsonl --assets assets --model vits_en --out runs/en_smoke
python generate.py --manifest examples/cases.jsonl --assets assets --model vits_zh --out runs/zh_smoke
```

每次输出路径必须新建；它是独立实验配置，不能通过换目录重复失败案例。新实验先冻结 CASE IDs、源文件 SHA、支持语言及样本筛选规则。已生成的原生语言案例直接复用，不因方案变更再次生成。

生成记录包含 WAV SHA、支持范围、输入语言、方法、原始状态。没有隐式重试。首个失败会停止批量，剩余 ID 未尝试。该 sherpa API 没有暴露统一的随机种子控制，不能声称与 Qwen seed 配对；应保留实际音频 hash，并预注册多重复试验而非只选好听一次。

### D. 核对实际英文并导出相同窗口

复制生成的 `audio.jsonl` 到审查版本，或用 `examples/reviewed_audio.template.jsonl` 导入现有 Qwen Original/Fixed/Linear 输出。试听/转写后补充：

- `english_verified=true`：确认实际是英文，不是 prompt 要求英文就设 true；
- `english_start_s` / `english_end_s`：连续英文的起止，不把中间中文或孤立英语词拼接成六秒；
- `content_group`、`condition`、`model`、`method`：用于配对与分层；
- `audio_sha256`：原音频 SHA；失败、截断和缺失仍留在 manifest。

```bash
python windows.py --manifest data/reviewed_audio.jsonl --out runs/windows
```

每段取确认英文区间的前六秒，16 kHz mono、同一落盘文件供三模型读。短于六秒、未审查和失败保持排除记录，不补齐、不换窗口挑高分。六秒是为沿用旧研究的比较协议，不是三个模型共同发表的最优长度。ASR 可辅助找候选边界，但人工仍需确认；此包没有把 ASR 文本的拉丁字母直接当可靠语音语言标签。

### E. 每个检测器先做一条 smoke，再跑全量

从已确认至少一条可评分的窗口构建 smoke manifest。每个 smoke 和主分析要显式标记为不同 run，主分析复用已评分且 SHA 相同的 smoke 样本时须合并缓存，避免重复推理。

```bash
python score.py --manifest data/one_reviewed_window.jsonl --assets assets --detector accentcl --out runs/smoke_accentcl
python score.py --manifest data/one_reviewed_window.jsonl --assets assets --detector mms --out runs/smoke_mms
python score.py --manifest data/one_reviewed_window.jsonl --assets assets --detector vox --out runs/smoke_vox
```

确认三者都实际出分后，对其余未尝试窗口运行：

```bash
python score.py --manifest data/remaining_windows.jsonl --assets assets --detector accentcl --out runs/accentcl
python score.py --manifest data/remaining_windows.jsonl --assets assets --detector mms --out runs/mms
python score.py --manifest data/remaining_windows.jsonl --assets assets --detector vox --out runs/vox
python report.py --scores runs/accentcl/scores.jsonl runs/mms/scores.jsonl runs/vox/scores.jsonl --out results/comparison
```

`score.py` 在首个错误后停止并记录原因；`--resume` 仅跳过此前所有已尝试 ID，包括失败，继续未尝试部分。参数/资产/manifest/代码 SHA 不相同会拒绝恢复。不要用新目录隐藏重试；加载失败后的修复需保留父记录，另冻结恢复协议。`COMPLETE.json` 表示 ledger 已结束，不代表全部成功，查看 `failed` 和 `ok`。

输出 `per_window.csv`、按模型/条件/方法分别的均值与分母、三检测器在同音频上的 Spearman 一致性。它不自动计算跨不同文本的“模型胜率”，也不包含内容组 bootstrap 或因果显著性分析。后续在内容配对且独立说话人足够时再做统计，不以最大分差选例替代总体评估。

## 5. 历史小试跑与解释范围（已停止挑战）

此前获授权尝试单语模型的非原生语言，随后用户改为单语只读单语。历史试跑冻结 ASCEND validation 的 5 条文本：2 英文、2 中文、1 混合，两模型合计 10 个配置。按文本长度技术筛选后，用固定内容 hash 排序选取，未看新生成分数。满足混合长度规则的候选只有 1 条，保留实际数量，不伪称选了 2 条。测试集未使用。原始 ledger 和失败保留，不再运行额外挑战。

本轮只回答“能不能生成、实际说了什么、是否有可评估英文”；无法仅用 5 条区分语言训练影响、模型架构和说话人因素。原生中文样本为能力检查；不应让英文口音检测器给整段中文打分，再把输出解释成中式英语概率。

## 文件

- `registry.json`：选定模型/检测器/来源与固定版本。
- `corpus.py`：语言元数据分类和计数。
- `prepare_assets.py`：资产下载、冻结与 SHA。
- `generate.py`：单语 TTS 对应语言生成，跳过其他语言。
- `windows.py`：经确认的同音频英文窗口。
- `detectors.py` / `score.py`：三个实际模型适配与完整 ledger。
- `report.py`：逐条分数和检测器一致性。
- `tests/`：无模型下载、无音频计算的协议检查。

GitHub 只提交本目录的源代码、示例及汇总分类。不要提交 `assets/`、真实 corpus/参与者录音、认证文件或私人 RPC 日志。没有在此包中捏造任何新模型评分。
