# Askr 摸鱼助手

**版本:Do Not Go Gentle (v1.0.0)**

实时讲座转录与 AI 总结系统,帮助你在讲座中有效参与,即使频繁分心也能快速跟上进度。专为专注学习和减少分心设计的摸鱼必备神器。

## 概述

Askr 摸鱼助手提供渐进式辅助,帮助学生和专业人士在讲座或演讲中保持参与,特别适合注意力难以持续集中或经常分心的人群。

**三层帮助机制:**

1. **短暂分神(1-2分钟)**: 实时 ASR 转录帮助快速补上错过的内容
2. **长时间走神(5分钟以上)**: AI 生成的段落摘要提供讲座主题概览
3. **紧急救援**: 被突然叫起来回答问题时,问题提示系统重复当前问题并提供答案提示

## 核心功能

- 基于 FunASR SenseVoiceSmall 的实时语音识别(多语言支持:中文、英文、日文、粤语)
- 两阶段 VAD 算法的智能句子分段
- 使用 pyannote.audio 声纹识别进行说话人验证(512维嵌入向量)
- AI 驱动的主题边界检测(Ollama)和段落摘要生成(Claude Sonnet 4.5)
- 紧急情况下的问题提示生成
- 会话恢复功能(断线后1小时内可重连)
- 性能指标和会话历史记录追踪
- 基于 React 的 Web 界面,通过 WebSocket 实时通信

## 使用场景

专为讲座或类讲座场景设计:
- 一个主讲人(教师/演讲者)贡献大部分信息
- 听众成员的个体身份不作区分
- 需要在短暂或长时间分心后快速补上进度的学生
- 被突然叫起来回答问题时提供紧急支持

## 隐私与数据保留

**⚠️ 重要隐私提示**

本系统会处理并可能存储来自讲座的敏感音频和转录数据。请注意以下事项:

**始终存储的内容:**
- AI 生成的摘要(抽象的高层内容)
- 问题提示(AI 生成的辅助信息)
- 讲座背景(如果您提供)
- 性能统计信息(非敏感元数据)

**可控制的内容** (通过 `config.py` - `PrivacyConfig` 配置):
- **原始音频文件** (`store_audio_files`): 默认 `False` - 默认不保存音频 .wav 文件
- **逐字转录文本** (`store_transcription`): 默认 `True` - 默认保存完整的逐字转录

**隐私建议:**
- 录制讲座时:使用前请获得讲师/演讲者许可
- 对于敏感内容:在 config.py 中同时禁用 `store_audio_files` 和 `store_transcription`
- 定期查看并删除 `/data/pcdata/transcription/session_history/` 中的会话历史
- 请注意,即使禁用逐字转录,AI 摘要仍可能包含敏感信息

**法律合规:**
用户有责任确保遵守当地录音法律、机构政策,并在录制讲座或会议前获得必要的同意。

## 系统要求

- **Python**: 3.12
- **操作系统**: 仅限 Linux(未在 Windows/macOS 上测试)
- **硬件**: 支持 CUDA 的 GPU(实时 ASR 和说话人验证必需)
- **API 访问**:
  - Claude API 密钥(需设置 ANTHROPIC_API_KEY 环境变量)
  - 本地运行的 Ollama 服务器(默认: http://localhost:19000)

## 安装

### 1. 安装 Python 依赖

提取以下依赖并通过 pip 安装:

```bash
pip install fastapi==0.104.0 uvicorn==0.24.0 websockets \
    numpy soundfile \
    funasr torch torchaudio \
    pyannote.audio \
    webrtcvad \
    anthropic httpx json-repair
```

**从代码中提取的完整依赖列表:**

核心框架:
- `fastapi` (0.104.0+)
- `uvicorn` (0.24.0+)
- `websockets`

数据处理:
- `numpy`
- `soundfile`

ASR 与说话人识别:
- `funasr` (FunASR 库)
- `torch`, `torchaudio`
- `pyannote.audio`
- `webrtcvad` (2.0.10+)

AI 服务:
- `anthropic` (Claude API 客户端)
- `httpx` (用于 Ollama 的异步 HTTP)
- `json-repair`

### 2. 手动下载模型

**重要提示**: 系统从本地目录加载模型,不会自动从 Hugging Face 下载。

#### a. FunASR SenseVoiceSmall 模型

手动下载模型并解压到 `/data/pcdata/transcription/models/SenseVoiceSmall`:

```bash
# 创建模型目录
mkdir -p /data/pcdata/transcription/models/SenseVoiceSmall

# 从 ModelScope 或 Hugging Face 下载
# 使用 git-lfs 示例:
git lfs install
git clone https://www.modelscope.cn/iic/SenseVoiceSmall.git /data/pcdata/transcription/models/SenseVoiceSmall
```

备选方案:从 Hugging Face 下载: `iic/SenseVoiceSmall`

#### b. pyannote.audio 说话人模型

下载 wespeaker 模型到本地缓存目录。模型路径:
`pyannote/wespeaker-voxceleb-resnet34-LM`

设置环境变量使用本地缓存:
```bash
export HF_HOME=/data/pcdata/transcription/models
export TRANSFORMERS_CACHE=/data/pcdata/transcription/models
export HUGGINGFACE_HUB_CACHE=/data/pcdata/transcription/models/hub
```

使用 Hugging Face CLI 或手动下载模型:
```python
from pyannote.audio import Model

model = Model.from_pretrained(
    "pyannote/wespeaker-voxceleb-resnet34-LM",
    cache_dir="/data/pcdata/transcription/models",
    trust_remote_code=True
)
```

### 3. 配置 Ollama

安装并启动 Ollama,使用推理模型(默认: gpt-oss:20b):

```bash
# 安装 Ollama(参考官方文档)
# 拉取模型
ollama pull gpt-oss:20b

# 在自定义端口启动 Ollama 服务器
OLLAMA_HOST=0.0.0.0:19000 ollama serve
```

### 4. 设置 API 密钥

```bash
export ANTHROPIC_API_KEY=your_claude_api_key_here
```

## 配置

所有配置集中在 `config.py` 中。关键设置:

**服务器:**
- `host`: "0.0.0.0"
- `port`: 19100

**ASR:**
- `model`: "/data/pcdata/transcription/models/SenseVoiceSmall" (本地路径)
- `device`: "cuda:0"

**说话人验证:**
- `model`: "pyannote/wespeaker-voxceleb-resnet34-LM"
- `threshold`: 0.70 (余弦相似度阈值,推荐 0.65-0.75)
- `max_voiceprint_samples`: 16 (FIFO 限制)

**AI 服务:**
- `ollama_host`: "http://localhost:19000"
- `ollama_model`: "gpt-oss:20b"
- `claude_model`: "claude-sonnet-4-5-20250929"
- `summary_force_threshold`: 80 句子(强制生成摘要)
- `summary_min_length`: 20 句子(边界检测的最小长度)

**路径:**
- `base_folder`: "/data/pcdata/transcription"
- 会话历史和声纹存储在 base folder 下

**隐私与数据保留:**
- `store_audio_files`: `False` (禁用保存原始 .wav 音频文件)
- `store_transcription`: `True` (启用保存逐字转录)
- **注意**: 无论这些设置如何,AI 摘要和问题提示始终会被保存

**VAD 调优:**
- `aggressiveness`: 2 (0-3,越高越激进)
- `silence_threshold_sec`: 0.60 (分段的基准静音时长)
- `latency_factor`: 0.2 (阶段1动态阈值缩放因子)
- `weight_factor`: 0.25 (阶段2回退算法权重)

**多语言提示词:**

编辑 `prompts.json` 自定义不同语言的 AI 提示词(英文、中文、日文)。

## 快速开始

### 1. 启动服务器

```bash
python server.py
```

服务器将:
- 加载 ASR 和说话人模型(可能需要 10-30 秒)
- 启动后台工作线程(摘要生成、孤立会话清理)
- 监听 http://0.0.0.0:19100

### 2. 访问 Web 界面

打开浏览器访问:
```
http://localhost:19100/
```

### 3. 基本工作流

**首次设置(可选):**
1. 点击"Record Voice Sample"并说话 10-20 秒
2. 点击"Upload"添加样本
3. 重复 2-3 次以提高准确度
4. 点击"Save Speaker"并输入你的姓名

**开始会话:**
1. 点击"Begin Session"
2. 在弹窗中配置设置:
   - **Lecture Background / Context**: 可选。提供讲座标题、主题或大纲以提高 AI 准确度
   - **Speaker**: 选择已保存的声纹进行说话人验证(或留空)
   - **Language**: 选择语言或"Auto Detect"
   - **Enable AI Summary**: 勾选以启用主题分段和摘要生成
3. 点击"Start Session"
4. 授予麦克风权限

**讲座进行中:**
- 转录实时出现在左侧面板
- 检测到主题边界时摘要出现在右侧面板
- 如果走神后被叫起来回答问题:点击"Question Hint"获取紧急帮助

**结束会话:**
- 点击"End Session"
- 文件保存到 `/data/pcdata/transcription/session_history/YYYYMMDD_HHMM/`

**断线恢复:**
- 如果浏览器断线,在1小时内刷新页面
- 点击"Resume Session"从中断处继续

## 文件组织

```
/data/pcdata/transcription/
├── session_history/
│   └── YYYYMMDD_HHMM/          # 会话 ID(时间戳)
│       ├── audio/
│       │   ├── 0.wav           # 单个句子(16kHz 单声道 WAV)
│       │   ├── 1.wav           # ⚠️ 仅在 store_audio_files=True 时保存
│       │   └── ...
│       └── text/
│           ├── context.txt     # 讲座背景(如果提供) - 始终保存
│           ├── transcript.txt  # 带时间戳的完整转录 - 仅在 store_transcription=True 时保存
│           ├── summary.txt     # 段落摘要 - 始终保存
│           └── perf.txt        # 性能统计 - 始终保存
└── voiceprints/
    ├── speaker_001/
    │   └── embeddings.npy      # 说话人嵌入向量(N x 512 float32)
    ├── speaker_002/
    │   └── embeddings.npy
    └── alias.json              # {"显示名称": "speaker_001"}
```

## 架构

系统采用事件驱动的异步 I/O 架构,基于 WebSocket 的实时通信:

**后端(Python):**
- 带 WebSocket 端点的 FastAPI 应用
- 模块化设计(6个模块,约2,800行代码):
  - `config.py`: 配置管理和日志
  - `asr.py`: VAD、ASR 引擎、说话人验证
  - `utils.py`: 文件操作和说话人管理
  - `ai_service.py`: Ollama 和 Claude API 集成
  - `session.py`: 会话状态管理
  - `server.py`: WebSocket 处理器和 FastAPI 应用

**前端(React):**
- 单页应用(嵌入在 `index.html` 中)
- 无需构建步骤(React UMD + Babel Standalone)
- WebSocket 二进制协议用于音频流

**音频处理流水线:**
```
浏览器麦克风(自适应采样率)
    → 重采样至 16kHz → 240ms 音频块
    → 服务器 VAD 处理器 → 句子分段
    → ASR 引擎(FunASR) → 转录
    → 说话人验证器 → 身份验证
    → AI 工作线程 → 主题边界检测 + 摘要生成
```

详细架构文档参见 [architecture.md](./architecture.md)。

## 高级功能

### 讲座背景

提供讲座背景可显著提高以下 AI 准确度:
- 主题边界检测(减少误报)
- 摘要生成(更好的上下文理解)
- 问题提示生成(更相关的答案)

示例背景:
```
课程:机器学习导论
主题:神经网络 - 反向传播算法
大纲:
1. 前向传播计算
2. 损失函数计算
3. 梯度下降优化
4. 反向传播中的链式法则应用
```

### 说话人验证

**注册:**
- 收集 3-5 个语音样本(每个 10-20 秒)
- 系统使用内部 VAD 预处理 + 峰值归一化
- Top-3 相似度平均以实现稳健验证

**验证:**
- 转录过程中实时说话人识别
- "Major_Speaker"(讲师) vs "Other_Speaker"(听众)
- 置信度分数显示在转录面板中

**最佳实践:**
- 在安静环境中录制样本
- 使用自然说话声音
- 从历史转录中添加置信度为 60-75% 的样本

### 问题提示系统

**双触发机制:**
1. **优先**: ASR 完成(句子结束后立即生成)
2. **后备**: 1秒超时(如果 ASR 耗时过长则强制生成)

**使用方法:**
1. 被突然叫起来时点击"Question Hint"按钮
2. 系统发送 1 秒静音帧以触发 VAD 完成
3. Claude 分析所有摘要 + 最近句子以识别问题并提供答案提示
4. 提示以绿色卡片形式出现在摘要面板中

**使用的上下文:**
- 所有先前段落摘要
- 所有排队句子(尚未摘要)
- 讲座背景(如果提供)

## 故障排除

**问题:模型加载失败**
- 验证模型文件存在于配置路径
- 检查 CUDA 可用性: `python -c "import torch; print(torch.cuda.is_available())"`
- 查看日志以获取具体错误信息

**问题:ASR 准确度低**
- 确保麦克风质量充足
- 检查语言设置是否与讲座语言匹配
- 验证采样率为 16kHz(自动重采样)

**问题:说话人验证总是显示"Other_Speaker"**
- 在 config.py 中降低阈值(尝试 0.65 而非 0.70)
- 添加更多语音样本(目标 5-8 个样本)
- 确保语音样本在相似声学环境中录制

**问题:摘要不生成**
- 验证 Ollama 服务器正在运行: `curl http://localhost:19000/api/version`
- 检查 Claude API 密钥是否已设置: `echo $ANTHROPIC_API_KEY`
- 查看日志以获取 API 超时或速率限制错误
- 确保队列达到最小长度(默认 20 个句子)

**问题:WebSocket 频繁断开**
- 检查网络稳定性
- 在 index.html 中增加心跳间隔(默认: 25 秒)
- 查看浏览器控制台以获取错误消息

**问题:转录延迟高**
- 确保正在使用 GPU(检查 `nvidia-smi`)
- 减少 VAD `silence_threshold_sec` 以加快分段(权衡:可能中途分割句子)
- 如果边界检测慢,考虑使用更小的 Ollama 模型

## 性能

推荐硬件(CUDA GPU)上的典型性能:

- **ASR 推理**: 每句 0.2-0.5 秒
- **说话人验证**: 0.05-0.15 秒
- **主题边界检测**: 2-5 秒(Ollama,取决于模型大小)
- **摘要生成**: 1-3 秒(带缓存的 Claude API)
- **端到端延迟**: 0.5-1.5 秒(VAD 检测到转录显示)

性能指标保存在每个会话文件夹的 `perf.txt` 中。

## 许可证

本项目采用 GNU 通用公共许可证 v3.0 (GPLv3) 授权。

完整许可证文本参见 [LICENSE](./LICENSE)。

## 版本历史

**Do Not Go Gentle (v1.0.0)** - 初始版本
- 支持多语言的实时 ASR
- AI 驱动的摘要和问题提示
- 说话人验证系统
- 会话恢复功能
- 基于 Web 的界面
