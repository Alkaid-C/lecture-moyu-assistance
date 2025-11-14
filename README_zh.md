# Askr 摸鱼助手

**[English](./README.md) | 中文**

**版本: Do Not Go Gentle (v1.0.0)**

实时讲座转录与 AI 总结系统,帮助你在讲座中有效参与,即使频繁分心也能快速跟上进度。

---

## 概述

**功能：** 提供实时转录和 AI 摘要,帮助你在分心后快速追上讲座进度。

**用户：** 参加讲座或演讲、偶尔会走神的学生和专业人士。

**技术：** WebSocket + GPU 加速 ASR + AI

---

## 核心功能

### 1. 基于分心时长的渐进式辅助

**短暂分神 (1-2 分钟)**
- 屏幕上出现实时逐字转录
- 直接向上滚动查看错过的内容
- 无需 AI 处理 - 即时补上进度

**长时间走神 (5 分钟以上)**
- AI 自动检测讲座的主题边界
- 为每个主题段落生成摘要
- 阅读简洁的摘要而非完整转录,快速理解发生了什么

**紧急救援**
- 讲师突然叫你回答问题时
- 点击"Question Hint"按钮获取 AI 生成的答案提示
- 系统分析最近的讲座内容和问题,提供指导

### 2. 说话人识别

- 区分主讲人(讲师)和其他发言人(听众)
- 录制一次声纹样本,系统跨会话记住你的声音
- 转录中显示是谁说的,提供更好的上下文

### 3. 会话恢复

- 不小心关闭浏览器?没问题
- 系统在断开连接后保持会话存活 1 小时
- 恢复后从断开的地方继续

### 4. 多语言支持

- 支持中文、英文、日文和粤语
- 可选自动语言检测
- AI 摘要以讲座语言生成

### 5. 隐私控制

- 选择保存什么:音频文件、转录文本或仅摘要
- 通过简单的配置设置控制数据保留
- 随时查看和删除会话历史

---

## 使用场景

本系统专为**讲座式场景**设计:
- 一个人(讲师/演讲者)提供大部分信息
- 你需要保持参与但偶尔会分心
- 你想快速补上进度而无需回放录音
- 你可能会被突然叫起来回答问题

**典型用户:**
- 听课或研讨会的大学生
- 参加培训或演讲的专业人士
- 在长时间演讲中难以持续集中注意力的人
- 参加线上或线下教育活动的人

**隐私提示:** 本系统会录制和处理音频、转录文本,并生成 AI 摘要。你对保存什么数据有完全控制权。录制讲座或会议前务必获得许可。详见下文"隐私与数据保留"部分。

---

## 快速开始

### 1. 安装

#### 系统要求

- **Python 3.12**
- **Linux 操作系统**(在 Ubuntu 上测试;未在 Windows/macOS 上测试)
- **支持 CUDA 的 NVIDIA GPU**(实时性能必需)
  - 最低: 6GB 显存
  - 推荐: 8GB+ 显存
- **Claude API 密钥**(在 anthropic.com 注册)
- **Ollama**(用于本地 AI 推理)

#### 安装依赖

```bash
pip install fastapi==0.104.0 uvicorn==0.24.0 websockets \
    numpy soundfile \
    funasr torch torchaudio \
    pyannote.audio \
    webrtcvad \
    anthropic httpx json-repair
```

#### 下载 AI 模型

**步骤 1: 创建模型目录**

创建用于存储模型的目录(你可以在 `config.py` 中通过 `PATH_CFG.base_folder` 和 `PATH_CFG.model_cache_dir` 更改基础路径):

```bash
mkdir -p /data/pcdata/transcription/models
```

**步骤 2: 设置模型缓存的环境变量**

```bash
export HF_HOME=/data/pcdata/transcription/models
export TRANSFORMERS_CACHE=/data/pcdata/transcription/models
export HUGGINGFACE_HUB_CACHE=/data/pcdata/transcription/models/hub
```

将这些添加到你的 `~/.bashrc` 或 `~/.zshrc` 中使其永久生效。

**步骤 3: 下载 ASR 模型 (SenseVoiceSmall)**

下载到 `config.py` 中指定的路径(`ASR_CFG.model`,默认: `/data/pcdata/transcription/models/SenseVoiceSmall`):

```bash
# 使用 git-lfs 从 ModelScope 下载
git lfs install
git clone https://www.modelscope.cn/iic/SenseVoiceSmall.git /data/pcdata/transcription/models/SenseVoiceSmall
```

备选方案:从 Hugging Face 下载: `iic/SenseVoiceSmall`

**步骤 4: 下载说话人验证模型**

运行以下 Python 代码一次以下载模型(使用 `SPEAKER_CFG.model`):

```python
from pyannote.audio import Model

model = Model.from_pretrained(
    "pyannote/wespeaker-voxceleb-resnet34-LM",
    cache_dir="/data/pcdata/transcription/models",
    trust_remote_code=True
)
```

#### 安装并配置 Ollama

Ollama 为主题边界检测提供本地 AI 推理(模型在 `AI_CFG.ollama_model` 中指定):

```bash
# 安装 Ollama(参见 https://ollama.ai 获取特定平台的安装说明)

# 下载推理模型(默认: gpt-oss:20b)
ollama pull gpt-oss:20b

# 在配置的端口上启动 Ollama 服务器(AI_CFG.ollama_host)
OLLAMA_HOST=0.0.0.0:19000 ollama serve
```

在单独的终端中保持运行,或作为后台服务运行。

#### 设置 API 密钥

```bash
export ANTHROPIC_API_KEY=your_api_key_here
```

添加到你的 shell 配置文件使其永久生效。

---

### 2. 必需配置

首次使用前,你**必须**在 `config.py` 中配置这些设置:

**验证模型路径与你的设置匹配:**
- `ASR_CFG.model` - SenseVoiceSmall 模型的路径
- `PATH_CFG.model_cache_dir` - 模型缓存位置

**验证 Ollama 连接:**
- `AI_CFG.ollama_host` - 必须匹配你的 Ollama 服务器地址(默认: `http://localhost:19000`)
- `AI_CFG.ollama_model` - 你下载的模型名称(默认: `gpt-oss:20b`)

**可选: 更改服务器端口:**
- `SERVER_CFG.port` - 默认是 `19100`,如果端口已被占用则更改

所有其他设置都有合理的默认值,可以稍后调整。

---

### 3. 启动服务器

```bash
# 从项目目录运行
python server.py
```

你应该看到:
```
Loading ASR model...
Loading speaker model...
Server started on http://0.0.0.0:19100
```

首次启动时模型加载需要 10-30 秒。

---

### 4. 首次设置

#### 访问 Web 界面

打开浏览器访问:
```
http://localhost:19100
```

#### (可选) 录制你的声音

如果你想要说话人识别:

1. 点击 **"Record Voice Sample"** 按钮
2. 自然说话 10-20 秒(朗读一段文字或描述某事)
3. 点击 **"Upload"** 保存样本
4. 重复 2-3 次以提高准确度
5. 点击 **"Save Speaker"** 并输入你的姓名
6. 你的声纹现已保存

如果不需要说话人识别,可以跳过此步骤。

---

## 使用方法

### 开始讲座会话

1. **点击顶部的 "Begin Session"** 按钮
2. 出现设置模态框,包含以下选项:

   **Lecture Context(讲座背景,可选)**
   - 提供讲座的背景信息以提高 AI 准确度
   - 示例:"CS101 - 算法导论,主题:二叉搜索树"
   - 这有助于 AI 更好地理解主题边界并生成相关摘要

   **Speaker Selection(说话人选择,可选)**
   - 从下拉菜单选择你保存的声纹
   - 如果选择,转录将显示"You"与"Other_Speaker"
   - 如果不需要说话人识别则留空

   **Language(语言)**
   - 选择讲座语言:中文、英文、日文、粤语或自动检测
   - 自动检测效果很好但可能有轻微延迟

   **Enable AI Summary(启用 AI 摘要,复选框)**
   - 勾选以启用自动主题检测和摘要生成
   - 如果只想要转录而不需要 AI 处理则取消勾选
   - **重要:** AI 处理需要同时配置 Ollama 和 Claude API

3. **点击 "Start Session"**
4. 浏览器请求时授予麦克风权限
5. 你会看到"Recording..."指示器 - 会话现已激活

### 讲座期间

**左侧面板: 实时转录**
- 讲座进行时显示逐字转录
- 每行显示:说话人姓名、时间戳和说话内容
- 自动滚动显示最新内容
- 随时向上滚动查看错过的内容

**右侧面板: AI 摘要**(如果启用)
- AI 在后台持续分析转录
- 检测到主题边界时出现摘要段落
- 每个摘要包括:
  - 主题标题
  - 总结该部分要点的段落
  - 时间范围
- 阅读摘要以追上长时间分心的内容

**Question Hint 按钮**(紧急使用)
- 当你被突然叫起来回答问题时点击此按钮
- 系统分析所有摘要 + 最近的句子
- 生成提示卡显示:
  - 问题可能是什么
  - 建议的答案要点
- 在摘要面板中显示为绿色卡片

### 结束会话

1. **点击 "End Session"** 按钮
2. 会话数据保存到存储(位置: `PATH_CFG.session_history_folder`)
3. 保存的文件取决于你的隐私设置(参见配置部分)

### 会话恢复(断开连接)

如果浏览器崩溃或你意外关闭标签页:

1. 在 1 小时内重新打开 Web 界面
2. 你会看到"Resume Session"选项
3. 点击它以重新连接到你的活动会话
4. 你断开连接期间生成的任何摘要都会发送给你

断开连接 1 小时后,会话会自动结束并保存。

### 管理声纹样本

**查看已保存的说话人**
- 下拉菜单显示所有已保存的说话人配置
- 每个配置都有唯一 ID 和显示名称

**为现有说话人添加更多样本**
- 从下拉菜单选择说话人
- 录制并上传新样本
- 提高识别准确度(推荐: 总共 5-8 个样本)

**删除说话人**
- 目前需要从 `PATH_CFG.voiceprints_folder` 手动删除文件
- 每个说话人都有一个名为 `speaker_XXX` 的文件夹

---

## 隐私与数据保留

### 你可以控制什么

系统在 `config.py`(`PRIVACY_CFG`)中提供两个隐私开关:

**1. 原始音频文件** (`store_audio_files`)
- **默认: `False`**(音频不保存)
- 当为 `True`: 单独的 .wav 文件保存到 `session_history/{session_id}/audio/`
- 当为 `False`: 音频仅在内存中处理,转录后丢弃
- **启用的使用场景:** 需要检查音频质量或调试识别错误

**2. 逐字转录** (`store_transcription`)
- **默认: `True`**(转录已保存)
- 当为 `True`: 完整逐字转录保存到 `session_history/{session_id}/text/transcript.txt`
- 当为 `False`: 仅保存 AI 摘要和问题提示
- **禁用的使用场景:** 在保留高级摘要的同时实现最大隐私

### 始终保存什么

这些文件**无论隐私设置如何都会保存**:
- **AI 生成的摘要**(`summary.txt`) - 抽象的主题概览,不是逐字内容
- **问题提示** - AI 生成的辅助,不是原始语音
- **讲座背景**(`context.txt`) - 你提供的背景信息
- **性能统计**(`perf.txt`) - 技术元数据,无内容

### 建议

**对于敏感讲座:**
- 同时设置 `store_audio_files=False` 和 `store_transcription=False`
- 仅保存摘要(无逐字内容)
- 注意摘要仍可能包含敏感信息

**对于个人复习:**
- 保持 `store_transcription=True` 以便稍后查看完整转录
- 设置 `store_audio_files=False` 以节省磁盘空间

**法律合规:**
- 录制讲座前务必获得讲师许可
- 检查你所在机构的录音政策
- 了解当地的录音同意法律

### 数据位置和删除

所有会话数据存储在: `PATH_CFG.session_history_folder`(默认: `/data/pcdata/transcription/session_history/`)

每个会话创建一个文件夹: `YYYYMMDD_HHMM/`(例如 `20250315_1430/`)

删除会话数据: 直接删除会话文件夹即可。

---

## 配置

所有设置都在 `config.py` 中。打开文件并修改配置类。

### 服务器设置 (`SERVER_CFG`)

```python
@dataclass
class ServerConfig:
    host: str = "0.0.0.0"  # 绑定的网络接口
    port: int = 19100       # 服务器端口
```

**何时更改:**
- `port`: 如果 19100 已被其他应用占用
- `host`: 保持 `"0.0.0.0"` 以接受来自任何网络接口的连接

---

### ASR 设置 (`ASR_CFG`)

```python
@dataclass
class ASRConfig:
    model: str = "/data/pcdata/transcription/models/SenseVoiceSmall"
    device: str = "cuda:0"
    cache_dir: Optional[str] = None
```

**参数:**
- `model`: ASR 模型目录的本地路径(启动服务器前必须存在)
- `device`:
  - `"cuda:0"` - 使用第一个 GPU(推荐)
  - `"cuda:1"` - 使用第二个 GPU(如果有多个 GPU)
  - `"cpu"` - 仅 CPU 模式(非常慢,不推荐用于实时使用)
- `cache_dir`: FunASR 缓存目录(通常保持 `None` 使用默认值)

**何时更改:**
- `model`: 如果你将模型存储在不同位置
- `device`: 如果使用多 GPU 系统或仅 CPU 模式

---

### 说话人验证设置 (`SPEAKER_CFG`)

```python
@dataclass
class SpeakerConfig:
    model: str = "pyannote/wespeaker-voxceleb-resnet34-LM"
    device: str = "cuda:0"
    threshold: float = 0.70
    max_voiceprint_samples: int = 16
```

**参数:**
- `model`: HuggingFace 模型 ID(除非使用不同模型否则不要更改)
- `device`: 要使用的 GPU(与 `ASR_CFG.device` 相同)
- `threshold`: **说话人匹配的余弦相似度阈值**
  - 范围: 0.0 到 1.0
  - 默认: 0.70(平衡)
  - 更高 = 更严格(更少误报,更多漏报)
  - 更低 = 更宽松(更多误报,更少漏报)
- `max_voiceprint_samples`: 每个说话人保留的最大声音样本数(达到限制时丢弃旧样本)

**何时更改:**
- `threshold`:
  - **太多错误的 "Other_Speaker"?** 降低到 0.65-0.68
  - **太多错误的 "You"?** 提高到 0.72-0.75
- `max_voiceprint_samples`: 如果想为每个人收集更多声音样本则增加(使用更多内存)

---

### AI 服务设置 (`AI_CFG`)

```python
@dataclass
class AIConfig:
    ollama_host: str = "http://localhost:19000"
    ollama_model: str = "gpt-oss:20b"
    ollama_timeout: int = 30
    summary_check_interval: int = 5
    summary_force_threshold: int = 80
    summary_min_length: int = 20
    anthropic_api_key: str = field(default_factory=lambda: os.getenv("ANTHROPIC_API_KEY"))
    claude_model: str = "claude-sonnet-4-5-20250929"
    max_tokens: int = 1024
```

**Ollama 设置:**
- `ollama_host`: Ollama 服务器运行的 URL(包括端口)
- `ollama_model`: 主题边界检测的模型名称
  - 必须是具备推理能力的模型(已测试: `gpt-oss:20b`)
  - 更大的模型 = 更好的准确度,更慢的性能
- `ollama_timeout`: 放弃前等待 Ollama 响应的秒数

**摘要生成设置:**
- `summary_check_interval`: 检查主题边界是否存在的频率(秒)
  - 更低 = 响应更快,CPU 使用率更高
  - 更高 = 响应更慢,CPU 使用率更低
- `summary_min_length`: 尝试边界检测前的最小句子数
  - 防止总结过短的段落
  - 推荐: 15-25 句
- `summary_force_threshold`: 即使未检测到边界,在此句子数后强制摘要
  - 防止无限制的转录累积
  - 推荐: 60-100 句

**Claude 设置:**
- `anthropic_api_key`: API 密钥(默认从环境变量加载)
- `claude_model`: 摘要的模型 ID
  - 推荐使用 Sonnet 4.5 以获得质量
  - Haiku 可用于更快/更便宜的处理
- `max_tokens`: 生成摘要的最大长度

**何时更改:**
- `ollama_host`: 如果在不同机器或端口上运行 Ollama
- `ollama_model`: 如果使用不同的本地推理模型
- `summary_min_length`: 对于较短的讲座降低(15),对于很长的讲座提高(30)
- `summary_force_threshold`: 如果想要更频繁的摘要则降低(60)

---

### 文件路径设置 (`PATH_CFG`)

```python
@dataclass
class PathConfig:
    base_folder: str = "/data/pcdata/transcription"
    model_cache_dir: str = "/data/pcdata/transcription/models"
```

**参数:**
- `base_folder`: 所有应用数据的根目录
  - 自动创建的子目录:
    - `session_history/` - 会话转录和摘要
    - `voiceprints/` - 说话人声音样本
- `model_cache_dir`: AI 模型缓存位置

**何时更改:**
- `base_folder`: 如果想将数据存储在不同驱动器/分区
- `model_cache_dir`: 如果想将模型与会话数据分开存储

**重要:** 更改路径后,你必须手动移动现有数据或重新开始。

---

### 隐私设置 (`PRIVACY_CFG`)

```python
@dataclass
class PrivacyConfig:
    store_audio_files: bool = False
    store_transcription: bool = True
```

详细说明参见上文"隐私与数据保留"部分。

**快速参考:**
- **最大隐私:** 都为 `False`(仅保存摘要)
- **平衡:** `store_audio_files=False`, `store_transcription=True`(默认)
- **完整存档:** 都为 `True`(保存所有内容)

---

### 音频处理设置 (`AUDIO_CFG`)

```python
@dataclass
class AudioConfig:
    sample_rate: int = 16000
    max_buffer_seconds: int = 60
```

**参数:**
- `sample_rate`: 音频采样率(Hz)
  - **不要更改** - ASR 模型需要 16kHz
- `max_buffer_seconds`: 强制处理前的最大音频缓冲时长
  - 防止在很长的静音期间内存溢出

**何时更改:**
- `max_buffer_seconds`: 如果在低内存系统上遇到内存问题则降低(30)

---

### 语音活动检测设置 (`VAD_CFG`)

调整句子分段行为的高级设置。大多数用户**不应**修改这些。

```python
@dataclass
class VADConfig:
    aggressiveness: int = 2
    frame_duration_ms: int = 30
    silence_threshold_sec: float = 0.60
    min_sentence_duration_sec: float = 0.5
    max_sentence_duration_sec: int = 24
    padding_ms: int = 180
    relax_min_silence_frames: int = 1
    force_split_at_sec: int = 18
    max_frames: int = 1000
    latency_factor: float = 0.2
    weight_factor: float = 0.25
```

**关键参数:**

**`aggressiveness` (0-3)**
- 过滤非语音音频的激进程度
- 0 = 最不激进(保留更多音频,可能包括呼吸/噪音)
- 3 = 最激进(更严格的语音检测,可能切掉轻声说话)
- 默认: 2(平衡)

**`silence_threshold_sec`**
- 静音必须持续多长时间才被视为句子边界
- 更低 = 更快的句子分段,可能会在句子中间分割
- 更高 = 更完整的句子,更高的延迟
- 默认: 0.60 秒

**`latency_factor` (第 1 阶段算法)**
- 动态静音阈值的缩放因子
- 更低 = 更激进的分割(更低的延迟)
- 更高 = 更保守的分割(更完整的句子)
- 范围: 0.1 - 0.5
- 默认: 0.2

**`weight_factor` (第 2 阶段算法)**
- 长句子中后面静音点的偏好权重
- 更高 = 偏好稍后分割(更完整的句子)
- 更低 = 偏好更早分割(更低的延迟)
- 范围: 0.0 - 0.5
- 默认: 0.25

**何时更改:**

**如果转录经常在句子中间分割:**
- 将 `silence_threshold_sec` 增加到 0.70-0.80
- 将 `weight_factor` 增加到 0.30-0.35

**如果延迟太高:**
- 将 `silence_threshold_sec` 减少到 0.50-0.55
- 将 `latency_factor` 减少到 0.15

**如果背景噪音导致问题:**
- 将 `aggressiveness` 增加到 3
- 将 `min_sentence_duration_sec` 增加到 0.8-1.0

---

### 多语言 AI 提示词

AI 服务的系统提示存储在 `prompts.json` 中,支持英文、中文和日文。

**自定义提示词:**
1. 在文本编辑器中打开 `prompts.json`
2. 修改所需语言键下的提示词文本:
   - `boundary_detection` - 主题边界检测的提示词(Ollama)
   - `summarization` - 摘要生成的提示词(Claude)
   - `question_hint` - 问题提示生成的提示词(Claude)
3. 保存并重启服务器

**示例结构:**
```json
{
  "boundary_detection": {
    "english": "Your custom prompt here...",
    "chinese": "你的自定义提示词...",
    "japanese": "カスタムプロンプト..."
  }
}
```

---

## 技术概览

### 系统架构

**后端 (Python FastAPI)**
- 用于实时双向通信的异步 WebSocket 服务器
- 模块化设计,包含 6 个核心模块(总共约 2,800 行):
  - `config.py` - 集中配置和日志
  - `asr.py` - 语音活动检测、ASR、说话人验证
  - `utils.py` - 文件 I/O 和说话人管理
  - `ai_service.py` - Ollama 和 Claude API 集成
  - `session.py` - 会话状态和编排
  - `server.py` - WebSocket 处理器和 HTTP 端点

**前端 (React 18)**
- 无需构建步骤的单页应用
- 使用 React UMD + Babel Standalone 进行浏览器内 JSX 编译
- 混合状态管理(useState + useRef)处理音频回调闭包

**音频处理流水线**
1. 浏览器捕获麦克风输入(自适应采样率)
2. 前端重采样为 16kHz 单声道,通过 WebSocket 发送 240ms 块
3. 后端 VAD 处理器缓冲并分段为句子
4. ASR 引擎转录每个句子
5. 说话人验证器识别说话人(如果启用)
6. 后台 AI 工作器检测主题边界并生成摘要

**智能句子分段**
- 两阶段算法平衡延迟和准确度:
  - **第 1 阶段:** 基于句子时长的动态静音阈值
  - **第 2 阶段:** 加权回退以偏好后面的静音点作为自然边界

**性能优化**
- 所有阻塞操作(ASR、说话人验证)在线程池中运行
- Claude API 使用提示词缓存(1 小时 TTL)降低成本
- 有界缓冲区防止内存增长
- 全程异步 I/O 实现高并发

详细架构文档参见 [architecture.md](./architecture.md)。

---

## 故障排除

### 服务器无法启动

**"Model not found" 错误:**
1. 验证 `config.py` 中的模型路径与你下载模型的位置匹配
2. 检查 `ASR_CFG.model` 是否存在: `ls /data/pcdata/transcription/models/SenseVoiceSmall`
3. 确保设置了环境变量(HF_HOME 等)

**"CUDA not available" 错误:**
1. 检查 GPU: `nvidia-smi`
2. 验证 PyTorch CUDA: `python -c "import torch; print(torch.cuda.is_available())"`
3. 如需要安装支持 CUDA 的 PyTorch

**"Port already in use" 错误:**
- 在 `config.py` 中将 `SERVER_CFG.port` 更改为不同端口(例如 19101)

---

### 转录问题

**没有转录出现:**
1. 检查浏览器控制台是否有 WebSocket 连接错误
2. 验证已授予麦克风权限
3. 确保你点击了"Start Session"(而不仅仅是"Begin Session")
4. 尝试说话更大声 - 音频可能太小

**转录非常延迟 (>5 秒):**
1. 确保正在使用 GPU: 检查 `ASR_CFG.device = "cuda:0"`
2. 监控 GPU 使用: `nvidia-smi` 应显示 python 进程
3. 降低 `VAD_CFG.silence_threshold_sec` 到 0.50 以加快分割
4. 检查系统负载 - 其他 GPU 进程可能在竞争

**句子在错误的地方分割:**
1. 将 `VAD_CFG.silence_threshold_sec` 增加到 0.70-0.80
2. 将 `VAD_CFG.weight_factor` 增加到 0.30
3. 如果讲师说话非常慢,将 `VAD_CFG.min_sentence_duration_sec` 减少到 0.3

**转录准确度差:**
1. 验证选择了正确的语言(或使用自动检测)
2. 确保麦克风质量足够
3. 检查背景噪音干扰
4. 将 `VAD_CFG.aggressiveness` 增加到 3 以过滤噪音

---

### 说话人验证问题

**总是显示 "Other_Speaker" 而不是 "You":**
1. 在 `config.py` 中将 `SPEAKER_CFG.threshold` 降低到 0.65
2. 录制更多声音样本(目标 5-8 个)
3. 确保样本在与讲座相似的声学环境中录制
4. 录制样本时自然说话(不要耳语或大喊)

**错误地将其他说话人识别为 "You":**
1. 将 `SPEAKER_CFG.threshold` 提高到 0.72-0.75
2. 在更安静的环境中重新录制声音样本
3. 确保样本每个都有 10-20 秒(不要太短)

---

### AI 摘要问题

**没有生成摘要:**
1. 检查 Ollama 是否运行: `curl http://localhost:19000/api/version`
2. 验证 Claude API 密钥: `echo $ANTHROPIC_API_KEY`
3. 确保启动会话时勾选了"Enable AI Summary"
4. 检查日志中的 API 错误(超时、速率限制)
5. 等待最小句子数(默认: 首次边界检查前 20 句)

**摘要太频繁:**
1. 将 `AI_CFG.summary_min_length` 增加到 30-40
2. 提供更好的讲座背景以减少误报的边界检测

**摘要太不频繁:**
1. 将 `AI_CFG.summary_min_length` 减少到 15
2. 将 `AI_CFG.summary_force_threshold` 减少到 60

**摘要不相关/不准确:**
1. 启动会话时提供详细的讲座背景
2. 使用更好的 Ollama 模型进行边界检测(更大的参数数量)
3. 检查讲座语言是否与 AI 提示词语言匹配

---

### 连接问题

**WebSocket 频繁断开:**
1. 检查网络稳定性
2. 在浏览器控制台中增加心跳间隔
3. 查看浏览器控制台获取具体错误消息
4. 确保防火墙允许 WebSocket 连接

**断开连接后无法恢复会话:**
1. 检查是否超过 1 小时(会话在 1 小时后过期)
2. 验证服务器没有重启(重启时会话丢失)
3. 检查服务器日志中的会话清理消息

---

### 问题提示问题

**"Question Hint" 按钮没有反应:**
1. 等待 2-3 秒 - 提示生成需要时间
2. 检查浏览器控制台是否有错误
3. 确保 Claude API 密钥有效且有额度
4. 检查是否存在最近的句子(没有上下文无法生成提示)

**提示与实际问题不相关:**
1. 会话开始时提供详细的讲座背景
2. 确保最近的句子被正确转录
3. 系统依赖于检测最近语音中的问题 - 如果问题很久以前提出则可能不起作用

---

## 性能

配备 GPU 的系统上的典型性能:

| 操作 | 时间 | 备注 |
|------|------|------|
| ASR 推理 | 0.2-0.5s | 每句 |
| 说话人验证 | 0.05-0.15s | 每句 |
| 主题边界检测 | 2-5s | 取决于 Ollama 模型大小 |
| 摘要生成 | 1-3s | 带缓存的 Claude API |
| 端到端延迟 | 0.5-1.5s | VAD 检测 → 转录显示 |

测试环境: NVIDIA RTX 3090 (24GB 显存)

性能指标记录在每个会话文件夹的 `perf.txt` 中。

---

## 许可证

本项目采用 GNU 通用公共许可证 v3.0 (GPLv3) 授权。

完整许可证文本参见 [LICENSE](./LICENSE)。

**这意味着:**
- 你可以自由使用、修改和分发本软件
- 如果你分发修改版本,必须在 GPLv3 下发布源代码
- 不提供任何保证 - 使用风险自负

---

## 版本历史

### Do Not Go Gentle (v1.0.0) - 初始版本

**包含内容:**
- 支持多语言的实时讲座转录
- AI 驱动的主题检测和摘要
- 紧急问题提示系统
- 说话人识别和声纹识别
- 断开连接后的会话恢复
- 数据保留的隐私控制
- 带实时更新的 Web 界面

**已知限制:**
- 仅限 Linux(未在 Windows/macOS 上测试)
- 需要 NVIDIA GPU(CPU 模式对于实时使用太慢)
- 断开连接后 1 小时会话超时
- 说话人验证每个会话支持一个注册说话人

**版本名称:** "Do Not Go Gentle" 引用 Dylan Thomas 的诗 - 鼓励在讲座期间积极参与而非被动观察。
