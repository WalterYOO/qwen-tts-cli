# qtts 六种音频格式与真·分段流式方案

- 基线：qwen-tts-cli 0.4.2（`main` = 923f86d）
- 范围：`response_format` 扩到 `mp3`/`opus`/`aac`/`pcm`；`stream_format` 新增 `sse`；新增真·分段 chunked 流式
- 实现状态：代码已落地并通过全量测试，尚未提交；本文件是设计定稿 + 实现对照，提交前请 Codex 评审

## 0. 目标与约束

要解决的问题：

1. OpenAI SDK 与第三方客户端默认请求 `mp3`，当前端点只认 `wav`/`flac`，直接 400。
2. 长文本必须等全部合成结束才有首字节，语音助手类场景不可用。
3. `say --format`、`voice preview`、`project init`、takes 产物都锁死在 `wav`/`flac`，后处理还要再走一遍 `qtts post`。

硬约束：

- 不引入 FastAPI/uvicorn，继续用 stdlib `ThreadingHTTPServer`。
- ffmpeg 保持**可选外部依赖**：缺失时只在真正用到它的格式上失败，不做启动期硬失败。
- `wav`/`flac` 的既有路径（soundfile 整文件编码）不变，避免回归。
- 缺省请求（不带 `stream_format`）的响应头与字节行为必须与 0.4.2 完全一致。

## 1. 决策记录

| # | 决策 | 理由 |
|---|---|---|
| 1 | 范围包含 CLI 表面，不只 HTTP | `say --format mp3` 是最直接的用户诉求；只改 serve 会让两套编码路径分叉 |
| 2 | 流式采用“真·分段”，不是伪流式 | 首字节延迟 ≈ 首句合成时间，才解决实际痛点；qwen_tts 不支持 token 级流式，分段是当前上限 |
| 3 | ffmpeg 缺失 → 请求时 503（OpenAI）/ 退出 3（CLI） | 保持可选依赖语义，不让只用 wav 的用户被迫装 ffmpeg |
| 4 | 流式允许全部 6 种格式 | 格式与传输方式正交；`wav` 用自写流式头，`pcm` 纯 numpy，其余走常驻 ffmpeg |
| 5 | 流式请求双编码（wire + 最终 `audio.<fmt>`） | 作业产物仍需完整落盘供下载/留存/重试；多一次 ffmpeg 的 CPU 换实现简单，后续可 tee 优化 |
| 6 | 缺省 `response_format` 仍为 `wav` | 不跟随 OpenAI 的 `mp3` 默认，保护既有客户端 |
| 7 | 缺省 `stream_format` 仍返回全量响应 | 显式传 `"audio"`/`"sse"` 才流式；与 OpenAI 规范的缺省 streaming 不同，属于刻意偏离 |
| 8 | `takes promote` 仍 copy-only | 转码属于 `post` 的职责；promote 只改变产物位置，不改变字节 |

## 2. 数据流

```text
HTTP handler (serve/http.py)
  └─ store.submit(request, pin=True, stream=<"sse"|"audio"|None>)
       └─ JobStore worker thread
            └─ runner.submit(..., stream=StreamChannel)
                 └─ say.run(..., sink=EncoderSink)
                      ├─ 每段合成完 → sink.segment(audio) → codecs.StreamEncoder
                      │     ├─ wav/pcm：numpy + 自写头，直接产出 bytes
                      │     └─ mp3/opus/aac/flac：每请求一个常驻 ffmpeg 管道
                      └─ 段间/首尾静音 → sink.pause()
                 say.run 末尾仍照常写完整 audio.<fmt>
       └─ handler 消费 StreamChannel：
            sse   → text/event-stream，base64 delta
            audio → Transfer-Encoding: chunked 原始字节
            None  → 现有 Content-Length 全量响应（逐字节不变）
```

关键取舍：`say.run` 不做 generator 化改造，只加一个可选 `sink` 回调。生成、缓存、字幕、QC、recipe、落盘逻辑全部保持原样；`sink=None` 时行为零差异。

## 3. `qtts_cli/codecs.py`（唯一 ffmpeg 封装层）

### 3.1 常量与能力探测

```python
FORMATS = ("wav", "flac", "mp3", "opus", "aac", "pcm")
LOSSY_FORMATS = ("mp3", "opus", "aac")
STREAM_FFMPEG_FORMATS = ("flac", "mp3", "opus", "aac")
PCM_SAMPLE_RATE = 24000

_ENCODER = {"mp3": "libmp3lame", "opus": "libopus", "aac": "aac", "flac": "flac"}
_MUXER   = {"mp3": "mp3", "opus": "ogg", "aac": "adts", "flac": "flac"}
_BITRATE = {"mp3": "192k", "opus": "96k", "aac": "192k"}
```

- `find_ffmpeg()` / `find_ffprobe()`：`shutil.which` + 进程内 `lru_cache`。
- `_available_encoders(executable)`：跑一次 `ffmpeg -hide_banner -encoders`，用 `^\s[A-Z.]{6}\s+(\S+)` 解析（编码器行的 flags 固定 6 字符，如 `A....D`）。
- `require_encoder(fmt)`：缺二进制或缺编码器时抛 `ModelError`（CLI 退出 3），消息包含格式名和建议。
- `require_ffmpeg()`：只要求二进制存在。

### 3.2 整文件编码/解码

- `encode_bytes(samples, sr, fmt)`：
  - `pcm`：先 `resample_to(…, 24000)`，再 clip 到 [-1, 1] 乘 32767 转 `<i2`；
  - `wav`：拒绝（属于 soundfile 的职责）；
  - 其余：`subprocess.run(ffmpeg -f f32le -ar sr -ac 1 -i pipe:0 -c:a … -f … pipe:1)`，非零退出转 `ModelError`，stderr 截尾 400 字符。
- `decode_audio(path, sample_rate=None)`：ffprobe 取采样率（或显式指定），ffmpeg 解码到 mono f32le；仅供 `read_audio` 兜底和 takes 评分读回有损产物。
- `resample_to` / `pcm16_bytes`：numpy 工具，`postprocess.resample` 复用既有实现。

### 3.3 流式编码 `StreamEncoder`

```python
StreamEncoder(fmt, *, on_start: Callable[[int], None], on_bytes: Callable[[bytes], None])
    .start(sample_rate)
    .feed(samples)
    .finish()
    .abort()
```

- `start`：确定输出采样率（`pcm` 固定 24 kHz，其余等于源采样率），回调 `on_start`；`wav` 立刻写 44 字节流式头，ffmpeg 格式立刻 `_spawn()`。
- 流式 WAV 头：RIFF size 与 data size 都填 `0xFFFFFFFF`（“读到连接关闭”，与 ffmpeg 的 pipe 输出一致）。客户端不能用它算时长，文档已注明。
- ffmpeg 进程参数：`-nostdin -hide_banner -loglevel error -fflags +flush_packets -f f32le -ar <sr> -ac 1 -i pipe:0 -flush_packets 1 -c:a … -f <muxer> pipe:1`；`bufsize=0`；stderr 重定向到临时文件（`finish` 失败时把尾部写进错误消息）。
- 一个请求只起一个 ffmpeg 进程；daemon 读线程按 64 KiB 读 stdout 并回调（可在读线程中调用，回调必须非阻塞）。opus 必须单进程，否则 Ogg 页会断。
- `finish`：先关 stdin，再 join 读线程（限 30 s），再 `wait`（限 10 s）；returncode 非零或读线程异常都转 `ModelError`。
- `abort`：关 stdin → `terminate`（2 s）→ 必要时 `kill`，join 读线程，关闭日志文件；幂等。

### 3.4 `EncoderSink`（`say.run` 的 sink 协议实现）

- `begin(sample_rate, leading_pause_ms)`：记录源采样率，启动 encoder，写前导静音。
- `segment(audio)`：`feed`。
- `pause(ms)`：按源采样率生成零样本并 `feed`（静音也参与编码，保证时间轴一致）。
- `end(trailing_pause_ms)`：尾部静音 + `finish`。
- `abort()`：直接 abort encoder。

## 4. 库与 CLI 表面

| 位置 | 变更 |
|---|---|
| `audio_io.SUPPORTED_FORMATS` | 直接引用 `codecs.FORMATS`，单一事实来源；`normalize_format` 错误信息列出 6 种 |
| `audio_io.format_from_path` | 支持 `.mp3/.opus/.aac/.pcm`；`.ogg` 作为 opus 别名；未知后缀报错时给出全部可用后缀 |
| `audio_io.read_audio` | soundfile 失败后：`.pcm` 按 s16le@24 kHz 原样读；其他后缀尝试 ffmpeg 解码；仍失败则保留原始 `InputError` |
| `audio_io.encode_audio` | `wav`/`flac` 仍走 soundfile；其余委托 `codecs.encode_bytes` |
| `cli.py` | `say --format`、`voice preview --format`、`project init --format`、`takes promote --format` 的 choices 改为 `list(SUPPORTED_FORMATS)` |
| `commands/say.py` | 脚本模式此前只按 `.wav`/`.flac` 推断 `--out` 后缀，其它后缀静默落回 `plan.format`；现改为按全部 6 种后缀推断，未知后缀仍保留旧的回落行为 |
| `commands/say.py`（JSONL） | `--stdin --jsonl` 的逐条 `format` 校验改用 `SUPPORTED_FORMATS` |
| `script.py` | `defaults.format` 校验改用 `SUPPORTED_FORMATS` |
| `batch.py` | manifest 的 `format` 与 `out` 后缀校验改用 `SUPPORTED_FORMATS` / `format_from_path` |
| `commands/voice.py` | “flac 必须配 `--out`”改为“非 wav 格式必须配 `--out`”（`--out` 缺省时只有 wav 走 stdout） |
| `commands/takes.py` | `_resolve_format` 用 `format_from_path`；语义仍是 copy-only，目标格式与作业格式不一致时报 `UsageError`（“promote does not transcode”） |
| `takes.py` | `_TAKE_FILE_RE` 与 `validate_job` 接受 6 种格式 |
| `doctor.py` | ffmpeg 缺失建议改为“mp3/opus/aac 输出与 post/dub 转换需要”，不再说“P0 可选” |

`project.py`、`plan.py`、`takes_run.py` 无需改动：它们都经 `write_audio` / `normalize_format`。

注意：`say` 的 `--out` 缺省仍是 `out.wav`，所以 `say --format mp3 "…"` 会因后缀不一致报错；需要 `--out x.mp3` 或 `--out -`。这与 0.4.2 的 flac 行为一致，本次未改变。

## 5. OpenAI 端点 `/v1/audio/speech`

### 5.1 请求映射

`serve/openai.py` 新增：

```python
@dataclass(frozen=True)
class SpeechMapping:
    request: dict[str, Any]   # 进入 JobStore 的作业字段
    stream: Optional[str]     # None | "audio" | "sse"，不写进 request

def map_speech_request(body) -> SpeechMapping
```

- `response_format` ∈ `_FORMATS`（6 种），缺省 `wav`；错误 details 的 `supported` 返回全部。
- `stream_format` 只接受缺省 / `"audio"` / `"sse"`，其余 400。
- `stream_format` **不落进 `job.request`**：避免污染 `request.json`、`GET /v1/jobs` 回显和产物路径推导。
- 其余字段（model/voice/speed/instructions/未知字段）校验保持原样。

### 5.2 预检与作业提交

1. `mapping = map_speech_request(body)`。
2. 需要 ffmpeg 时先 `require_encoder(fmt)`：条件为 `fmt in LOSSY_FORMATS or (stream is not None and fmt == "flac")`。`ModelError` → OpenAI 形状的 `503 model_error`，且发生在任何响应头之前。
3. `store.submit(request, pin=True, stream=mapping.stream is not None)`。
4. `finally: store.unpin(job.id)`。

### 5.3 三种响应模式

| `stream_format` | 响应 | 状态 |
|---|---|---|
| 缺省 | `Content-Length` 全量响应，`Connection: close` | 与 0.4.2 逐字节一致 |
| `"audio"` | `Transfer-Encoding: chunked` 原始音频；含 `X-Sample-Rate`、`Content-Disposition` | 新增 |
| `"sse"` | `text/event-stream; charset=utf-8` + chunked | 新增 |
| 其他 | 400 `invalid_request`，details 给出 `["audio","sse"]` | 收紧 |

**`"audio"` 模式**：先等 `start`（或终态）再发头，所以“首段就失败”仍能返回正常 JSON 错误；拿到 `start` 后发 chunked 头，持续写 `data`，`done` 时发终止块。中途失败只能截断流（raw 音频没有带内错误帧），服务端记 stderr/日志。

**`"sse"` 模式**：立即返回 200 头，循环 `channel.get(0.25)`：

```text
event: speech.audio.delta
data: {"type":"speech.audio.delta","audio":"<base64>","response_format":"pcm","sample_rate":24000,"channels":1}

event: speech.audio.done
data: {"type":"speech.audio.done","duration":2.78,"usage":{"input_tokens":0,"output_tokens":0,"total_tokens":0}}

event: speech.audio.error
data: {"type":"speech.audio.error","error":{"message":"…","type":"server_error","code":"model_error"}}

data: [DONE]
```

终态之后必发 `data: [DONE]`（成功、失败、取消都发）。`usage` 目前是零值：qwen_tts 不提供 token 计数，不伪造。

### 5.4 错误映射（流开始前）

| 作业错误码 | HTTP | OpenAI `code` |
|---|---|---|
| 2 用法/参数 | 400 | `invalid_request` |
| 3 模型/后端/ffmpeg | 503 | `model_error` |
| 4 输入/路径 | 400 | `invalid_request` |
| 5 不可处理 | 422 | `unprocessable` |
| 6 内部错误 | 500 | `internal_error` |
| 取消 | 503 | `cancelled` |

运行期错误走 SSE `speech.audio.error` 或截断 chunked 流。

### 5.5 连接生命周期

- `BrokenPipeError` / `ConnectionResetError` / `TimeoutError` / 服务 shutdown → `store.cancel(job.id)` + `channel.abandon()`，跳出循环；`finally` 里 `unpin`。
- 取消按分段协作：已经开始的合成会跑完当前段，之后在下一个 `_check_cancel` 检查点停止；ffmpeg 由 runner 的 `except BaseException: sink.abort()` 回收。
- `channel.abandon()` 后 `emit` 仍继续吞字节（不阻塞 ffmpeg 读线程），保证 worker 能顺利收尾。

## 6. 原生 API

- `/v1/jobs` 的 `format` 接受 6 种，产物仍是 `audio.<fmt>`，留存/下载逻辑不变。
- 新增 `GET /v1/jobs/{id}/audio?stream=1`：已完成的音频按 64 KiB 分块 chunked 输出；不带 `?stream=1` 时保持全量 `Content-Length`。未知 query 参数 → 400。
- 原生 API 不提供 SSE：错误/进度仍靠 `GET /v1/jobs/{id}` 查询。

## 7. `say.run` 的 sink 接入点

```python
run(cfg, args, *, engine_cache=None, aligner_cache=None, cancel_check=None, sink=None)
```

- 循环改为 `for seg_index, seg in enumerate(plan.segments)`；在首段采样率确定并校验一致之后：

  ```python
  if sink is not None:
      if seg_index == 0:
          sink.begin(int(sr), int(plan.leading_pause_ms or 0))
      sink.segment(audio)
      if seg_index < len(plan.segments) - 1:
          sink.pause(int(seg.pause_after_ms or 0))
  ```

- `write_audio` / `write_audio_stdout` 成功后：`sink.end(int(plan.trailing_pause_ms or 0))`。
- 段间 pause 与 `concat` 丢弃末段 pause 的行为一致；首尾静音由 `begin`/`end` 负责。
- `say.run` 内部不包 `try/except` 调 `sink.abort()`：abort 的责任在调用方（`InProcessSayRunner`），这样 CLI 直连时 `sink=None` 完全不受影响。

## 8. 作业与流通道（`serve/jobs.py`）

### 8.1 `StreamChannel`

```text
数据事件：queue.Queue(maxsize=32)          # 背压
终态事件：单槽 + Event                     # 不占队列，不阻塞 worker
接口：start(sr) / emit(bytes) / done(duration) / error(msg, code) / cancelled()
      get(timeout) / abandon() / bind(cancel_event)
```

- 终态只写一次；写入后在队列排空后由 `get` 反复返回，消费者不会因为“错过一次”而挂死。
- `emit` 用 0.25 s 超时轮询 `cancel_event` 与 `abandoned`；被放弃后返回 False 并继续吞数据。
- `abandon()` 清空队列并标记放弃；`get` 之后返回 `None`。
- 数据事件（`start`/`emit`）从不进入 `JobStore._cond`；终态回调可能出现在 `cancel()`/`shutdown()` 的持锁路径上（`jobs.py:411,416,729,735,739`），但 `_finish` 只做一次赋值不阻塞，单槽正是为此设计，不会死锁。

### 8.2 作业生命周期

- `submit(..., stream=False)` 创建 `StreamChannel(cancel_event=job.cancel_event)` 并挂到 `Job.stream`。
- `_execute`：`runner.submit(..., stream=stream)` → `_finish_done` → `stream.done(duration_s)`；`CancelledError` → `stream.cancelled()`；`QttsError` → `stream.error(msg, code)`；未知异常 → `stream.error("internal server error", 6)`。
- 排队中取消 / `shutdown()` 也调用 `stream.cancelled()`，让等待中的 handler 立刻解除阻塞。

### 8.3 `serve/runner.py`

- `SayRunner` 协议与 `InProcessSayRunner.submit` 增加仅关键字参数 `stream=None`。
- 有 stream 时构造 `EncoderSink(request["format"], on_start=stream.start, on_bytes=stream.emit)` 传给 `say_run(sink=sink)`；`except BaseException: sink.abort(); raise`。

## 9. 行为矩阵

| 场景 | 0.4.2 | 本方案 |
|---|---|---|
| `response_format: wav/flac` | 200 全量 | 不变 |
| `response_format: mp3/opus/aac/pcm` | 400 | 200；缺 ffmpeg 时 503（发头前） |
| `stream_format: "audio"` | 200 全量（同步等完） | 200 chunked 原始音频 |
| `stream_format: "sse"` | 400 | 200 SSE |
| `stream_format: "json"` | 400 | 400（message 改为 audio/sse） |
| 无 `stream_format` | 200 全量 | 不变 |
| 原生 `format` | wav/flac | 6 种 |
| 原生 `?stream=1` | 无此参数 | chunked 文件下载 |
| `say --format` | wav/flac | 6 种 |

## 10. 兼容性与刻意偏离

必须写进发布说明的偏离：

1. **缺省 `response_format` 仍是 `wav`**，不是 OpenAI 的 `mp3`。改默认会破坏既有客户端与既有测试。
2. **缺省 `stream_format` 仍是全量响应**。OpenAI 规范里 `stream_format` 缺省为 `audio`（流式）；这里把“缺省”保留为 0.4.2 的同步全量语义，只有显式传值才流式。
3. **`pcm` 固定 24 kHz**：与 OpenAI 约定一致；若源采样率不同则重采样，SSE 的 `sample_rate` 与 `"audio"` 模式的 `X-Sample-Rate` 会告知实际值。
4. **流式 WAV 的长度字段是 `0xFFFFFFFF`**：无法回填；客户端应读到连接关闭。非流式 WAV 不受影响。
5. **`speech.audio.done` 的 `usage` 全零**：不伪造 token 计数。
6. **流式有损格式是双编码**：wire 一次、最终 `audio.<fmt>` 一次；CPU 成本换产物完整性与实现简单。
7. **SSE 的 `speech.audio.delta` 以段（句）为粒度**，不是 token/字粒度；`audio` 是 base64 的该段编码字节。

## 11. 风险与缓解

| 风险 | 缓解 | 验证 |
|---|---|---|
| 慢/断开的客户端卡住 worker | 有界队列 + `abandon()` 后继续吞数据 + 每段 `cancel_check` | 自动测试：断开 → 作业 cancelled；ffmpeg 进程退出由 codecs 的 abort 测试与 runner 的 `sink.abort()` 覆盖 |
| ffmpeg 输出缓冲导致无早期字节 | `-flush_packets 1`、`-fflags +flush_packets`、独立读线程、`bufsize=0` | 实测首字节 7.06 s / 总时 8.77 s |
| Ogg/Opus 连续性 | 每请求单进程，绝不按段起进程 | 产物 `ffprobe` 识别为单个 `ogg` 流 |
| 流式 WAV 无长度 | 0xFFFFFFFF 占位 + 文档 | 测试检查头部 |
| 留存误删流式作业 | 流式提交 `pin=True`，handler `finally` unpin | pin 期间清理测试 |
| shutdown 时 handler 卡住 | `cancelled()` 唤醒 + 0.25 s 轮询 `shutdown_event` | lifecycle/shutdown 测试 |
| 格式集合漂移 | `audio_io.SUPPORTED_FORMATS` 直接引用 `codecs.FORMATS`；HTTP 与 OpenAI 集合同源 | 集合断言测试 |
| 有损截断无带内错误 | 接受；服务端记录 stderr，SSE 有 `speech.audio.error` 可兜底 | 运行期失败测试 |

## 12. 测试与验证

新增：

| 文件 | 覆盖 |
|---|---|
| `tests/test_codecs.py` | pcm/wav 流式字节与头；`require_encoder` 成功/缺编码器；真实 ffmpeg 下 mp3/opus/aac/flac 流式增量产出 + 解码时长、`finish`、`abort`（含真实进程退出）、opus 单逻辑流（恰好一个 BOS 页） |
| `tests/test_audio_io_formats.py` | 6 种 `normalize_format`/`format_from_path`；各格式魔数；缺 ffmpeg 抛 `ModelError`；pcm 读写；CLI choices；`takes promote` 匹配格式 |
| `tests/test_say_sink.py` | `say.run(sink=...)` 的 begin/segment/pause/end 顺序与静音长度；`sink=None` 无差异 |
| `tests/test_serve_stream.py` | SSE 事件顺序与 base64 解码；chunked 拼接字节；缺省响应头不变；ffmpeg 缺失发头前 503；运行期错误进 SSE；客户端 RST 断开 → 作业 cancelled；`?stream=1`；runner sink 接线 |
| `tests/test_serve_jobs.py` | `StreamChannel`：终态在队列排空后重放、背压、`abandon()` 释放阻塞的生产者、`cancel_event` 唤醒 `emit` |
| `tests/test_p1_script.py` | 脚本模式按 `.mp3/.opus/.aac/.pcm` 推断输出格式；`defaults.format: mp3` 可通过编译 |
| `tests/test_p1_batch.py` | manifest 接受 `format: mp3` + `.mp3` 输出；未知后缀报错并列出 6 种后缀 |

改造：`test_serve_helpers.py`（RecordingRunner 支持 stream）、`test_serve_http.py`（新格式/新 stream_format 的期望；无 ffmpeg 时跳过有损断言）、`test_serve_lifecycle.py`（stub 签名）、`test_review_p0.py`（未知后缀改用 `m4a`）。

验证记录：

- 全量 `pytest` 通过（exit 0）。
- CLI：`say --format mp3/opus/pcm` 实跑；`ffprobe` 对 opus 报 `format_name=ogg`、时长正常；pcm 约 133 KB ≈ 2.78 s @ 24 kHz。
- serve：
  - buffered mp3 正常；
  - chunked pcm 首字节 7.06 s、总时 8.77 s；
  - SSE 6 个 delta，解码后 170,880 字节，与 chunked pcm 完全一致；
  - 原生 `?stream=1` 正常；
  - 客户端提前断开 → 作业 cancelled，无残留 ffmpeg。

## 13. 不在范围

- token 级流式（qwen_tts 不支持）。
- `post --format` 扩展到 opus/aac（仍是 wav/flac/mp3/m4a）。
- 流式请求的 tee 单次编码优化。
- 原生 API 的 SSE（只提供 chunked 文件下载）。
- 流式请求的断点续传 / Range 支持。

## 14. 评审记录

### v1（2026-11-26，Codex 首轮）

结论 BLOCKERS，3 项均成立，已修正：

1. `say --script` 的输出格式推断只认 `.wav`/`.flac`，其它后缀会静默落回 `plan.format`，可能把 wav 字节写进 `.mp3`。→ 改为按全部 6 种后缀推断，未知后缀保留旧回落行为；新增参数化测试。
2. `--stdin --jsonl`、`script.defaults.format`、batch manifest 的格式校验仍写死 `wav/flac`。→ 三处统一改用 `SUPPORTED_FORMATS` / `format_from_path`，补充 script/batch 测试。
3. 文档声称的“断开取消测试”实际不存在。→ 新增真实 socket + RST 的端到端测试，验证作业在客户端断开后变为 `cancelled`。

同时修正的非阻断项：

- §8.1 关于“所有通道操作都在锁外”的表述不准确，改为区分数据事件与终态回调。
- §12 的 codecs 覆盖被夸大：补充 mp3/opus/aac/flac 四种流式增量 + 解码验证，opus 用 BOS 页计数证明单逻辑流，abort 验证真实 ffmpeg 进程退出。
- `test_serve_http.py` 的有损格式断言在无 ffmpeg 机器上会失败：改为跳过有损断言（503 路径由 `test_serve_stream.py` 覆盖）。
- 新增 `StreamChannel` 直接单测（终态重放、背压、abandon、cancel_event）。
- `say --format mp3` 必须配合 `--out x.mp3`/`--out -` 的既有约束已写入 §4。

### v2（2026-11-26，Codex 复审）

结论 PASS：3 项 blocker 均 FIXED，未引入新 blocker。复审自行实测：

- 定向测试 102 passed；全量 `1774 passed, 13 skipped`（与本文记录一致）。
- 脚本模式 `--out out.mp3` 真实写盘，文件头 `49443304`（ID3），不再是 WAV 字节。
- stdin JSONL `format: mp3` 写盘成功，文件头同为 ID3。
- 断开测试点名运行通过。

剩余非阻断备注（接受，不修改）：

- 断开测试用假 runner，只断言作业 `cancelled`；ffmpeg 进程终止由 codecs abort 测试与 runner 的 `sink.abort()` 覆盖（§11 措辞已区分）。
- `say --script` 未显式 `--out` 时仍默认 `out.wav`，会覆盖 `defaults.format`；这是 0.4.2 既有行为，已在 §4 与 README 说明。
- 未知后缀仍回落 `plan.format`，保留旧行为（§4）。
