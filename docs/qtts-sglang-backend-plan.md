# qtts built-in `sglang` TTS backend 设计方案

- 基线：qwen-tts-cli 0.4.3（`main` = 8fff343）
- 上游：SGLang-Omni 0.2.0（PyPI 最新版，2026-12-01 核对）
- 范围：只做设计，不写实现；本文件是后续实现的契约
- 目标 backend 名：`sglang`

## 0. 结论摘要

1. 新增 built-in backend `sglang`，通过 SGLang-Omni 的 OpenAI 兼容
   `POST /v1/audio/speech` 调用 Qwen3-TTS，覆盖 builtin / clone / design 三种模式。
2. SGLang-Omni 一个 server 只跑一个 checkpoint，因此 **capabilities 必须按
   `--backend-model` 推断，只声明当前 checkpoint 的那一种 mode**；不能像
   `vllm-omni` 那样声明三模式并集。
3. 默认模型为 `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice`（builtin）。clone / design
   必须显式传 `--backend-model`，否则会在 preflight 阶段以 capability error
   （exit 4）拒绝，而不是带着错误的请求打 server。
4. 只用标准库 `urllib`，不新增 `requests`/`httpx`/`openai` 依赖；非流式请求
   `response_format="wav"`，用已有的 `soundfile` 解码。
5. 克隆参考音频以 base64 data URL 发送；上游参考音频上限 10 MiB。上传音色、
   共享文件系统、HTTP URL、预计算 embedding 等备选方案在第 6.6 节讨论。
6. backend identity 为 `sglang:{base_url}:{model_id}`，同时进入 voice identity、
   audio cache key 和 batch job_key；不含 API key。
7. `resolve_backend` 保持 metadata-only；`--dry-run` 不发任何网络请求，也不
   import 任何可选运行时。`/health` 只在人工排查 / 未来的 `qtts doctor` 中使用，
   不在 dry-run 或 load() 中强制探测。
8. 本版采纳审核意见，包含两项共享框架小改：`registry.preflight_voice_ref()`
   读取 `voice.json.kind`，让已存 design 音色在单 mode 后端可用、远程 finetune
   音色得到明确错误（§9.2）；clone identity 在缺 `prompt.safetensors` 时纳入
   `ref_audio_sha256`，替换参考音频会失效缓存（§9.3）。B3/B4 与 19 条 nits 的
   处理结果见 §13「审核意见处理记录」。

---

## 1. 目标与非目标

### 1.1 目标

- 用户可以在已启动的 SGLang-Omni server 上执行：

  ```bash
  qtts say "你好，世界" --backend sglang \
    --backend-model Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice \
    --voice builtin:Vivian --out out.wav
  ```

- 三种 voice ref 与上游三种 checkpoint 一一对应：

  | qtts voice ref | qtts mode | 上游 checkpoint / `task_type` |
  |---|---|---|
  | `builtin:Vivian` | `builtin` | `*-CustomVoice` / `CustomVoice` |
  | `voice:alice` | `clone` | `*-Base` / `Base` |
  | `design:温柔的女声` | `design` | `*-VoiceDesign` / `VoiceDesign` |

- 复用现有 backend 框架全部行为：cache key、recipe、batch job_key、`--json`、
  `--dry-run`、`--offline`、`serve`、`audiobook build`、`dub build`、
  `script compile`、`batch plan/run`。
- 失败时给出稳定的 exit code 与可诊断的 message，不泄 traceback、不泄 API key、
  不把参考音频 base64 写进错误信息。

### 1.2 非目标

- **不做 ASR / 强制对齐**：字幕、`--select cer`、speaker-sim 仍走本地
  `qwen_asr` / `transformers`；与 dashscope 的现有约束一致。
- **不改变远程 backend 的既有约束**：`--takes` / `--select` / `--reference-voice`
  仍要求 `transformers`；`--subtitle` 仍需要本地 aligner 模型。这些检查在
  `say` 的通用逻辑里，`sglang` 不需要新代码。
- **不扩展没有 `--backend` 的命令**：`voice preview`、`design audition` 等仍走
  本地 `transformers`；本方案只影响已经接入 backend 的 `say` / `script compile`
  / `batch plan|run` / `serve` / `audiobook build` / `dub build`。
- **不做流式**：上游支持 `stream=true`、SSE、WebSocket，本阶段统一请求完整
  WAV；qtts 自己的分段流式（`codecs.StreamEncoder`）与后端流式是两件事。
- **不做 `/v1/audio/speech/batch`**：qtts 的 batch 是 CLI 层调度，每段一个
  `/v1/audio/speech`；上游 batch 端点留作后续优化。
- **不做 `/v1/audio/voices` 上传 / 删除 / 管理**：不把 qtts 音色库同步到
  server 持久存储；克隆仍走 data URL。
- **不支持 Qwen3-TTS 之外的 SGLang-Omni 模型**（Fish、CosyVoice、MOSS、dots 等）。
  只识别 Qwen3-TTS checkpoint 命名。
- **不管理 server 生命周期**：不负责启动、GPU 调度、权重下载、健康检查守护。
- **不做 mTLS / 自签名证书 / OAuth**：只支持可选静态 Bearer token。
- **不暴露 `speed` / `sample_rate` / `epsilon_cutoff`**：qtts 没有对应 CLI，
  保持 1.0 与模型原生 24 kHz。
- **不实现预计算 speaker embedding**（`references[0].speaker_embedding`）。

---

## 2. 上游事实核对

SGLang 主仓不支持 Qwen3-TTS；Qwen3-TTS 由 SGLang-Omni 提供。本 backend 只面向
`sglang-omni` 的 OpenAI 兼容 HTTP server，不 import `sglang` / `sglang_omni`
任何 Python 模块。

以下事实在 2026-12-01 通过 `gh api` 读取 `sgl-project/sglang-omni` 的
`main` 分支源码、文档与 PyPI 元数据核对。实现前若上游已发新版，应重新核对
`protocol.py` 与 `speech_service.py`。

| # | 事实 | 依据 |
|---|---|---|
| 1 | PyPI 最新版为 `sglang-omni==0.2.0`；安装示例为 `uv pip install --prerelease=allow "sglang-omni==0.2.0"` | PyPI JSON API |
| 2 | 启动命令为 `sgl-omni serve --model-path ... --config examples/configs/... --port 8000` | `docs/cookbook/qwen3_tts.md` |
| 3 | 五种 Qwen3-TTS checkpoint：0.6B/1.7B-CustomVoice、0.6B/1.7B-Base、1.7B-VoiceDesign | 同上 |
| 4 | `POST /v1/audio/speech` 为 OpenAI 兼容入口，非流式默认返回完整 WAV | `docs/basic_usage/tts.md` |
| 5 | 请求体字段见 `CreateSpeechRequest`：`model`、`input`、`voice`（默认 `default`）、`response_format`（默认 `wav`）、`sample_rate`、`speed`、`stream`、`stream_format`、`task_type`、`language`、`instructions`、`ref_audio`、`ref_text`、`references`、`x_vector_only_mode`、`max_new_tokens`、`temperature`、`top_p`、`top_k`、`repetition_penalty`、`seed` 等 | `sglang_omni/serve/protocol.py` |
| 6 | `task_type` 可选，取值 `Base` / `CustomVoice` / `VoiceDesign`；CustomVoice server 由 `validate_custom_voice_request` 校验它必须等于自身配置，Base / VoiceDesign 的错配由 `validate_qwen3_tts_model_task` 在模型侧以 `... checkpoint does not support ...` 拒绝 | `speech_service.py` |
| 7 | `references` 的 `audio_path` 支持 server 本地路径、`file://`、`data:` URL、HTTP(S) URL | `speech_service.py::load_media_reference_descriptor` |
| 8 | 参考音频上限 `MAX_REFERENCE_AUDIO_BYTES = 10 * 1024 * 1024`（解码后字节） | `sglang_omni/serve/speech_limits.py` |
| 9 | CustomVoice 官方音色：`Serena`、`Vivian`、`Uncle_Fu`、`Ryan`、`Aiden`、`Ono_Anna`、`Sohee`、`Eric`、`Dylan`；省略或 `default` 选择 `Vivian`；大小写不敏感；未知音色返回 400 | `docs/cookbook/qwen3_tts/reference.md`、`validate_custom_voice_request` |
| 10 | CustomVoice 拒绝 `ref_audio` / `ref_text` / `references` / `x_vector_only_mode` | 同上 |
| 11 | 0.6B CustomVoice 会把 `instructions` 传入 prompt，但官方明确不可靠；1.7B 才支持稳定风格控制 | `docs/cookbook/qwen3_tts/reference.md` |
| 12 | VoiceDesign 必须使用 1.7B checkpoint，必须非空 `instructions`，并省略 `voice` 与参考音频字段 | `docs/basic_usage/tts.md` |
| 13 | Qwen3-TTS 支持 10 种语言：Chinese、English、Japanese、Korean、German、French、Russian、Portuguese、Spanish、Italian | `protocol.py` 的 `SUPPORTED_TTS_LANGUAGES` |
| 14 | 采样默认值：temperature 0.9、top_p 1.0、top_k 50、repetition_penalty 1.05；`max_new_tokens` CustomVoice/VoiceDesign 默认 8192，Base 动态且上限 2048 | `docs/cookbook/qwen3_tts/reference.md` |
| 15 | 非流式响应带 `X-Finish-Reason: stop \| length \| unknown`；`length` 表示可能被截断 | 同上 |
| 16 | `GET /v1/audio/voices` 返回 `default` + 当前 checkpoint 音色；`GET /health` 健康时 200，否则 503；`GET /v1/models` 返回 served model 名 | `serve/openai_api.py` |
| 17 | 错误为 OpenAI 风格 `{"error": {"message", "type", "param", "code"}}` | `serve/speech_errors.py` |
| 18 | 未知请求字段**默认被静默忽略**，不会 400：`validate_supported_fields` 只在 pipeline config 声明了 `supported_speech_fields` 时拒绝（目前只有 fishaudio 声明），Qwen3-TTS 未声明；`CreateSpeechRequest` 的 Pydantic 配置是 `extra=ignore`。`do_sample` 之类字段只会被丢弃 | `speech_service.py::validate_supported_fields`、`protocol.py::CreateSpeechRequest` |
| 19 | 0.2.0 的 `/v1/audio/speech` 未挂 auth 依赖；API key 只用于 admin 路由 | `serve/openai_api.py` 的 `register_admin` |
| 20 | 请求里的 `model` 不参与能力路由；server 以启动时的 checkpoint 为准（源码未与 served model 比对）。但错误的 `task_type` 仍会在模型侧被拒（见第 6 条） | `build_generate_request`、`validate_qwen3_tts_model_task` |
| 21 | 非流式响应也带 `X-Sample-Rate`（不只是流式）；可与 WAV header 的采样率交叉校验 | `serve/openai_api.py` |
| 22 | `/v1/models` 返回 `--model-name` 或 pipeline 配置名，**不保证**等于 HF repo id | `app.state.model_name`、`serve/openai_api.py` |

> 第 20 条的含义：`model` 字段主要用于日志与网关观测，不能靠它切换模式。
> qtts 仍应发送正确的 id，但能力判断必须发生在客户端。
>
> 第 18 条的含义：qtts 的采样字段白名单是**客户端防御**，不是依赖 server 400；
> 实现和测试都不能假设未知字段会报错。

参考来源：

- <https://github.com/sgl-project/sglang-omni/blob/main/docs/basic_usage/tts.md>
- <https://github.com/sgl-project/sglang-omni/blob/main/docs/cookbook/qwen3_tts.md>
- <https://github.com/sgl-project/sglang-omni/blob/main/docs/cookbook/qwen3_tts/reference.md>
- <https://github.com/sgl-project/sglang-omni/blob/main/sglang_omni/serve/protocol.py>
- <https://github.com/sgl-project/sglang-omni/blob/main/sglang_omni/serve/speech_service.py>
- <https://pypi.org/project/sglang-omni/>

---

## 3. 配置与身份

### 3.1 环境变量

| 变量 | 默认 | 校验 / 语义 |
|---|---|---|
| `SGLANG_BASE_URL` | `http://localhost:8000` | 必须带 `http://` 或 `https://`；去掉尾部 `/`；拒绝 query / fragment；**拒绝 userinfo（`@`）**；允许路径前缀（反向代理场景） |
| `SGLANG_API_KEY` | 未设置 | 设置后每个请求带 `Authorization: Bearer <key>`；拒绝 `\r` / `\n`；不进入 identity / recipe / 日志 / 错误信息 |
| `SGLANG_TIMEOUT` | `600` 秒 | 有限正浮点数（拒绝 `0`、负数、`inf`、`nan`、非数字）；语义是**单次阻塞 socket 操作**的超时，不是整个请求的 deadline。非法值 → `UsageError`（exit 2），details 带变量名 |

实现约定：

- 环境变量只在 `_sglang_spec()` 中读取一次，解析后的 `base_url` / `timeout` /
  `api_key` 通过 `create` 闭包传给 `SglangBackend`；`__init__` 不再读
  `os.environ`。这样 identity、超时与请求目标来自同一份快照，进程运行中环境
  变量变化不会造成“cache key 指向 A server、请求发到 B server”。（审核 nit 13）
- 不读取 `OPENAI_BASE_URL` / `OPENAI_API_KEY`，避免与用户已有 OpenAI 配置串味。
- 端点拼接：`{base_url}/v1/audio/speech`。`base_url` 约定为 server 根地址；
  若用户写成 `.../v1`，会得到 `.../v1/v1/audio/speech`，由 404 → exit 3 的
  错误信息提示检查 `SGLANG_BASE_URL`。
- Base URL 规范化：

  ```python
  def normalize_base_url(raw: str | None) -> str:
      value = DEFAULT_BASE_URL if raw is None else raw.strip()
      if not value:
          raise UsageError("SGLANG_BASE_URL must not be empty")
      parsed = urllib.parse.urlsplit(value)
      if parsed.scheme.lower() not in ("http", "https"):
          raise UsageError(...)                       # exit 2
      if not parsed.netloc:
          raise UsageError(...)                       # exit 2
      if "@" in parsed.netloc:                        # B4：拒绝 userinfo
          raise UsageError(
              "SGLANG_BASE_URL must not contain userinfo; use SGLANG_API_KEY instead",
              details={"variable": "SGLANG_BASE_URL"},
          )
      if parsed.query or parsed.fragment:
          raise UsageError(...)                       # exit 2
      scheme = parsed.scheme.lower()
      netloc = parsed.netloc.lower()
      path = parsed.path.rstrip("/")
      return urllib.parse.urlunsplit((scheme, netloc, path, "", ""))
  ```

  这样 `HTTP://LOCALHOST:8000/` 与 `http://localhost:8000` 落到同一个 identity。
- **不要在 identity 中静默 strip userinfo 后继续使用**：用户会误以为 basic auth
  生效，而实际请求不会带这段凭证；密码还会进入 voice identity、cache key、
  batch job_key、recipe 与 `--json`。因此直接 exit 2，指向 `SGLANG_API_KEY`。
- `SGLANG_API_KEY` 含 `\r` / `\n` 时同样在 spec 构造阶段 exit 2：`urllib` 的
  header 校验会抛 `ValueError`，若不提前拦截，可能以 traceback 形式泄漏。
  空字符串按“未设置”处理（不加 Authorization），与 dashscope 一致。
- `SGLANG_TIMEOUT` 校验用 `value = float(raw); math.isfinite(value) and value > 0`；
  `float("nan") > 0` 为假、`float("inf") > 0` 为真，都必须显式排除。
- 不提供 `SGLANG_INSECURE` / 关闭证书校验的开关；自签名 HTTPS 由用户通过
  `SSL_CERT_FILE` 解决。
- `urllib` 会自动读取 `http_proxy` / `https_proxy`；文档中注明。

### 3.2 `--backend-model` 语义与默认值

- 对 `sglang`，`--backend-model` 是 **server 启动时的 Qwen3-TTS checkpoint id**，
  同时决定：
  - `ModelInfo.kind`（builtin / clone / design）
  - capabilities 的 `modes` / `instruct_modes`
  - `supports_instruct`（0.6B CustomVoice 为 false）
  - 请求体里的 `model` 与 `task_type`
- 优先级：`--backend-model` > 配置文件 `backend_model` > 默认值。
- 默认值：`Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice`（与上游文档的启动示例一致）。
- `--model` 对 `sglang` 非法；沿用 `_check_model_flags()` 的通用分支：
  `--model selects a local model; use --backend-model for backend 'sglang'`（exit 2）。
- 不新增 `SGLANG_MODEL` 环境变量：checkpoint 决定 capabilities，必须显式、
  可审计地出现在命令 / batch plan 中。若后续发现批量部署不便，再评估。
  （见第 11 节开放问题。）

### 3.3 backend identity

```python
def backend_identity(base_url: str, model_id: str) -> str:
    return f"sglang:{base_url}:{model_id}"
```

示例：

```text
sglang:http://localhost:8000:Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice
sglang:https://gw.example.com/sglang:Qwen/Qwen3-TTS-12Hz-1.7B-Base
sglang:http://10.0.0.5:8000:Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign
```

约定：

- identity 是 **不透明字符串**，不要解析；`:` 与 `/` 同时出现是可接受的。
- 必须同时区分 URL 与模型：同模型不同 server、同 server 不同模型都必须不同。
- 不含 API key、超时、代理、`response_format`（固定 wav）。
- 进入 `VoiceResolution.identity["backend"]` → `cache_key()`；batch 的
  `job_key` 也包含 `backend_identity`。因此换 server / 换 checkpoint 会自动
  失效缓存，不会读到上一台机器的音频。
- 同一 URL 重新部署了不同权重但模型 id 不变时，identity 不变；这是已知风险，
  见第 11 节。

### 3.4 密钥与日志

- API key 只存在 `urllib` 请求头里；不写 recipe、不写 batch plan、不写
  `--json` payload、不进异常 message。
- `SGLANG_BASE_URL` 在规范化阶段就拒绝 userinfo，因此 `backend_identity`
  及其进入的所有下游产物天然不含 URL 密码；不要依赖“输出时再脱敏”。
- 错误信息可以包含 base URL 与 model id，但不能包含 request body（克隆请求
  的 body 里有参考音频 base64）。
- 测试需覆盖：设置 `SGLANG_API_KEY` 后，`--json` / recipe / batch plan /
  错误 message 均不包含 key；`SGLANG_BASE_URL=http://u:p@host:8000` 直接
  exit 2，且 `p` 不出现在任何输出。
- `User-Agent: qtts/<qtts_version>`，便于 server 侧观测。

---

## 4. 模型解析

### 4.1 checkpoint 命名识别

只接受 Qwen3-TTS 命名，大小写不敏感，允许 `_` 与 `-` 混用，允许带目录前缀
（取 basename）：

```text
(?i)^(?:.*/)?Qwen3[-_]TTS[-_].+[-_](0\.6B|1\.7B)[-_](CustomVoice|Base|VoiceDesign)$
```

等价地，以下都合法：

```text
Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice
Qwen3-TTS-12Hz-1.7B-Base
/models/Qwen3-TTS-12Hz-0.6B-Base
qwen3_tts_12hz_1.7b_customvoice
```

不接受：

```text
Qwen3-TTS-Base                 # 缺 size，无法判断 supports_instruct
Qwen3-TTS-12Hz-1.7B            # 缺 variant
Qwen3-ASR-0.6B                 # 非 TTS
```

无法识别时抛 `UsageError`（exit 2），message 给出合法模板：

```text
--backend-model must name a Qwen3-TTS checkpoint:
Qwen3-TTS-12Hz-{0.6B|1.7B}-{CustomVoice|Base}
Qwen3-TTS-12Hz-1.7B-VoiceDesign
```

理由：这是 `--backend-model` 的取值形状错误，发生在任何 load / 网络之前，
用 exit 2 比 exit 3（模型运行失败）更准确。

### 4.2 推断结果

| checkpoint 后缀 | `tts_model_type` | `kind` | mode | `size` | `supports_instruct` |
|---|---|---|---|---|---|
| `0.6B-CustomVoice` | `custom_voice` | `builtin` | builtin | `0b6` | false |
| `1.7B-CustomVoice` | `custom_voice` | `builtin` | builtin | `1b7` | true |
| `0.6B-Base` | `base` | `clone` | clone | `0b6` | false |
| `1.7B-Base` | `base` | `clone` | clone | `1b7` | false |
| `1.7B-VoiceDesign` | `voice_design` | `design` | design | `1b7` | true |

说明：

- 上游没有发布 `0.6B-VoiceDesign`。命名解析命中 `size=0b6 && variant=VoiceDesign`
  时直接 `UsageError`（exit 2），不要伪装成可用，也不要等 server 报错。
- 0.6B CustomVoice 在上游仍会接收 `instructions`，但官方明确不可靠。qtts 与本地
  catalog 的策略一致：`supports_instruct=False`，`--instruct` 在 preflight
  阶段以 exit 4 拒绝，不把不可靠的行为暴露给用户。
- VoiceDesign 的 `instructions` 就是音色描述；`build_plan` 已把
  `design:<description>` 填进 `plan.instruct`，后端直接转发。
- Base 的 `supports_instruct=False`，clone 模式也不会收到 instruct
  （`build_plan` 对 clone 显式置 `None`）。

### 4.3 synthetic `ModelInfo`

```python
ModelInfo(
    path=Path(f"<sglang:{base_url}:{model_id}>"),
    name=model_id,                       # 完整 id，dry-run 直接展示
    model_type="qwen3_tts",
    tts_model_type=parsed.tts_model_type,  # custom_voice / base / voice_design
    kind=parsed.kind,                      # builtin / clone / design
    size=parsed.size,                      # 1b7 / 0b6
    speakers=list(CUSTOMVOICE_SPEAKERS) if parsed.kind == "builtin" else [],
    languages=list(SGLANG_LANGUAGES),      # 10 种
    supports_instruct=parsed.supports_instruct,
    tokenizer_type=None,
    revision=None,
    fingerprint=f"sglang:{model_id}",
)
```

- `path` 带 URL 与 model：`say` 的 engine slot key 使用
  `f"{spec.name}:{voice.model.path}|{cfg.device}"`，必须让两台 server / 两个
  checkpoint 落在不同 slot。
- **`path` 是不透明槽位键，不要解析，也不要断言其字符串形态。** POSIX
  `Path` 会把 `<sglang:http://...>` 中的 `//` 折叠成 `/`，`str(path)` 不等于
  原始 f-string。唯一性不受影响（同一 URL 规范化后一致），但测试只能比较两个
  `path` 是否相等 / 不等，不能断言包含 `http://`。（审核 nit 7）
- `path` 是合成路径，不存在于磁盘；`codec_rate()` 读
  `<path>/speech_tokenizer/config.json` 失败后回落到 12.5，符合 Qwen3-TTS 的
  12 Hz codec。
- `fingerprint` 只含 model id，不含 base_url：同一 checkpoint 在两台 server 上
  `plan.to_dict()` / recipe 的 `model.fingerprint` 相同。缓存与 job 隔离由
  `VoiceResolution.identity["backend"]`（含 base_url）负责，二者不要混用。
  （审核 nit 8）
- `speakers` 只给 CustomVoice，避免 Base/Design 出现无意义的 `require_speaker`。
- `languages` 不包含 `Auto`：`language_supported()` 对 `auto` 直接返回 true；
  per-segment 语言在 `build_plan` 里已解析成具体语言。

### 4.4 默认值与错误

- 未传 `--backend-model` / 配置：用 `DEFAULT_MODEL_ID`（1.7B CustomVoice）。
- 显式传 `--backend-model ""`：沿用 `_check_model_flags()` 的 exit 2。
- 无法解析：exit 2，见 4.1。
- 用户把 Base/Design server 当成默认 CustomVoice 用：`builtin:` 与
  `voice:` / `design:` 的 modes 检查会在 preflight 失败（exit 4）。
- 本版在 §9.2 顺带增强通用 `CapabilityError`：details 增加
  `identity` 与 `model_kind`，message 保持简洁。这样用户能看到“当前推断的是
  哪个 server / checkpoint”，再结合 `--backend-model` 排查，而不是只看到
  `backend sglang does not support voice: voices`。
- 对 `finetune` 音色，错误信息由 §9.2 单独给出（不是通用 mode 错误），明确
  说明它绑定本地 checkpoint、远程 backend 应改用 `builtin:<speaker>`。

---

## 5. capabilities

### 5.1 按 checkpoint 生成，而不是模块常量

```python
def capabilities_for(model: ModelInfo) -> BackendCapabilities:
    kind = model.kind                       # builtin / clone / design
    instruct = (
        frozenset({"builtin"}) if kind == "builtin" and model.supports_instruct
        else frozenset({"design"}) if kind == "design"
        else frozenset()
    )
    return BackendCapabilities(
        modes=frozenset({kind}),            # 单 checkpoint，单模式
        instruct_modes=instruct,
        sampling=frozenset(
            {"temperature", "top_p", "top_k", "repetition_penalty", "max_new_tokens"}
        ),
        languages=SGLANG_LANGUAGES,
        remote=True,
        notes=(
            "one checkpoint per server",
            "non-streaming WAV",
            "requires sglang-omni 0.2.0",
            "reference audio <= 10 MiB",
        ),
    )
```

| checkpoint | `modes` | `instruct_modes` | `sampling` |
|---|---|---|---|
| 1.7B-CustomVoice | `{builtin}` | `{builtin}` | 5 项 |
| 0.6B-CustomVoice | `{builtin}` | `{}` | 5 项 |
| *-Base | `{clone}` | `{}` | 5 项 |
| 1.7B-VoiceDesign | `{design}` | `{design}` | 5 项 |

关键点：

- `modes` 必须是单元素集合。若声明三模式并集，`preflight_voice_ref()` 会放行
  当前 server 根本不支持的 ref，随后 `select()` 才以 ModelError（exit 3）失败，
  错误码和语义都不对。
- `sampling` 列的是 **qtts 愿意转发的白名单**，不是上游字段全集：
  `CreateSpeechRequest` 还接受 `epsilon_cutoff`、`speed`、`sample_rate` 等，
  但 §1.2 明确不暴露。`do_sample` 不在白名单；上游 Qwen3-TTS 目前会静默忽略
  未知字段（§2 #18），但 qtts 不能依赖这一行为，`_validate_sampling_capabilities()`
  仍在转发前过滤。
- `languages` 是 10 种文档语言；`Cantonese` / `Beijing Dialect` 等本地 catalog
  可能存在的方言不在上游文档列表中，`--language` 会以 exit 4 拒绝。
- `remote=True`：dry-run 显示 `device="remote"`、`dtype=None`、内存估算
  `{"remote": true, "estimated_peak_gb": null}`；`serve` 允许远程并发。

### 5.2 speaker 策略：`strict_speakers=False`

`BackendSpec.strict_speakers=False` → `speaker_policy()` 返回
`canonical_or_passthrough`：

- 已知 9 个官方音色（+ `default`）大小写不敏感地 canonicalize：
  `builtin:vivian` → `Vivian`。
- 未知音色原样透传，并产生 warning：
  `backend voice 'X' is not in the known list; passing it through`。
- server 是最终权威：未知音色由上游返回 400，qtts 映射为 exit 4，message
  带 server 的 `Supported voices: ...` 列表。

为什么不用 strict：

1. 上游 server 可以部署微调后的 CustomVoice checkpoint，音色表与官方 9 个不同；
   客户端硬编码列表会误杀。
2. 与 `dashscope` 的远程策略一致：远程服务的音色集合可能变化，本地列表只用于
   canonicalize 与提示。
3. 代价是拼写错误从“本地 exit 4”变成“一次网络请求后 exit 4”。对于 batch，
   这会浪费一次请求；但 server 是唯一权威，且错误信息更完整。

`default` 处理：把 `default` 放进已知列表，避免 `builtin:default` 产生误导性
warning。上游把 `default` 映射为 `Vivian`。

### 5.3 `require_clone_prompt=False`

与 `vllm-omni` 同理：sglang 克隆只需要 `ref.wav` + 可选 `ref_text`，不需要
qtts 冻结的 `prompt.safetensors`。因此：

- `voice add` 未执行 `--materialize-clone` 的音色也能用；
- `resolve_voice()` 不会因为缺 `prompt.safetensors` 提前 exit 4；
- 缓存正确性由 §9.3 的共享改动保证：`prompt_sha256 is None` 时，
  `VoiceResolution.identity` 会加入 `ref_audio_sha256`。替换 `ref.wav` 后
  `cache_key` 与 batch `job_key` 都会变化，不会静默复用旧音频。
- 该改动会一次性失效 vllm-omni 的旧缓存（其 `prompt_sha256` 通常也是
  `None`），但语义是正确的；transformers / dashscope 有
  `prompt.safetensors`，identity 不变。

---

## 6. 请求映射

### 6.1 公共字段

所有模式共享：

```json
{
  "model": "<effective model id>",
  "input": "<segment text>",
  "task_type": "CustomVoice | Base | VoiceDesign",
  "language": "<Chinese|English|...>",
  "response_format": "wav",
  "stream": false,
  "seed": 1234,
  "temperature": 0.9,
  "top_p": 1.0,
  "top_k": 50,
  "repetition_penalty": 1.05,
  "max_new_tokens": 2048
}
```

- `task_type` 永远显式发送，且与推断 mode 一致。CustomVoice server 会校验它
  必须等于自身配置；Base / VoiceDesign 的错配由模型侧的
  `validate_qwen3_tts_model_task` 拒绝（§2 #6）。客户端 capabilities 仍是
  第一道防线。
- `language` 用 qtts 的 canonical 名称（`Chinese` / `English` / ...）；上游
  大小写不敏感。
- `response_format="wav"`、`stream=false`：强制非流式、完整 WAV。
- 不发送 `speed`、`sample_rate`：保持上游默认 1.0 与原生 24 kHz。
- 采样字段来自 `sampling` dict 的白名单拷贝；绝不 `**sampling` 全量转发。
- `max_new_tokens` 来自 qtts 的 `DEFAULT_MAX_NEW_TOKENS=2048`，不是上游
  CustomVoice 的 8192。qtts 的分段预算按 2048 切分，因此这是有意为之；
  用户要更慢/更长的语音时用 `--max-new-tokens` 显式提高。

### 6.2 builtin（CustomVoice）

```json
{
  "model": "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
  "input": "你好，世界。",
  "task_type": "CustomVoice",
  "voice": "Vivian",
  "instructions": "用温柔、鼓励的语气",
  "language": "Chinese",
  "response_format": "wav",
  "stream": false,
  "seed": 1234,
  "temperature": 0.9,
  "top_p": 1.0,
  "top_k": 50,
  "repetition_penalty": 1.05,
  "max_new_tokens": 2048
}
```

规则：

- `speaker` 为空 → `InputError`（exit 4）。
- `instructions` 仅在非空时发送；0.6B 在能力层已拒绝 instruct。
- 不发送 `references` / `ref_audio` / `ref_text` / `x_vector_only_mode`：
  CustomVoice 会 400。

### 6.3 clone（Base）

ICL（有 `ref_text`，`voice.icl=True`）：

```json
{
  "model": "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
  "input": "要合成的文本。",
  "task_type": "Base",
  "language": "Chinese",
  "response_format": "wav",
  "stream": false,
  "seed": 1234,
  "temperature": 0.9,
  "top_p": 1.0,
  "top_k": 50,
  "repetition_penalty": 1.05,
  "max_new_tokens": 2048,
  "references": [
    {
      "audio_path": "data:audio/wav;base64,UklGRiQAAABXQVZF...",
      "text": "参考音频的逐字文本"
    }
  ]
}
```

x-vector（无 `ref_text`，`voice.icl=False`）：

```json
{
  "...": "同上",
  "references": [
    {"audio_path": "data:audio/wav;base64,UklGRiQAAABXQVZF..."}
  ],
  "x_vector_only_mode": true
}
```

规则：

- `x_vector_only_mode` 只在 xvec 模式下发送 `true`；ICL 模式**不发送该键**
  （不是显式 `false`）。上游的 `has_param()` 对“键是否存在”敏感，测试必须
  断言 `"x_vector_only_mode" not in body`，精确锁定 JSON 形状。（审核 nit 14）
- 不发送 `instructions`：Base 不使用，且部分模型会拒绝 instructions 与
  reference transcript 同时出现。
- 不发送 `voice`：上游默认 `default`；避免误选 server 上已上传的同名音色。
- 参考音频路径解析复用 `vllm_omni._ref_audio_path()` 的安全逻辑（见 6.6）。

### 6.4 design（VoiceDesign）

```json
{
  "model": "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
  "input": "你好，世界。",
  "task_type": "VoiceDesign",
  "instructions": "A warm, natural young adult voice.",
  "language": "English",
  "response_format": "wav",
  "stream": false,
  "seed": 1234,
  "temperature": 0.9,
  "top_p": 1.0,
  "top_k": 50,
  "repetition_penalty": 1.05,
  "max_new_tokens": 2048
}
```

规则：

- 必须省略 `voice` 与全部参考音频字段（上游文档明确要求）。
- `instructions` 为空 → `CapabilityError`（exit 4）；`build_plan` 已保证
  `design:<description>` 与已存 design 音色的 description 非空。
- **已保存的 design 音色可用**：`voice add --kind design` 后的 `voice:<name>`
  通过 §9.2 的 store-aware preflight；`resolve_voice()` 的 design 分支读取
  `voice.json` 的 description，返回远程 VoiceDesign 模型，请求体与
  `design:<description>` 完全等价。voice 名仍进入 identity，缓存可复用。
- `voice:<finetune>` 在远程 sglang 上会被 §9.2 明确拒绝（exit 4），而不是
  落到 `select()` 报 exit 3；错误信息提示改用 `builtin:<speaker>` 引用 server
  上的 checkpoint。

### 6.5 sampling / seed 映射

| qtts 来源 | 请求字段 | 说明 |
|---|---|---|
| `plan.sampling["temperature"]` | `temperature` | 默认 0.9 |
| `plan.sampling["top_p"]` | `top_p` | 默认 1.0 |
| `plan.sampling["top_k"]` | `top_k` | 默认 50 |
| `plan.sampling["repetition_penalty"]` | `repetition_penalty` | 默认 1.05 |
| `plan.sampling["max_new_tokens"]` | `max_new_tokens` | 默认 2048 |
| `seed` 参数 | `seed` | qtts 0..2^31-1 |
| `plan.sampling["do_sample"]` | **丢弃** | 不在 qtts 白名单；上游 Qwen3-TTS 目前静默忽略未知字段，未来可能收紧 |

实现时显式白名单：

```python
_FORWARD_SAMPLING = ("temperature", "top_p", "top_k",
                     "repetition_penalty", "max_new_tokens")
```

`seed` 上游不保证逐字节可复现（官方文档明确说明），qtts 的缓存仍按 seed 区分。

### 6.6 克隆参考音频传输

**默认方案：base64 data URL**

```python
data_url = f"data:{media_type};base64,{base64.b64encode(path.read_bytes()).decode('ascii')}"
```

- **只用 `references[0].audio_path`，不要混用 `references[0].data` /
  `media_type`。** `audio_path`（以及 `ref_audio` / `audio`）走
  `load_media_reference_descriptor()`，用 `urlparse` 识别 `data:` scheme；
  而 `data` + `media_type` 走 `SpeechReferenceMediaIO.load_base64`，是另一条
  路径。v0 统一用 `audio_path`，避免实现者写出两种形态。（审核 nit 4）
- 上限：解码后 10 MiB（`MAX_REFERENCE_AUDIO_BYTES`）。base64 膨胀约 4/3，
  JSON body 约 13.3 MiB；实现必须在 preflight 用
  `path.stat().st_size` 早失败（exit 4），不要等 server 400。
- `media_type`：qtts 的 `ref.wav` 通常就是 WAV。用 `soundfile.info(path).format`
  做 best-effort 映射（WAV→`audio/wav`、FLAC→`audio/flac`、OGG→`audio/ogg`、
  `MP3` 或 `MPEG`→`audio/mpeg`），失败回落到 `audio/wav`。注意 qtts 的
  `copy_ref_audio()` 总是把文件命名为 `ref.wav`，扩展名不可靠；`soundfile`
  对 MP3 报告的 format 可能是 `MPEG` 而非 `MP3`。（审核 nit 16）
- 内存：10 MiB 文件 → 约 13.3 MiB base64 字符串，再加 JSON 编码峰值；单次
  可接受。`prompt_cache` 按 voice identity 缓存 `prompt_items`，但它的作用域
  是**单次 `say.run`**：同一段文本的多句、同一 plan 内的多段只编码一次；
  跨 batch item / 跨 audiobook 段落 / 跨 `say` 调用不会复用。若需要跨 item
  复用，需把缓存提升到 batch/serve 层，v0 不做。（审核 nit 19）
- 安全：读取前做与 vllm-omni 相同的目录逃逸检查：

  ```python
  base = store.dir_for(name).resolve()
  candidate = (base / ref).resolve()
  if candidate != base and base not in candidate.parents: reject
  if not candidate.is_file(): reject
  ```

**备选方案（不在 v0 实现，记录取舍）**

| 方案 | 优点 | 缺点 |
|---|---|---|
| `POST /v1/audio/voices` 上传一次，按名引用 | 后续请求小；server 持久化 | 需要 consent 字段、命名映射、清理策略；有状态；跨 server 需同步 |
| server 本地路径 / `file://` | 零拷贝 | 只有 qtts 与 server 共享文件系统时可用；`file://` 需 server 启动 `--allowed-local-media-path`；跨机不可用 |
| HTTP(S) URL | 请求小，可复用 CDN | 需要额外托管；server 需配置 `--allowed-media-domain`；有隐私/生命周期问题 |
| 预计算 `speaker_embedding` | 最小请求体，无需传音频 | 需要在客户端跑 `qwen-tts` 生成 1024/2048 维向量；与 qtts 现有 safetensors 不兼容；超出本阶段范围 |

v0 选择 data URL 的理由：无状态、跨机可用、不要求 server 额外启动参数、
与 qtts 现有 voice store 解耦。大参考音频的部署问题写入文档与错误提示。

### 6.7 WAV 解码与采样率

```python
import io, soundfile, numpy as np

data, sr = soundfile.read(io.BytesIO(payload), dtype="float32", always_2d=True)
```

- 空 body / 非音频 / `soundfile` 解码失败 → `ModelError`（exit 3）。
- `array.shape[0] == 0` → 空音频 → `ModelError`。
- 多声道取均值转 mono；`np.isfinite` 检查。
- `sr` 必须是正整数；否则 `ModelError`。
- 采样率以 WAV header 为准。`X-Sample-Rate` **在非流式响应里也存在**（§2 #21），
  作为 cross-check：两者不一致时记 `logger.debug`，不改变以 WAV 为准的行为。
  （审核 nit 15）
- 非流式响应没有逐段采样率变化问题；`say` 仍会检查多段之间 `sr` 一致。

---

## 7. HTTP 层

### 7.1 urllib 实现

不新增依赖。单个 POST，不需要连接池 / 重试 / 流式，`urllib.request` 足够：

```python
request = urllib.request.Request(
    f"{base_url}/v1/audio/speech",
    data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
    headers={
        "Content-Type": "application/json",
        "Accept": "audio/wav",
        "User-Agent": f"qtts/{__version__}",
        **({"Authorization": f"Bearer {api_key}"} if api_key else {}),
    },
    method="POST",
)
with _urlopen(request, timeout) as response:
    payload = response.read(MAX_RESPONSE_BYTES + 1)
    if len(payload) > MAX_RESPONSE_BYTES:
        raise ModelError("sglang response exceeds MAX_RESPONSE_BYTES")
    finish_reason = response.headers.get("X-Finish-Reason")
    request_id = response.headers.get("X-Request-Id")
    header_sr = response.headers.get("X-Sample-Rate")
```

- 模块级 `_urlopen(request, timeout)` 是测试 seam；测试用 monkeypatch 替换，
  不需要起本地 HTTP server。
- `json.dumps(..., ensure_ascii=False)` 让中文文本按 UTF-8 传输，减小 body；
  `Content-Type: application/json` 不带 charset，上游按 UTF-8 解析（JSON 默认）。
- 不发送 `Content-Encoding`；urllib 不做压缩。
- 响应读取必须有上限：`MAX_RESPONSE_BYTES = 512 * 1024 * 1024`。用
  `payload = response.read(MAX_RESPONSE_BYTES + 1)`，超过上限直接
  `ModelError`（exit 3），避免错误或恶意 server 让客户端无限占内存。
  （审核 nit 9）
- `X-Finish-Reason` / `X-Request-Id` / `X-Sample-Rate` 从 `response.headers`
  读取；缺失时为 `None`，不视为错误。

### 7.2 超时

- `SGLANG_TIMEOUT` 默认 600 秒。**语义是 `urllib.request.urlopen(timeout=...)`
  的单次阻塞 socket 操作超时，不是整个请求的总 deadline**；慢速 trickle 的
  server 可以让总耗时超过 600 秒。v0 接受 per-operation 语义；若需要硬总时限，
  在 `read()` 外层用 `time.monotonic()` 检查。（审核 nit 5）
- 长文本（2048 tokens ≈ 164 秒音频）在 GPU 上通常远快于实时，但仍可能因排队
  超过 60 秒；600 秒与上游 Python 示例一致。
- 超时映射为 `ModelError`（exit 3），message 提示：
  `sglang request timed out after {timeout}s; raise SGLANG_TIMEOUT or shorten the segment`。
- 不做自动重试；batch 的 `--retry` 负责重试语义。

### 7.3 HTTP / 网络 / JSON 错误映射

| 条件 | 异常 | exit | 说明 |
|---|---|---|---|
| `--offline` | `UsageError` | 2 | preflight 拒绝，与 dashscope 一致 |
| `SGLANG_BASE_URL` / `SGLANG_TIMEOUT` 非法 | `UsageError` | 2 | 配置形状错误 |
| `--backend-model` 无法识别 | `UsageError` | 2 | 见 4.1 |
| mode / instruct / language 不被当前 checkpoint 支持 | `CapabilityError` | 4 | 网络前 |
| 参考音频缺失 / 逃逸 / >10 MiB / ICL 缺 ref_text | `InputError` | 4 | 网络前 |
| HTTP 400 / 422（`BadRequestError`） | `InputError` | 4 | 带 server message/type/param |
| HTTP 401 / 403 | `ModelError` | 3 | 凭证/网关配置；提示 `SGLANG_API_KEY` |
| HTTP 404 | `ModelError` | 3 | 端点不存在；提示检查 `SGLANG_BASE_URL` |
| HTTP 407 | `ModelError` | 3 | 代理认证；提示检查代理凭证 / `https_proxy` |
| HTTP 408 / 429 / 5xx | `ModelError` | 3 | 超时 / 限流 / server 故障 |
| HTTP 413 | `InputError` | 4 | 请求体过大；提示“减小参考音频 / 提高反向代理 `client_max_body_size`” |
| 其他 4xx | `InputError` | 4 | 保守按请求错误处理 |
| `URLError` / `socket.timeout` / `TimeoutError` | `ModelError` | 3 | 不可达；提示 `curl {base}/health` |
| 200 但 body 为空 / 非 WAV / 解码失败 | `ModelError` | 3 | 非法音频 |
| WAV 采样率非法 / 样本非有限 | `ModelError` | 3 | 非法音频 |

错误信封解析：

```python
{
  "error": {
    "message": "Unknown voice 'X'. Supported voices: ...",
    "type": "BadRequestError",
    "param": "voice",
    "code": 400
  }
}
```

- 优先使用 `error.message`；`details` 带
  `{"backend": "sglang", "status": 400, "server_type": ..., "param": ..., "code": ...}`。
- 非 JSON 错误 body：取前 500 字符，去掉换行；不转储整个 body。
- 错误 message 不包含请求 body（含参考音频 base64）。
- `HTTPError` 必须 `read()` 并 `close()`，避免连接泄漏。

### 7.4 `info` dict

`generate()` 返回 `(audio, sr, info)`，`info` 至少包含：

```python
{
    "generate_ms": round(elapsed_ms, 1),
    "sample_rate": sr,
    "duration_s": round(len(audio) / float(sr), 3),
    "mode": mode,
    "language": language,
    "backend": "sglang",
    "request_id": request_id,        # X-Request-Id，可能为 None
    "finish_reason": finish_reason,  # stop / length / unknown / None
    "header_sample_rate": header_sr, # X-Sample-Rate，可能为 None；仅用于 cross-check
}
```

- `say` 当前只把 `generate_ms` / `sampling_forwarded` 写入 `--json`；其余字段
  留给 debug 日志与未来的 truncation 警告。
- `header_sample_rate` 与 `sample_rate` 不一致时只记 debug，不覆盖解码结果。
- `finish_reason == "length"` 的音频仍可用，但可能被截断。v0 只记
  `logger.debug`，不改 `say` 的输出契约（见第 11 节）。

---

## 8. preflight / dry-run / configured / health

### 8.1 `preflight(plan, cfg, args)`

必须是 metadata-only + 本地文件检查，绝不发网络请求：

1. `cfg.offline` → `UsageError("sglang backend cannot be used with --offline")`。
2. 不重新读取 `SGLANG_BASE_URL` / `SGLANG_TIMEOUT`：它们在 `_sglang_spec()`
   中已校验并快照，backend 使用的也是同一份值（§3.1、审核 nit 13）。因此
   spec 构造后环境变量变化不会改变行为，也就不存在“preflight 重验”的需要。
   若未来改为不捕获，则必须在这里重验并以 exit 2 失败。
3. 遍历 `plan.voice` 与所有 `seg.voice`（去重）：
   - `mode` 必须等于当前 checkpoint 的 mode；理论上 registry 已拦截，这里防御性
     再查一次。
   - `mode == "clone"`：解析 ref 路径、做逃逸检查、存在性检查、10 MiB 上限；
     `icl` 时 `ref_text` 必须非空。
   - `mode == "builtin"`：`speaker` 必须非空。
   - `mode == "design"`：`instruct` / `description` 必须非空。
4. 不检查 `SGLANG_API_KEY`：它是可选的；401 在请求时映射为 exit 3。
5. 不探测 `/health`。

### 8.2 `--dry-run`

- 调用链：`resolve_backend()` → `preflight_voice_ref()` → `build_plan()` →
  `run_preflight()` → 构造 dry-run payload。全程不 import `torch` /
  `qwen_tts` / `requests` / `httpx`，不打开 socket。
- `preflight_voice_ref()` 在 `voice:<name>` 上会读取本地 `voice.json`
  （§9.2）；这是本地文件读取，不是网络请求，也不写文件，不违反 dry-run 契约。
- dry-run payload 的 `backend` 字段：

  ```json
  {
    "name": "sglang",
    "model": "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
    "remote": true,
    "identity": "sglang:http://localhost:8000:Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
    "configured": true
  }
  ```

- `dependencies.tts` 为 `null`：客户端只用标准库，没有可选运行时。这与
  dashscope（`dashscope` SDK）和 vllm-omni（`vllm_omni`）不同，需在 README 说明。
- `device="remote"`、`dtype=null`、`memory_estimate` 走既有远程分支。
- 子进程测试必须验证：dry-run 退出 0，且
  `{"requests","httpx","torch","qwen_tts","vllm_omni"} & set(sys.modules) == set()`。

### 8.3 `configured()`

```python
def configured() -> bool:
    return True
```

语义：**客户端配置完整**，不是“server 可达”。

- `SGLANG_BASE_URL` 有默认值，`SGLANG_API_KEY` 可选，因此不存在“缺凭证”状态。
- 非法 base URL / timeout 在 spec 构造时已 exit 2，不会走到 `configured()`。
- 与 dashscope 的差异：dashscope 用 `bool(DASHSCOPE_API_KEY)` 表示“有凭证”；
  sglang 没有必需凭证，所以恒为 true。
- `serve` / `batch run` 的 `configured` 门禁因此不会误伤本地默认端点。
- 若用户指向一个未启动的 server，第一次 POST 以 URLError → exit 3 报错；
  这是可接受的，因为 metadata-only 阶段无法知道 server 是否在跑。

### 8.4 是否探测 `/health`

**建议：v0 不自动探测。** 理由：

1. `resolve_backend` / `--dry-run` 有硬性的“零网络”契约；`/health` 不能进
   这两个阶段。
2. `load()` 探测会让每次 `say` 多一次 RTT，并且 `/health` 在 server 启动中
   返回 503；这会把“正在 warmup”误判为失败，而实际 speech 请求可能已经可用。
3. 反向代理 / router 部署下，`/health` 可能未暴露或被网关改写；POST 的错误
   信封已经足够诊断。
4. 上游 `/health` 返回 200/503 与 JSON，适合人工排查：
   `curl -i {base}/health`。错误信息里直接给出这条提示。

后续可在 `qtts doctor --backend sglang` 中做显式探测（`/health` +
`/v1/models` + `/v1/audio/voices`），不影响 say/batch 的热路径。本阶段不做。

`doctor` 的注意点：`/v1/models` 返回的是 `--model-name` 或 pipeline 配置名，
**不一定等于 HF repo id**（§2 #22）。因此它只能作为“server 在跑什么”的辅助
信息，不能直接与 `--backend-model` 做字符串比对；需要严格核对时，要求部署方
启动时显式传 `--model-name <checkpoint id>`。（审核 nit 11）

---

## 9. 变更清单

### 9.1 新增 `qtts_cli/backends/sglang.py`

模块只 import 标准库 + `numpy`；`soundfile` 在解码函数内 lazy import，保持
模块导入轻量。

```python
NAME = "sglang"
DEFAULT_BASE_URL = "http://localhost:8000"
DEFAULT_TIMEOUT_S = 600.0
DEFAULT_MODEL_ID = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"
MAX_REFERENCE_AUDIO_BYTES = 10 * 1024 * 1024
MAX_RESPONSE_BYTES = 512 * 1024 * 1024

SGLANG_LANGUAGES = (
    "Chinese", "English", "Japanese", "Korean", "German",
    "French", "Russian", "Portuguese", "Spanish", "Italian",
)

CUSTOMVOICE_SPEAKERS = (
    "Serena", "Vivian", "Uncle_Fu", "Ryan", "Aiden",
    "Ono_Anna", "Sohee", "Eric", "Dylan", "default",
)

TASK_TYPE = {"builtin": "CustomVoice", "clone": "Base", "design": "VoiceDesign"}
FORWARD_SAMPLING = ("temperature", "top_p", "top_k",
                    "repetition_penalty", "max_new_tokens")


@dataclass(frozen=True)
class ParsedModel:
    model_id: str
    kind: str                 # builtin / clone / design
    tts_model_type: str       # custom_voice / base / voice_design
    size: str                 # 1b7 / 0b6
    supports_instruct: bool


def parse_model_id(model_id: str) -> ParsedModel: ...
def normalize_base_url(raw: str | None) -> str: ...
def timeout_s() -> float: ...
def api_key_from_env() -> str | None: ...    # 拒绝 \r / \n（B4）
def synthetic_model(model_id: str, base_url: str) -> ModelInfo: ...
def capabilities_for(model: ModelInfo) -> BackendCapabilities: ...
def backend_identity(base_url: str, model_id: str) -> str: ...
def _urlopen(request, timeout): ...          # 测试 seam
def _decode_wav(payload: bytes) -> tuple[np.ndarray, int]: ...
def _ref_audio_path(store, name: str) -> Path: ...
def _data_url(path: Path) -> str: ...
def preflight(plan, cfg, args) -> None: ...
def configured() -> bool: ...


class SglangBackend:
    name = "sglang"

    def __init__(
        self,
        cfg,
        model: ModelInfo,
        *,
        base_url: str,
        timeout: float,
        api_key: str | None,
    ) -> None:
        # TtsBackend 协议要求的实例属性（B3）；remote 后端没有本地 engine，
        # device / dtype_name 保持 None，但属性必须存在。
        self.model_info: ModelInfo = model
        self.model: Any = None
        self.device: Optional[str] = None
        self.dtype_name: Optional[str] = None
        self.load_ms: Optional[float] = None
        self.capabilities: BackendCapabilities = capabilities_for(model)
        self.base_url = base_url
        self.timeout = timeout
        self.api_key = api_key

    def load(self) -> "SglangBackend":
        if self.model is None:
            started = time.perf_counter()
            self.model = self            # sentinel：远程后端无本地 engine
            self.load_ms = (time.perf_counter() - started) * 1000.0
        return self

    def build_clone_prompt_items(self, store, voice_name: str) -> Any: ...
    def generate(self, *, text, language, mode, speaker=None,
                 instruct=None, prompt_items=None, sampling=None,
                 seed=1234) -> tuple[np.ndarray, int, dict[str, Any]]: ...
    def release(self) -> None:
        self.model = None
```

实现细节：

- `__init__` **不读环境变量**：`base_url` / `timeout` / `api_key` 由
  `_sglang_spec()` 解析后通过 `create` 闭包传入（审核 nit 13）。`capabilities`
  为实例属性（`capabilities_for(model)`），因为每个 spec 只有一种 mode。
- `ensure_instance_protocol()` 要求 `name`、`model_info`、`model`、`device`、
  `dtype_name`、`load_ms`、`capabilities` 七个属性，以及 `load` / `generate` /
  `build_clone_prompt_items` / `release` 四个方法都**存在**（即使当前 checkpoint
  不是 clone，`build_clone_prompt_items` 也必须是可调用方法）。按上面的骨架
  初始化即可通过；测试必须先断言一次。（B3）
- `load()` 只校验配置、设置哨兵与 `load_ms`，不做网络请求。`say` 的
  `if engine.model is None: load()` 依赖 `self.model is not None`；哨兵用
  `self` 而不是 `True`，便于调试时识别。
- `build_clone_prompt_items()` 返回：

  ```python
  {
      "data_url": "data:audio/wav;base64,...",
      "ref_text": "..." or None,
      "x_vector_only_mode": not voice_icl,
  }
  ```

  这样 data URL 只编码一次，由 `say` 的 `prompt_cache` 在同一 `say.run` 内复用。
- `generate()` 先 `self.load()`，按 6.2/6.3/6.4 组 body，POST，解码，返回
  `audio, sr, info`。
- `release()` 把 `self.model` 置 None；`load_ms` 保留最后一次的值（协议只要求
  属性存在，`say` 在 release 前已读取）。
- 不把 `vllm_omni._ref_audio_path` 抽到公共模块；v0 在 `sglang.py` 内实现
  同样的解析与逃逸检查，避免改动 vllm-omni。后续可抽到
  `backends/ref_audio.py`。

### 9.2 `qtts_cli/backends/registry.py`

- `BUILTIN_NAMES = ("transformers", "dashscope", "vllm-omni", "sglang")`
- `builtin_backends()` 增加 `"sglang": _sglang_spec`
- 顶部 `from . import sglang as sglang_backend`（该模块 import 轻量）
- 新增：

  ```python
  def _sglang_spec(cfg, args) -> BackendSpec:
      model_id = (
          _check_model_flags("sglang", args, cfg)
          or sglang_backend.DEFAULT_MODEL_ID
      )
      base_url = sglang_backend.normalize_base_url(
          os.environ.get("SGLANG_BASE_URL")
      )  # 拒绝非 http(s) / 缺 netloc / userinfo / query / fragment
      timeout = sglang_backend.timeout_s()       # 有限正数，否则 exit 2
      api_key = sglang_backend.api_key_from_env()  # 拒绝 \r / \n
      model = sglang_backend.synthetic_model(model_id, base_url)
      return BackendSpec(
          name="sglang",
          identity=sglang_backend.backend_identity(base_url, model_id),
          models=[model],
          capabilities=sglang_backend.capabilities_for(model),
          create=lambda cfg_, model_: sglang_backend.SglangBackend(
              cfg_,
              model_,
              base_url=base_url,
              timeout=timeout,
              api_key=api_key,
          ),
          remote=True,
          strict_speakers=False,
          require_clone_prompt=False,
          preflight=sglang_backend.preflight,
          runtime_module=None,
          configured=sglang_backend.configured,
      )
  ```

- `_check_model_flags()` 不需要改：`sglang` 落入通用分支，已正确拒绝
  `--model`、校验空 `--backend-model`、允许 `--backend-model`。
- `validate_spec_models()` 会校验 `model.kind ∈ capabilities.modes`；因为
  `modes={kind}`，天然通过。

#### 9.2.1 B1：`preflight_voice_ref()` 读取 `voice.json.kind`

当前实现把 `voice:<name>` 一律映射成 `clone`，不看 store 里的实际 kind。对
单 mode 的 sglang spec，这会让已存 design 音色（本可用）和 finetune 音色都
在 `resolve_voice()` 之前被笼统拒绝。修法是给函数增加可选 `store` 参数：

```python
def preflight_voice_ref(
    raw_ref: str,
    spec: BackendSpec,
    store: "VoiceStore | None" = None,
) -> None:
    from ..capabilities import parse_voice_ref

    parsed = parse_voice_ref(raw_ref)
    mode = parsed.kind
    if parsed.kind == "voice":
        mode = "clone"
        if store is not None:
            meta = store.require(parsed.value)   # 不存在 -> InputError（exit 4）
            kind = str(meta.get("kind") or "clone")
            if kind == "finetune":
                if spec.remote:
                    raise CapabilityError(
                        f"backend {spec.name} cannot use stored finetune voice "
                        f"{parsed.value!r}; finetune voices are bound to a local "
                        "checkpoint. Use builtin:<speaker> with the checkpoint "
                        "served by this backend.",
                        details={
                            "backend": spec.name,
                            "voice": parsed.value,
                            "kind": kind,
                            "identity": spec.identity,
                        },
                    )
                mode = "builtin"
            elif kind == "design":
                mode = "design"
            else:
                mode = "clone"                   # 未知 kind 维持旧行为
    if mode not in spec.capabilities.modes:
        raise CapabilityError(
            f"backend {spec.name} does not support {mode} voices",
            details={
                "backend": spec.name,
                "mode": mode,
                "supported": sorted(spec.capabilities.modes),
                "identity": spec.identity,       # B1 的可诊断性增强
                "model_kind": (
                    spec.models[0].kind if spec.models else None
                ),
            },
        )
    if spec.preflight_voice_ref is not None:
        spec.preflight_voice_ref(raw_ref)
```

调用点与影响面：

| 调用点 | 改动 | 说明 |
|---|---|---|
| `commands/say.py:284` | `preflight_voice_ref(args.voice, spec, store)` | `store` 在 232 行已构造 |
| `script.py:429` | `preflight_voice_ref(voice_ref, backend_spec, store)` | `store` 是 `compile_script` 参数 |
| `batch.py:247` | `preflight_voice_ref(request["voice"], backend_spec, voice_store)` | `voice_store` 已在本函数构造 |
| `dub/synth.py:46` | `preflight_voice_ref(ref, spec, store)` | `resolve_voice_ref()` 已接收 `store` |
| `audiobook/__init__.py:424`（补充） | 在 `resolve_chapter_voice()` 前加同样的调用 | 审核未列出；目前 audiobook build 完全绕过 preflight，远程 finetune 会漏过检查。补一行即可与其它命令一致 |

行为变化：

- `voice:<design>` 在 VoiceDesign spec 上通过 preflight，交给 `resolve_voice()`
  的 design 分支，正常合成。
- `voice:<finetune>` 在远程 backend 上 exit 4，message 明确“bound to a local
  checkpoint / use builtin:<speaker>”；本地 backend（transformers）仍映射为
  builtin，行为不变。
- 多 mode 后端（transformers / vllm-omni）行为不变：design/clone 本来就在
  modes 里；dashscope 的“只支持 builtin”仍由它自己的 `preflight_voice_ref`
  执行（`voice:<finetune>` 会先被通用的远程 finetune 检查拦截，错误更明确）。
- `store.require()` 只对 `voice:` ref 触发本地 `voice.json` 读取；builtin /
  design 内联 ref 仍然完全不碰 store。`--dry-run` 仍零网络、零写入。
- 错误信息从 `does not support voice: voices` 改为带 mode 名称，并增加
  `identity` / `model_kind`，便于定位“当前是哪个 server / checkpoint”。
- VoiceStore 的 `require()` 会把不存在的 voice 报成 `voice not found`
  （exit 4），比之前笼统的 mode 错误更准确。

实现细节：`registry.py` 用 `TYPE_CHECKING` 导入 `VoiceStore` 仅为类型标注，
运行时不新增 import；`store=None` 时保持旧行为，兼容第三方 plugin 直接调用
两参数签名。这是本方案涉及共享代码的 mode 语义改动；与 sglang 的实现可以
分开提交，先合入更安全。

### 9.3 `qtts_cli/plan.py`（B2：clone 缓存身份）

`resolve_voice()` 的 clone 分支在 `prompt_sha is None` 时补齐 ref 音频 hash：

```python
identity: dict[str, Any] = {
    "type": "voice",
    "name": voice_ref.value,
    "prompt_sha256": prompt_sha,
    "mode": "icl" if icl else "xvec",
}
ref_sha = source.get("ref_audio_sha256")
if prompt_sha is None and isinstance(ref_sha, str) and ref_sha:
    identity["ref_audio_sha256"] = ref_sha
if icl:
    identity["ref_text_sha256"] = sha256_text(ref_text or "")
```

- 只对“没有冻结 prompt”的后端生效（sglang、vllm-omni、远程 plugin）。
- transformers / dashscope 有 `prompt.safetensors`，`prompt_sha256` 非空，
  identity 不变，现有缓存不受影响。
- vllm-omni 旧缓存会一次性失效（其 prompt hash 通常也是 None）；这是修正，
  不是回归：之后替换 `ref.wav` 会让 `cache_key` 变化。
- `cache_key()` 与 batch `job_key` 对 ref 变化的语义从此一致；`batch` 的
  `voice.to_dict()` 本来就带 `ref_audio_sha256`。
- 旧 voice store 若缺 `source.ref_audio_sha256`，则不添加该键（无法凭空生成）；
  这种情况仍退化为旧行为，文档在 README 提示“旧音色建议重新 `voice add`”。
- `ref_audio_sha256` 来自 `voice.json` 的 `source`，由 `voice add` 写入。**直接
  手工覆盖 `ref.wav` 而不重新 `voice add`** 时，metadata 仍是旧 hash，identity
  不会变化；这是 voice store 的契约，README 需明确“替换参考音频请走
  `voice add`”。若将来要支持直接覆盖，可在 `resolve_voice` 中对
  `prompt_sha is None` 实时计算 `sha256_file(ref.wav)`，但会给每次 resolve
  增加一次文件 hash，v0 不做。（审核 B2 的边界补充）

### 9.4 CLI / completion / plugins / 文档

- `qtts_cli/cli.py` 的 `_add_backend_flags()`：
  - `--backend` help 增加 `sglang`：
    `transformers (default), dashscope, vllm-omni, sglang, or an installed plugin name`
  - `--backend-model` help 补充：
    `sglang: Qwen3-TTS checkpoint id (e.g. Qwen/Qwen3-TTS-12Hz-1.7B-Base); selects the mode`
- `qtts_cli/completion/engine.py:51`：`_BACKENDS` 增加 `"sglang"`，否则 shell
  completion 不补全。（审核 nit 12）
- `qtts_cli/plugins.py:249`：unknown-backend 错误信息改用模块顶部已导入的
  `BUILTIN_NAMES`，而不是硬编码三个名字；否则加了 sglang 后错误信息仍然说
  “built-ins are transformers, dashscope, vllm-omni”。（审核 nit 12）
- `README.md`：
  - backend 表 / 章节增加 `sglang`：server 启动命令、三种模式示例、环境变量、
    10 MiB 参考音频限制、`dependencies.tts` 为 null、非流式限制。
  - 放一张 **server checkpoint ↔ `--backend-model`** 对照表（0.6B/1.7B ×
    CustomVoice/Base、1.7B VoiceDesign），并说明“server 跑什么 checkpoint，
    就传什么 `--backend-model`”。这是用户最容易犯的错。（审核 nit 18）
  - 明确 `--backend-model` 必须匹配 server 启动的 checkpoint。
  - 说明长文本可能被 `max_new_tokens` 截断，必要时用 `--max-new-tokens`
    提高；`X-Finish-Reason: length` 目前只记 debug。（审核 nit 17）
  - 说明 sglang 支持 `voice:<已存 design/clone>`；`voice:<finetune>` 在远程
    backend 上需改用 `builtin:<speaker>`（B1 的最终语义）。
- `CHANGELOG.md`：`Unreleased` 下增加
  `Added: built-in sglang backend (SGLang-Omni OpenAI-compatible /v1/audio/speech)`；
  另记两条共享修复（preflight 读取 voice kind、clone identity 纳入
  `ref_audio_sha256`）。
- `docs/qtts-sglang-backend-plan.md`：本文件。

### 9.5 测试

新增两个文件，沿用 `test_p2_backends.py` / `test_p2_backends_cli.py` 的
fake 注入风格：

- `tests/test_p2_sglang_backend.py`
- `tests/test_p2_sglang_cli.py`

共享改动的回归测试放在既有文件里，避免 sglang 测试成为唯一覆盖：

- B1：`tests/test_p2_backends_cli.py` 加 `voice:<design>` / `voice:<finetune>`
  用例，并跑一遍 transformers / vllm-omni / dashscope 回归；
- B2：`tests/test_p2_backends.py`（已有 backend identity ↔ cache key 用例）
  加 ref 替换用例；
- B3/B4：放在 `tests/test_p2_sglang_backend.py`。

统一 seam：

```python
def _fake_urlopen(calls):
    def fake(request, timeout):
        calls.append((request, timeout))
        class Response:
            status = 200
            headers = {
                "X-Finish-Reason": "stop",
                "X-Request-Id": "req-1",
                "X-Sample-Rate": "24000",
            }
            def read(self, n=-1):       # 实现用 read(MAX_RESPONSE_BYTES + 1)
                return _wav_bytes()[:n] if n >= 0 else _wav_bytes()
            def __enter__(self): return self
            def __exit__(self, *exc): return None
        return Response()
    return fake
```

测试前用 `monkeypatch.setattr(sg, "_urlopen", fake)`；错误场景抛
`urllib.error.HTTPError(url, status, msg, headers, io.BytesIO(body))`。

**模型 / 能力（unit）**

1. `parse_model_id`：
   - 1.7B/0.6B CustomVoice → `builtin`，`supports_instruct` 分别为 true/false；
   - 0.6B/1.7B Base → `clone`，instruct false；
   - 1.7B VoiceDesign → `design`，instruct true；
   - 下划线 / 大小写 / 目录前缀；
   - `0.6B-VoiceDesign`（上游未发布）→ `UsageError`，code 2；
   - 非法命名 / 缺 size / 缺 variant → `UsageError`，code 2。
2. `capabilities_for`：
   - `modes` 单元素；
   - `instruct_modes` 按 4.2 表；
   - `sampling` 恰好 5 项且不含 `do_sample`；
   - `languages` 10 项，不含 `Cantonese`；
   - `remote is True`。
3. `synthetic_model`：
   - `kind` / `tts_model_type` / `size` / `speakers` / `languages`；
   - `path` 由 URL 与 model 唯一确定（只比较相等/不等，不断言 `http://`
     字符串，见 4.3）；
   - `fingerprint == "sglang:<model_id>"`（不含 base_url）。
4. `backend_identity`：
   - 同模型不同 URL → 不同；
   - 同 URL 不同模型 → 不同；
   - base URL 尾斜杠 / 大小写规范化后相同；
   - 不含 API key。
5. `resolve_backend("sglang")`：
   - 默认 model id；
   - `--backend-model` 覆盖；
   - `--model` → exit 2；
   - 空 `--backend-model` → exit 2；
   - identity 与 models[0] 正确；
   - 不 import 外部 `sglang` / `requests` / `httpx`。

**请求映射（unit）**

6. builtin（1.7B）：
   - body 字段精确等于 6.2；
   - `task_type="CustomVoice"`、`voice` canonical（`builtin:vivian` → `Vivian`）；
   - `instructions` 仅非空时出现；
   - 无 `references` / `ref_audio` / `x_vector_only_mode`；
   - `do_sample` 不出现。
7. builtin 0.6B + `--instruct`：
   - exit 4（`CapabilityError`），`_urlopen` 调用次数 0。
8. clone ICL：
   - 请求体 `references[0].text` 存在；
   - data URL 前缀 `data:audio/`，`base64.b64decode` 后字节等于 `ref.wav`；
   - 断言 `"x_vector_only_mode" not in body`（键不存在，不是 false）；
   - 无 `instructions` / `voice` / `data` 字段。
9. clone xvec：
   - 无 `text`，`x_vector_only_mode is True`。
10. design：
    - `task_type="VoiceDesign"`；
    - `instructions` 等于描述；
    - 无 `voice` / `references` / `ref_audio`。
11. 语言：
    - `--language Cantonese` → exit 4（本地 capabilities）；
    - `Chinese` / `English` 正常。
12. mode 不匹配：
    - Base spec + `builtin:Vivian` → exit 4；
    - Base spec + `design:温柔` → exit 4；
    - CustomVoice spec + `voice:alice` → exit 4；
    - VoiceDesign spec + `builtin:Vivian` → exit 4；
    - 均断言 `_urlopen` 未被调用。

**preflight / 错误**

13. 缺 `ref.wav` → exit 4，无网络；
14. `ref.wav` 指向 voice 目录外 → exit 4；
15. 参考音频 >10 MiB → exit 4，message 含大小与上限；
16. ICL 缺 `ref_text` → exit 4；
17. `--offline` → exit 2，无网络（`say` / `script compile` / `batch plan`）；
18. HTTP 400 OpenAI 信封 → exit 4，message 带 server message，details 带
    status/type/param；含 server 返回
    `... checkpoint does not support ...`（task_type 错配）的用例；正常路径
    仍断言客户端 capabilities 先拦截、`_urlopen` 0 次；
19. 400 非 JSON body → exit 4，message 截断且无 traceback；
20. 401 / 403 / 404 / 429 / 500 / 503 → exit 3（参数化）；
21. `URLError` / `socket.timeout` → exit 3；
22. 200 + 空 body / `b"not audio"` → exit 3；
23. WAV sample rate 0 / 非有限样本 → exit 3；
24. `SGLANG_TIMEOUT=abc` / `-1` / `0` / `inf` / `nan` → exit 2；
25. `SGLANG_BASE_URL=ftp://...` / 空字符串 / 缺 netloc / 带 query / fragment →
    exit 2；
26. `SGLANG_BASE_URL=http://u:p@host:8000` → exit 2，且 `p` 不出现在
    `--json` / recipe / batch plan / 错误 message（B4）。

**CLI 集成**

27. `say --backend sglang` builtin 成功：
    - exit 0，输出 WAV 可读；
    - `--json` 的 `backend.name/identity/remote/configured` 正确；
    - recipe 的 backend identity 与 payload 一致；
    - `device="remote"`、`dtype=null`。
28. `say --dry-run --backend sglang`：
    - exit 0；
    - `_urlopen` 未被调用；
    - 独立子进程断言没有 import `requests`/`httpx`/`torch`/`qwen_tts`/`vllm_omni`。
29. `say --backend sglang --voice voice:alice`（Base）：
    - 成功；
    - request body 的 `references` 是 data URL；
    - `info` / recipe 正常。
30. **B1：`voice:<已存 design>` 在 VoiceDesign spec 上**：
    - preflight 通过，`resolve_voice` 返回 design；
    - 请求体 `task_type=VoiceDesign`、`instructions` 等于存库 description；
    - `--dry-run` 无网络，只本地读 `voice.json`。
31. **B1：`voice:<finetune>` 在远程 sglang 上**：
    - exit 4，message 含 “bound to a local checkpoint” 与
      `builtin:<speaker>`；
    - `_urlopen` 0 次；
    - 同一音色在 `transformers` backend 上仍走原 finetune 路径（回归）。
32. `script compile --backend sglang`：
    - plan 的 `cache_key` 含 backend identity；
    - 同一 script 在 `transformers` 与 `sglang` 下 cache key 不同；
    - 缺 ref.wav 在写 plan 前 exit 4；
    - 片段里的 `voice:<design>` 与 `voice:<finetune>` 按 B1 语义处理。
33. `batch plan` / `batch run`：
    - plan 记录 `backend="sglang"`、`backend_model`、`backend_identity`；
    - job_key 随 identity 变化；
    - `batch plan` 不需要网络；`batch run` 用 fake 成功；
    - resume 时 backend identity 不一致 → exit 2，且不修改 plan/status；
    - manifest 里的 `voice:<design>` 通过 preflight。
34. cache key：
    - 两个不同 URL / 不同 model 的 synthetic model，`build_plan` 产生不同
      `seg.cache_key`；
    - 相同 URL+model 产生相同 key。
35. `SGLANG_API_KEY`：
    - 设置时请求带 `Authorization: Bearer ...`；
    - 未设置时无 Authorization；
    - key 不出现在 `--json`、recipe、plan、错误 message；
    - key 含 `\r` / `\n` → exit 2。
36. **B2：clone 参考音频替换**：
    - 同一 voice 名、同一 `ref_text`，两次不同 `ref.wav` 字节；
    - `require_clone_prompt=False` 下 `cache_key` 必须不同；
    - `batch.job_key` 与 `cache_key` 对 ref 变化语义一致；
    - 有 `prompt.safetensors`（transformers）时 identity 不变（回归）。
37. **B3：协议属性**：
    - `ensure_instance_protocol(SglangBackend(...), spec)` 通过；
    - 断言 `model_info is model`、`model is None`、`device is None`、
      `dtype_name is None`、`load_ms is None`、`capabilities` 正确；
    - `load()` 后 `model is instance`、`load_ms` 为 float；`release()` 后
      `model is None`。
38. **未知字段**：
    - builtin / design 请求体断言 `"do_sample" not in body`、
      `"epsilon_cutoff" not in body`、`"speed" not in body`、
      `"sample_rate" not in body`；
    - 不构造“server 对 do_sample 返回 400”的用例（上游会忽略，§2 #18）。
39. **HTTP 状态**：
    - 413（代理 body 上限）→ exit 4，message 含大小/代理提示；
    - 407 → exit 3，message 含代理认证提示；
    - 502 / 503 → exit 3。
40. **响应头**：
    - `X-Finish-Reason: length` + 合法 WAV → exit 0，`info.finish_reason` 为
      `length`，音频仍返回；
    - `X-Sample-Rate` 与 WAV header 不一致 → 仍以 WAV 为准，只记 debug。
41. **响应体上限**：fake 返回 `MAX_RESPONSE_BYTES + 1` 字节 → exit 3。
42. **B1 补充调用点**：`dub build` / `audiobook build` 各跑一条最短 fake 路径，
    确认 `voice:<design>` 可用、远程 finetune 被拒绝、sampling 过滤生效。
43. **completion / plugin 集成**：
    - shell completion 的 `--backend` 候选包含 `sglang`；
    - unknown backend 错误信息包含 `sglang`。

---

## 10. 实施顺序

1. 共享改动 B1：`registry.preflight_voice_ref(store=...)` + 五个调用点 +
   回归测试（先合入，独立于 sglang）。
2. 共享改动 B2：`plan.resolve_voice()` clone identity 纳入 `ref_audio_sha256`
   + cache key 回归测试。
3. `qtts_cli/backends/sglang.py`：常量、模型解析、capabilities、identity、
   WAV 解码、HTTP seam、`SglangBackend`（含 B3 的协议属性与 B4 的 URL/key
   校验）。
4. 单元测试：模型解析 / capabilities / 请求映射 / 错误映射 / 协议属性。
5. `registry.py`：注册 builtin、`_sglang_spec`（捕获 base_url / timeout /
   api_key）。
6. CLI / completion / plugins 集成 + README / CHANGELOG。
7. CLI 集成测试：say / dry-run / script / batch / cache key / dub / audiobook。
8. 若时间允许：`qtts doctor --backend sglang` 的 `/health` + `/v1/models` +
   `/v1/audio/voices` 探测（独立于本方案）。

验收标准：

- 全量 `pytest` 通过，且 transformers / dashscope / vllm-omni 无回归；
- 三种模式各有至少一个 fake-HTTP 端到端用例；
- `--dry-run` 子进程无网络、无可选运行时 import；
- 所有错误路径的 exit code 与第 7.3 节表一致；
- `voice:<design>` 可用、远程 `voice:<finetune>` 有明确错误；
- 替换 `ref.wav` 后 `cache_key` 变化；
- B4 的 URL/key 不出现在任何输出；
- 不新增运行时依赖。

---

## 11. 风险与开放问题

1. **单 checkpoint 导致 model id 必须正确**
   - 现象：用户对 Base server 忘了传 `--backend-model`，默认按 CustomVoice
     推断，`voice:` 在 preflight 被 exit 4 拒绝。
   - 缓解：默认值与上游文档最常见示例一致；README 三种模式都给完整命令，
     并放 checkpoint ↔ `--backend-model` 对照表；dry-run 的 `models[0].id`
     可用于核对当前推断。通用 preflight 的 exit 4 details 已包含
     `identity` / `model_kind`（§9.2.1），能直接看出当前推断的是哪个
     server / checkpoint。
   - 可选后续：`resolve_backend` 之外增加 `qtts doctor --backend sglang`，
     用 `GET /v1/models` / `/v1/audio/voices` 交叉验证，但不进入 metadata 路径。

2. **请求 `model` 不参与 server 能力路由**
   - 上游以启动 checkpoint 为准；传错 model id 不会切换模式，只会影响日志。
   - 因此客户端 capabilities 是唯一防线；不能依赖 server 400 来发现模式错误
     （虽然最终会 400）。

3. **音色列表是静态快照**
   - 官方 9 个音色 + `default` 可能随上游版本变化；微调 checkpoint 可能有
     自定义音色。
   - 缓解：`strict_speakers=False`，server 为权威；静态列表只用于
     canonicalize 与 warning。
   - 若上游新增音色，canonicalize 失效但透传仍可用，不会硬失败。

4. **`voice:<name>` 的粗粒度 preflight（已由共享改动解决）**
   - 原问题：`registry.preflight_voice_ref()` 把所有 `voice:` 视为 clone，
     不读 `voice.json.kind`，导致单 mode spec 上已存 design 音色被误拒、
     finetune 音色错误笼统。
   - 本版采用 §9.2.1 的共享修法：`preflight_voice_ref(raw_ref, spec, store)`
     在 `voice:` 上读取 kind，再映射 `clone` / `design` / `finetune→builtin`；
     远程后端的 finetune 给出明确错误。
   - 已存 design 音色在 VoiceDesign spec 上可用；CustomVoice spec 上
     finetune 需改用 `builtin:<speaker>`。
   - 影响面：registry + say / script / batch / dub 四个既有调用点 +
     audiobook 的补充调用点；多 mode 后端行为不变。
   - 剩余注意：若第三方 plugin 直接调用旧的两参数签名，仍按旧语义工作
     （`store=None` 时 `voice:` 视为 clone），不会破坏兼容性。

5. **克隆缓存身份缺 ref.wav hash（已由共享改动解决）**
   - 本版在 `plan.resolve_voice()` 的 clone 分支加入：`prompt_sha256 is None`
     时把 `source["ref_audio_sha256"]` 放进 identity（§9.3）。
   - 替换 `ref.wav` 后 `cache_key` 与 batch `job_key` 都会变化；不再需要
     `--no-cache` 或重新 materialize。
   - vllm-omni 旧缓存会一次性失效，语义正确；transformers / dashscope 有
     prompt hash，identity 不变。
   - 旧 voice store 缺 `source.ref_audio_sha256` 时仍退化为旧行为；README
     建议旧音色重新 `voice add`。
   - 边界：hash 来自 `voice.json`，手工覆盖 `ref.wav` 而不重新 `voice add`
     不会更新它；README 明确替换参考音频必须走 `voice add`。

6. **参考音频 data URL 的体积与代理限制**
   - 10 MiB 解码上限 → 约 13.3 MiB base64；反向代理（nginx
     `client_max_body_size` 默认 1 MiB、API 网关）可能先返回 413。
   - 错误信息应提示“减小参考音频 / 提高代理 body 上限 / 改用共享文件系统”。
   - 备选方案见 6.6；v0 不做上传音色或 server 本地路径。

7. **`finish_reason=length` 截断不进入 `--json`**
   - `say` 当前只输出 `generate_ms` / `sampling_forwarded`，不输出后端 info 的
     其他字段；服务端截断对用户是静默的。
   - v0 用 `logger.debug` 记录 `finish_reason`；后续可在 `say` 的 segment
     meta 中增加 `finish_reason` 并在 `length` 时输出 warning。这需要改
     `commands/say.py`，不在本阶段范围。
   - README 的 sglang 章节明确提示“长文本可能被 `max_new_tokens` 截断，
     用 `--max-new-tokens` 提高”，减少静默截断的困惑。（审核 nit 17）

8. **`max_new_tokens` 与上游默认不同**
   - qtts 固定发送 2048；上游 CustomVoice/VoiceDesign 默认 8192。
   - qtts 的分段预算按 2048 设计，正常文本不会截断；刻意放慢语速或超长句
     可能触发 `length`。用户可用 `--max-new-tokens` 提高。
   - 不建议在 sglang backend 里省略 `max_new_tokens` 让 server 用 8192，
     否则 qtts 的预算/缓存/时长估算与实际不一致。

9. **非流式导致长文本首字节延迟**
   - 每段等完整 WAV；qtts 已按句/预算切段，单段不会太长。
   - 上游支持流式，但接入 qtts 的 `sink` 需要 PCM 增量解码与 WAV 头处理，
     留作后续。

10. **server 认证现状**
    - 0.2.0 的 `/v1/audio/speech` 不校验 Authorization；`SGLANG_API_KEY` 主要
      为反向代理 / 网关 / 未来版本准备。
    - 若网关返回 401/403，映射为 exit 3 并提示检查 `SGLANG_API_KEY`。
    - 不支持 mTLS、OAuth、动态 token。

11. **同一 URL 权重变更 / 多副本**
    - identity 只有 URL + model；重新部署不同权重但 id 不变时，缓存不会失效。
    - 多副本 router 后面若各 worker 权重不同，同一 identity 可能命中不同音色。
    - 可选后续：`SGLANG_SERVER_TAG`（用户填 git sha / 部署日期）进入 identity；
      或 `qtts doctor` 记录 `/v1/models` 的 revision。v0 文档提示“换权重后
      `--no-cache` 或清 cache”。

12. **上游版本漂移**
    - 本方案按 0.2.0 / main（2026-12-01）核对；字段、错误码、音色列表都可能
      变化。
    - 不发送任何非 `CreateSpeechRequest` 字段；新增字段必须先在 `protocol.py`
      确认。
    - 建议在 README 标注“verified with sglang-omni 0.2.0”。

13. **`speed` / `sample_rate` / `epsilon_cutoff` 不暴露**
    - 不是本阶段需求；上游默认值稳定。用户需要变速时可在 qtts 后处理
      （`qtts post`）完成，避免后端与后处理两套语义。

14. **是否增加 `SGLANG_MODEL`**
    - 当前要求 `--backend-model` 显式出现，便于 batch plan / 审计。
    - 若部署方希望“环境变量固定 checkpoint”，可后续增加 `SGLANG_MODEL`，
      优先级放在 flag / config 之后；需要同时更新 identity 测试与文档。

---

## 12. 命令示例

启动 server（用户侧，不在 qtts 内）：

```bash
# builtin
sgl-omni serve \
  --model-path Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice \
  --config examples/configs/qwen3_tts_1_7b_customvoice.yaml \
  --port 8000

# clone
sgl-omni serve \
  --model-path Qwen/Qwen3-TTS-12Hz-1.7B-Base \
  --config examples/configs/qwen3_tts_1_7b.yaml \
  --port 8000

# design
sgl-omni serve \
  --model-path Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign \
  --config examples/configs/qwen3_tts_1_7b_voicedesign.yaml \
  --port 8000
```

qtts 调用：

```bash
# builtin
SGLANG_BASE_URL=http://localhost:8000 \
qtts say "你好，世界。" --backend sglang \
  --backend-model Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice \
  --voice builtin:Vivian --out out.wav

# clone（需要已 voice add 的 alice）
SGLANG_BASE_URL=http://localhost:8000 \
qtts say "你好，世界。" --backend sglang \
  --backend-model Qwen/Qwen3-TTS-12Hz-1.7B-Base \
  --voice voice:alice --out out.wav

# design（内联描述）
SGLANG_BASE_URL=http://localhost:8000 \
qtts say "你好，世界。" --backend sglang \
  --backend-model Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign \
  --voice "design:温柔、自然的年轻女声" --out out.wav

# design（已 voice add --kind design 保存的音色；经 B1 共享改动可用）
SGLANG_BASE_URL=http://localhost:8000 \
qtts say "你好，世界。" --backend sglang \
  --backend-model Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign \
  --voice voice:mydesign --out out.wav

# finetune 音色绑定本地 checkpoint；远程 sglang 会 exit 4。
# 若 server 跑的正是该微调 checkpoint，改用 builtin:<speaker>：
SGLANG_BASE_URL=http://localhost:8000 \
qtts say "你好，世界。" --backend sglang \
  --backend-model Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice \
  --voice builtin:MYSpeaker --out out.wav

# 只验证规划，不发网络
qtts say "你好。" --backend sglang --dry-run --json

# batch
qtts batch plan manifest.jsonl --out-dir run \
  --backend sglang \
  --backend-model Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice
qtts batch run manifest.jsonl --out-dir run --resume \
  --backend sglang \
  --backend-model Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice

# serve
qtts serve --backend sglang \
  --backend-model Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice
```

人工排查：

```bash
curl -i "$SGLANG_BASE_URL/health"
curl -s "$SGLANG_BASE_URL/v1/audio/voices" | jq
curl -s "$SGLANG_BASE_URL/v1/models" | jq   # 注意：不保证等于 HF repo id（§2 #22）
```

---

## 13. 审核意见处理记录

审核报告：`docs/qtts-sglang-backend-review.md`（Verdict: REQUEST CHANGES）。
本节记录每一项的落点与结论。

### 13.1 Blocking

| ID | 结论 | 落点 | 摘要 |
|---|---|---|---|
| B1 | 采纳审核推荐的共享修法 | §9.2.1、§6.4、§11.4、§9.5 测试 30/31/32/42 | `preflight_voice_ref` 增加可选 `store`，`kind=="voice"` 时读 `voice.json.kind`：clone→clone、design→design、finetune→本地 builtin / 远程明确 exit 4。四个既有调用点（say、script、batch、dub/synth）传 store；另补 audiobook 构建路径。错误 details 增加 `identity` / `model_kind`。**不使用** `design:` / `builtin:` 内联绕过作为最终方案。 |
| B2 | 采纳共享修法 | §9.3、§5.3、§11.5、§9.5 测试 36 | `plan.resolve_voice()` 的 clone 分支在 `prompt_sha256 is None` 时把 `source["ref_audio_sha256"]` 放进 identity。替换 `ref.wav` 会让 `cache_key` 与 batch `job_key` 一起变化；vllm-omni 旧缓存一次性失效，语义正确；transformers / dashscope 不受影响。 |
| B3 | 采纳 | §9.1、§9.5 测试 37 | `SglangBackend.__init__` 显式初始化 `model_info` / `model` / `device` / `dtype_name` / `load_ms` / `capabilities`；`load()` 设 `self` 哨兵与 `load_ms`，`release()` 清空 `model`；补 `ensure_instance_protocol` 断言。`build_clone_prompt_items` 对所有 mode 都必须是可调用方法。 |
| B4 | 采纳 | §3.1、§3.4、§9.2、§9.5 测试 26/35 | `normalize_base_url()` 拒绝 netloc 中的 `@`（exit 2），不静默 strip；`SGLANG_API_KEY` 拒绝 `\r` / `\n`。二者都在 spec 构造阶段失败。测试覆盖密码不出现在 `--json`、recipe、batch plan、错误 message。 |

### 13.2 Non-blocking nits

19 条全部采纳；其中 #13 与审核给出的实现阶段测试 #14 存在冲突，按 #13 处理
（见下）。

| # | 结论 | 落点 / 说明 |
|---|---|---|
| 1 | 采纳 | §2 #18 改为“Qwen3-TTS 静默忽略未知字段”；§5.1、§6.5 同步；测试 38 不断言 server 对 `do_sample` 返回 400。 |
| 2 | 采纳 | §2 #6 / #20 补充 `validate_qwen3_tts_model_task` 的模型侧拒绝。 |
| 3 | 采纳 | §5.1 改为“qtts 转发的白名单”，并列出上游还存在 `epsilon_cutoff` / `speed` / `sample_rate`。 |
| 4 | 采纳 | §6.6 明确只用 `audio_path`，不混用 `references[0].data` + `media_type`。 |
| 5 | 采纳 | §7.2 改为“单次 socket 操作超时”，并说明慢速 trickle 可超过总时限。 |
| 6 | 采纳 | §3.1 使用 `math.isfinite(value) and value > 0`；测试 24 覆盖 `inf` / `nan`。 |
| 7 | 采纳 | §4.3 注明 `Path` 会折叠 `//`，path 是不透明槽位键；测试 3 只比较相等/不等。 |
| 8 | 采纳 | §4.3 注明 `fingerprint` 只含 model id，缓存隔离靠 backend identity。 |
| 9 | 采纳 | §7.1 增加 `MAX_RESPONSE_BYTES = 512 MiB` 防御性读取上限；测试 41。 |
| 10 | 采纳 | §7.3 单列 413（exit 4）与 407（exit 3），并给代理提示。 |
| 11 | 采纳 | §8.4 注明 `/v1/models` 不保证等于 HF repo id，doctor 只作辅助信息。 |
| 12 | 采纳 | §9.4 增加 `completion/engine.py` 的 `_BACKENDS` 与 `plugins.py` 改用 `BUILTIN_NAMES`；测试 43。 |
| 13 | 采纳 | §3.1 / §9.1 / §9.2：`base_url` / `timeout` / `api_key` 在 `_sglang_spec()` 解析后经 `create` 闭包传入，`__init__` 不读环境变量；§8.1 相应取消“preflight 重验环境变量”。因此审核测试 #14（构造 spec 后改坏 `SGLANG_TIMEOUT`，要求 preflight 重新校验）**不再适用**：设计目标是快照语义——环境变量变化不影响已建 spec，backend 不会出现“cache key A、请求 B”。若未来放弃快照，才需要该测试。 |
| 14 | 采纳 | §6.3 与测试 8：ICL 断言 `"x_vector_only_mode" not in body`。 |
| 15 | 采纳 | §2 #21、§6.7、§7.4：非流式也有 `X-Sample-Rate`，与 WAV header cross-check，仅 debug。 |
| 16 | 采纳 | §6.6 的 media type 映射同时接受 `MP3` / `MPEG`。 |
| 17 | 采纳 | §9.4 / §11.7：README 提示 `max_new_tokens` 截断与 `--max-new-tokens`。 |
| 18 | 采纳 | §9.4：README 放 checkpoint ↔ `--backend-model` 对照表。 |
| 19 | 采纳 | §6.6：`prompt_cache` 作用域限定为单次 `say.run`；不承诺跨 batch / 跨段落复用。 |

### 13.3 尚存的开放问题

B1–B4 已全部落到设计；以下不是本次审核的阻塞项，仍保留为开放问题：

1. 单 checkpoint 下 model-id 选错只能靠客户端 capabilities + preflight 拦截，
   server 的 `model` 字段不参与路由（§11.1–11.2）。
2. 官方音色列表是静态快照；微调 checkpoint 的 speaker 依赖
   `strict_speakers=False` 透传（§11.3）。
3. 同一 URL 重新部署不同权重、或 router 后多副本权重不一致时，identity 不变，
   缓存可能跨权重命中；需要部署侧 `--no-cache` 或未来的 `SGLANG_SERVER_TAG`
   （§11.11）。
4. `/v1/models` 的名称不保证等于 `--backend-model`，doctor 无法严格核对
   （§8.4）。
5. `finish_reason=length` 仍不进入 `--json`，只在 README 提示与 debug 日志
   （§11.7）。
6. 流式、`/v1/audio/voices` 上传、预计算 speaker embedding 均未实现（§1.2）。
7. 上游版本漂移：本设计按 0.2.0 / main @ 2026-12-01 核对，新增字段或错误码
   变化需重新验证（§11.12）。
