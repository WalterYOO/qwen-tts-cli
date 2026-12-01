# qtts `sglang` backend 设计审核

- 审核对象：`docs/qtts-sglang-backend-plan.md`（1273 行，审核时为唯一未跟踪文件）
- 基线：qwen-tts-cli 0.4.3（`main` = 8fff343）
- 上游核对：`sgl-project/sglang-omni` `main` @ `a0c53e2`（2026-12-01），`__version__ = "0.2.0"`
- 审核方式：逐节阅读设计；对照 `qtts_cli/backends`、`plan.py`、`capabilities.py`、`commands/say.py`、`script.py`、`batch.py`、`serve/`、`dub/`、`audiobook/`；clone 上游源码核对 `protocol.py`、`speech_service.py`、`request_builders.py`、`openai_api.py`
- 结论：**Verdict: REQUEST CHANGES**

## 总体评价

这份设计整体质量较高：单 checkpoint / 单 mode 的 capabilities 推断方向正确，`resolve_backend` 的
metadata-only 约束、WAV 非流式请求、HTTP 错误映射、dry-run 零网络、batch/script 复用现有框架
等关键点都想清楚了，32 条测试也覆盖了大部分主路径。上游请求字段、10 MiB 限制、10 种语言、
CustomVoice 9 个官方音色、`X-Finish-Reason`、`X-Request-Id` 等核心事实经核对基本准确。

但设计仍有 4 个会直接影响实现正确性或用户可见行为的阻塞问题，其中第 4 点（`voice:` 粗粒度
preflight）是本次审核的重点争议点。下面按阻塞程度给出结论。

---

## Blocking issues

### B1. `voice:` 被一律当作 clone，单 mode spec 下已存 design/finetune 音色不可用

**位置**

- 设计：§6.4「保存的 design 音色在 v0 的 preflight 中会被粗粒度地当成 clone 而拒绝」、§11.4
- 代码：`qtts_cli/backends/registry.py:214-231`（`preflight_voice_ref`）、`qtts_cli/plan.py:236-249`
  （design 分支）、`qtts_cli/plan.py:250-330`（finetune 分支）、`qtts_cli/plan.py:340-376`（clone 分支）
- 调用点：`qtts_cli/commands/say.py:284`、`qtts_cli/script.py:429`、`qtts_cli/batch.py:247`、
  `qtts_cli/dub/synth.py:46`

**问题**

`preflight_voice_ref()` 只看 ref 字符串：

```python
mode = "clone" if parsed.kind == "voice" else parsed.kind
if mode not in spec.capabilities.modes:
    raise CapabilityError(...)
```

它不读 `voice.json` 的 `kind`。而 `resolve_voice()` 在 clone/design/finetune 三个分支里会根据
voice store 的 `kind` 正确映射：

- `kind=clone` → clone（Base）
- `kind=design` → design（VoiceDesign）
- `kind=finetune` → builtin（CustomVoice，且绑定本地 checkpoint）

因此在 sglang 这种「一个 spec 只有一种 mode」的后端上：

- Base spec：`voice:alice`（clone）正常，没问题。
- VoiceDesign spec：`voice:mydesign`（已存 design 音色）在进入 `resolve_voice` 之前就被
  `CapabilityError` 拒绝，尽管 `resolve_voice` 的 design 分支本可正确用远程 VoiceDesign 模型合成。
- CustomVoice spec：`voice:myfinetune`（已存 finetune 音色）同样被拒绝；即使用户的 server 正好
  跑的是该 finetune checkpoint，也无法直接引用。

而且错误信息是 `backend sglang does not support voice: voices`，对用户几乎没有诊断价值：
它没有说明当前推断的是哪个 checkpoint、哪个 mode，也没有提示 `design:` / `builtin:` 的替代写法。

**为什么阻塞**

这不是「文档里写一句 workaround」就能接受的小瑕疵：

1. 它让 qtts 已有的 `voice add --kind design` 和 finetune 注册在 sglang 上直接变成死功能，
     而 `resolve_voice` 本身已经能正确处理 design 音色。设计是在用一个上游/registry 的粗粒度
     检查去否定一个本来可用的功能。
2. 设计声称 sglang 覆盖 builtin / clone / design 三种模式，但「已存 design 音色」是 design
     模式的正常入口；只支持 `design:<description>` 内联，等于把 design 模式砍成「每次手写描述」。
3. `script compile`、`batch`、`dub` 都在 `resolve_voice` 之前调用
     `preflight_voice_ref`，所以 workaround 必须同时写进这四条路径的文档和错误信息，否则用户
     会在不同命令里得到不一致的行为。

**建议修法（推荐现在改共享代码）**

给 `registry.preflight_voice_ref()` 增加可选的 `store` 参数，在 `kind == "voice"` 时读取
`voice.json.kind` 再做 mode 检查：

```python
def preflight_voice_ref(raw_ref: str, spec: BackendSpec, store: VoiceStore | None = None) -> None:
    parsed = parse_voice_ref(raw_ref)
    mode = parsed.mode
    if parsed.kind == "voice" and store is not None:
        meta = store.require(parsed.value)  # 不存在的 voice 仍是 InputError/exit 4
        kind = str(meta.get("kind") or "clone")
        if kind == "finetune":
            if spec.remote:
                raise CapabilityError(
                    f"backend {spec.name} cannot use stored finetune voice {parsed.value!r}; "
                    "finetune voices are bound to a local checkpoint. Use builtin:<speaker> "
                    "with the checkpoint served by this backend.",
                    details={"backend": spec.name, "voice": parsed.value, "kind": kind},
                )
            mode = "builtin"
        elif kind == "design":
            mode = "design"
        else:
            mode = "clone"
    if mode not in spec.capabilities.modes:
        raise CapabilityError(...)
    if spec.preflight_voice_ref is not None:
        spec.preflight_voice_ref(raw_ref)
```

调用点把已有的 `store` 传进去即可：`say.py:284`、`script.py:429`、`batch.py:247`、
`dub/synth.py:46`。影响面很小：

- 对 transformers / dashscope / vllm-omni 这些多 mode spec，`voice:` 原本就能通过 mode 检查，
  行为不变；dashscope 自己的 `preflight_voice_ref` 仍会按既有策略拒绝非 builtin。
- 对 sglang，VoiceDesign spec 的 `voice:<design>` 会开始正常工作；CustomVoice spec 的
  finetune 会得到明确的「绑定本地 checkpoint，请用 builtin:<speaker>」错误，而不是
  `does not support voice: voices`。
- `store.require()` 的 I/O 只发生在 `voice:` ref 上，不影响 builtin/design 内联 ref 的
  metadata-only 路径；`--dry-run` 仍然零网络。

如果团队决定 v0 不做这个共享改动，那么至少要在 §6.4、§11.4、README 和 CLI help 中明确写：
「单 mode 后端不支持 `voice:<已存 design/finetune>`，请使用 `design:<description>` 或
`builtin:<speaker>`」，并且把 preflight 错误 details 补上 `spec.identity` / `model.kind`。
但我的建议是现在改，因为改动只有十几行，且能避免一个已知的功能缺口进入实现。

### B2. `require_clone_prompt=False` 时 clone 缓存身份缺 `ref_audio_sha256`，替换 `ref.wav` 会静默复用旧音频

**位置**

- 设计：§5.3、§11.5（自己已承认「替换 ref.wav 不会让 audio cache 失效」，只给了文档提示）
- 代码：`qtts_cli/plan.py:348-376`（clone identity）、`qtts_cli/cache.py:14-45`（`cache_key`
  只使用 `voice_identity`）、`qtts_cli/plan.py:60-84`（`VoiceResolution.to_dict()` 实际包含
  `ref_audio_sha256`）、`qtts_cli/commands/say.py:783-786`（recipe 也记录 `ref_audio_sha256`）

**问题**

`resolve_voice()` 的 clone 分支在 `prompt_sha is None` 时（`require_clone_prompt=False` 的
正常路径）构造：

```python
identity = {
    "type": "voice",
    "name": voice_ref.value,
    "prompt_sha256": None,
    "mode": "icl" if icl else "xvec",
}
```

没有把 `source["ref_audio_sha256"]` 放进 identity。而 `cache_key()` 的 voice 部分只使用
`voice_identity`，所以：

1. 用户 `voice add alice ref1.wav`；
2. `qtts say --voice voice:alice` 生成并缓存；
3. 用户用同一个名字重新 `voice add alice ref2.wav`（或直接替换 `ref.wav`）；
4. `ref_audio_sha256` 变了，但 `cache_key` 不变，`say` 直接命中旧音频。

这个问题对 sglang 尤其重要，因为 sglang 选择 `require_clone_prompt=False`，`prompt.safetensors`
通常不存在，`prompt_sha256` 一般是 `None`，identity 里没有音频内容标识（除非用户额外做过
materialize）。`batch` 的
`job_key` 反而通过 `voice.to_dict()` 包含了 `ref_audio_sha256`（`batch.py:362-378`），所以
batch 会认为这是新 job，但 `say.run` 内部的 audio cache 仍可能返回旧音频——两个键的语义不一致。

**为什么阻塞**

这是静默的音频正确性问题，不是「性能/提示」问题：用户换参考音频后听到旧声音，且没有任何
warning。设计把它列为「已知风险 + 文档提示」不够，因为：

- `--no-cache` 需要用户每次记得加；
- `voice add` 不 materialize 是 sglang 的推荐路径，正好命中这个缺口；
- 设计 §3.3 声称「换 server / 换 checkpoint 会自动失效缓存」，但换 ref 音频不会，容易让
  实现者误以为 identity 已经完整。

**建议修法（一行级）**

在 `plan.py` 的 clone 分支里，当 `prompt_sha is None` 时把 ref 音频 hash 放进 identity：

```python
ref_sha = source.get("ref_audio_sha256")
if prompt_sha is None and ref_sha:
    identity["ref_audio_sha256"] = ref_sha
```

只对 `require_clone_prompt=False` 的后端生效，不影响 transformers/dashscope 现有的
`prompt.safetensors` 缓存键；vllm-omni 会一次性失效旧缓存，但这是正确的修正。若不想改共享
代码，则设计必须要求 sglang 在 clone + 无 prompt hash + cache enabled 时输出一次性 warning，
并在 README 明确写「替换参考音频后必须 `--no-cache`」，同时补测试。两者选其一，不能只写文档。

### B3. §9.1 的 `SglangBackend` 缺少 `TtsBackend` 必需实例属性，首个 `say` 会被 protocol 门禁拒绝

**位置**

- 设计：§9.1 `class SglangBackend` 代码骨架
- 代码：`qtts_cli/backends/base.py:56-75`（`TtsBackend` 协议）、`base.py:100-145`
  （`ensure_instance_protocol`）、`qtts_cli/commands/say.py:489`（每个后端实例都会检查）、
  `qtts_cli/backends/vllm_omni.py:152-156`（现有实现的属性初始化范式）

**问题**

设计骨架只写了：

```python
class SglangBackend:
    name = "sglang"
    def __init__(self, cfg, model: ModelInfo) -> None: ...
    def load(self) -> "SglangBackend": ...
```

并说明 `capabilities` 是实例属性、`load()` 把 `self.model` 设为哨兵、记录 `load_ms`。但没有
明确 `model_info`、`device`、`dtype_name` 的初始化。`ensure_instance_protocol()` 要求实例具备：

```
name, model_info, model, device, dtype_name, load_ms, capabilities
```

其中 `model_info` 还必须是 `ModelInfo` 实例。按当前骨架实现，第一次 `say` 在 `acquire()` 后就会
抛 `ModelError`（exit 3），而不是进入 `generate()`。

**为什么阻塞**

这是后端协议硬门禁，不是可选优化；设计作为「实现契约」漏掉必需属性，实现者照抄骨架会直接失败。
`vllm_omni.py` 已经给出了正确范式：

```python
self.model_info = model
self.model: Any = None
self.device: Optional[str] = None
self.dtype_name: Optional[str] = None
self.load_ms: Optional[float] = None
```

**建议修法**

在 §9.1 明确列出并初始化这 5 个属性；`load()` 设置 `self.model = self` 哨兵与
`self.load_ms`；`release()` 同时把 `self.model = None`。在测试 §26 之前加一条
`ensure_instance_protocol(SglangBackend(...), spec)` 的 unit 断言，防止以后再漏。

### B4. `SGLANG_BASE_URL` 未拒绝 URL userinfo，密码会进入 identity / recipe / `--json`

**位置**

- 设计：§3.1 的 base URL 规范化、§3.3 identity、§3.4「API key 不进报告」
- 代码：`docs/qtts-sglang-backend-plan.md` §3.1 的
  `strip -> urlsplit -> scheme/netloc -> urlunsplit` 伪代码；`qtts_cli/commands/say.py:774-786`
  （`backend_payload["identity"]` 进入 `--json` / recipe）

**问题**

`urlsplit("http://user:...@host:8000")` 的 `netloc` 保留 `user:...@host:8000`，
`urlunsplit()` 会原样保留。设计只规定拒绝 query / fragment，没有拒绝 userinfo。于是：

- `backend_identity` 变成 `sglang:http://user:...@host:8000:Qwen/...`；
- 该字符串进入 voice identity、`cache_key`、batch `job_key`、recipe、`--json` payload；
- 任何把 `--json` / recipe 贴到 issue、日志、CI artifact 的场景都会泄露密码。

设计 §3.4 只保证 `SGLANG_API_KEY` 不进报告，但 URL userinfo 是同等敏感的凭证。

**为什么阻塞**

这是安全/门禁问题，而且与设计自己的「密钥不进入报告」承诺矛盾。修复成本极低。

**建议修法**

在 `normalize_base_url()` 中显式拒绝：

```python
if "@" in parsed.netloc:
    raise UsageError(
        "SGLANG_BASE_URL must not contain userinfo; use SGLANG_API_KEY instead",
        details={"variable": "SGLANG_BASE_URL"},
    )
```

并加测试：`SGLANG_BASE_URL=http://u:p@host:8000` → exit 2，且 `p` 不出现在任何 `--json` /
recipe 输出。不要在 identity 里静默 strip 后继续使用，因为用户可能误以为 basic auth 生效。
顺带建议在读取 `SGLANG_API_KEY` 时拒绝 `\r` / `\n`：`urllib` 对 header 值做校验，带换行的
key 会抛 `ValueError`，若没有被 `generate()` 包成 `ModelError` 就会泄漏 traceback。

---

## 第 4 点争议：明确结论

**结论：v0 的 `design:` / `builtin:` 内联绕过可以短期接受，但不应该作为最终方案；我建议在
sglang 实现前做 B1 的共享小改，把 `voice:` 的 mode 检查延后到读取 `voice.json.kind` 之后。**

具体判断：

1. **`voice:<design>` 不应该被拒绝。** 已存 design 音色就是 `voice.json` 里的一条 description，
   `resolve_voice()` 的 design 分支会 `select(models, "design")` 并返回远程 VoiceDesign 模型，
   与 `design:<description>` 内联完全等价。拒绝它只会丢失 voice 名字和复用能力，没有架构上的
   必要性。
2. **`voice:<finetune>` 在远程 sglang 上应该被拒绝，但错误要清楚。** finetune voice 绑定的是
   本地 `model.path`，不是远程 server 的 checkpoint；直接放行会让 `resolve_voice` 返回本地
   ModelInfo，和 spec 的单模型假设冲突。正确行为是给出「finetune 绑定本地 checkpoint，请用
   `builtin:<speaker>` 引用 server 上的 checkpoint」的明确错误，而不是笼统的
   `does not support voice: voices`。
3. **`voice:<clone>` 在 Base spec 上继续正常工作**，这是当前唯一被正确覆盖的情况。

影响面（B1 的共享改动）：

- `registry.py:214` 增加可选 `store` 参数；
- 四个调用点传 `store`：`say.py:284`、`script.py:429`、`batch.py:247`、`dub/synth.py:46`；
- 多 mode 后端行为不变；dashscope 的「只支持 builtin」策略由它自己的
  `preflight_voice_ref` 继续执行；
- 不改变 `resolve_backend` 的 metadata-only 属性，`--dry-run` 仍然零网络；
- 需要新增 design/finetune 单 mode 回归测试（见最后一节）。

如果产品上明确接受 v0 限制，那么文档必须同时满足三个条件，否则不能算「可接受」：

1. README 的 sglang 章节明确写「单 mode 后端不支持 `voice:<已存 design/finetune>`」；
2. CLI help / preflight 错误 details 带上 `spec.identity`、`model.kind` 和替代写法；
3. 测试里固定这个限制，避免以后误以为它已经支持。

---

## 结论小结

设计的总体架构和大部分上游事实是可靠的；但 B1–B4 分别涉及「单 mode 下已存音色不可用」、
「clone 缓存静默复用旧音频」、「后端 protocol 必需属性缺失」和「URL 凭证泄露」，都属于
实现前必须解决的阻塞项。建议按 B1 → B2 → B3 → B4 的顺序修订设计（B1 同时决定是否做共享
registry 小改），再进入实现。

---

## Non-blocking nits

以下问题不改变总体方向，但建议在实现前顺手修正文档或测试，避免实现者按错误事实写代码。

1. **§2 #18「未知字段会 400」对 Qwen3-TTS 不成立。** `validate_supported_fields()` 只在
   `speech_service.supported_speech_fields is not None` 时拒绝；Qwen3-TTS 的 pipeline config
   没有声明该字段（目前只有 fishaudio 声明），且 `CreateSpeechRequest` 的 Pydantic 配置是
   `extra=ignore`。所以 `do_sample` 会被**静默忽略**，不会以 `unknown speech request field`
   返回 400。设计仍然应该做客户端白名单（这是对的），但请把理由改成「上游会忽略/未来可能拒绝，
   qtts 不依赖 server 行为」，测试也不要断言 server 对 `do_sample` 返回 400。
2. **§2 #6 / #20 对 `task_type` 的描述不完整。** `validate_custom_voice_request()` 只校验
   CustomVoice server 的 task_type；Base/VoiceDesign 的错配由
   `validate_qwen3_tts_model_task()` 在模型侧拒绝（`... checkpoint does not support ...`）。
   客户端 capabilities 仍是第一道防线，但文档应说明「错 task_type 最终也会被 server 拒绝」，
   而不是只写「model 不参与能力路由」。
3. **§2 #5 / §5.1 的「5 个采样字段」是 qtts 白名单，不是上游全集。**
   `CreateSpeechRequest` 还接受 `epsilon_cutoff`、`speed`、`sample_rate` 等；设计 §1.2 已明确
   不暴露它们，建议在 §5.1 写成「qtts 只转发这 5 个」而不是「上游真正接受的 5 个字段」。
4. **§6.6 关于 `urlparse` 的说法只对 `audio_path` 成立。** `normalize_speech_reference()` 对
   `references[0].data` + `media_type` 走 `SpeechReferenceMediaIO.load_base64`，不经过
   `urlparse`；对 `audio_path` / `ref_audio` / `audio` 才走
   `load_media_reference_descriptor()`。设计使用的是 `audio_path` data URL（已核对可用），
   但建议明确「只用 `audio_path`，不要混用 `data` 字段」，避免实现者写出两种形态。
5. **§7.2「覆盖 connect + read 总超时」不准确。** `urllib.request.urlopen(timeout=...)` 的
   timeout 作用于每次阻塞 socket 操作，不是整个请求的总 deadline；慢速 trickle 的 server 可以
   超过 600 秒。v0 可以接受 per-operation 语义，但请把文档改成「单次 socket 操作超时」，或
   在 `read()` 外层用 `time.monotonic()` 实现总 deadline。
6. **§3.1 `SGLANG_TIMEOUT` 应拒绝 `inf` / `nan`。** `float("inf") > 0` 为真，`float("nan") > 0`
   为假但错误信息可能不直观；建议显式 `math.isfinite(value) and value > 0`，并加入测试。
7. **§4.3 `Path("<sglang:http://...>")` 会被 POSIX `Path` 把 `//` 折叠成 `/`。**
   这不会影响唯一性（同一 URL 规范化后一致），但测试不要断言 `str(path)` 包含 `http://`；
   建议用不含 `//` 的合成名（例如 `Path(f"<sglang:{base_url.replace('/', '_')}:{model_id}>")`）
   或在文档里注明「path 是不透明槽位键，不要解析」。
8. **§4.3 `fingerprint=f"sglang:{model_id}"` 不含 base_url。** 同一 model 在两台 server 上
   `plan.to_dict()` / recipe 的 `model.fingerprint` 相同；缓存隔离靠 voice identity 的
   backend 字段仍然成立，但建议在 README/注释里说明 fingerprint 是 model-only，避免误用。
9. **§7.1 的 `response.read()` 没有上限。** 设计提到可选 `MAX_RESPONSE_BYTES`，建议 v0 就加一个
   防御性上限（例如 512 MiB），否则恶意/错误 server 可以让客户端无限占内存。
10. **§7.3 错误表没有显式列出 413。** nginx `/ API gateway` 的 413 会落在「其他 4xx」→ exit 4，
    语义上合理（用户 payload 太大），但建议单独列出并提示「减小参考音频 / 提高代理 body 上限」；
    407（代理认证）目前也落在 exit 4，若希望提示检查代理凭证可映射到 3。
11. **§8.4 / `qtts doctor` 不能拿 `/v1/models` 的 id 直接比对 `--backend-model`。**
    上游 `app.state.model_name = model_name or pipeline_config.name`，`/v1/models` 返回的是
    `--model-name` 或 pipeline 名，不一定是 HF repo id。建议文档注明这一点，doctor 只把它当
    「server 在跑什么」的辅助信息，或要求部署方启动时显式传 `--model-name`。
12. **§9.3 变更清单漏了两处 CLI 集成。**
    - `qtts_cli/completion/engine.py:51` 的 `_BACKENDS = ["transformers", "dashscope", "vllm-omni"]`
      需要加 `sglang`，否则 shell completion 不会补全。
    - `qtts_cli/plugins.py:249` 的 unknown-backend 错误信息硬编码了
      `transformers, dashscope, vllm-omni`；虽然文件顶部已导入 `BUILTIN_NAMES`，这里应改为
      使用 `BUILTIN_NAMES`，否则加了 sglang 后错误信息仍然说只有三个内置后端。
13. **§9.1 的 `__init__` 重新读环境变量会让 identity 不是权威。** `_sglang_spec()` 已经
    规范化了 base_url / timeout，建议通过 `create` 闭包把解析后的 `base_url`、`timeout`、
    `api_key` 传给 `SglangBackend`，而不是在 `__init__` 再读一次 `os.environ`。否则进程运行中
    环境变量变化会导致「cache key 指向 A server，请求发到 B server」。
14. **§6.3 建议在测试里断言 `x_vector_only_mode` 键不存在，而不是 `is False`。**
    上游 `has_param()` 对「键存在」敏感；Base 的 ICL 模式虽然 false 也能工作，但设计自己的
    规则是「ICL 不发送」，测试应精确锁定 JSON 形状。
15. **§6.7 / §7.4 的 `X-Sample-Rate` 不是仅流式。** 非流式响应也会带 `X-Sample-Rate`
    （`openai_api.py` 在非流式 headers 里设置）。可以用它和 WAV header 做 cross-check，
    不一致时 debug log，而不是写「该头主要面向流式」。
16. **§6.6 的 `soundfile.info().format` 可能返回 `MPEG` 而不是 `MP3`。** 映射表建议同时接受
    `MP3` / `MPEG`，其余回落 `audio/wav`；这不影响主路径，但能避免 FLAC/MP3 ref 的 media_type
    误判。
17. **§11.7 `finish_reason=length` 静默截断。** 设计只 debug log，不改 `--json`；作为 v0
    可以接受，但建议至少在 README 的 sglang 章节提示「长文本可能被 `max_new_tokens` 截断，
    用 `--max-new-tokens` 提高」，否则用户很难发现。
18. **§11.1 的 0.6B / 1.7B 默认值建议在 README 放一张表。** 设计 §4.2 已列出，但实现者/用户
    最容易犯的错是「Base server 忘传 `--backend-model`」；把「server checkpoint ↔
    `--backend-model`」对照表放进 README 会比只在设计文档里更有效。
19. **§6.6「同一 voice 在多段 / batch 中只编码一次」不准确。** `batch.py:554-571` 是每个
    job 调一次 `say.run`，`audiobook/segments.py` 是每个段落调一次；`prompt_cache` 只在单次
    `say.run` 内有效。多段文本确实只编码一次，但跨 batch item / 跨段落不会复用。若要跨 item
    复用，需要把 prompt cache 提升到 batch/serve 层；否则请把文档改成「同一 `say.run` 内多段
    只编码一次」，避免对内存/性能做过度承诺。

---

## 实现阶段必须补的测试

除设计 §9.4 的 32 条之外，建议至少补以下回归用例（按优先级排序）：

1. **`voice:<stored design>` on VoiceDesign spec**：如果采用 B1 的共享修法，断言 preflight 通过、
   `resolve_voice` 返回 design、请求体 `task_type=VoiceDesign` 且 `instructions` 等于存库
   description；如果 v0 保持限制，断言 exit 4 且错误 details 含 `model.kind` / `spec.identity`。
2. **`voice:<finetune>` on CustomVoice spec**：远程 sglang 断言 exit 4，错误信息含
   「bound to local checkpoint」与 `builtin:<speaker>` 提示；transformers 现有 finetune 路径
   不应回归。
3. **clone identity 失效**：同一个 voice 名 / 同一 `ref_text`，两次不同的 `ref.wav` 字节，
   `require_clone_prompt=False` 下 `cache_key` 必须不同；`batch.job_key` 与 `cache_key` 对
   ref 变化的语义要一致。
4. **`SGLANG_BASE_URL` userinfo**：`http://user:...@host:8000` → exit 2；`--json`、recipe、
   batch plan 中不出现该 userinfo。
5. **请求体精确形状**：ICL clone 断言 `"x_vector_only_mode" not in body`；builtin / design
   断言 `"references" not in body`、`"do_sample" not in body`、`"epsilon_cutoff" not in body`；
   xvec clone 断言 `x_vector_only_mode is True` 且 `references[0]` 无 `text`。
6. **server 端 task_type 错配**：fake 返回 400 `... checkpoint does not support ...` →
   exit 4，message 带 server message；同时断言客户端 capabilities 在正常路径已经先拦截，
   `_urlopen` 调用次数 0。
7. **413 代理错误**：fake `HTTPError` 413 + HTML body → exit 4，message 含大小/代理提示；
   502/503 → exit 3。
8. **`SGLANG_TIMEOUT=inf` / `nan`** → exit 2；`SGLANG_TIMEOUT=-1` / `abc` 已在设计里，补
   `inf` / `nan`。
9. **`serve --backend sglang` + `--offline`** → exit 2；`batch plan --offline` → exit 2；
   `batch run --resume` 在 backend identity / model 变化时 exit 2，且 plan/status 文件不被改写。
10. **`dub build` / `audiobook build` smoke**：用 fake `_urlopen` 跑一条最短路径，确认它们通过
    `say.run` adapter 时 preflight / sampling 过滤仍然生效；设计只列了 say/script/batch。
11. **`say --script` 中 clone voice + `--instruct`** → exit 4，`_urlopen` 0 次；这是现有
    `script.py:462` 的通用行为，补 sglang 回归防止以后被绕过。
12. **completion / plugin 集成**（如果采纳 nit 12）：`qtts` shell completion 包含 `sglang`；
    unknown-backend 错误信息包含 `sglang`。
13. **`X-Finish-Reason: length`**：200 + 合法 WAV + `length` → 仍返回音频、`info.finish_reason`
    为 `length`、不抛异常；确认 debug log 不包含 base64。
14. **`SGLANG_TIMEOUT` 在 spec 构造后被改坏**：`resolve_backend` 之后把环境变量改成 `abc`，
    `preflight` 必须重新校验并 exit 2（设计 §8.1 已声明，补测试）。

---

## 第二轮复核（2026-12-01）

- 复核对象：`docs/qtts-sglang-backend-plan.md`（1700 行；第一轮为 1273 行；本轮唯一变更文件）
- 代码基线：qwen-tts-cli 0.4.3（`main` = 8fff343）；上游 `sgl-project/sglang-omni` main @ `a0c53e2`，`__version__ = 0.2.0`
- 复核范围：§13 的 B1–B4 与 19 条 nits 是否落到正文；`preflight_voice_ref` 全部调用点；`resolve_voice` clone identity；`batch.job_key`；serve / dub / audiobook 路径；43 条测试对第一轮 14 条必补用例的覆盖；上游 `protocol.py`、`speech_service.py`、`speech_limits.py` 的再次核对。

**Verdict: APPROVE**

**仍阻塞：无。**

设计已能直接指导实现：B1–B4 均有正文改动与测试落点，第一轮指出的 API 事实与架构约束没有被破坏；剩余问题集中在文档口径、边界错误处理和测试夹具上，不需要再改设计方向。下面列出闭合证据、仍应在实现阶段修正的 non-blocking 项，以及必须补的测试。

### B1–B4 闭合核对

| 项 | 结论 | 证据 | 残余风险 |
|---|---|---|---|
| B1 | **闭合** | §9.2.1 的 `preflight_voice_ref(raw_ref, spec, store=None)` 读取 `voice.json.kind`，映射 clone / design / finetune；远程 finetune 明确 `CapabilityError` 并提示 `builtin:<speaker>`。四个既有调用点已逐一核对存在：`commands/say.py:284`（`store` 在 232 行）、`script.py:429`（`store` 是 `compile_script` 参数）、`batch.py:247`（`voice_store` 在 238 行）、`dub/synth.py:46`（`resolve_voice_ref()` 已接收 `store`）；`audiobook/__init__.py:424` 是唯一遗漏的**合成**调用路径，设计已补。`serve` 通过 `serve/runner.py:100-118` → `commands.say.run` 间接覆盖。 | ① `batch.py` 的预检循环在 per-request `try` 之外（见 N4）；② 第三方 plugin 也会因调用点统一传 store 而获得新语义；若 plugin 的 `voice:` 语义不同，需在实现时明确兼容策略（设计未单列）。 |
| B2 | **闭合（范围比文档描述窄）** | §9.3 在 `prompt_sha is None` 时把 `source["ref_audio_sha256"]` 放进 clone identity，进入 `cache_key()`；`batch.job_key` 本来就把 `voice.to_dict()["ref_audio_sha256"]` 纳入（`batch.py:362-374`），修复后两者语义一致。`prompt_for()` 的缓存键使用 `voice.identity`，因此替换 ref 也会重建 prompt。 | 正常 `voice add --kind clone` 总会写 `prompt.safetensors`（`commands/voice.py:255-296`；`--materialize-clone` 只属于 design，`voice.py:368`），所以 B2 主要覆盖 prompt-less 的旧 store / 手工导入 / vllm-omni 旧数据，而不是 sglang 的常见路径。§5.3、§11 第 5 条、§13 B2 的措辞需要收窄（N1）。 |
| B3 | **闭合** | §9.1 初始化 `model_info` / `model` / `device` / `dtype_name` / `load_ms` / `capabilities`；`load()` 用 `self` 哨兵并写 `load_ms`；`release()` 清空 `model`；`build_clone_prompt_items` 对所有 mode 都是可调用方法。已对照 `backends/base.py:104-205` 的 `ensure_instance_protocol()`（7 个属性 + 4 个方法）与 `ensure_instance_capabilities()`；测试 37 覆盖。 | 无。 |
| B4 | **闭合** | §3.1 `normalize_base_url()` 拒绝 netloc 中的 `@`（exit 2）且错误信息不回显原始值；`api_key_from_env()` 拒绝 `\r` / `\n`；§3.3 identity 只含 base_url + model；测试 26/35 覆盖 `--json`、recipe、batch plan、错误 message。 | `urlsplit()` 对非法 IPv6 会抛 `ValueError`，`parsed.port` 对非数字/越界端口也会抛；当前函数没有包住（N3）。 |

### 第 4 点争议：共享修法 vs `design:` / `builtin:` 内联绕过

**明确结论：采用 §9.2.1 的共享修法，不把内联绕过作为 v0 的正式方案。**

理由：

1. `resolve_voice()` 已经按 `voice.json.kind` 正确区分 clone / design / finetune；只在 `preflight_voice_ref()` 里把 `voice:` 一律当 clone，属于共享层的语义错误，不是 sglang 的局部限制。让 preflight 与 resolve 读同一份 metadata，才是根因修复。
2. 若保持绕过，`voice add --kind design` 在 VoiceDesign server 上仍是死功能，用户必须改写成 `design:<description>`；batch / script / dub / audiobook 四条路径还要各自解释“为什么 `voice:` 不行”，行为与错误信息会长期分叉。
3. 共享改动很小：`store` 可选、`store=None` 保持旧两参数行为，第三方 plugin 直接调用不会硬崩；影响面集中在五个调用点，先于 sglang 合入也安全。
4. 设计已明确“不使用 `design:` / `builtin:` 内联绕过作为最终方案”，与审核建议一致。实现时不要因为测试麻烦而退回绕过。

### nit #13 与测试 #14 的取舍

**结论：删掉第一轮的测试 #14 是正确的；但必须补一条正向的快照测试。**

第一轮 #14 的前提是“`__init__` 重新读环境变量”，因此要求在 spec 构造后改坏 `SGLANG_TIMEOUT`、再让 preflight 重验并 exit 2。修订版改为在 `_sglang_spec()` 一次性读取并校验 `base_url` / `timeout` / `api_key`，再通过 `create` 闭包传入；`SglangBackend.__init__()` 不读 `os.environ`，§8.1 也明确取消 preflight 重验。这样环境变量在 `resolve_backend()` 之后变化不会造成“cache key 指向 A server、请求发到 B server”，#14 断言的行为已经不再是设计目标，继续保留它会迫使实现重新引入 bug。

但“删测试”本身不构成验证。需要在实现阶段补一条正向用例：

- `resolve_backend("sglang")` 后修改 `SGLANG_BASE_URL` / `SGLANG_TIMEOUT`（例如改成 `http://other:9999` / `abc`）；
- 断言已建 spec 的 `identity`、`create()` 出的 backend 的 `base_url` / `timeout` 仍是旧快照；
- 发起一次 fake 请求，断言目标仍是旧 URL，且不会因新环境变量抛 exit 2。

如果实现者选择在 preflight 重新读取环境变量，就会重新引入第一轮的 identity/request 不一致问题；这是实现阶段的硬性 watchpoint。

### §13 处理记录与正文一致性

- §13.1 的 B1/B2 落点写成 `§11.4` / `§11.5`，但 §11 是**有序列表**，没有 11.4/11.5 子节；建议改成“§11 第 4 条 / 第 5 条”，避免读者找不到。
- §9.4 nit 12 写“`plugins.py` 模块顶部已导入 `BUILTIN_NAMES`”不准确：实际是 `plugins.py:131` 在 `_builtin_backend_names()` 内**懒导入**（注释也说明是为了 import-light / 避免循环）。修法本身正确，正文措辞要改。
- §13.2 nit 12 的表格措辞（“`plugins.py` 改用 `BUILTIN_NAMES`”）与实际修法一致；问题只在 §9.4 的“模块顶部”描述。
- §13.2 nit 13 与 §8.1 一致：确实取消了 preflight 重验，并明确“若未来放弃快照才需要重验”。
- §13 声称 19 条 nits 全部采纳；逐条对照正文，除上述 nit 12 的措辞外，其余 18 条的落点与正文一致。nit #1（未知字段静默忽略）、#3（sampling 是 qtts 白名单）、#5（per-operation timeout）、#9（响应上限）、#10（413/407）、#18（README 对照表）都能在正文找到对应段落。

### 43 条测试对第一轮 14 条必补用例的覆盖

| 第一轮必补 | 本轮测试 | 结论 |
|---|---|---|
| 1. stored design on VoiceDesign | 30 | 覆盖。 |
| 2. stored finetune on CustomVoice / transformers 回归 | 31 | 覆盖。 |
| 3. clone identity 随 ref 变化 | 36 | 有覆盖，但夹具必须构造 **prompt-less** clone（见“必须补的测试”）。 |
| 4. base URL userinfo | 26 | 覆盖。 |
| 5. 请求体精确形状 | 6–10、38 | 覆盖。 |
| 6. server task_type 错配 400 | 18 | 覆盖。 |
| 7. 413 / 502 / 503 | 39 | 覆盖。 |
| 8. `SGLANG_TIMEOUT=inf/nan` | 24 | 覆盖。 |
| 9. serve / batch `--offline` 与 resume identity | 17、33 | **部分覆盖**：batch plan offline 与 resume 有；`serve --backend sglang --offline` 没有专门用例（generic 检查在 `serve/__init__.py:205-206`）。 |
| 10. dub / audiobook smoke | 42 | 覆盖。 |
| 11. `say --script` clone + `--instruct` → exit 4 | 无 | **缺口**：现有 `script.py:460-463` 行为存在，但没有 sglang 回归用例。 |
| 12. completion / plugin 集成 | 43 | 覆盖。 |
| 13. `X-Finish-Reason: length` | 40 | 覆盖。 |
| 14. spec 构造后改坏环境变量 | 删除，改快照语义 | **取舍正确，但缺正向快照测试**（见上一节）。 |

统计：14 条中 11 条完全覆盖，1 条部分覆盖（#9），1 条缺失（#11），1 条被快照语义取代（#14）。这三项都不构成设计阻塞，但应在实现阶段补齐。

### Non-blocking nits（实现阶段应修正）

**N1. §5.3 / §11 第 5 条 / §13 B2 对 B2 的覆盖面描述过宽。**
`voice add --kind clone` 在 `_add_clone()` 中总会调用 `store.save_prompt_tensors()`（`commands/voice.py:255-296`；`voice_store.py:341-384`），正常创建的 sglang clone 音色 `prompt_sha256` 非空，identity 不会走 `ref_audio_sha256` 分支。`--materialize-clone` 只用于 `voice add --kind design`（`commands/voice.py:368`），不是 clone 的可选项。B2 实际覆盖的是：prompt-less 的旧 store、手工导入、以及 vllm-omni 的旧数据。建议把“sglang 克隆只需要 ref.wav，所以 voice add 未 materialize 也能用”改成“sglang 不要求 prompt；正常 `voice add --kind clone` 仍会生成 prompt，B2 为没有 prompt 的旧/导入音色兜底”。

**N2. §13 B2 的“vllm-omni 旧缓存一次性失效”只对 prompt-less 音色成立。**
有 `prompt.safetensors` 的 vllm-omni 音色 `prompt_sha256` 非空，identity 不变；不应写成所有旧缓存都会失效。建议改为“prompt-less 的 vllm-omni 旧缓存会一次性失效”。

**N3. `normalize_base_url()` 需要包住 `urlsplit()` / 端口解析的 `ValueError`。**
`urllib.parse.urlsplit("http://[::1")` 会抛 `ValueError`；`parsed.port` 对 `http://host:abc`、`:99999` 也会抛。当前 §3.1 的骨架没有 try/except，CLI 的 `main()` 只捕获 `QttsError` / `KeyboardInterrupt`，这些会以 traceback 形式变成 exit 1，与“非法 base URL → exit 2”的契约不一致。建议在 `normalize_base_url()` 内统一捕获并转 `UsageError`，同时显式访问一次 `parsed.port` 做范围校验；补 `http://[::1`、`http://host:abc`、`http://host:99999` 三个用例。

**N4. `batch.py` 的预检循环在 per-request `try` 之外，B1 会丢掉 manifest 行号上下文。**
当前 `batch.py:244-247` 对所有 request 先做 `preflight_voice_ref()`，而带 `manifest line/id` 的 `_line_error` / `try` 在 250 行之后。B1 的 `store.require()` 让 `voice:<missing>` 在预检阶段就抛 `InputError`，不再进入原来的 `build_plan()` try，用户会失去 `line` / `id` 信息。建议把预检调用移进 per-request `try`（在 `build_plan()` 之前），或对预检单独包一层 `_line_error`；同时可对同一 voice 做一次 memo，避免大 manifest 重复读 `voice.json`。补一条 `batch plan` 缺 voice 的错误上下文用例。

**N5. finetune 错误提示 `builtin:<speaker>` 在 Base / VoiceDesign / dashscope 上会误导。**
§9.2.1 对远程 finetune 统一提示“use `builtin:<speaker>` with the checkpoint served by this backend”。但 Base / VoiceDesign 没有 builtin 模式，dashscope 的 builtin speaker 也不是 finetune 的 speaker。建议按 `spec.models[0].kind` / `spec.name` 分支：CustomVoice 提示 `builtin:<speaker>`；Base / VoiceDesign 提示“该 checkpoint 不支持 finetune 音色，改用 clone/design 或对应模式的 server”；dashscope 提示其自身 voice 命名。补一条 Base/VoiceDesign spec 上 stored finetune 的诊断用例。

**N6. §9.4 nit 12 的 import 位置描述错误。**
`plugins.py` 并没有“模块顶部已导入 `BUILTIN_NAMES`”；实际是 `plugins.py:131` 在 `_builtin_backend_names()` 内懒导入。请把 §9.4 改成“复用 `_builtin_backend_names()`（内部懒导入 `BUILTIN_NAMES`）”。

**N7. §2 #13 的“10 种语言”与上游 11 个取值字面不一致。**
上游 `protocol.py:463-477` 的 `SUPPORTED_TTS_LANGUAGES` 是 `Auto` + 10 种具体语言。§4.3 已解释 qtts 的 `languages` 不含 `Auto`，因为 `language_supported()` 对 `auto` 直接返回 true、`build_plan()` 会把 auto 解析成具体语言；但 §2 #13 仍写“10 种语言”。建议在 §2 #13 加一句“另有 `Auto`，qtts 在客户端解析，不作为 capability 语言”。

**N8. `X-Sample-Rate` 是字符串，§7.4 原样存入 `header_sample_rate` 会导致 cross-check 永远“不一致”。**
HTTP header 取出来是 `str`；若实现直接和 `int` 的 `sample_rate` 比较，任何响应都会走 debug 分支。建议 `int(header_sr)`（失败则 `None`）后再比较，或在 §7.4 明确“解析为 int 后比较”；测试 40 应覆盖“头与 WAV 一致时不产生 mismatch debug”。

**N9. `MAX_RESPONSE_BYTES` 的读取方式与测试 41 需要调整。**
`response.read(MAX_RESPONSE_BYTES + 1)` 在 `HTTPResponse` 上可能返回少于请求的字节数（尤其 chunked / 慢速 server），单次 read 不能严格证明 body 不超过上限；建议循环读到 EOF 或累计到 `MAX + 1` 即失败。测试 41 若按字面构造 512 MiB + 1 字节会占用大量内存且很慢；建议 monkeypatch 模块级 `MAX_RESPONSE_BYTES` 为小值（例如 1024），再断言超限路径。

**N10. `audiobook` / `dub` 的 dry-run 不调用后端 `preflight`，设计“补一行即可与其它命令一致”说法不准确。**
`run_preflight()` 只在 `say` / `script compile` / `batch` 调用；`audiobook build` 非 dry-run 会通过 `SaySegmentRunner` → `say.run` 间接跑到，但 dry-run 在 `audiobook/__init__.py:486` 就返回 payload，不会执行 `sglang.preflight` 的 offline / ref 路径 / 10 MiB / ICL 检查。`dub build` 的 `resolve_voice_ref()` 会做 `preflight_voice_ref()`，但同样不跑 `run_preflight`。建议明确“audiobook/dub 的 dry-run 只做 voice 模式检查，不做 ref 文件 preflight”，或在这两处补 `run_preflight`；至少补一条 `audiobook build --dry-run --offline` 的期望行为用例。

**N11. §11 的交叉引用格式。**
§13 多处写 `§11.4` / `§11.5` / `§11.7` / `§11.11` / `§11.12`，但 §11 是 1–14 的有序列表。建议改为“§11 第 4 条”等，避免实现者/读者按子节查找失败。

**N12. 422 的 FastAPI `detail` envelope 没有在 §7.3 说明。**
上游 400 走 `speech_errors.py` 的 OpenAI envelope；但 FastAPI 请求校验失败通常返回 422 `{"detail": [...]}`，不是 `{"error": {...}}`。qtts 自组 body 类型正确时很少触发，但 §7.3 应明确“无 `error` 键时回落到截断 body / `detail` 的安全字符串化”，避免实现里 `payload["error"]["message"]` 直接 KeyError。

### 实现阶段必须盯的点

1. **HTTP 异常顺序**：先捕 `HTTPError`（它是 `URLError` 子类）再捕 `URLError`；`HTTPError` 必须 `read()` 并 `close()`；错误 message 不包含 request body、base64 参考音频或 API key。
2. **采样白名单**：只转发 `temperature` / `top_p` / `top_k` / `repetition_penalty` / `max_new_tokens`；绝不透传 `do_sample`、`speed`、`sample_rate`、`epsilon_cutoff`，也不依赖 server 对未知字段报 400。
3. **B1 五个调用点**：say（`store` 在 232 行）、script（`store` 参数）、batch（`voice_store`；按 N4 移进 try）、dub（`resolve_voice_ref` 的 `store`）、audiobook（`resolve_chapter_voice` 前）；serve 走 `say.run` 间接覆盖。`store=None` 必须保留旧行为。
4. **B2 prompt-less 夹具**：测试必须构造没有 `prompt.safetensors`、但有 `source.ref_audio_sha256` 的 clone；若用正常 `voice add --kind clone`，`prompt_sha256` 非空，测试会在 B2 代码缺失时仍然通过。
5. **B3 协议门禁**：`model_info` / `model` / `device` / `dtype_name` / `load_ms` / `capabilities` 七个属性都要在 `__init__` 存在；`load()` 用 `self` 哨兵，`release()` 清 `model`；`build_clone_prompt_items` 即使非 clone checkpoint 也必须是可调用方法。
6. **B4 URL / key**：拒绝 userinfo、query、fragment、非法 IPv6/端口；`SGLANG_API_KEY` 拒绝 CRLF；identity / recipe / `--json` / batch plan / 错误 message 都不出现 key 或 URL 密码。
7. **preflight 纯本地**：`--offline` 在 `sglang.preflight()` exit 2；ref 路径逃逸、缺失、>10 MiB、ICL 缺 `ref_text` 都在网络前 exit 4；不探测 `/health`。
8. **configured / load**：`configured()` 恒 true（客户端配置完整，不代表 server 可达）；`load()` 不发网络；dry-run 不 import `requests` / `httpx` / `torch` / `qwen_tts` / `vllm_omni`，`soundfile` 保持 lazy import。
9. **identity 全链路**：`sglang:{base_url}:{model_id}` 进入 voice identity → `cache_key` → `batch.job_key` → recipe / `--json`；同模型不同 URL、同 URL 不同模型必须不同。
10. **CLI 集成**：`completion/engine.py:51` 的 `_BACKENDS` 加 `sglang`；`plugins.py` 的 unknown-backend 错误改用 `_builtin_backend_names()` / `BUILTIN_NAMES`；`--backend` / `--backend-model` help 与 README / CHANGELOG 同步。
11. **WAV 解码**：空 body / 非 WAV / 解码失败 / 空音频 / `sr <= 0` / 非有限样本 → exit 3；多声道取均值；`X-Sample-Rate` 解析后再 cross-check，以 WAV header 为准。
12. **10 MiB 口径**：`path.stat().st_size` 与上游 base64 解码后字节数一致（`speech_limits.py:10` + `estimated_base64_decoded_size`），不要把它误写成 PCM 解码后大小；base64 / JSON 峰值内存按 ~13.3 MiB body 估算。
13. **错误映射**：400/422 → exit 4；401/403/404/407/408/429/5xx → exit 3；413 → exit 4（提示代理 body 上限）；`URLError` / `socket.timeout` / `TimeoutError` → exit 3；`--offline` → exit 2。
14. **vLLM / transformers 回归**：B2 只对 `prompt_sha256 is None` 生效；有 prompt 的 transformers / dashscope / vllm-omni identity 不变；若现有测试断言 identity 的精确字典，需要同步更新 vllm-omni prompt-less 夹具。

### 实现阶段必须补的测试

1. **`serve --backend sglang --offline` → exit 2**（generic 检查存在，但没有 sglang 用例）。
2. **`say --script` 中 clone voice + `--instruct` → exit 4，`_urlopen` 0 次**；现有 `script.py:460-463` 的通用行为需要 sglang 回归。
3. **快照语义正向用例**：`resolve_backend()` 后改坏 `SGLANG_TIMEOUT` / `SGLANG_BASE_URL`，已建 spec 的 timeout/base_url 不变，fake 请求仍打到旧 URL。
4. **B2 prompt-less 夹具**：删除 `prompt.safetensors` 后，两次不同 `ref.wav` 字节必须产生不同 `cache_key`；有 prompt 时 identity 不变（回归）。
5. **batch 缺 voice 的行号上下文**：`voice:<missing>` 的 `InputError` 必须带 `manifest line` / `id`，不能被 B1 的预检提前抛掉。
6. **stored design on CustomVoice / stored finetune on Base 或 VoiceDesign 的诊断**：exit 4，details 含 `identity` / `model_kind` / `supported`，message 不应错误建议 `builtin:<speaker>`。
7. **非法 URL 边界**：`http://[::1`、`http://host:abc`、`http://host:99999` → exit 2，无 traceback。
8. **`X-Sample-Rate` 一致/不一致**：一致时不应产生 mismatch debug；不一致时仍以 WAV 为准。
9. **`MAX_RESPONSE_BYTES`**：monkeypatch 成小值（如 1024），fake 返回 1025 字节 → exit 3，避免真的分配 512 MiB。
10. **audiobook / dub dry-run 的 offline / ref 检查**：至少明确 `audiobook build --dry-run --offline` 的期望（exit 2 或“dry-run 不验证”），并按结论加用例。
11. **422 `detail` envelope**：fake 返回 422 `{"detail":[...]}` → exit 4，message 可读、无 traceback（若实现选择支持）。

### 一句话结论

设计已通过第二轮门禁：B1–B4 均在正文闭合，可以进入实现；实现时优先修正 B2 的测试夹具与文档口径、batch 预检的行号上下文、URL 边界错误处理，并补齐 serve offline、script clone+instruct、快照正向测试这三条回归。

---
