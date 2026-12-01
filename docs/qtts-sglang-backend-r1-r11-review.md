# qtts sglang 后端 R1–R11 修复复核

- 复核基线：`c56316d feat(backends): add sglang TTS backend over SGLang-Omni`
- 复核范围：`git diff c56316d` 的未提交修改，以及 `docs/` 下未跟踪文档
- 约束：本次只写本审核文件；未修改代码、测试、设计文档或 `uv.lock`，未 commit

**Verdict: APPROVE**

## 结论摘要

R1–R11 的主体修复都已落到代码和测试，而不是只改文档。R1、R3（有 `ref_audio_sha256` 的 profile）、R4、R5、R6、R7、R8、R10、R11 闭合；R2 按实现者声明的范围（参考音频存在/≤10 MiB、ICL `ref_text`）闭合，但 dry-run 的合成 plan 没有 instruct，仍有一个非阻塞的校验缺口；R9 只在直接 `say` 路径闭合，`batch`/`audiobook`/`dub` 没有把 `say.run()` 返回的 warning 继续上抛，属于非阻塞的可见性缺口。

未发现会产出错误音频、错误退出码、静默复用有哈希 profile 的缓存、泄露凭证或绕过协议/门禁的阻塞问题。两个 `tests/test_p1_project.py` 失败已独立确认为环境缺少 `qwen-asr`，与本分支无关。

## 独立测试结果

| 命令 | 结果 |
|---|---|
| `uv run --frozen --extra dev pytest -q tests/test_p2_sglang_backend.py tests/test_p2_sglang_cli.py` | **106 passed**（JUnit: 106 tests, 0 failures, 0 errors, 0 skipped） |
| `uv run --frozen --extra dev pytest -q` | **1893 collected: 1875 passed, 2 failed, 16 skipped** in 49.8s |

实现者报告的 `106 passed` 与 `1875 passed, 2 failed, 16 skipped` 均与独立复跑一致。测试过程使用 `--frozen`，`git status` 中没有 `uv.lock` 变更。

聚焦测试从上一轮的 88 条增至 106 条，新增 18 条，覆盖 R1–R11 中除 R10（仅补回归测试）外的每项修复。

### 两个既有失败的环境归因

失败用例：

- `tests/test_p1_project.py::test_lock_records_full_sha256_and_no_timestamp`
- `tests/test_p1_project.py::test_lock_missing_aligner_for_subtitle_fails`

实际错误：

```text
qtts_cli.errors.ModelError: project requests subtitles but the qwen-asr package is not installed
AssertionError: Regex pattern did not match.
Expected regex: 'forced aligner'
Actual message: 'project requests subtitles but the qwen-asr package is not installed'
```

独立证据：

1. `git diff c56316d -- qtts_cli/project.py` 为 0 行；本分支未修改 `qtts_cli/project.py`。
2. `importlib.util.find_spec("qwen_asr") is None`，当前环境未安装 `qwen-asr`（需要 `--extra align`）。
3. 两个失败都发生在 `project.lock` 的 aligner 预检处，而不是 sglang 后端或共享改动路径。

结论：**环境问题，与本次 R1–R11 修改无关；不需要为此安装重量级依赖来判定本分支。**

## R1–R11 逐项结论

| 条目 | 状态 | 结论 |
|---|---|---|
| R1 错误体有界读取 | 闭合 | `_http_error()` 使用 `exc.read(MAX_ERROR_BODY_BYTES)`；新增测试断言只读一次 64 KiB。 |
| R2 dry-run voice preflight | 闭合（声明范围） | `BackendSpec.preflight_resolved` 仅 sglang 为真；audiobook/dub 在 dry-run 解析 voice 后调用 `preflight_resolved_voices()`；其他后端早退。合成 plan 的 `instruct=None`，不覆盖 instruct 校验（见 N2）。 |
| R3 参考音频哈希 | 闭合（有 hash 的 profile） | 哈希针对实际读取并发送的 `payload`；正常 `voice add` 路径的 hash 与 `ref.wav` 一致。旧 profile 无字段时跳过，符合批准设计的兼容策略（见 N4）。 |
| R4 5xx 参数化补 502 | 闭合 | 参数化加入 502；实现本来就走 `500 <= status <= 599` 分支。 |
| R5 stored design + VoiceDesign e2e | 闭合 | 新 e2e 断言 `task_type=VoiceDesign`、`instructions == source.description`、body 无 `voice`/`references`。 |
| R6 batch offline / resume identity | 闭合 | `batch plan --offline` exit 2 且不建 run dir；`--resume` 在 URL/model 变化时 exit 2 且 plan/status 字节不变。 |
| R7 magic MIME 判断 | 闭合 | 不再依赖 `soundfile`；RIFF/WAVE、FLAC、OggS、ID3、MPEG frame sync 均有测试。边界误判见 N5。 |
| R8 dry-run 子进程零可选 import | 闭合 | 子进程跑完整 `say --dry-run --backend sglang`，断言不 import `torch/qwen_tts/qwen_asr/vllm_omni`；未断言 `soundfile`/`sglang_omni`（N7）。 |
| R9 finish_reason warning | 部分闭合 | 直接 `say`（含 `say --script`）的 `--json` 与人类可读摘要均可见；`batch`/`audiobook`/`dub` 丢弃了内部 `say.run()` 的 warnings（N1）。 |
| R10 clone + instruct | 闭合（前提成立） | 现有 `validate_capabilities()` 已在 `build_plan()` 阶段 exit 4；新测试断言 exit 4 且零 HTTP，不需要额外代码。 |
| R11 dashscope finetune hint | 闭合 | 新测试覆盖 dashscope + stored finetune 的 message/details/identity。 |

## 详细核查

### R1：错误响应体

`qtts_cli/backends/sglang.py:462-472` 现在是：

```python
raw = exc.read(MAX_ERROR_BODY_BYTES)  # 64 KiB
```

并在 `finally` 中关闭 `HTTPError`。`test_http_error_body_read_is_bounded`（`tests/test_p2_sglang_backend.py:689-704`）用一个 4 MiB 的 tracking body 断言 `read_sizes == [sg.MAX_ERROR_BODY_BYTES]`，同时断言最终 message 小于 1024 字符。该修复没有改变 400/422/413 与 401/403/404/407/408/429/5xx 的映射。

### R2：`preflight_resolved` 与 dry-run

- `BackendSpec.preflight_resolved` 默认 `False`（`qtts_cli/backends/base.py:92`），只有 sglang spec 设为 `True`（`qtts_cli/backends/registry.py:184`）。因此 dashscope/vllm-omni/transformers/plugin 的 dry-run 行为没有被改变。
- `preflight_resolved_voices()`（`registry.py:400-423`）对每个去重后的 resolved voice 构造
  `SimpleNamespace(voice=voice, segments=[], instruct=None)` 并调用 `run_preflight()`。
- audiobook 在 voice 解析后、`_dry_run_payload()` 前调用（`qtts_cli/audiobook/__init__.py:440-445`）；dub 在 `resolutions` 解析后、媒体预检前调用（`qtts_cli/dub/__init__.py:917-922`）。两处都在写文件/建目录等副作用之前。
- 该路径确实能捕获：clone 参考音频缺失、>10 MiB、ICL 缺 `ref_text`，以及 design 缺 description；`test_audiobook_dry_run_runs_sglang_preflight` 与 `test_dub_dry_run_runs_sglang_preflight` 验证了缺失 `ref.wav` 时的 exit 4 和补齐后的 exit 0。
- 残留缺口：合成 plan 的 `instruct=None`，因此 audiobook 的 chapter `instruct`、dub 的 cue `instruct` 以及 0.6B CustomVoice + `--instruct` 不会被 dry-run 的 `preflight_instruct()` 检查。实际合成仍会在 `build_plan()`/`validate_capabilities()` 处 exit 4，所以不会产出错误音频；这是非阻塞的 dry-run 覆盖缺口。

### R3：参考音频完整性

`qtts_cli/backends/sglang.py:585-612`：

1. `_ref_audio_path()` 解析并限制在 voice 目录内。
2. `_check_reference_size()` 用 `stat()` 检查 ≤10 MiB。
3. `_read_reference()` 只读取一次实际文件字节。
4. `hashlib.sha256(payload)` 与 `source["ref_audio_sha256"]` 用 `hmac.compare_digest()` 比较。
5. `_data_url(payload)` 使用同一份 `payload`，因此校验的确实是最终发送的字节，没有二次读取或“校验 A、发送 B”。

正常路径的 `source.ref_audio_sha256` 来自 `voice add` 的 `staged_ref`（`qtts_cli/commands/voice.py:272`），而 `staged_ref` 就是最终复制的 `ref.wav`；`voice add` 不会在计算 hash 后转码该文件，所以不会出现“hash 是原输入、发送的是转码 WAV”的误报。

`legacy` profile 缺字段时跳过，是批准设计明确接受的兼容策略（`docs/qtts-sglang-backend-plan.md:1178-1179`：无法凭空生成，退化为旧行为）。它仍有一个残余风险：旧 profile 的 `ref.wav` 被手工替换时，cache key 没有 ref hash，可能复用旧音频；这属于已知兼容边界，不是本次引入的回归。若要彻底关闭，需要在 `resolve_voice()` 对 `prompt_sha is None` 时实时计算实际 `ref.wav` 哈希，或强制旧音色重新 `voice add`。

其他观察：

- 错误 details 含有 `path: str(path)` 绝对路径（`sglang.py:599-605`）。CLI 用户本来能看到自己的路径，风险低；若要收紧，可改为 voice 名或相对路径。
- `hmac.compare_digest(actual, expected)` 在 `expected` 含非 ASCII 字符时会抛 `TypeError`，而不是 `InputError`。正常 `voice add` 写入的是 64 位十六进制，不会触发；损坏的 `voice.json` 才可能触发。
- 性能：单次 `build_clone_prompt_items()` 只读一次 10 MiB 文件并做一次 SHA-256，成本可接受；但 audiobook/dub 的 `SaySegmentRunner` 每个段落都重新调用 `say.run()`，`prompt_cache` 是 `say.run()` 的局部变量，因此每个段落都会重新读取/哈希参考音频。10 MiB、数千段落时会有可测量的额外 I/O/CPU，建议后续把 prompt cache 提升到 `SaySegmentRunner` 级别，或接受当前成本。

### R4：5xx

`tests/test_p2_sglang_backend.py` 的错误映射参数化加入了 `(502, ModelError, 3)`；实现 `sglang.py:486-487` 的 `500 <= status <= 599` 分支覆盖 502、503 等。没有行为变化。

### R5：stored design e2e

`test_say_stored_design_on_voicedesign_sends_description` 使用 `voice:design-v`（`voice.json.kind=design`、`source.description`）和 `VoiceDesign` checkpoint，断言：

- `task_type == "VoiceDesign"`
- `instructions == source.description`
- body 中没有 `voice` 与 `references`

这补上了上轮“preflight 通过但未验证实际 body”的缺口。

### R6：batch

- `test_batch_plan_offline_with_sglang_is_exit_two` 断言 exit 2 且 run dir 不存在。
- `test_batch_resume_rejects_sglang_identity_change` 先 `batch plan`，再分别修改 `SGLANG_BASE_URL` 和 `--backend-model`，断言两次 `batch run --resume` 都 exit 2，且 `plan.json`/`status.jsonl` 字节不变。

测试没有断言错误 message/details，但核心行为（身份变化拒绝、无写入）已被锁定。

### R7：MIME magic

`_media_type(payload)`（`sglang.py:347-360`）当前判断顺序：

- `RIFF` + `WAVE` → `audio/wav`
- `fLaC` → `audio/flac`
- `OggS` → `audio/ogg`
- `ID3` → `audio/mpeg`
- `0xFF` + 高 3 位全 1 → `audio/mpeg`
- 其他 → `audio/wav`

测试覆盖 WAV/FLAC/OGG/ID3/MPEG frame sync/未知字节。边界误判风险见 N5。

### R8：dry-run 子进程

`test_say_dry_run_imports_no_optional_runtimes` 在子进程中调用完整 `main(["say", "--dry-run", ...])`，断言 `torch/qwen_tts/qwen_asr/vllm_omni` 都不在 `sys.modules`。这比仅测 `resolve_backend()` 更接近真实 CLI 路径，且 `rc == 0` 防止“提前失败所以没 import”的假阳性。测试没有把 `soundfile`、`sglang_omni` 放进 forbidden 集合；`soundfile` 是核心依赖，不算可选运行时，`sglang_omni` 理论上也不应被 import，建议后续补上断言（N7）。

### R9：finish_reason warning

`commands/say.py:567-571` 在非缓存生成且 `finish_reason == "length"` 时追加 warning，`618` 合并到既有 `warnings`，最终进入 `payload["warnings"]`（`say.py:882`）和人类可读 formatter。`--json` schema 没有新增字段，方向正确。

但 warning 只存在于 `commands/say.py` 的内部返回值；以下路径丢弃了它：

- `batch.py:577` 调 `say_run()` 后没有保留返回值；
- `audiobook/segments.py:420` 调 `say_run()` 后只取 `sample_rate/duration/dtype/device/languages`，没有读取 `payload["warnings"]`；
- dub 使用同一个 `SaySegmentRunner`（`dub/synth.py:19-20`、`dub/__init__.py:1029`），因此同样丢失。

直接 `say`（包括 `say --script`）的用户能看到警告；`batch`/`audiobook`/`dub` 的用户看不到。README `README.md:1052` 的“`--json` 与人类可读摘要都会显示”应限定为直接 `say`，或让内部调用方采集 warnings。见 N1。

### R10：clone + instruct 前提

`plan.build_plan()` 在生成前调用 `validate_capabilities()`（`qtts_cli/plan.py:624` 起）；Base 的 `supports_instruct=False`，因此 `say --voice voice:alice --instruct happy` 在 `validate_capabilities()` 处抛 `CapabilityError`，不会创建 backend 或发 HTTP。新测试 `test_say_clone_with_instruct_is_rejected` 断言 exit 4、`calls.calls == []`、message 含 `--instruct`，前提成立，无需改代码。

### R11：dashscope finetune hint

`test_preflight_voice_ref_dashscope_finetune_hint` 覆盖 dashscope + stored finetune，断言 message 含 “dashscope cannot load local finetune checkpoints” 与 `builtin:<voice-id>`，并断言 details 的 `backend`/`kind`/`identity`。上轮 R11 闭合。

## 共享改动与回归面

### `BackendSpec.preflight_resolved`

新增字段默认 `False`，只有 sglang spec 显式设 `True`。`preflight_resolved_voices()` 在 `spec.preflight is None or not spec.preflight_resolved` 时直接返回，因此：

- transformers：无 `preflight`，且默认 false，行为不变；
- dashscope：有 `preflight` 但默认 false，dry-run 不新增调用；
- vllm-omni：有 `preflight` 但默认 false，dry-run 不新增调用；
- plugin：默认 false，行为不变。

该字段是可选的扩展点，没有改变 `TtsBackend` 协议本身；`BackendSpec` 的现有构造均使用关键字参数，新增字段不构成内部回归。

### `plan.resolve_voice()` 的 ref identity

`qtts_cli/plan.py:363-365` 只在 `kind == "clone"`、`prompt_sha is None` 且 `source.ref_audio_sha256` 为非空字符串时加入 identity。回归面：

- transformers：`require_clone_prompt=True`，正常 clone 有 `prompt.safetensors`，identity 不变；
- dashscope：clone 在 mode 检查处已被拒绝，不受影响；
- vllm-omni：`require_clone_prompt=False`，prompt-less 旧音色会一次性失效缓存，这是设计声明的修正，不是回归；
- sglang：同样 prompt-less 音色失效旧缓存；有 prompt 的音色 identity 仍以 prompt 为准；
- 远程 plugin：若 `require_clone_prompt=False`，也会受到同样的 ref hash 变化影响；设计只点名 sglang/vllm-omni，建议在 README 或 plugin 文档里补一句（非阻塞）。

`VoiceResolution.to_dict()` 仍始终带 `ref_audio_sha256`，因此 batch `job_key`（`batch.py:368-380`）对 ref 变化的敏感性与设计一致。

### `preflight_voice_ref(store=...)` 调用点

已确认 5 个直接调用点全部传 store：

- `commands/say.py:284`
- `script.py:429`
- `batch.py:299`
- `dub/synth.py:46`
- `audiobook/__init__.py:428`

`serve` 经 `serve/runner.py` → `commands/say.run()` 间接覆盖；`takes`/`bench`/`voice preview` 没有挂 `_add_backend_flags`，不属于 sglang 路径。未发现遗漏的调用点。`store=None` 仍保留旧的“voice 即 clone”语义，兼容第三方调用。

## Blocking issues

无。

## Non-blocking issues

**N1. R9 warning 未透出到 batch/audiobook/dub。**
`qtts_cli/batch.py:577`、`qtts_cli/audiobook/segments.py:420` 丢弃 `say_run()` 返回值；dub 复用 `SaySegmentRunner`。直接 `say` 的 `--json`/人类输出可见，但这三个入口看不到 `finish_reason=length` 警告。修法：内部调用方收集 `payload["warnings"]` 合并到各自的 warnings/manifest，或明确把 README/CHANGELOG 的范围限定为直接 `say`。不影响音频正确性或退出码，非阻塞。

**N2. R2 合成 plan 不包含 instruct。**
`registry.py:419` 构造 `SimpleNamespace(..., instruct=None)`，因此 dry-run 不会检查 audiobook chapter instruct、dub cue instruct、0.6B CustomVoice + `--instruct`。实际 `build_plan()` 仍会 exit 4；如果希望 dry-run 与真实运行同样严格，应把章节/cue 的 instruct 传入合成 plan，或在 preflight_resolved 里显式调用 `validate_capabilities()`。非阻塞。

**N3. R2 测试只覆盖“缺 ref.wav”。**
`test_audiobook_dry_run_runs_sglang_preflight` 与 `test_dub_dry_run_runs_sglang_preflight` 没有覆盖 >10 MiB 与 ICL 缺 `ref_text`，虽然代码路径存在。建议补两条参数化用例，锁定 dry-run 的完整声明范围。非阻塞。

**N4. R3 legacy profile 仍可能静默复用缓存。**
旧 profile 缺 `source.ref_audio_sha256` 时，`plan.resolve_voice()` 的 identity 不含 ref hash，`build_clone_prompt_items()` 跳过校验；手工替换 `ref.wav` 可能命中旧 cache。批准设计明确接受这一兼容退化（`plan.md:1178-1179`），因此不阻塞；若要彻底关闭，建议在 `prompt_sha is None` 时实时计算实际 ref hash，或要求旧音色重新 `voice add`。

**N5. R7 magic 的边界误判。**
`RIFF` 非 `WAVE`（如 AVI/WebP）会回落 `audio/wav`；`ID3` 也可能是 AAC；`0xFF 0xE0` 掩码也会匹配 AAC ADTS（`0xFF 0xF1`），被标成 `audio/mpeg`。这些只是发送给服务端的 MIME hint，错误通常由上游 400 兜底；若要收紧，建议只对已知音频容器声明 MIME，或增加 RIFF 非 WAVE、ADTS 的反例测试。非阻塞。

**N6. R3 错误 details 暴露绝对路径，且非 ASCII hash 会 TypeError。**
`sglang.py:599-605` 带 `path` 绝对路径；建议改为 voice 名或相对路径。`hmac.compare_digest()` 对非 ASCII `expected` 会抛 `TypeError`，正常 `voice add` 不会产生这种值；可在比较前校验 64 位十六进制。非阻塞。

**N7. R8 的 forbidden 集合不包含 `soundfile`/`sglang_omni`。**
当前测试已覆盖实现者声明的四个模块；`soundfile` 是核心依赖而不是可选运行时，但上轮 R8 的措辞包含它，若也要锁定可在测试里一并断言；`sglang_omni` 更值得加入 forbidden 集合。非阻塞。

**N8. R6 用例没有断言错误 message/details。**
当前只断言 exit 2 与 plan/status 不变；建议断言错误里出现 `backend_identity` 或 `SGLANG_BASE_URL`，避免未来在其他 exit 2 路径上出现假阳性。非阻塞。

## 实现阶段必须盯的点

1. **R9 的传播语义**：如果产品要求 `batch`/`audiobook`/`dub` 也显示截断警告，必须在 `batch._execute_job()`、`SaySegmentRunner.synthesize()` 中保留并合并 `say.run()` 的 `warnings`；否则把 README/CHANGELOG 明确限定为直接 `say`。
2. **R2 dry-run 的 instruct 口径**：决定 dry-run 只验证参考音频/ICL，还是也验证 instruct；若后者，合成 plan 不能固定 `instruct=None`。
3. **R3 legacy 迁移**：保持当前“跳过 + 文档提示”可以接受，但不要在 README 中承诺旧 profile 也会因替换 ref 而 exit 4；若要强保证，需实时计算实际 hash 或强制重新 `voice add`。
4. **R7 MIME 兜底**：保留未知格式回落 `audio/wav` 的上游 400 兜底，避免把非音频字节误判为可接受容器；补 RIFF 非 WAVE/ADTS 边界测试。
5. **R8 的零 import 断言**：如果未来加入 `sglang_omni` 或 `soundfile` 的懒加载，扩展 forbidden 集合，防止 dry-run 回归。

## 最终结论

**Verdict: APPROVE。** R1–R11 的实现主体与批准设计一致，未发现阻塞问题；两个 `test_p1_project.py` 失败为环境缺少 `qwen-asr`，与本分支无关。R9 的 batch/audiobook/dub 透出与 R2 dry-run 的 instruct 覆盖是仅有的两个非阻塞缺口，建议在后续小步或文档中明确。
