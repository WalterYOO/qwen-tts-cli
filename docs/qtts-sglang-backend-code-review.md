# qtts sglang 后端实现审查（独立复核）

- 审查对象：分支 `WalterYOO/sglang-backend` 的未提交工作区改动。
  - 新增：`qtts_cli/backends/sglang.py`（742 行）、`tests/test_p2_sglang_backend.py`、`tests/test_p2_sglang_cli.py`
  - 修改：`backends/registry.py`、`plan.py`、`commands/say.py`、`script.py`、`batch.py`、`dub/synth.py`、`dub/__init__.py`、`audiobook/__init__.py`、`cli.py`、`completion/engine.py`、`plugins.py`、`README.md`、`CHANGELOG.md`
  - 说明：`uv.lock` 的 3148 行改动是 `uv run` 用本机镜像重写 lock 的环境噪声，未按实现变更审查，也未修改。
- 设计基线：`docs/qtts-sglang-backend-plan.md`（已批准，第二轮 `Verdict: APPROVE`）与 `docs/qtts-sglang-backend-review.md`（两轮设计审核，含 14 条必补测试与 B1–B4 watchpoint）。
- 上游：`sgl-project/sglang-omni` 0.2.0 的 `POST /v1/audio/speech` 契约。

**Verdict: APPROVE**

## 结论摘要

实现与批准设计一致，未发现会产出错误音频、错误退出码、静默复用缓存、泄露凭证或绕过协议/门禁的阻塞问题。B1（`preflight_voice_ref` 按 `voice.json.kind` 分类，五个调用点全部传 `store`）、B2（prompt-less clone identity 纳入 `ref_audio_sha256`）、B3（`TtsBackend` 协议 7 属性 + 4 方法、`load()` 哨兵、`release()` 清空）、B4（base URL userinfo / CRLF key 拒绝）都已落到代码而不是只写在文档里。三个后端（transformers / dashscope / vllm-omni）的共享回归面收窄且可解释。

仍有一些 non-blocking 的实现加固建议与测试缺口（见文末），但都不影响本次实现合入；建议在 follow-up 小步补上。两个 `tests/test_p1_project.py` 失败已确认是环境缺少 `qwen-asr`，与本次改动无关。

## 独立测试结果

| 命令 | 结果 |
|---|---|
| `uv run --frozen --extra dev pytest tests/test_p2_sglang_backend.py tests/test_p2_sglang_cli.py` | **88 passed** in ~2.1s |
| `uv run --frozen --extra dev pytest -o addopts="" -q --tb=no` | **2 failed, 1857 passed, 16 skipped, 1 warning** in ~43s（collected 1875） |

实现者报告的 `1857 passed, 2 failed, 16 skipped` 与独立复跑完全一致。

### 2 个既有失败的环境归因

失败用例：

- `tests/test_p1_project.py::test_lock_records_full_sha256_and_no_timestamp`
- `tests/test_p1_project.py::test_lock_missing_aligner_for_subtitle_fails`

结论：**环境问题，与本次改动无关，不阻塞本实现。**

证据：

1. `git diff -- qtts_cli/project.py` 为 0 行，本次未触碰 `qtts_cli/project.py`。
2. `qwen_asr` 未安装（`importlib.util.find_spec("qwen_asr") is None`），而 `qtts_cli/project.py:235-238` 在 project 请求字幕且 `qwen-asr` 不可用时抛
   `ModelError("project requests subtitles but the qwen-asr package is not installed")`。
3. 第一个用例断言 `data["aligner"] is not None`，但在缺包时 `project.lock` 提前失败；第二个用例期望 `ModelError` 消息匹配 `forced aligner`，实际消息是 `... qwen-asr package is not installed`，因此正则不匹配。

即：这两个用例需要 `--extra align`（安装 `qwen-asr`）才会通过。无需为此判定实现失败；若要在 CI 上消除噪声，应单独补 align extra，而不是修改本分支。未安装 `qwen-asr` 也不影响 sglang 后端（模块导入与 `--dry-run` 都不依赖它）。

## Blocking issues

无。

## 与批准设计的一致性（B1–B4）

| 项 | 结论 | 实现证据 |
|---|---|---|
| B1 | 闭合 | `registry.preflight_voice_ref(raw_ref, spec, store=None)` 读取 `voice.json.kind`：clone→clone、design→design、finetune→本地 `builtin` / 远程 `CapabilityError`（`registry.py:284-352`）。五个调用点全部传 `store`：`commands/say.py:284`、`script.py:429`、`batch.py:299`、`dub/synth.py:46`、`audiobook/__init__.py:428`。`serve` 经 `serve/runner.py` → `commands.say.run` 间接覆盖。`store=None` 保留旧的“voice 即 clone”语义。 |
| B2 | 闭合 | `plan.py:363-365` 仅在 `prompt_sha is None` 且 `source.ref_audio_sha256` 为非空字符串时加入 identity；`plan.py:380` 仍把 `ref_audio_sha256` 放进 `VoiceResolution`，进入 `cache_key()` 与 batch `job_key`。`test_clone_identity_includes_ref_audio_when_prompt_less` 同时验证了 prompt-less 失效与 prompt-full 不变。 |
| B3 | 闭合 | `SglangBackend.__init__` 初始化 `model_info/model/device/dtype_name/load_ms/capabilities`（`sglang.py:563-569`）；`load()` 用 `self` 哨兵并记录 `load_ms`（`sglang.py:571-576`）；`release()` 清空 `model`（`sglang.py:741-742`）；`build_clone_prompt_items` 对所有 mode 可调用（`sglang.py:578-590`）。`ensure_instance_protocol` / `ensure_instance_capabilities` 通过。 |
| B4 | 闭合 | `normalize_base_url()` 包住 `urlsplit()` 与 `parsed.port` 的 `ValueError`，拒绝 userinfo / query / fragment / 非 http(s)（`sglang.py:157-198`）；`api_key_from_env()` 拒绝 CR/LF（`sglang.py:226-236`）；identity 只含 `base_url + model_id`。测试覆盖 `http://[::1`、`:abc`、`:99999`、userinfo 与 CRLF。 |

## 实现正确性核对

### 模型推断与能力

- `parse_model_id()` 大小写不敏感、允许 `_`/`-` 与目录前缀；`0.6B-VoiceDesign` 直接 `UsageError`（exit 2）（`sglang.py:114-155`）。
- 1.7B CustomVoice → `builtin` + `supports_instruct=True`；0.6B CustomVoice → `builtin` + `supports_instruct=False`；`*-Base` → `clone`、无 instruct；`1.7B-VoiceDesign` → `design` + instruct（`sglang.py:143-152`）。
- `capabilities_for()` 的 `modes` 是单元素集合，`instruct_modes` 为 `{builtin}` 或 `{design}` 或空（`sglang.py:262-287`），与设计 §5.1 表一致；`validate_spec_models()` 通过（kind 唯一）。
- `languages` 为 10 种具体语言、不含 `Auto`；`language_supported()` 对 `auto` 返回 true，`build_plan` 在 per-segment 已解析成具体语言（`catalog.py:466-471`）。
- `strict_speakers=False` → `canonical_or_passthrough`；`builtin:vivian` 由 `ModelInfo.canonical_speaker()` 归一为 `Vivian`，未知音色原样透传并由上游 400 → exit 4。

### 配置快照与免网络

- `_sglang_spec()` 一次性读取 `SGLANG_BASE_URL` / `SGLANG_TIMEOUT` / `SGLANG_API_KEY`，通过 `create` 闭包传入；`SglangBackend.__init__` 与 `preflight` 都不再读 `os.environ`。
- `test_snapshot_config_survives_later_env_changes` 证明：`resolve_backend()` 后把环境变量改成 `http://other:9999` / `abc`，已建 backend 仍请求旧 URL、旧 timeout，且不因新环境变量抛 exit 2。第一轮担心的 identity/request 漂移被快照语义消除。
- `test_resolve_backend_imports_no_optional_runtime` 在子进程断言 `resolve_backend("sglang")` 不导入 `sglang/sglang_omni/requests/httpx/torch`；`test_say_dry_run_reports_sglang_metadata` 断言 `--dry-run` 时 `_urlopen` 调用为 0。

### 请求体精确形状

- 公共字段：`model`、`input`、`task_type`、`language`、`response_format="wav"`、`stream=False`、`seed`、白名单采样（`sglang.py:610-640`）。
- builtin：`voice` 必填，`instructions` 仅在非空且 `supports_instruct` 时发送；不含 `references` / `ref_audio` / `ref_text` / `x_vector_only_mode`。
- clone ICL：`references[0]` = `{audio_path: data URL, text: ref_text}`；**`x_vector_only_mode` 键不存在**（不是显式 `false`）；不含 `voice` / `instructions`。
- clone xvec：`references[0]` 只有 `audio_path`，`x_vector_only_mode=True`；不含 `text`。
- design：`instructions` 必填；省略 `voice` 与所有参考音频字段。
- `test_clone_icl_body` 对 base64 解码后与原始字节做相等断言；`test_builtin_body_is_exact` / `test_design_body` 对禁止键做存在性断言。

### 传输、超时与错误

- `generate()` 先捕获 `urllib.error.HTTPError`，再捕获 `URLError` / `TimeoutError`；`_http_error()` 读取并 `close()` 错误体（`sglang.py:457-498`）。
- 状态码映射与设计 §7.3 一致：400/422/413 → exit 4；401/403/404/407/408/429/5xx → exit 3；其他 4xx → exit 4；`URLError` / `TimeoutError` → exit 3；`offline` → exit 2。
- `_server_error()` 只读取响应体，截断到 500 字符并压平换行；不回显请求体（含参考音频 base64）、不回显 API key（`sglang.py:414-437`）。
- 成功响应 `_read_capped()` 循环读到 EOF，累计超过 `MAX_RESPONSE_BYTES` 即 `ModelError`（`sglang.py:440-455`），对应第一轮 N9。
- `_decode_wav()` 处理空音频、非 WAV、非有限样本、非法采样率，均 `ModelError`（exit 3）；`X-Sample-Rate` 解析为 `int` 后与 WAV 头交叉校验，不一致仅 debug（`sglang.py:290-319`、`test_finish_reason_length_and_sample_rate_cross_check`）。
- `X-Finish-Reason: length` 仍返回音频并写入 `info.finish_reason`，符合设计 §7.4。

### 克隆数据通道与安全

- `_ref_audio_path()` 对 `voice.json.source.ref_audio` 做 `resolve()` + 目录包含检查，绝对路径 / `..` 逃逸 / symlink 逃逸都会 exit 4（`sglang.py:321-349`）；`_check_reference_size()` 按解码后字节限制 10 MiB（`sglang.py:373-390`）。
- base64 膨胀与内存峰值（10 MiB → ~13.3 MiB）已在设计 §6.6 说明；实现按 `data:<media>;base64,` 发送。
- API key 只出现在 `Authorization` 头；`test_authorization_header_and_no_key_in_info` 断言 `info` 不含 key。userinfo 在 `normalize_base_url()` 阶段即 exit 2，因此 identity / recipe / batch plan / `--json` 都不会带 URL 密码。

## 共享改动回归分析

- **`plan.py`**：identity 变化只在 `kind == "clone"` 且 `prompt_sha256 is None` 时发生（`plan.py:357-366`）。带 `prompt.safetensors` 的 clone（transformers / dashscope 的正常路径，以及 vllm-omni 的常见路径）identity 不变；transformers / dashscope 行为保持。`test_clone_identity_includes_ref_audio_when_prompt_less` 显式验证了 prompt-full 的“不变”分支。
- **vllm-omni**：`require_clone_prompt=False` 且 prompt-less 的旧音色会一次性失效缓存（设计 §5.3、§13 B2 已声明）；这是语义正确的更新，且文档已把范围收窄为“prompt-less”。
- **dashscope**：`modes={builtin}`，`voice:<clone/design>` 仍在 registry 的 mode 检查处 exit 4；`voice:<finetune>` 走远程 finetune 分支并给出 dashscope 专属提示（`registry._finetune_hint`）。
- **transformers / vllm-omni**：`remote=False`，`voice:<finetune>` 映射为 `builtin` 并继续加载本地 checkpoint；原有 finetune 路径不被拦截。
- **调用点完整性**：除 `preflight_voice_ref` 的五个调用点外，`serve` 走 `commands.say.run`，`bench` / `voice preview` 不挂 `_add_backend_flags`，不属于 sglang 路径；未发现遗漏的 store 传递。
- **batch**：预检已移进 per-request `try` 并对同一 voice 做 memo（`batch.py:245`、`296-302`），缺失 voice 时保留 `manifest line 1 (a)` 上下文（`test_batch_missing_voice_keeps_manifest_line_and_id`）。

### dub / audiobook 的 preflight 位置（已评估，非阻塞）

`dub build` 与 `audiobook build` 不直接调用 `run_preflight`，只在解析阶段做 `preflight_voice_ref` + `resolve_chapter_voice`，并在顶层拒绝“远程后端 + `--offline`”（`dub/__init__.py:897`、`audiobook/__init__.py:415`）。真正的合成经 `audiobook/segments.py:410-420` 的 `say.run`，后者会执行 `build_plan()` 的 `validate_capabilities()` 与 `run_preflight()`，因此：

- 参考音频缺失/越界/>10 MiB、ICL 缺 `ref_text`、0.6B instruct 等错误仍会在合成前以 exit 4 抛出，不会产出错误音频；
- 差别只在 `--dry-run`：dub/audiobook 的 dry-run 不跑 `say.run`，因此不会提前暴露这些 sglang preflight 错误；
- 这是 dashscope / vllm-omni 既有的模式（它们同样不在 dub/audiobook 顶层调用 `run_preflight`），不是本次引入的回归。

因此列为 non-blocking（见 R2）。

## 实现阶段必须盯的点是否闭合

| watchpoint | 结论 |
|---|---|
| 不退回 `design:` / `builtin:` 内联绕过，使用 B1 共享修法 | 闭合。`preflight_voice_ref` 读 store；stored design 在 VoiceDesign spec 上通过。 |
| 若 preflight 重读环境变量会重新引入 identity/request 不一致 | 闭合。实现采用 spec 构造期快照，`__init__` / `preflight` 不读 env；有正向快照测试。 |
| 上轮 N1/N2：B2 的覆盖面措辞收窄为 prompt-less | 闭合。README/CHANGELOG 均写明“无 frozen prompt 的 clone”，并注明带 prompt 的音色行为不变。 |
| 上轮 N3：`urlsplit()` / 端口 `ValueError` 包住 | 闭合。`sglang.py:166-175` try/except + `parsed.port`；三个非法用例覆盖。 |
| 上轮 N4：batch 预检移进 per-request try + memo | 闭合。`batch.py:296-302`；manifest line/id 回归测试存在。 |
| 上轮 N5：finetune 提示按 checkpoint kind 分支 | 闭合。`registry._finetune_hint()` 对 dashscope / builtin / clone / design 分支；Base / VoiceDesign / CustomVoice 有测试。dashscope 分支本身无独立测试（见 R11）。 |
| 上轮 N6：`plugins.py` 懒导入描述 | 闭合（文档口径，不影响代码）。 |
| 上轮 N7：10 种语言 vs 上游 `Auto` | 闭合（文档口径）。 |
| 上轮 N8：`X-Sample-Rate` 解析为 int | 闭合。`_parse_header_sample_rate()`；测试覆盖一致/不一致两种。 |
| 上轮 N9：响应上限循环读取 + 小上限测试 | 闭合。`_read_capped()`；`test_response_size_cap` monkeypatch `MAX_RESPONSE_BYTES=8`。 |

## 第一轮 14 条必补测试覆盖

| 第一轮必补 | 实现测试 | 结论 |
|---|---|---|
| 1. stored design on VoiceDesign | `test_preflight_voice_ref_store_mapping`（preflight 通过）；`test_stored_design_voice_on_customvoice_is_exit_four`（反向） | 基本覆盖；缺“stored design 在 VoiceDesign server 上真的发出 `task_type=VoiceDesign` + description”的 e2e（见 R5）。 |
| 2. stored finetune on CustomVoice / Base / Design | `test_preflight_voice_ref_store_mapping`、`test_stored_finetune_on_base_gets_a_base_specific_hint` | 覆盖。 |
| 3. clone identity 随 ref 变化 | `test_clone_identity_includes_ref_audio_when_prompt_less` | 覆盖（含 prompt-full 不变分支）。未直接断 batch `job_key`，但 job_key 复用同一 identity（见 R6 的 batch 覆盖建议）。 |
| 4. base URL userinfo | `test_normalize_base_url_rejects`、`test_userinfo_url_error_never_leaks_credentials` | 覆盖。 |
| 5. 请求体精确形状 | `test_builtin_body_is_exact`、`test_clone_icl_body`、`test_clone_xvec_body`、`test_design_body`、`test_sampling_whitelist_drops_unknown_keys` | 覆盖。 |
| 6. server task_type 400 | `test_http_400_message_and_details` | 覆盖（400 映射与 message/param details）。 |
| 7. 413 / 502 / 503 | `test_http_413_has_proxy_hint`、`test_http_error_mapping`（500、503） | 413 与 5xx 分支覆盖；**502 未单列**（见 R4）。 |
| 8. `SGLANG_TIMEOUT=inf/nan` | `test_timeout_and_api_key_validation` | 覆盖（`abc/""/-1/0/inf/nan`）。 |
| 9. serve / batch offline 与 resume identity | `test_serve_offline_with_sglang_is_exit_two`、`test_say_offline_with_sglang_is_exit_two`、`test_dub_offline...`、`test_audiobook_offline...` | serve/say/dub/audiobook offline 覆盖；`batch plan --offline` 与 `batch run --resume` 身份变化无 sglang 专项用例（见 R6）。 |
| 10. dub / audiobook smoke | 仅 offline 用例（`test_dub_offline...`、`test_audiobook_offline...`） | 部分覆盖；没有用 fake transport 跑一条最短合成路径（见 R2）。 |
| 11. `say --script` clone + `--instruct` → exit 4 且 0 HTTP | `test_script_clone_with_instruct_is_exit_four_and_never_posts` | 覆盖。 |
| 12. completion / plugin 集成 | `test_completion_and_plugin_errors_list_sglang` | 覆盖。 |
| 13. `X-Finish-Reason: length` | `test_finish_reason_length_and_sample_rate_cross_check` | 覆盖（含 base64 不进 log 的间接保证）。 |
| 14. spec 构造后改坏环境变量 | `test_snapshot_config_survives_later_env_changes` | 覆盖正向快照语义。 |

统计：14 条中 9 条完全覆盖，5 条部分覆盖（#1 缺 e2e body、#3 缺 batch `job_key` 断言、#7 缺 502、#9 缺 batch offline/resume、#10 只做 offline smoke）。均非阻塞。

## Non-blocking nits

**R1. `_http_error()` 对错误响应体做无上限 `exc.read()`。**
`qtts_cli/backends/sglang.py:460`。成功路径有 `MAX_RESPONSE_BYTES` 上限，但错误体是无界读取后再截断到 500 字符；一个返回超大错误页的反向代理可能造成内存峰值。建议 `exc.read(64 * 1024)` 后再走 `_short_text()`，并与成功路径的上限语义对齐。失败场景：错误网关返回数 GB HTML。非阻塞（server 是用户配置的可信端）。

**R2. dub / audiobook 的 `--dry-run` 不跑 sglang preflight。**
`qtts_cli/dub/__init__.py:897`、`qtts_cli/audiobook/__init__.py:415` 只做 offline 检查；真正的合成在 `audiobook/segments.py:410-420` 才经 `say.run` 触发 `run_preflight`。结果：真实运行仍会 exit 4，行为正确；但 dry-run 不会提前暴露“参考音频缺失/>10 MiB/ICL 缺 ref_text/0.6B instruct”。这是既有模式（dashscope / vllm-omni 也一样），建议在 README 的 dry-run 说明里明确“dub/audiobook dry-run 只做 voice 模式检查”，或后续补一次顶层 `run_preflight`。非阻塞（不会产出错误音频）。

**R3. clone identity 信任 `voice.json.source.ref_audio_sha256`，不在请求时重算 `ref.wav` 哈希。**
`qtts_cli/plan.py:363-365`、`qtts_cli/backends/sglang.py:580-590`。正常 `voice add` / bundle 导入都会写该字段（`commands/voice.py:272`、`:480`），所以常规路径一致；若用户手工替换 `ref.wav` 而不重跑 `voice add`，identity 会停留在旧哈希，而请求体发送新字节，可能读到旧缓存。建议在 `build_clone_prompt_items()` 里对实际读取的 ref 字节做一次哈希校验，或在文档强调“替换参考音频请用 `voice add --force`”。失败场景：手工篡改 store。非阻塞。

**R4. 5xx 参数化缺少 502。**
`tests/test_p2_sglang_backend.py:617` 的参数化含 500/503，未含 502。`500 <= status <= 599` 分支已被 500/503 覆盖，502 只是网关常见值；补一条以防未来分支收窄。非阻塞。

**R5. 缺“stored design voice 在 VoiceDesign server 上发出正确 body”的 e2e。**
`tests/test_p2_sglang_backend.py:868` 只断言 preflight 通过；`test_design_body` 用的是 `design:<description>` 内联值，不是 `voice:<stored design>`。建议补一条 CLI e2e：`--voice voice:design-v --backend-model <VoiceDesign>`，断言 `task_type=VoiceDesign`、`instructions == voice.json.source.description`、`voice` 与 refs 均不出现。非阻塞（preflight + resolve 已分别覆盖）。

**R6. batch 侧缺 `--offline` 与 `--resume` 身份变化用例。**
`batch.py:653-672` 的 resume identity 检查是通用逻辑，sglang 只提供 `backend_identity`；但第一轮 #9 明确要求。建议补：`batch plan --backend sglang --offline` exit 2；以及 plan 后改 `SGLANG_BASE_URL` / `--backend-model` 再 `batch run --resume`，断言 exit 2 且 plan/status 不被改写。非阻塞（逻辑已存在且被 dashscope 用例间接覆盖）。

**R7. `_media_type()` 在 `soundfile` 失败时静默回落到 `audio/wav`。**
`qtts_cli/backends/sglang.py:351-358`。若 ref 实际是 FLAC/OGG 且 `soundfile` 不可用/读取失败，data URL 的 MIME 会写成 `audio/wav`。`soundfile` 是核心依赖、`voice add` 也会做音频准入，风险低；可改为读取文件头 magic 或在文档注明“仅支持 WAV 参考音频”。非阻塞。

**R8. `--dry-run` 的“零可选 import”只有 `resolve_backend` 子进程测试。**
`tests/test_p2_sglang_backend.py:365` 在子进程验证 `resolve_backend` 干净；`test_say_dry_run_reports_sglang_metadata` 只在进程内断言 0 次 `_urlopen`，没有子进程断言整条 `say --dry-run` 不导入 `torch/soundfile`。建议把 dry-run CLI 也放进子进程做 `sys.modules` 断言，防止未来在 dry-run 分支里引入可选 import。非阻塞（当前代码路径确实不导入）。

**R9. `X-Finish-Reason: length` 静默返回可能被截断的音频。**
设计 §7.4 只要求写入 `info.finish_reason`，实现符合设计；但用户侧没有 warning。可考虑在 `length` 时打一条 warning（“output may be truncated; raise --max-new-tokens”）。非阻塞（设计已接受）。

**R10. `--instruct` 在 clone voice 上的行为在 `say` 与 `script` 之间不一致。**
`script.py:461-463` 对 clone + instruct 显式 `CapabilityError`；`plan.py` 对 clone 直接 `doc_instruct = None`，因此 `say --voice voice:x --instruct ...` 会静默丢弃 instruct。这是既有通用行为，不是 sglang 引入；但与 `--script` 的严格性不一致，建议后续统一（要么都拒绝，要么文档说明 clone 忽略 instruct）。非阻塞。

**R11. dashscope 的 finetune 提示分支无独立测试。**
`registry._finetune_hint()` 有 `spec.name == "dashscope"` 分支，但 `test_preflight_voice_ref_store_mapping` 只覆盖 sglang 的 CustomVoice/Base/VoiceDesign。建议补一条 dashscope + stored finetune 的 details/message 断言。非阻塞（分支简单）。

## 安全与文档

- 凭证：userinfo 在 `normalize_base_url()` 阶段 exit 2 且错误信息不回显原值；CRLF key exit 2；API key 只进 `Authorization` 头，不进 identity / `info` / recipe / batch plan / `--json`。`test_userinfo_url_error_never_leaks_credentials`、`test_crlf_api_key_is_rejected`、`test_authorization_header_and_no_key_in_info` 覆盖。
- 路径注入：`_ref_audio_path()` 对绝对路径、`..`、symlink 逃逸做 resolve 后目录包含检查；参考音频读取失败/越界均 exit 4。
- 文档：`README.md` 的 sglang 行（1040、1043-1050）与 `CHANGELOG.md` 的 Added/Changed/Fixed 与实现一致；`CHANGELOG` 已把 B2 的范围写成“无 frozen prompt 的 clone”。`cli.py:65-85` 的 `--backend` / `--backend-model` help 已列出 sglang 与 checkpoint 语义。

## 最终结论

**Verdict: APPROVE。** 无 blocking issue；两个 `test_p1_project.py` 失败已归因为环境缺少 `qwen-asr`，与本分支无关。建议在后续小步处理 R1–R11，其中优先 R2（dry-run 口径）与 R6（batch offline/resume 回归），其余为测试补强与文档口径。
