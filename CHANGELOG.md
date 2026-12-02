# Changelog

本项目的所有重要变更记录在此文件。

格式遵循 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/)，
版本号遵循 [Semantic Versioning](https://semver.org/lang/zh-CN/)。

## [0.4.5] - 2026-12-02

### Added

- **`sglang` 真流式**：`qtts serve` 的 OpenAI 流式请求（`stream_format: audio|sse`）现在向 sglang-omni 发送 `stream=true` + `response_format=pcm`，按 chunked 响应的到达节奏读取 s16le mono PCM，转成 float32 后立即喂给 `sink`/编码器；首块延迟从“整句合成完”降到服务端首个音频块。`say.run(sink=...)` 仅在 sink 存在时选择 `generate_stream()`，普通 CLI/batch 仍走整段 WAV。流结束后 best-effort `GET /v1/audio/speech/{request_id}` 取 `finish_reason`（1 秒上限、不计入 `generate_ms`；`length` 仍触发截断 warning）；校验 `X-Channels`/`X-Bit-Depth` 为 mono/s16，缺失 `X-Sample-Rate` 时按 24 kHz 并 warning；服务端忽略 `stream` 返回 WAV（含 octet-stream 的 RIFF）时按单块处理，仅当 400/422 指向 `stream`/`pcm`/`response_format` 才回退整段 WAV，其他输入错误不重试。`say.run(sink=...)` 在每块之间响应 `cancel_check`，失败时自行 `sink.abort()`。

## [0.4.4] - 2026-12-01

### Added

- **内置 `sglang` 后端**：`say`/`script compile`/`batch`/`serve`/`audiobook`/`dub` 新增 `--backend sglang`，通过 `sglang-omni` 的 OpenAI 兼容 `POST /v1/audio/speech` 合成。`--backend-model` 选择一个服务端 checkpoint（`Qwen3-TTS-12Hz-{0.6B,1.7B}-CustomVoice`、`{0.6B,1.7B}-Base`、`1.7B-VoiceDesign`），每个 checkpoint 只暴露一种模式（builtin/clone/design）。clone 支持 xvec 与 ICL（后者要求 `ref_text`），参考音频以 base64 data URL 发送且上限 10 MiB；1.7B CustomVoice 与 VoiceDesign 支持 `--instruct`。采样仅转发 `temperature`/`top_p`/`top_k`/`repetition_penalty`/`max_new_tokens`。HTTP 由标准库 `urllib` 实现，不引入第三方依赖；模块导入、`--dry-run` 与 `plugins list` 不联网也不导入任何 TTS 运行时。配置：`SGLANG_BASE_URL`（默认 `http://localhost:8000/v1`，与 `QTTS_OPENAI_BASE_URL` 一致须带 `/v1`）、`SGLANG_TIMEOUT`（默认 600s）、可选 `SGLANG_API_KEY`（Bearer）。错误映射：400/422/413→4，401/403/404/407/408/429/5xx/连接失败→3，`--offline`→2。
- `qtts serve`、shell 补全与“未知后端”提示均列出 `sglang`。

### Changed

- **`voice:<name>` 预检按存储类型分类（B1）**：`preflight_voice_ref()` 现在读取 `voice.json.kind`，把 stored design 映射为 `design:`、stored finetune 映射为 `builtin`（本地后端）或在远端后端直接以退出 4 拒绝，并附带该后端的 finetune 提示（例如 Base 服务器提示改用 clone/CustomVoice，而不是给出错误的 `builtin:<speaker>` 建议）。`say`/`script compile`/`batch`/`audiobook`/`dub` 的所有调用点都传入 store。
- `audiobook build` 与 `dub build` 在解析后端后立即拒绝“远程后端 + `--offline`”（退出 2），与 `say`/`serve` 一致，不再等到后续阶段。
- **dub/audiobook `--dry-run` 执行 sglang voice preflight**：两者的 dry-run 只持有已解析的 `VoiceResolution`、不构建 `GenerationPlan`；新增 `spec.preflight_resolved` 与 `preflight_resolved_voices()`，`sglang` 在 dry-run 阶段就检查参考音频存在/≤10 MiB 与 ICL `ref_text`。其他后端的 dry-run 行为不变。
- **`X-Finish-Reason: length` 用户可见 warning**：`say` 在 `warnings`（`--json` 与人类可读摘要）中提示音频可能被截断、必要时提高 `--max-new-tokens`；JSON schema 不变。

### Fixed

- **无 frozen prompt 的 clone 缓存身份（B2）**：只依赖 `ref.wav` 的后端（`sglang`/`vllm-omni`）在 `prompt_sha256 is None` 时把 `source.ref_audio_sha256` 纳入 voice identity，从而进入 `cache_key()` 与 batch `job_key`。替换参考音频会使旧缓存失效；带 `prompt.safetensors` 的音色行为不变。
- **sglang clone 参考音频完整性**：请求前重算实际 `ref.wav` 的 sha256，与 `voice.json.source.ref_audio_sha256` 不一致时退出 4，并提示重跑 `qtts voice add ... --force`，避免手工替换文件后仍以旧身份复用缓存（旧 profile 无该字段时跳过校验）。
- **sglang 错误响应体与参考音频 MIME**：错误体最多读取 64 KiB（与成功路径的上限语义一致），不再无界读取；参考音频 MIME 改为按文件头 magic（RIFF/WAVE、FLAC、OggS、ID3/MPEG）判断，soundfile 不可用或读取失败时也不会把 FLAC/OGG/MP3 误标为 `audio/wav`。

## [0.4.3] - 2026-11-26

### Added

- **六种音频格式**：`audio_io` 新增 `mp3`/`opus`/`aac`/`pcm`，与 `wav`/`flac` 一起用于 `say --format`、`voice preview --format`、`project init --format`、takes 产物与 `takes promote`（仍为 copy-only，目标格式必须与作业一致）；`--stdin --jsonl`、脚本 `defaults.format` 与 `batch` manifest 的 `format`/`out` 后缀也同步接受六种。新增 `qtts_cli/codecs.py` 统一封装 ffmpeg：`mp3`=`libmp3lame`、`opus`=`libopus`（Ogg）、`aac`=`aac`（ADTS）；`pcm` 为 signed 16-bit little-endian mono @ 24 kHz，纯 numpy 无需 ffmpeg。整文件 `wav`/`flac` 仍由 soundfile 写出；流式 `flac` 与其他流式有损格式一样走 ffmpeg。ffmpeg 仍是可选外部依赖，缺失时仅在实际用到它的格式时报 `ModelError`（退出 3 / OpenAI 503），普通 `wav`/`flac`/`pcm` 输出不受影响。
- **OpenAI `response_format` 扩展**：`/v1/audio/speech` 接受 `wav`/`flac`/`mp3`/`opus`/`aac`/`pcm`；原生 `/v1/jobs` 的 `format` 同步扩展。
- **真·分段流式**：`say.run(sink=...)` 在每段合成完成后回调；`qtts serve` 的 OpenAI 端点新增 `stream_format: "audio"`（`Transfer-Encoding: chunked` 原始音频）与 `stream_format: "sse"`（`speech.audio.delta`/`speech.audio.done`/`speech.audio.error` + `data: [DONE]`）。首块在首段合成后立即发送；mp3/opus/aac/flac 使用每请求一个常驻 ffmpeg 进程，opus 保持单个连续 Ogg 流。`stream_format` 缺省时仍是原来的全量 `Content-Length` 响应。
- **原生流式下载**：`GET /v1/jobs/{id}/audio?stream=1` 以 chunked 方式分块返回已完成音频。
- 流式/有损作业照常发布 `audio.<fmt>` 产物并参与 `--keep-jobs` 留存；流式请求使用 `pin` 防止下载期间被清理。客户端断开或取消会停止后续分段并回收 ffmpeg。

### Changed

- `/v1/audio/speech` 的 `pcm` 统一重采样到 24 kHz；SSE 的 `speech.audio.done` 目前返回零值 `usage`（无 token 计数）。
- `takes promote` 的 `--format`/后缀校验改为六种格式，但仍不转码。

## [0.4.2] - 2026-11-13

### Added

- **btts design recipe 导入**：`voice import-btts` 新增 `--design-mode auto|recipe|clone`。默认 `auto` 将 design 音色离线导入为 qtts `kind=design` recipe，不 scan 模型、不跑 ASR；clone 音色仍按原路径导入。显式 `--auto-ref-text`/`--ref-text`/`--asr-model`/`--mode`/`--model` 时自动按 `clone` 处理以兼容旧调用；`recipe|auto` 与 clone-only 选项互斥（退出 2）。recipe 保留 instruction（含 identity fallback）、structured、模板、seed/cfg/max_new_tokens、内嵌 `design.yaml` 与哈希，并明确 `acoustic-equivalence-not-possible`，不重放 btts seed/cfg。
- **btts 模板别名与 4 个新模板**：6 个 btts 模板 ID 与 `btts/...` 被 canonicalize 为 `qtts/...`；新增 `qtts/zh-documentary-narrator/v1`、`qtts/zh-anime-character/v1`、`qtts/en-audiobook-narrator/v1`、`qtts/en-game-character/v1`，`design init` 使用各自 starter。btts 词表 token 全部进入 qtts compiler（含 `far_field`/`far_mic`）。
- **`voice import-btts --dry-run`**：只做 bundle 解析、选择、冲突/互斥与离线 ref admission；不写 store/staging、不 scan 模型、不加载 TTS/ASR。存在 pending journal 时拒绝 dry-run。
- **btts 多音色 journal**：新增 `voice_import_journal.py` 与 `.btts-import.json`/`.btts-import.lock`，覆盖 backup/replace/restore/staging 清理崩溃窗口，恢复过程幂等；`source.btts` 增加 tags、consent、defaults.direction、truncations（超长字段含 sha256）、basename-only bundle 与 preview hash；`voice preview` 覆盖后更新 `source.preview.origin="qtts"`。

### Changed

- **BREAKING**：`voice import-btts` 对 design 音色的默认行为从“必须给 ref 文本并导入 clone”改为“导入 recipe”；需要旧行为请显式 `--design-mode clone` 并配合 `--auto-ref-text`/`--ref-text`/`--mode xvec`。`--mode` 默认值改为 `None`，仅在 clone 路径生效。
- `consent.license` 从 `btts:<model license>` 改为 `btts-import`；btts 模型许可证完整保留在 `source.btts.license`。

### Fixed

- **btts import journal fail-closed 加固**：`schema_version` 必须是整数 `1`，`committed` 与各 entry flag 必须是布尔值，`committed=true` 要求所有 entry `installed=true`；`existing_path` 必须与 target 仅大小写不同；`restored/staging_removed` 但 backup 仍存在、`backup_done` 且 target 与 backup 同时存在、`existing_path` 指向其他真实音色等组合一律 fail-closed，保留 journal、backup 与 target。修复替换导入回滚时可能丢失旧 profile 的路径。
- **并发导入**：等待导入锁期间重新核对 store，目标被其他进程改变时拒绝提交；`finally` 只在没有 pending journal 时清理 staging，避免把恢复所需状态误删。

## [0.4.1] - 2026-11-12

### Added

- **多音色归档**：`voice export --all --out-dir DIR` 与 `voice import-bundle DIR [--force] [--dry-run]`。bundle 目录以 `bundle.json`（`format="qtts-voice-bundle"`、`bundle_schema_version=2`）索引若干单音色 `.qttsvoice`（archive schema 1 不变），逐个记录 `name/kind/archive/sha256/size`。导出/导入都先 staging 全部归档再统一发布，失败整体回滚；导出写 `.bundle-export.json`、导入写 `.bundle-import.json`，崩溃后自动恢复（发布中回滚、已提交保留）。拒绝大小写冲突、symlink、非托管文件、大小/哈希不符；导入 `--dry-run` 只校验不落盘。
- **`design prune RUN_DIR --keep N`**：按 report 排序保留前 N 个候选，其余进入一等 `pruned` 状态（`run.json` 记录 `pruned/pruned_sha256`，`wav/recipe=null`）。默认 dry-run，`--yes` 才执行；两阶段 `.prune/<uuid>` 移动 + 原子重写 manifest，异常恢复，启动时按 journal 修复中断状态；拒绝 symlink 目录/候选。report/CSV 将 pruned 候选排在最后且不参与 best/missing_full 统计。
- **check/bench 声学指标（opt-in）**：`check --qc-metrics basic|full`（另支持 `--qc-recipe`、`--hnr-backend`）与 `bench --qc-metrics basic|full`。结果写入嵌套 `qc`（check 为单个 `metrics`，bench 为 `qc.cases[]`），只报告，不改变 CER/WER 门禁与退出码；`--qc-recipe` 未配 `--qc-metrics` → 2，bench 与 `--dry-run` 同用 → 2。
- **多语言设计模板**：`design init --language ja|ko|de|fr|ru|pt|es|it` 与对应 `qtts/<lang>-podcast-host/v1` 模板；非中文模板用英文 renderer 编译，lint 接受 10 种语言并按模板语言校验。
- **Windows run 锁**：`design explore` 的 `.lock` 在 Windows 使用 `msvcrt.locking(LK_NBLCK)`，POSIX 继续用 `fcntl.flock`，拿不到统一退出 2。
- **design report CSV 补全**：新增 F0 mean/std/p10/p90 与 LTAS slope 列；report 目录为 symlink/非目录时拒绝写入。

## [0.4.0] - 2026-11-12

### Added

- **结构化音色设计（design）**：新增 `qtts design init/lint/explore/report/freeze`。设计 YAML 采用 btts 风格结构化字段加 qtts 模板（`qtts/zh-late-night-radio/v1`、`qtts/en-podcast-host/v1`），`description`/`instruction_override` 为逃生口；严格拒绝 anchor/alias、重复 key、超过 256 KiB 与非 UTF-8。`lint` 离线编译并输出五维评分、block/warn/info 与 `green/yellow/red`（有 block 强制 red），`--strict` 把 warning 提升为退出 1。`explore` 以确定性矩阵（默认 2 seed × 2 sampling profile，`--wide` 叠加第二条 cover，上限 16）一次加载 VoiceDesign 模型，逐候选原子写 WAV/recipe 与 `run.json`，支持 `--resume`（design/template/compiler/source/matrix/model 任一变化退出 2）、`--retry-failed`、`--dry-run` 与 fcntl run 锁。`report` 只读 run 目录，按 `failure_count → completion 严重度 → clipping → silence → hnr → voiced_ratio → take_id` 排序，生成 `report.json`/`metrics.csv`/`report.md`/`audition.html`（盲听模式）/`all_candidates.wav`；缺失指标为 `null` 不计 failure，损坏 WAV/路径逃逸候选标记 failed 而不中止，`--require-full-metrics`/`--fail-on-degraded` 退出 5。`freeze --as design` 写入可重生成配方与 `source.description`；`--as clone` 以 take 为 ICL 参考，要求 `--confirm-transcript`、拒绝失败/疑似截断候选、`--force` 备份替换并在失败时恢复。
- **`say --design FILE`**：解析并 lint 设计 YAML，编译 instruction 后按 `design:` 路径生成；与 `--voice`/`--instruct`/`--script`/`--jsonl` 互斥，recipe 记录 `design_yaml_sha256`/`rendered_instruction_sha256`/`compiler_version`。`voice add --kind design --design-yaml FILE` 同样内嵌 design provenance。
- **full 音频指标与完成度**：`qc --metrics full` 新增 YIN/CMNDF F0（median/mean/std/p10/p90）、voiced ratio、praat HNR、spectral centroid、LTAS slope 与 HF/LF ratio；缺失依赖/帧数时统一 `null` + `unavailable`。新增 token 预算/时长/tail 能量驱动的 complete/unknown/suspect_truncated/too_short 判定，`--require-full-metrics` 与 `--fail-on-incomplete` 接入 QC 门禁。新增 `audio_features.py`、`completeness.py` 与 `tests/test_audio_features.py`、`tests/test_completeness.py`。
- **voice 资产库管理面**：`voice list` 支持 query/match/tag/kind/language/names-only/include-builtin 与 warnings；新增 `voice show/inspect/rename/tag/delete`（`rm` 兼容），rename 使用 journal 崩溃恢复与大小写-only 安全校验，tag 写入拒绝 symlink，delete 使用 tombstone；`voice preview --no-save`、`voice export --dry-run` 与 symlink/归档路径防护。
- **QC/quality 扩展**：新增 `--metrics basic|full`、`--recipe FILE`、`--hnr-backend praat`、`--fail-on-incomplete`、`--require-full-metrics` 及 duration/voiced/HNR/F0/centroid/LTAS/HF-LF opt-in 阈值；basic 模式指标集合与旧版逐字节兼容。

### Changed

- `design` 与 `voice` 的 JSON 文本输出增加 `tags`、`source_kind`、`design_template`、warnings 与降级信息；旧字段保持不变。

## [0.3.2] - 2026-11-09

### Added

- **btts 音色导入（FR-P2-09）**：新增 `qtts voice import-btts BUNDLE (--voice NAME ... | --all)`，直接消费 `btts voice export --mode full` 的目录或 `.zip`。有 `manifest.json` 时逐文件校验 SHA-256/大小并校验 manifest 与 profile 的 voice/kind/language/profile 哈希一致；拒绝绝对路径、盘符、反斜杠、`..`、符号链接、特殊文件、大小写冲突、未知文件、目录穿越与超限成员；zip 必须带 manifest，目录缺 manifest 时显式报告 `manifest.present=false`。clone 音色默认用 `reference.audio` + `reference.transcript` 走 ICL，复用 `voice add --kind clone` 抽出的 `_freeze_clone_prompt`（不 shell out），`--mode xvec` 可免文本；design 音色没有参考文本，默认退出 4，必须显式 `--auto-ref-text`（Qwen3-ASR 转写 `preview.wav`）、`--ref-text TEXT`（单音色）或 `--mode xvec`，导入后为 qtts clone profile 且不把 btts design 指令写成 `default_instruct`。必须显式 `--i-have-rights`，btts profile 的 consent 仅作 provenance；`voice.json.source.origin="btts"` 并保留 btts name/voice_id/kind/language/license/model/profile sha256/manifest 摘要/文件哈希，`model` 仍记录实际生成本地 prompt 的 Qwen Base。`--name` 仅允许单音色；所有选中音色先 staging 后统一发布，`--force` 备份-替换-回滚，失败不留半成品。新增 `qtts_cli/voice_btts.py` 与 `tests/test_voice_import_btts.py`。畸形 zip 的 central directory/local header 解析异常（unsupported `extract_version`、非法 UTF-8 文件名、`OSError`、`LargeZipFile`、`struct.error` 等）统一包装为带 `bundle`/`file` details 的退出 4，不会 traceback 或误报为 usage；重叠 zip 成员的 `UserWarning` 同样被提升为输入错误，默认环境与 `PYTHONWARNINGS=error` 下都保持 stderr 单 JSON 对象。真实 `btts voice export --mode wav` 布局会提示用 `--mode full` 重新导出；`manifest.json` 与 `profile.json` 同样限制 1 MiB，bundle 成员上限为 512。已有音色的重名检查改为枚举 store 目录并按 `casefold` 比较，不依赖文件系统大小写语义；`--force` 会替换仅大小写不同的已有目录。

### Changed

- **Shell 补全安装布局**：`qtts completion --install` 不再把完整补全脚本写进 `~/.zshrc`/`~/.bashrc`。zsh 优先复用一个已在 `fpath` 中的目录（含 Oh My Zsh `custom/completions`），否则写 `~/.zfunc/_qtts` 并只追加 `fpath` + `compinit` 三行 block；bash 优先使用 bash-completion drop-in，否则写 `~/.local/share/qtts/completion.bash` 并追加一行 `source` block；fish 写 `fish/completions/qtts.fish` 且不碰 rc。新增 `--dir` 只写补全文件（忽略全局 `QTTS_COMPLETION_RC`）；marker 版本升到 v2，`--install`/`--uninstall` 会清理旧布局文件与 block，包括 `.zshenv`/`.bash_profile` 等备用 rc 中的旧 block，`--status` 会把这些残留报告为 `stale`。

## [0.3.1] - 2026-11-09

### Added

- **Shell 补全**：新增 `qtts completion [auto|bash|zsh|fish]`，打印补全脚本；`--install` 以固定 marker block 幂等写入 `~/.bashrc`、`~/.zshrc` 或 fish `conf.d`，重复执行字节级不变，`--uninstall` 只删除该 block，`--status` 区分 `current`/`stale`/`not_installed`/`malformed`/`unsupported_version`/`symlink_refused`。支持 `--rc-file`/`QTTS_COMPLETION_RC`、`--follow-symlinks`、`--dry-run`、`--json`/`--quiet`；默认拒绝符号链接与损坏 marker 且零写入。补全引擎为隐藏命令 `qtts __complete`，实时遍历 argparse 树，覆盖子命令、选项、枚举、`--voice`（builtin/voice/design）、本地模型名与文件/目录类型提示；TAB 时不加载模型、不访问网络、不写缓存、不 import torch/qwen。PowerShell 本次未实现；`--opt=value` 文件路径暂不作原生补全。

## [0.3.0] - 2026-11-09

### Added

- **模型微调（FR-P2-07）**：新增 `qtts finetune prepare|train|eval`，以严格项目 schema（未知/重复键、alias、多文档、NUL、路径包含与 pairwise distinct 检查全部退出 4）驱动官方 `prepare_data.py` 与 `sft_12hz.py`。`prepare` 校验 24 kHz 单声道 WAV、0.5–30 s 条目与 2–30 s 参考音频，写确定性 raw JSONL，校验 16 列 `audio_codes` 后原子发布；`train` 以固定 argv/cwd/env 启动子进程并实时转发输出，校验 `checkpoint-epoch-<N>`（config、非空权重、speech tokenizer、`custom_voice` builtin 与 speaker），以 `.partial`/`.old` 与延迟信号处理器原子发布，失败保留 partial、提交点后中断保留新目录，并可注册为 `voice:` profile（权重/config/数据集哈希与 consent，不复制 checkpoint）；`eval` 生成保留文本音频，按需计算 CER 与说话人相似度，阈值失败输出完整 payload 并退出 5。项目锁与 artifact 锁按固定顺序非阻塞获取（冲突退出 4），`--dry-run` 不 import torch/qwen/dashscope/vllm、不取锁、不建目录、不写文件；`--json` 错误恰好一个对象写 stderr，中断 130 且 stdout 为空。`voice list/inspect/preview/rm` 支持 finetune profile，`voice export` 与导入 manifest 明确拒绝机器本地 profile。
- **视频配音（FR-P2-04）**：新增 `qtts dub build TIMELINE.srt|TIMELINE.edl`，按严格 SRT 与 CMX3600 子集 EDL 解析 cue（编号/时间码/重叠/文本长度/8 MB 文件上限等全部退出 4）。SRT 按空行或纯空白行分块，每个块必须是索引行、时间行与非空文本；缺时间行、空文本、文本中另起时间行、仅由正整数构成的文本行或末尾悬空索引都退出 4。以 `speaker: text` 和项目 `speakers` 映射音色（优先级 `--speaker-voice` → 项目说话人 → `--voice` → 项目默认），`--language` 覆盖项目 `language` 并作用于所有 cue，`--instruct` 作为全局默认但项目逐 speaker `instruct` 优先；两者均进入合成、dry-run 与缓存指纹。`__anonymous__` 是无 speaker cue 的保留键，出现在时间轴 speaker 中无论是否导出 stems 都退出 4。逐句经 `say.run` 合成为单声道缓存 WAV，并按半开区间 `[start, end)` 放置到 master。时长适配先求 `目标帧/渲染帧` 速度比，夹到 `--min-speed`/`--max-speed`（默认 0.85/1.25），仅在超出 0.005 死区时执行一次 `ffmpeg atempo`，再精确重采样、尾部补静音；仍有溢出时按 `--overflow warn|fail` 警告或退出 5。缓存指纹覆盖文本、音色身份与 clone 参考哈希、模型文件、后端身份、有效 device/dtype、语言/instruct、采样参数、seed 与归一化版本，损坏 WAV/sidecar 视为 miss；`--force` 同时刷新输出与缓存。输出支持 wav/flac（soundfile）与 m4a/mp3（ffmpeg），可选 `--video` 设置混音长度、显式 `--bed-db` 混入视频音轨、`--mux` 写出 mp4、`--stems-out` 导出逐说话人 WAV 与 canonical `timeline.json`；stems 按 speaker 排序逐个分配、写入并释放，峰值内存为 master + 一个 stem，不随说话人数线性增长。已存在的 stems 目录无需 `--force`，但已存在的 stem 文件/`timeline.json` 仍需 `--force`。默认响度归一化与 true-peak 限幅，`--no-loudness` 关闭限幅但仍测量实际峰值。manifest 写 `<out-stem>.dub.json`；soundfile/ffmpeg 输出写入、回读哈希以及 manifest/timeline.json 写入失败统一映射为退出 3（JSON 模式 stderr 恰好一个错误对象），且不吞掉取消或内存错误。发布按最终音频 → stems/timeline.json → mux → manifest 固定顺序，每个文件以 UUID 临时文件原子替换并受 work-dir flock 保护。**这是逐文件原子性，没有跨文件 journal**：SIGKILL/掉电可能留下新旧混合的一组文件，重跑（必要时 `--force`）即可重建；SIGINT/SIGTERM 在首次替换前清理临时文件并退出 130，首次替换后完成整组发布并打印 `interrupted after publish`。`--dry-run` 不 import torch/qwen/dashscope、不建目录、不取锁。
- **有声书构建（FR-P2-03）**：新增 `qtts audiobook build PROJECT.yaml|PROJECT.json`，按严格项目 schema（未知/重复键、alias/anchor、多文档、非有限数值、节点/深度与字节上限均退出 4）把章节文本逐段经 `say.run` 合成，再完成重采样、段落/章节静音拼接、BGM 相位连续循环与 20 ms 帧单极点 ducking（-35 dB 阈值、0.05/0.30 s attack/release、仅在书首尾淡入淡出）、逐章 LUFS/true-peak 归一化与 wav/flac 流式或 ffmpeg m4a/m4b/mp3 编码。m4b 写入单调且不重叠的章节 START/END 元数据（同一毫秒章节也保留 1 ms 窗口），编码后解码复测 true peak 并检查时长。分段缓存以合成输入指纹（文本、音色身份、clone `ref.wav` 实际哈希、模型文件 size/mtime、后端身份、有效 device/dtype、语言/instruct、采样参数、seed、归一化版本）判定复用，主参数（采样率/暂停/BGM/响度/格式）不触发重合成；损坏缓存视为 miss。发布使用 `prepared`→`published` journal、UUID 备份、独立 final/manifest 回滚与下次构建恢复；`--dry-run` 不 import torch/qwen/dashscope、不建目录、不写文件、不取锁。SIGINT/SIGTERM 在提交点前回滚并退出 130，提交点后保留完整新文件并输出 `interrupted after publish`。
- **HTTP 服务（FR-P2-01）**：新增 `qtts serve`，仅用标准库 `ThreadingHTTPServer` 提供原生 JSON API（`/health`、`/v1/jobs` 创建/列表/查询/取消、音频与字幕下载）和 OpenAI 兼容端点（`/v1/audio/speech`、`/v1/models`）。默认只绑定 loopback；非 loopback 必须显式 token，所有请求校验 `Host`、请求体 framing（单一 `Content-Length`、拒绝 `Transfer-Encoding`、上限与 JSON 严格解析）与并发连接数。作业状态机为 `queued -> waiting_lock -> running -> done|failed|cancelled`，同一把锁内完成状态迁移、取消与唯一一次终态发布（`request.json`/`result.json`/脱敏 `run.log`，整体 rename）。本地 backend 强制单并发并共享模型缓存；远程 backend 按 `--max-concurrency` 并发，带字幕的远程作业仍持本地 aligner 锁。`say.run` 新增可选 `cancel_check`（六个只读检查点，抛出非 `QttsError` 的 `CancelledError`），SIGINT/SIGTERM 先取消排队作业，`--shutdown-timeout` 后由主线程强制发布 `cancelled`，daemon worker 保证进程可退出；第二次 SIGINT 以 130 退出。所有服务端生成字符串经统一脱敏，作业终态目录按 `--keep-jobs` 保留并在启动时后台清理 staging 与孤儿目录。
- **可插拔后端（FR-P2-02）**：新增 `--backend transformers|dashscope|vllm-omni|PLUGIN` 与 `--backend-model`，覆盖 `say`、`say --stdin --jsonl`、`script compile`、`batch plan/run`。`BackendSpec`/`BackendCapabilities` 统一描述 modes、instruct、sampling、语言与远程属性；后端身份（`dashscope:<model>:<region>:<workspace>` / `plugin:<name>@<version>:<model>` / `transformers` / `vllm-omni`）写入 voice identity、cache key、batch `job_key`、recipe 与 JSON payload。`dashscope` 仅支持 `builtin:` 与实时会话 API（`dashscope>=2.0.1`，key 只从 `DASHSCOPE_API_KEY` 读取，永不进入报告），`vllm-omni` 为离线 batch 且 clone 只需 `ref.wav`。后端解析、语音 capability、instruction、offline/key、ref 路径等检查全部发生在 create/load/写文件之前；`--dry-run` 不 import `dashscope`/`vllm_omni`/`torch`/`qwen_tts`。TTS 模型来自后端，aligner/QC/takes 仍使用本地扫描模型。`batch --resume` 检测 `plan.json` 的后端身份不一致并在任何写入前退出 2。
- **插件 SDK（FR-P2-08）**：通过 `qtts.backends` / `qtts.postprocess` entry point 发现插件；后端插件实现 `api_version`、`name`、`capabilities()`、`models(cfg, backend_model=None)`、`create(cfg, model)` 与可选 `preflight`，后处理插件实现 `process(samples, sr, params)`。新增 `qtts plugins list [--strict] [--json]`，状态为 `ok/unsupported_api/broken/invalid/duplicate_name`，发现阶段异常只产生 warning，`--strict` 在任一插件不可用时退出 3。`post --plugin` 在重采样后、响度增益前执行，严格校验返回的声道/采样率/finite/时长（0.5x–2.0x），失败不写输出；`--plugin-param KEY=VALUE` 拒绝重复 key 与 `NaN/Infinity`。
- **音频后处理（FR-P2-05）**：`qtts post INPUT ... (--out FILE | --out-dir DIR)` 按固定顺序完成静音修剪、声道转换、重采样、BS.1770-4 响度归一化、`lookahead-min-4x` true-peak 限幅与 wav/flac/mp3/m4a 编码。`--lufs` 未配 `--true-peak` 时默认 -1.0 dBTP；最终 true peak 以发布文件 PCM 解码测量为准（mp3/m4a 编码后解码回 24-bit WAV），必要时最多重编码 2 次，仍超限则该文件失败且不替换输出。输入仅接受 wav/flac；输出后缀与 `--format` 必须一致，输入/输出/report 在写入前做 symlink、大小写与 NFC 规范化碰撞检查。多输入逐文件报告，部分失败退出 6；`--dry-run` 不创建目录、不编码、不写报告；`--json` 与 `--report` 逐字节一致。
- **性能基准（FR-P2-06）**：新增 `qtts bench --suite smoke|batch|longform`，支持 `--model/--voice/--language/--text/--text-file/--count/--runs/--cer/--asr-model/--speaker-sim/--reference-voice/--max-cer/--min-speaker-similarity/--dry-run/--report/--json`。计时用外部 `perf_counter` 未舍入值聚合，`rtf` 取每 run 中位数、`wall_rtf=全场 wall/全场 audio`；TTS → 释放 → ASR（可选）→ 释放 → Base（可选）单驻留，`finally` 保证释放。CER 逐 case 按该段语言转写并累计字符编辑距离；speaker-sim 优先 prompt `ref_spk_embedding`、否则用同一 Base 从 `ref.wav` 提取，任一段空/零/维度不符时整体为 `null` 并记录已评分段数。`--dry-run` 只做元数据/文件/计划检查，不 import torch/qwen、不加载权重、不写文件；`--json` 与 `--report` 逐字节一致，门禁失败输出完整 payload 并退出 5，报告写失败退出 4。

## [0.2.0] - 2026-11-04

### Added

- **多 take 资产库（FR-P1-04）**：`say --takes N --select cer,speaker-sim,lufs` 一次生成 2–16 个可复现 take，按准则优先级排序并自动选择；take 1 保留原 seed，后续 take 在 plan 与每个 segment 上依次加 `t−1`，溢出在生成前退出 2。新增 `takes list/compare/promote`（不加载模型），资产写入 `<data-dir>/takes/<job_id>/`，`job_id` 由规范化请求哈希得到；相同请求复用已完成 job，`scoring_failed` 只重试评分；job 锁、staging 发布、损坏隔离、sha256 校验与符号链接/路径穿越防护齐备。`--takes` 与 JSONL/batch 互斥；promote 只复制原始字节、不转码。
- **长音频对齐（FR-P1-11）**：`align` 对 >300s 音频按合格静音切窗（core 240–285s、目标 270s、至少 2s 重叠、单窗 ≤300s），默认逐窗用 Qwen3-ASR 无时间戳转写做单调文本锚定，再逐窗调用 forced aligner，最后按全局字符归属合并并只构建一次 cue；新增 `--window-seconds`、`--window-overlap`、`--approximate`、`--asr-model`。SRT 输入以 cue 边界为硬锚点且不跑 ASR，`--srt --approximate` 在加载模型前退出 2；`--approximate` 按实际 audio 区间（含重叠）分配文本，静音计划无解时退化为固定间隔并 warning，时间倒退做确定性单调裁剪；末窗允许有界尾部溢出并裁剪。长路径报告/recipe 增加真实覆盖率门禁与 `windowing`，短音频保持原字节且 `windowing.enabled=false`。字幕与 recipe 先 staging 后原子提交且在失败时回滚，ASR 完全释放后才加载 aligner。
- **多角色脚本**：`script lint FILE`、`script compile FILE -o PLAN.json`、`say --script FILE`，接受 YAML/JSON；逐段 `voice/language/instruct/seed/max_new_tokens/pause_after_ms`，缺省 id 自动生成，重复 id/未知字段/能力冲突在加载模型前失败；编译计划稳定可复现。
- **词典与导演标记**：`say/align --lexicon` 让 TTS 读 `spoken`、字幕保留原文 `term`，显式 spoken→display 字符映射；`[[pause:MS]]` 支持句首/句间/句尾/连续出现，负数和 `speed/rate/pitch` 等不支持标记退出 2。
- **批量清单**：`batch plan/run`，`--jobs`、`--resume`、`--retry`、`--fail-fast`、`--watch`；确定性 `plan.json`、原子 `status.jsonl`、job_key/输出 sha256/recipe 校验、部分失败退出 6。
- **ASR 质检**：`check AUDIO --text/--text-file/--srt`，Qwen3-ASR 转写后按语言自动选 CER/WER，输出编辑距离、错误片段与 `schema_version:1` 报告；`ratio > threshold` 退出 5，参考输入互斥、音频上限 300s、`errors[].start/end` 在 Wave 3a 固定为 `null`。
- **音频 QC**：`qc AUDIO` 测量 peak/clipping/DC/silence/LUFS/true peak/speech rate/speaker similarity；所有阈值可选且默认 `None`，只测量时退出 0，越界退出 5；`--json` 与 `--report` 逐字节一致。`say --qc` 复用同一实现并把指标写入 payload 与 recipe。
- **自动参考文本**：`voice add --kind clone --auto-ref-text`（可配 `--language`/`--asr-model`）在 staging 内用 ASR 转写参考音频，成功后释放 ASR 再加载 TTS；`voice.json` 记录 `ref_text_source=asr` 与 `asr_model`。
- ASR 模型发现：`catalog.scan()` 区分 `Qwen3-ASR-*` 与 `Qwen3-ForcedAligner-*`（两者可能同为 `model_type=qwen3_asr`），新增独立 `select_asr()`，缺失退出 3、歧义退出 2；`models list`/`doctor` 显示 ASR 能力。
- `scipy>=1.10` 基础依赖，用于 BS.1770-4 LUFS 与 true peak 重采样；scipy 不可用时对应指标为 `null` 并给出 `unavailable` 原因。
- `TtsEngine.extract_speaker_embedding()`：对非 24kHz 音频重采样后调用底层说话人编码器，返回扁平 CPU float32。
- `PyYAML>=6.0` 基础依赖；YAML 严格拒绝重复 key、多文档、alias/anchor 与超大输入。

### Changed

- `SegmentPlan` 保存完整 voice/model 快照与 `source_segment_id`；预算切分 id 形如 `s001.p2`。多处执行器只保留一个 TTS 模型槽，切换模型前释放旧 engine 与 clone prompt。
- 文本投影顺序固定为 raw → marker → 词典 display → spoken → 分句/预算；缓存键包含词典内容哈希，recipe 记录逐段 voice/model 与 `lexicon_sha256`。`PreparedText` 额外携带 display 字符的原始 `source_spans`，SRT 长音频只投影一次即可把原始 cue 边界映射到 display 坐标。

### Fixed

- Wave 3c 返修：speaker-sim 的参考音色身份（名称/kind/prompt 与 ref 哈希/embedding 来源/评分版本）进入 canonical request、job_id 与每 take recipe，切换 `--reference-voice` 不再复用旧 job；`takes promote` 在 `scoring_failed` 上先校验音频/recipe 与更新后的 job，再写 job 和目标文件，失败不留半写产物；damaged job 重建失败会恢复备份；`--select cer` 在 TTS 前预检 `qwen_asr`；`takes list/compare` 校验音频哈希与 recipe；复用 job 与下游输出前校验 selected recipe；`validate_job` 补齐 segment 结构/seed/时间边界校验；`--out`/`--recipe-out`/字幕前缀禁止覆盖 job 资产。
- 报告类命令的 canonical JSON 不再把进程 `exit_code` 写入文档，`--json` 与 `--report` 保持逐字节一致。
- Wave 3a 返修：`check` 在任何音频/模型检查前校验并 canonicalize ASR 语言（非法语言恒退出 2）；小写语言名与规范名产生相同的数字/日期/货币归一化；`asr.language` 不再用参考语言回填，新增 `comparison_language`。
- `voice add` 补齐 `--asr-model`，与 `check` 共用 `select_asr` 消歧；`say --qc --reference-voice` 在生成前校验 profile，失败不产生音频/recipe。
- 说话人 embedding 能力改为类级探测、加载权重前失败；qc 的 Base 模型选择错误统一退出 3；空文本不再触发语速门禁（退出 2）。
- ASR 缓存键包含 aligner；ASR `model_type` 只接受精确 `qwen3_asr`；Wave 3a 集成测试改从 `QTTS_SMOKE_MODEL_DIR` 读取模型目录。
- `say --qc --reference-voice` 在生成前解析 Base 并做无权重能力探测；参数/输出组合错误优先于 profile/模型预检。`voice add` 在没有 `--auto-ref-text` 时拒绝 `--asr-model`。
- 多角色脚本：一个 segment 含多句、marker 分块或预算切分时，所有 piece 使用唯一稳定 id（`s001.p1`），不再重复 `s001`。
- `say --script` 不再静默忽略 TEXT/`--stdin`/`--file`（退出 2）；显式 `--language/--instruct/--max-new-tokens/--pause-ms` 覆盖脚本 defaults 并进入 plan/recipe。
- 脚本 schema 错误统一退出 2（重复 id、未知字段、类型/整数错误、未闭合 marker、顶层 `project`），并先校验脚本再扫描模型；YAML 纯 anchor 也会被拒绝。
- 脚本 segment 首尾 `[[pause:MS]]` 进入计划与音频；中间段首尾停顿合并到相邻 `pause_after_ms`。
- `align --srt --lexicon` 的 coverage 按 aligner 实际读取的 spoken 文本计算；顺序投影只跳过标点/空白，不再跳过内容字符。
- batch `job_key` 纳入 `lexicon_sha256`；显式 `format` 不再绕过输出后缀校验；仅 transient 失败重试，永久失败不会因 `--resume --retry` 复活；status 使用 `last_error`/`transient`，manifest 重复 key 退出 2。
- ICL clone 的 `ref_text` 进入 voice identity/cache key；`--out -` 的 fallback recipe 使用完整请求 hash 命名。

## [0.1.1] - 2026-11-03

### Added

- `--granularity sentence` for `say` and `align`：按句子分段生成 cue；`char` / `word` 保留。
- 中英文逐句字幕与 `join(cue.text) == normalized_text` 的回归测试。

### Changed

- 字幕粒度默认从 `char` 改为 `sentence`，一句一 cue，修复中文 SRT 默认逐字、不可读的问题。
- `GenerationPlan.granularity` 与 `build_plan()` 默认值同步为 `sentence`；`--dry-run` 与 recipe 报告同一值。

### Fixed

- 默认 SRT 输出不再把 CJK 文本拆成单字 cue。

### Known Limitations

- `sentence` 模式暂不切分超长句、不合并过短句；CPS 与行宽门禁属 P1。

## [0.1.0] - 2026-11-03

首个 P0 / M0 版本。定位是「以原文为内容真值的本地语音制作工具」：统一音色资产，生成音频与时间轴，产出可复现配方。

### Added

- **统一生成入口 `qtts say`**
  - `builtin:`、`voice:`、`design:` 三种音色引用，自动路由到 CustomVoice、Base 克隆或 VoiceDesign
  - 输入支持位置参数、stdin（`-`）、`--file`、`--script`
  - 输出支持 wav/flac、文件或 stdout（`--out -`）
  - `--subtitle srt,vtt,ass,json` 与 `--subtitle-out-prefix`
  - `--dry-run` 输出分段、模型、语言、token/时长预算、缓存命中与依赖，不加载模型
- **音色资产库 `qtts voice`**
  - `add`（clone / design）、`list`、`inspect`、`preview`、`rm`
  - 克隆支持 ICL 与 xvec 模式；design 支持 `--materialize-clone` 固化为克隆 profile
  - profile 保存 `voice.json`、`prompt.safetensors`、`ref.wav`、`preview.wav`
  - 原子提交：临时目录写完再 `os.replace`，失败不留半成品
- **参考音频准入检查**
  - 时长、采样率、声道、削波、静音比例、有效语音占比等
  - consent / license 元数据与 `--i-have-rights`
- **文本流水线**
  - 数字、日期、金额、单位、URL、emoji、全半角规范化
  - 语义分段与 token/时长预算（`max_new_tokens`，12Hz ≈ 12.5 token/秒）
  - `--language auto` 逐段判定并校验
  - 中文日期紧邻与长引号分段处理
- **字幕与对齐**
  - `qtts align` 支持 `--text` / `--text-file` / `--srt` / `--script`
  - SRT / VTT / ASS / JSON 四格式；`--srt` 输入保留原 cue 编号与边界
  - `say --subtitle` 逐段对齐并累加时间偏移
  - 未匹配区间填充、时间裁剪到 `[0, audio_duration]`、强制单调且 `end > start`
  - 字符覆盖率检查：低于 30% 退出 4，30–80% 告警
- **可复现与缓存**
  - 每次生成写 `<stem>.recipe.json`：seed、模型 revision、dtype、采样参数、文本/音频/prompt 哈希、逐段语言与 instruct
  - 内容哈希缓存；命中时不加载模型
  - 缓存键包含模型 fingerprint 与实际 dtype
  - `--no-cache`、缓存探测、并发安全的原子写
- **模型管理**
  - `qtts models list/pull/prune`
  - HF / ModelScope 源、revision pin、`--offline`
- **诊断与基线**
  - `qtts doctor`：Python/torch/设备、ffmpeg/SoX、磁盘、模型完整性、依赖版本与钉版告警、能力矩阵
  - `doctor --bench`：加载耗时、RTF、峰值 RSS
- **CLI 基础设施**
  - 全部命令支持 `--json`
  - 稳定退出码：0/2/3/4/5/6/130
  - stdout 单消费者约束；`--out -` 时 stdout 为纯音频，摘要写 stderr
  - argparse 级错误也遵守 `--json` 单对象输出
- **测试**
  - 119 个测试：能力矩阵、分段、预算、缓存、字幕、voice store、CLI、审查回归
  - 5 个集成 smoke：中文 / 英文 / 同进程 TTS→align
  - 集成测试通过 `RUN_INTEGRATION=1` 启用

### Changed

- 二进制命令名使用 `qtts`，PyPI distribution 为 `qwen-tts-cli`，import package 为 `qtts_cli`，避免与官方 `qwen-tts` 冲突。
- M0 采用**单环境混装**：`qwen-tts 0.1.1` + `qwen-asr 0.0.6` + `transformers 4.57.6`。两者元数据钉版不一致，但端到端实测可用；`pip check` 告警属预期。子进程桥接保留为 fallback。
- sidecar 命名从 `<audio>.recipe.json` 统一为 `<stem>.recipe.json`（`a.wav` → `a.recipe.json`）。
- `say` 的对齐按段执行，5 分钟限制按单段而非整篇计算。
- `serve` 定位为 P2；Agent 场景优先 `say --stdin --jsonl`。

### Fixed

预发布审查中发现并修复：

- `--subtitle` 的 aligner 选择与 5 分钟校验移到模型加载前；`--dry-run` 同步报告缺失依赖
- stdout 同时承载音频、字幕、JSON 的冲突；`--out -` 二进制流不再混入摘要
- `ValueError` / `FileNotFoundError` 统一包装为退出码 2/4，不再输出 traceback
- `--json` 错误路径只输出单个可解析 JSON
- sidecar 路径、顶层 seed、stdout 输出落点与 preview 字段补全
- 字幕部分匹配时的重叠、零时长、越界与单调性问题
- `voice add` / `preview` 绕过能力矩阵；clone preview 在加载前检查 prompt 与 ICL 元数据
- 逐段语言未校验、clone prompt 缺失发现过晚
- 未知输出后缀静默回退 WAV
- `--offline` 未传递到模型加载器
- profile 非原子写入与 design→clone 期间的双模型驻留
- SRT 输入丢失原 cue 边界
- 缓存 probe 忽略 `--no-cache`、空文件误命中；缓存键缺 model fingerprint 与实际 dtype
- 取消删除命令返回非 0 退出码
- 缓存/profile 固定 `.tmp` 文件名导致的并发覆盖

### Known Limitations

- 没有本地 token 级流式生成；`non_streaming_mode` 只模拟流式文本输入。
- Base 与 0.6B CustomVoice 不支持 instruct；0.6B 的 instruct 在底层被静默丢弃，CLI 在参数层报错。
- ForcedAligner 单样本约 5 分钟；超长音频分窗尚未实现。
- 字幕低覆盖率阈值（0.3 / 0.8）为经验值，极短文本可能误报。
- 缓存 fingerprint 对大权重只取文件名与大小，同尺寸替换无法发现。
- SRT 输入会先规范化再对齐：cue 边界保留，但文本是规范化后的写法。
- MPS 不保证 bit-perfect；同 seed 只保证趋势一致。
- ASR 转写侧在 `transformers==4.57.3` 下未验证；P1 实现 `check` 时需补测。
