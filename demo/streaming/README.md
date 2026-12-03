# qtts 真流式 Web Demo

一个单页 Web 演示，用来直观看到 `qtts serve` + `sglang` 后端的**真流式**效果：

- `response_format=pcm` + `stream_format=sse`，每收到一块音频就排进 Web Audio 播放队列；
- 实时曲线同时画「已生成音频秒数」和「已播放音频秒数」，中间的差值就是流式领先量；
- 实时显示首包延迟、首音延迟、分块大小/到达节奏和播放波形；
- 「缓冲对照」模式跑同一条文本，等整段 WAV 合成完再播放，用来对比首音延迟。

## 结构

```
demo/streaming/
├── index.html     页面
├── app.js         SSE 解析 / Web Audio 播放 / 三个 canvas 可视化
├── style.css
└── server.py      静态页 + /api/speech 流式转发（stdlib，无额外依赖）
```

浏览器不直接跨域请求 `qtts serve`，而是请求同源的 `server.py`；后者用
`resp.read1()` 逐块转发上游 SSE，不做缓冲。

## 在 GPU 服务器上启动后端

`sglang-omni` 与 `qtts serve` 各占一个 tmux：

```bash
# 1) sglang-omni（约 14G 显存，Base checkpoint 支持 clone）
tmux new-session -d -s sglang-tts \
  'sgl-omni serve \
     --model-path /path/to/Qwen3-TTS-12Hz-1.7B-Base \
     --model-name Qwen/Qwen3-TTS-12Hz-1.7B-Base \
     --host 127.0.0.1 --port 8100 \
     --tts_engine.engine.mem_fraction_static 0.45 \
     --vocoder.gpu_memory_fraction 0.10 \
     --tts_engine.engine.max_running_requests 8 \
     --tts_engine.engine.cuda_graph_max_bs 8 2>&1 | tee ~/sglang.log'
curl -s -o /dev/null -w '%{http_code}\n' http://127.0.0.1:8100/health   # 200

# 2) qtts serve（必须 --no-cache，否则第二次起走缓存，分块会变大）
cd /path/to/qwen-tts-cli                       # 0.4.5+
PYTHONPATH=$PWD SGLANG_BASE_URL=http://127.0.0.1:8100/v1 \
  <venv>/bin/python -m qtts_cli --no-cache serve \
  --backend sglang \
  --backend-model Qwen/Qwen3-TTS-12Hz-1.7B-Base \
  --host 127.0.0.1 --port 8101 --max-concurrency 4
```

> demo 默认音色是 `voice:narrator`（clone profile，要求 Base checkpoint）。页面会读取
> `/v1/models`，按当前 checkpoint 自动置灰不兼容的音色：Base→克隆、VoiceDesign→设计、
> CustomVoice→内置。

> `--no-cache` 很重要：命中缓存的分段会整段一次性下发，曲线仍能走，但看不出
> 细粒度流式。演示环境建议关闭缓存。

## 打开 demo（直连服务器，无隧道）

把 demo 也跑在 GPU 服务器上，浏览器直接访问服务器 IP：

```bash
# 把 demo/streaming/ 同步到服务器后
tmux new-session -d -s qtts-web \
  'cd /path/to/demo/streaming && \
   python3 server.py --host <server-lan-ip> --port 8765 \
     --upstream http://127.0.0.1:8101'
```

打开 **http://&lt;server-lan-ip&gt;:8765/**。

- `qtts serve` 继续只绑 `127.0.0.1:8101`，不暴露到局域网；`server.py` 在同机
  转发即可，页面与 `/api/speech` 同源，没有 CORS 问题。
- 如果从另一台机器访问，把 `--host` 改成 `0.0.0.0`（或该机器的 LAN IP）。
- 想在本机调试也可以：`ssh -N -L 8101:127.0.0.1:8101 <gpu-host>`，再在本机
  `python3 server.py --port 8765`，然后开 `http://127.0.0.1:8765/`。

## 指标读法

| 指标 | 含义 |
|---|---|
| 首音延迟 | 点击开始到第一帧声音实际排入播放队列（含 60ms 抖动缓冲） |
| 首包 | 请求到第一块音频数据到达浏览器 |
| 已生成 / 已播放 | 已收到音频的秒数 / 已经播出的秒数 |
| 领先量 | 已生成 − 已播放，真流式的核心观感 |
| 实时倍率 | 已生成音频秒数 ÷ 生成阶段墙钟秒数；>1 表示比实时快 |
| 分块到达 | 每根竖线是一块 SSE 音频；高度是该块包含的音频时长 |

## 说明

- 直连时服务端本机经 LAN IP 首包实测约 70ms；走 SSH 隧道时隧道会额外贡献
  ~0.1–0.5s。
- PCM 24kHz s16le mono 约 48 KB/s 音频；链路带宽不足时生成会被限速，
  曲线斜率随之下降，这是链路而不是模型的限制。
- 播放使用 AudioBufferSourceNode 顺序排程，块与块之间无缝；Web Audio 会自动
  把 24kHz 重采样到声卡采样率。
