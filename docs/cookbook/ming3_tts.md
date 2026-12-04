# Ming-3.0-TTS

[Ming-3.0-tts-tiny](https://huggingface.co/inclusionAI/Ming-3.0-tts-tiny) and [Ming-3.0-tts-0.5B](https://huggingface.co/inclusionAI/Ming-3.0-tts-0.5B) synthesize speech from text and can clone one reference voice. A flow-matching head predicts one continuous 64-dimensional latent per step, a CAM++ speaker embedding conditions the prompt, and an AudioVAE decoder turns the latents into a 44.1 kHz waveform.

Tiny uses a Ling V3 mixture-of-experts backbone. Leaving out `ref_audio` writes a zero speaker embedding. `ref_text` is accepted and does not change that embedding. The checkpoint temperature is 1.5. Speech can stop when the stop head exceeds 0.5, and not before 13 steps. `max_new_tokens` is clamped to 250.

The 0.5B checkpoint uses a dense Qwen2.5-0.5B backbone. Leaving out `ref_audio` inserts no speaker token. `ref_text` is the transcript of the reference recording, and the server encodes that recording into prompt latents only when `ref_text` is present. The checkpoint temperature is 0. Speech can stop when the stop head exceeds 0.5, and not before 5 steps. `max_new_tokens` is clamped to 1000.

## Installation and Startup

Install SGLang-Omni by following [Installation](../get_started/installation.md).

Startup uses one GPU. Both checkpoints run the backbone and AudioVAE decoder on that GPU. Tiny uses CPU preprocessing with one worker, while dense 0.5B uses GPU preprocessing with four workers. Select the checkpoint with the model path.

```bash
sgl-omni serve --model-path inclusionAI/Ming-3.0-tts-tiny
```

```bash
sgl-omni serve --model-path inclusionAI/Ming-3.0-tts-0.5B
```

## Ascend NPU

On one Ascend NPU, install the stack from [Ascend NPU installation](../other_platforms/installation_npu.md), then start either checkpoint with the same command. SGLang selects the Ascend attention and PyTorch sampling backends, so the backbone and the acoustic flow head run on the device and the decode graph is captured. Tiny's preprocessing stays on CPU, where the CAM++ speaker encoder already runs; 0.5B encodes its reference prompts on the NPU.

The pipeline defaults `PER_STREAM_QUEUE` to `1` for the engine process when the environment does not already set it, because torch_npu caches its Host queue settings at process start. An explicit environment value wins. Startup rejects a decode, prefill, or acoustic graph when `PER_STREAM_QUEUE` is not `1`, `TASK_QUEUE_ENABLE` is set to anything but unset or `1`, or launch blocking is on. To serve without graphs, pass `--tts_engine.engine.disable_cuda_graph true`.

`torch.compile` stays off on NPU: the torch_npu inductor backend cannot compile this backbone's graphs, so the decode graph carries the launches instead. The fused Triton flow head and the CUDA vocoder graphs also stay off, which leaves the module flow head and eager AudioVAE decode on NPU. On 0.5B, prefill graphs are disabled on NPU and prefill runs eagerly, because a batched prefill replay does not observe the staged embedding rows; the decode and acoustic graphs stay on.

The tuned recipe is `examples/configs/ming3_tts_npu.yaml`. It pins the Ascend attention and PyTorch sampling backends, keeps `torch.compile` off, and leaves the decode graph enabled. The same file serves both checkpoints; select one with `--model-path`.

```bash
sgl-omni serve --config examples/configs/ming3_tts_npu.yaml --port 8000
```

Add `--model-path <repo id or snapshot directory>` to pick tiny or 0.5B, whether or not the weights are already on disk.

The speech endpoint is `POST /v1/audio/speech`. With `stream=false`, the response is one complete waveform. With `stream=true` and `response_format="pcm"`, CUDA vocoders return incremental PCM for both Tiny and 0.5B; CPU vocoders retain complete-waveform decoding. The default decoder group is eight latents. Buffering and lookahead delay the first non-empty chunk until latent 17; shorter utterances flush when synthesis finishes. This is a decoder grouping rule, not an elapsed-time first-packet guarantee. The requests below are the same for both servers. Set `model` to the checkpoint id used at startup. The examples use `inclusionAI/Ming-3.0-tts-tiny`.

## Zero-shot speech

Leave out `ref_audio`. `seed` fixes the flow-matching noise. `response_format` accepts `wav`, `mp3`, `flac`, and `pcm`. The default is `wav`.

1. Use curl

```bash
curl -X POST http://127.0.0.1:8000/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{
    "model": "inclusionAI/Ming-3.0-tts-tiny",
    "input": "Get the trust fund to the bank early.",
    "response_format": "wav",
    "seed": 123
  }' \
  --output speech.wav
```

2. Use Python

```python
import requests

response = requests.post(
    "http://127.0.0.1:8000/v1/audio/speech",
    json={
        "model": "inclusionAI/Ming-3.0-tts-tiny",
        "input": "Get the trust fund to the bank early.",
        "response_format": "wav",
        "seed": 123,
    },
    timeout=180,
)
response.raise_for_status()
open("speech.wav", "wb").write(response.content)
```

The same request synthesizes Chinese. An empty `input` is HTTP 400.

```bash
curl -X POST http://127.0.0.1:8000/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{
    "model": "inclusionAI/Ming-3.0-tts-tiny",
    "input": "明天早上八点在会议室见。",
    "response_format": "wav",
    "seed": 123
  }' \
  --output speech-zh.wav
```

`temperature` overrides the checkpoint default. `max_new_tokens` limits the latent steps and is clamped to that checkpoint's maximum. Speech can stop earlier, when the stop head exceeds 0.5.

```bash
curl -X POST http://127.0.0.1:8000/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{
    "model": "inclusionAI/Ming-3.0-tts-tiny",
    "input": "Get the trust fund to the bank early.",
    "response_format": "mp3",
    "temperature": 0.8,
    "max_new_tokens": 40,
    "seed": 7
  }' \
  --output speech.mp3
```

## Voice cloning

`ref_audio` is one recording. A bare path is read by the server from its working directory, so start the server at the repository root when the path is `tests/data/query_to_cars.wav`. A `data:` URL is also accepted. A second reference is rejected.

1. Use curl

```bash
curl -X POST http://127.0.0.1:8000/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{
    "model": "inclusionAI/Ming-3.0-tts-tiny",
    "input": "Get the trust fund to the bank early.",
    "ref_audio": "tests/data/query_to_cars.wav",
    "ref_text": "how many cars are there in the picture",
    "response_format": "wav",
    "seed": 123
  }' \
  --output cloned.wav
```

2. Use Python

```python
import requests

response = requests.post(
    "http://127.0.0.1:8000/v1/audio/speech",
    json={
        "model": "inclusionAI/Ming-3.0-tts-tiny",
        "input": "Get the trust fund to the bank early.",
        "ref_audio": "tests/data/query_to_cars.wav",
        "ref_text": "how many cars are there in the picture",
        "response_format": "wav",
        "seed": 123,
    },
    timeout=180,
)
response.raise_for_status()
open("cloned.wav", "wb").write(response.content)
```
