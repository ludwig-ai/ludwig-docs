# Serving Ludwig Models

Ludwig provides two REST servers for ECD models, one that reads forms with file uploads and one that reads JSON, and an
OpenAI-compatible server for LLMs. Models can also be deployed with [Ray Serve](#ray-serve) and [KServe](#kserve).

## REST API Server

### Starting the server

```bash
ludwig serve --model_path=/path/to/model
```

This spawns a FastAPI server with the following endpoints:

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Health check |
| `/predict` | POST | Single-record prediction |
| `/batch_predict` | POST | Batch prediction |
| `/metrics` | GET | Prometheus metrics (if prometheus_client is installed) |

### Single prediction

Send a form with a field for each input feature. Image and audio features need the file itself, with `@`:

```bash
curl http://0.0.0.0:8000/predict -X POST \
  -F "text_feature=words to predict" \
  -F "number_feature=42" \
  -F "image_feature=@photo.jpg"
```

Response:
```json
{
  "output_predictions": "class_a",
  "output_probabilities_class_a": 0.82,
  "output_probabilities_class_b": 0.18,
  "output_probability": 0.82
}
```

### Batch prediction

Send the rows as JSON in the field `dataset`. Image and audio columns hold the names of files that are uploaded in the
same request:

```bash
curl http://0.0.0.0:8000/batch_predict -X POST \
  -F 'dataset={"columns": ["text_feature", "image_feature"], "data": [["first", "a.jpg"], ["second", "b.jpg"]]}' \
  -F "file=@a.jpg" \
  -F "file=@b.jpg"
```

### JSON server

`ludwig.serve_v2` has an application that reads JSON bodies. It does not support image and audio inputs. In addition to the
endpoints above, it describes the features of the model at `/info`, and it logs every request with its method, path,
status, duration and client.

```python
import uvicorn
from ludwig.serve_v2 import create_app

app = create_app(
    model_path="path/to/model",
    allowed_origins=["*"],
    prediction_timeout=300.0,
)
uvicorn.run(app, host="0.0.0.0", port=8000)
```

```bash
curl http://0.0.0.0:8000/predict -X POST \
  -H "Content-Type: application/json" \
  -d '{"text_feature": "words to predict", "number_feature": 42}'

curl http://0.0.0.0:8000/batch_predict -X POST \
  -H "Content-Type: application/json" \
  -d '[{"text_feature": "first", "number_feature": 1}, {"text_feature": "second", "number_feature": 2}]'
```

### Limits

Since Ludwig 0.18.3, all servers refuse work that would use up the resources of the machine:

| Limit | Value | Status |
|-------|-------|--------|
| Size of a request | 64 MiB | 413 |
| Rows of a batch | 256, or `--max_batch_rows` of `ludwig serve` | 413, or 400 with KServe |
| Characters of a value, except for vectors and time series | 100,000 | 413, or 400 with KServe |
| Characters of all values of a request | 2 million | 413, or 400 with KServe |
| Columns of a batch besides the inputs of the model | 1000 | 413 |
| Time to receive a request | 30 seconds | 408 |
| Incomplete requests over 1 MiB, together | 256 MiB | 503 |
| Predictions at the same time, per process or replica | 2 | 503 |
| Duration of a prediction | 30 seconds, or `--prediction_timeout` of `ludwig serve` | 504 |

A prediction that timed out cannot be interrupted, so it counts as running until it ends. Ray Serve queues up to 100
requests before it answers with 503. Split larger datasets into several requests, or use `ludwig predict`. Calls through a
Ray Serve handle (`handle.predict.remote(...)`) are not limited in size or duration.

Uploads to `ludwig serve` have further limits. Images and audio count once for each row that uses them:

| Limit | Value |
|-------|-------|
| Size of a file | 16 MiB |
| Pixels of an image, and of all images of a request | 16 million, 32 million |
| Length of an audio file, and of all audio of a request | 10 minutes, 1 hour |
| Samples of all audio of a request, over all channels | 64 million |
| Image formats | JPEG, also with embedded previews, and PNG, GIF and WebP with a single frame |
| Audio formats | WAV, MP3, FLAC, Ogg, AIFF, AAC, M4A, WebM, AU, CAF, WMA, Wave64, AC-3, TTA, VOC, WavPack, AMR and MPEG-TS |
| Sampling rate | 4 to 384 kHz |

If a feature has `sampling_rate_in_hz`, files with an unusual sampling rate, such as 47,999 Hz, can be refused, because
the conversion takes too much work. A model that uses the same column as image or audio and as another type cannot be
served.

The servers do not authenticate clients. Put a gateway that does in front of a server that others can reach.

## LLM Serving with vLLM

For LLM models, Ludwig provides an OpenAI-compatible serving backend powered by vLLM with PagedAttention and continuous batching.

### Prerequisites

```bash
pip install vllm
```

### Starting the server

```python
from ludwig.serve_vllm import run_vllm_server

run_vllm_server(
    model_path="path/to/ludwig/model",
    host="0.0.0.0",
    port=8000,
    gpu_memory_utilization=0.9,
)
```

### OpenAI-compatible endpoints

The vLLM server exposes the same API as OpenAI's API:

```bash
# Chat completions
curl http://localhost:8000/v1/chat/completions -X POST \
  -H "Content-Type: application/json" \
  -d '{
    "model": "ludwig-llm",
    "messages": [{"role": "user", "content": "What is machine learning?"}],
    "temperature": 0.7,
    "max_tokens": 256
  }'

# Text completions
curl http://localhost:8000/v1/completions -X POST \
  -H "Content-Type: application/json" \
  -d '{
    "model": "ludwig-llm",
    "prompt": "Machine learning is",
    "max_tokens": 100
  }'

# List models
curl http://localhost:8000/v1/models
```

### Configuration

| Parameter | Default | Description |
|-----------|---------|-------------|
| `model_path` | required | Path to Ludwig model or HuggingFace model ID |
| `gpu_memory_utilization` | 0.9 | Fraction of GPU memory to use |
| `tensor_parallel_size` | 1 | Number of GPUs for tensor parallelism |
| `quantization` | None | Quantization method: awq, gptq, fp8 |
| `max_model_len` | auto | Maximum sequence length |

Requests can have up to 64 MiB and 256 prompts, and up to 16,384 `max_tokens` for each prompt and 65,536 for all prompts
together. Generations take turns: up to 32 requests are accepted at the same time,
and others get status 503. A generation that takes longer than `generation_timeout`, by default 600 seconds, gets status
504.

### Using with OpenAI Python client

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="not-needed")

response = client.chat.completions.create(
    model="ludwig-llm",
    messages=[{"role": "user", "content": "Hello!"}],
)
print(response.choices[0].message.content)
```

---

## Ray Serve

[Ray Serve](https://docs.ray.io/en/latest/serve/index.html) provides autoscaling multi-replica
serving on a Ray cluster. Use this for production deployments where you need horizontal scaling
or traffic splitting.

### Install

```bash
pip install "ludwig[distributed]"
```

### Deploy

```python
import ray
from ludwig.serve_ray_serve import deploy_ludwig_model

ray.init(ignore_reinit_error=True)

handle = deploy_ludwig_model(
    model_path="results/experiment_run/model",
    name="sentiment",
    num_replicas=2,
    ray_actor_options={"num_gpus": 1},  # omit for CPU
)
```

Or via the CLI helper:

```bash
python examples/serving/ray_serve/deploy.py \
    --model_path ./results/my_model \
    --num_replicas 2 \
    --gpu \
    --block
```

### Send predictions

```bash
curl -X POST http://localhost:8000/sentiment \
  -H "Content-Type: application/json" \
  -d '{"text": "I love this product!"}'

# Batch (list of records)
curl -X POST http://localhost:8000/sentiment \
  -H "Content-Type: application/json" \
  -d '[{"text": "great"}, {"text": "terrible"}]'
```

---

## KServe

[KServe](https://kserve.github.io) is the standard for Kubernetes ML inference, implementing
the Open Inference Protocol v2. Use this for cloud/Kubernetes production deployments.

### Install

```bash
pip install kserve
```

### Serve locally

```bash
python -m ludwig.serve_kserve \
    --model_name sentiment \
    --model_path results/experiment_run/model
```

### Send v2 protocol requests

```bash
curl -X POST http://localhost:8080/v2/models/sentiment/infer \
  -H "Content-Type: application/json" \
  -d '{
    "inputs": [
      {"name": "text", "shape": [1], "datatype": "BYTES", "data": ["I love this!"]}
    ]
  }'
```

The endpoint `/v1/models/sentiment:predict` accepts `{"instances": [{"text": "I love this!"}]}`. Image and audio inputs are
not supported.

For full deployment examples (autoscaling, A/B testing, Kubernetes manifests) see the
[Ray Serve and KServe example](../examples/ray_serve.md).

---

## Choosing a serving option

| Option | Scale | Protocol | Best for |
|--------|-------|----------|----------|
| `ludwig serve` (FastAPI) | Single process | REST forms with uploads | Development, simple APIs |
| Ray Serve | Multi-replica, autoscaling | REST JSON | Production on Ray clusters |
| KServe | Kubernetes-native | OIP v2 | Enterprise Kubernetes |
| `ludwig.serve_vllm` | GPU-optimized | OpenAI-compatible | LLM serving |
