{% from './macros/includes.md' import render_fields, render_yaml %}
{% set mv_details = "See [Missing Value Strategy](./input_features.md#missing-value-strategy) for details." %}
{% set type = "See explanations for each type [here](audio_features.md#input-features)." %}
{% set details = {"missing_value_strategy": mv_details, "type": type} %}

# Preprocessing

Example of a preprocessing specification (assuming the audio files have a sample rate of 16000):

{% set preprocessing = get_feature_preprocessing_schema("audio") %}
{{ render_yaml(preprocessing, parent="preprocessing") }}

Ludwig supports reading audio files using PyTorch's [Torchaudio](https://pytorch.org/audio/stable/index.html) library. This library supports `WAV`, `AMB`, `MP3`, `FLAC`, `OGG/VORBIS`, `OPUS`, `SPHERE`, and `AMR-NB` formats. It needs [FFmpeg](https://ffmpeg.org/).

Ludwig uses the first channel of each file, so a dataset can mix mono and stereo files.
Files that can't be read are replaced by the mean of the other files with `mode: eager`, and by silence otherwise.
To list them before training, run [`ludwig preprocess --check_data`](../../user_guide/datasets/data_preprocessing.md#finding-bad-files-before-training).

Parameters:

{{ render_fields(schema_class_to_fields(preprocessing), details=details) }}

Preprocessing parameters can also be defined once and applied to all audio input features using the [Type-Global Preprocessing](../defaults.md#type-global-preprocessing) section.

## Padding

Files that are shorter than `audio_file_length_limit_in_s` are padded with `padding_value` at the end. The encoders ignore
those steps, so the length limit doesn't change the output for shorter files.

## Preprocessing Modes

Ludwig supports three preprocessing modes for audio features, controlled by the `mode` parameter:

| Mode | Preprocessing memory | Training epoch 1 | Training epoch 2+ | Best for |
|------|----------------------|------------------|---------------------|----------|
| `eager` | High (O(N×tensor)) | Fast | Fast | Small datasets that fit in RAM |
| `lazy` (default) | Low (O(batch)) | Slower (decode-bound) | Slower | Large datasets |
| `lazy_cached` | Low (O(batch)) | Fast (GPU pipelined) | Very fast (memmap) | Large datasets, any GPU speed |

### `mode: lazy` (default)

Ludwig stores file paths in the processed dataset and decodes audio clips on-the-fly, one batch at
a time, during training.  Decoding runs in a `ThreadPoolExecutor` that overlaps with the GPU forward
pass.  For FBANK features, the thread-pool size is automatically capped to avoid CPU
over-subscription (each decode already uses PyTorch's internal thread pool).

### `mode: lazy_cached`

On the first training epoch, audio is decoded per batch (same as `lazy`) and written to a numpy
memmap alongside the Parquet cache.  From epoch 2 onward, the memmap is read directly
(~0.1 ms/batch), eliminating decode overhead entirely.

### `mode: eager`

All audio files are decoded during preprocessing and stored as tensors in the Parquet cache.
Use this only when the full decoded dataset fits comfortably in memory.

### Configuration Examples

```yaml
input_features:
  - name: audio
    type: audio
    preprocessing:
      mode: lazy               # default
      prefetch_size: null      # auto (4 for lazy/lazy_cached, 0 for eager)
      lazy_cache_dir: null     # default: ~/.cache/ludwig/lazy_media/<feature_name>/
      audio_file_length_limit_in_s: 7.5
      type: fbank
      num_filter_bands: 80
```

```yaml
input_features:
  - name: audio
    type: audio
    preprocessing:
      mode: lazy_cached        # decode+cache on epoch 1; memmap from epoch 2+
      lazy_cache_dir: /fast/nvme/audio_cache
```

```yaml
input_features:
  - name: audio
    type: audio
    preprocessing:
      mode: eager              # decode everything upfront
```

See [Choosing a Preprocessing Mode](../../user_guide/datasets/data_preprocessing.md#choosing-a-preprocessing-mode)
for a full comparison.

### Lazy Preprocessing with HuggingFace Datasets

When loading a HuggingFace dataset (e.g. `datasets.load_dataset(...)`), audio columns are delivered
as Python dicts — not file paths:

```python
{
    "array": np.ndarray,  # decoded waveform, shape (samples,)
    "sampling_rate": 16000,  # sample rate in Hz
    "path": "/path/to/cache.wav",  # optional: HF's local cache path
}
```

Ludwig handles this transparently:

1. **If `path` points to an existing file on disk** (HuggingFace's local cache), Ludwig reuses that
   file directly — no copy is made.
2. **Otherwise**, Ludwig writes the waveform to a WAV file in `lazy_cache_dir` and uses that path.

The cache is persistent and idempotent — subsequent runs skip the write step entirely.

### Controlling the Cache Directory

`lazy_cache_dir` controls where WAV files are written for in-memory sources (HuggingFace datasets).
The decoded memmap for `lazy_cached` mode is placed next to the Parquet cache, not inside
`lazy_cache_dir`.

```yaml
input_features:
  - name: speech
    type: audio
    preprocessing:
      mode: lazy_cached
      lazy_cache_dir: /fast/nvme/my_project/audio_cache
```

The per-feature subdirectory is created automatically.

### Bare Tensor Inputs

If your dataset delivers bare `torch.Tensor` objects (shape `(channels, samples)` or `(samples,)`)
instead of dicts, Ludwig treats them the same as the in-memory dict case: tensors are written to WAV
files in `lazy_cache_dir` using the sample rate recorded in the feature metadata.

# Input Features

Audio files are transformed into one of the following types according to `type` under the `preprocessing` configuration.

- **`raw`**: Audio file is transformed into a float valued tensor of size `N x L x W` (where `N` is the size of the dataset and `L` corresponds to `audio_file_length_limit_in_s * sample_rate` and `W = 1`).
- **`stft`**: Audio is transformed to the `stft` magnitude. Audio file is transformed into a float valued tensor of size `N x L x W` (where `N` is the size of the dataset, `L` corresponds to `ceil(audio_file_length_limit_in_s * sample_rate - window_length_in_s * sample_rate + 1/ window_shift_in_s * sample_rate) + 1` and `W` corresponds to `num_fft_points / 2`).
- **`fbank`**: Audio file is transformed to FBANK features (also called log Mel-filter bank values). FBANK features are implemented according to their definition in the [HTK Book](http://www.inf.u-szeged.hu/~tothl/speech/htkbook.pdf): Raw Signal -> Preemphasis -> DC mean removal -> `stft` magnitude -> Power spectrum: `stft^2` -> mel-filter bank values: triangular filters equally spaced on a Mel-scale are applied -> log-compression: `log()`. Overall the audio file is transformed into a float valued tensor of size `N x L x W` with `N,L` being equal to the ones in `stft` and `W` being equal to `num_filter_bands`.
- **`stft_phase`**: The phase information for each stft bin is appended to the `stft` magnitude so that the audio file is transformed into a float valued tensor of size `N x L x 2W` with `N,L,W` being equal to the ones in `stft`.
- **`group_delay`**: Audio is transformed to group delay features according to Equation (23) in this [paper](https://www.ias.ac.in/article/fullyext/sadh/036/05/0745-0782). Group_delay features has the same tensor size as `stft`.

The encoder parameters specified at the feature level are:

- **`tied`** (default `null`): name of another input feature to tie the weights of the encoder with. It needs to be the name of
a feature of the same type and with the same encoder parameters.

Example audio feature entry in the input features list:

```yaml
name: audio_column_name
type: audio
tied: null
encoder:
    type: parallel_cnn
```

## Encoders

Audio feature encoders include all [Sequence Features](sequence_features.md#input-features) encoders as well as the
pretrained audio encoders described below.

The pretrained encoders take the waveform. For features with one of them, Ludwig sets `type: raw`,
`sampling_rate_in_hz: 16000`, `padding_value: 0` and `norm: null` in the `preprocessing` section, and converts files with
other sampling rates. They need Ludwig 0.18.3 or later.

Encoder type and encoder parameters can also be defined once and applied to all audio input features using the [Type-Global Encoder](../defaults.md#type-global-encoder) section.

### Wav2Vec2 Encoder

The Wav2Vec2 encoder (Baevski et al., "wav2vec 2.0: A Framework for Self-Supervised Learning of Speech
Representations", NeurIPS 2020) processes raw audio waveforms using self-supervised contrastive learning
over masked latent representations. It produces contextualized speech features suitable for speech
recognition, audio classification, and speaker identification.

Default pretrained model: `facebook/wav2vec2-base`

{% set wav2vec2_encoder = get_encoder_schema("audio", "wav2vec2") %}
{{ render_yaml(wav2vec2_encoder, parent="encoder") }}

Parameters:

{{ render_fields(schema_class_to_fields(wav2vec2_encoder, exclude=["type"])) }}

### Whisper Encoder

The Whisper encoder (Radford et al., "Robust Speech Recognition via Large-Scale Weak Supervision",
ICML 2023) is the encoder portion of OpenAI's Whisper model, trained on 680,000 hours of multilingual
audio data. It excels at noisy and multilingual speech tasks.

The encoder computes the log-mel spectrogram from the waveform. It works on 30 seconds of audio: shorter audio is padded, and
the rest of longer audio is ignored.

Default pretrained model: `openai/whisper-base`

{% set whisper_encoder = get_encoder_schema("audio", "whisper") %}
{{ render_yaml(whisper_encoder, parent="encoder") }}

Parameters:

{{ render_fields(schema_class_to_fields(whisper_encoder, exclude=["type"])) }}

### HuBERT Encoder

The HuBERT encoder (Hsu et al., "HuBERT: Self-Supervised Speech Representation Learning by Masked
Prediction of Hidden Units", IEEE/ACM TASLP 2021) uses self-supervised masked prediction to learn
speech representations. It is particularly effective for speaker verification, emotion recognition,
and audio classification tasks.

Default pretrained model: `facebook/hubert-base-ls960`

{% set hubert_encoder = get_encoder_schema("audio", "hubert") %}
{{ render_yaml(hubert_encoder, parent="encoder") }}

Parameters:

{{ render_fields(schema_class_to_fields(hubert_encoder, exclude=["type"])) }}

# Output Features

There are no audio decoders at the moment.

If this unlocks an interesting use case for your application, please file a GitHub Issue or ping the
[Community Discord](https://discord.gg/CBgdrGnZjy).
