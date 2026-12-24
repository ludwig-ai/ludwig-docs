---
description: Install Ludwig via pip, Docker, or from source. Supports optional dependency groups for LLMs, distributed training on Ray, audio, and more.
---

# Use pip

For users familiar with Python, we recommend installing with [`pip`](https://pip.pypa.io/en/stable/) within an isolated
[virtual environment](https://docs.python-guide.org/dev/virtualenvs/). If not, you can use our
pre-built [`docker`](https://hub.docker.com/search?q=ludwigai) images.

```sh
pip install ludwig
```

Ludwig needs Python 3.12 or later, and installs PyTorch 2.11 or later. To read audio files, install
[FFmpeg](https://ffmpeg.org/) too, for example with `apt install ffmpeg` or `brew install ffmpeg`.

For large or long-running workloads, Ludwig can be run remotely in the cloud or on a private compute cluster using [`Ray`](ray.md).

## Install additional packages

Optional Ludwig functionality is separated out into subpackages. Install what you need:

- `ludwig[llm]` for LLM dependencies.
- `ludwig[serve]` for serving dependencies.
- `ludwig[viz]` for visualization dependencies.
- `ludwig[hyperopt]` for hyperparameter optimization with [Ray Tune](https://docs.ray.io/en/latest/tune/index.html) or [Optuna](https://optuna.org/).
- `ludwig[distributed]` for distributed training on [Ray](https://www.ray.io/) using [Dask](https://dask.org/).
- `ludwig[explain]` for prediction explanations.
- `ludwig[test]` for running ludwig's integration and unit tests.
- `ludwig[benchmarking]` for Ludwig model benchmarking.
- `ludwig[full]` for the full set of dependencies.

## Install from git

```sh
pip install git+https://github.com/ludwig-ai/ludwig.git
```

## Install from source

```sh
git clone https://github.com/ludwig-ai/ludwig.git
cd ludwig
pip install -e .
```

# Use devcontainers

Ludwig supports development on [VSCode devcontainers](https://code.visualstudio.com/docs/devcontainers/containers). See Ludwig's [devcontainer files](https://github.com/ludwig-ai/ludwig/tree/main/.devcontainer).

# Use pre-build docker images

See Ludiwg's [docker docs](docker.md).
