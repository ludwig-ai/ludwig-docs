---
description: "What is new in Ludwig 0.18: GRPO, DPO, KTO and ORPO training, group splits, Optuna search, anomaly detection, prediction uncertainty, and what to check when you upgrade."
---

Ludwig 0.18 trains LLMs on your own rewards and preferences, searches hyperparameters without a Ray cluster, and detects
anomalies. Its patch releases also make many documented options work that had no effect, or failed, in earlier versions.

```shell
pip install --upgrade ludwig
```

Ludwig 0.18 needs Python 3.12 or later. If you use an earlier version, read the [upgrade notes](#upgrade-notes): some
models have to be trained again.

## Highlights

### Align LLMs with rewards and preferences

| Trainer | Learns from | Since |
| --- | --- | --- |
| [`grpo`](../configuration/trainer.md#grpo-trainer) | A Python function of yours that scores the responses of the model | 0.18.0 |
| `dpo`, `orpo` | Pairs of a preferred and a rejected response | 0.18.1 |
| `kto` | Responses that are labeled as good or bad | 0.18.1 |

```yaml
model_type: llm
base_model: meta-llama/Llama-3.1-8B-Instruct

input_features:
  - name: prompt
    type: text

output_features:
  - name: chosen
    type: text

adapter:
  type: lora

trainer:
  type: dpo
  rejected_column: rejected
```

All of them work with LoRA and other adapters. `evaluate` reports the reward margin and reward accuracy of DPO, KTO and
ORPO models. [Read more about LLM alignment](../examples/llm/alignment.md).

### Estimate how certain predictions are

*Since 0.18.4.* `mc_dropout_samples` runs the model several times with dropout, and adds the column
`<feature>_uncertainty` to the predictions. `calibration` makes the probabilities match the accuracy of the model.

```yaml
output_features:
  - name: label
    type: category
    decoder:
      type: mlp_classifier
      dropout: 0.3
      mc_dropout_samples: 20
      calibration: temperature_scaling
```

[Read more about uncertainty](../user_guide/uncertainty.md).

### Detect anomalies

*Since 0.18.3.* Anomaly output features train Deep SVDD, Deep SAD or DROCC with or without labels, and choose the
threshold after the training. [Read more about anomaly features](../configuration/features/anomaly_features.md).

### Keep related rows in the same split

*Since 0.18.1.* A group split keeps all rows of a user, patient or document together, so that they cannot leak from the
training set into the test set.

```yaml
preprocessing:
  split:
    type: group
    column: user_id
```

### Search hyperparameters without Ray

*Since 0.18.1.* The `optuna` executor runs the trials one after the other, stops those that are losing, and can store
them in a database to continue later. Install it with `pip install 'ludwig[hyperopt]'`.

```yaml
hyperopt:
  executor:
    type: optuna
    num_samples: 50
    pruner: median
    storage: sqlite:///trials.db
```

[Read more about the Optuna executor](../configuration/hyperparameter_optimization.md#native-optuna-executor).

### Predict ordered classes

*Since 0.18.4.* The [`corn` loss](../configuration/features/loss_functions.md#corn-ordered-classes) learns ratings,
grades and other ordered classes in their order.

### Also new

- **Audio:** `wav2vec2`, `hubert` and `whisper` can be fine-tuned, and `sampling_rate_in_hz` converts all files to the
  same sampling rate (0.18.3).
- **Losses:** `focal`, `poly`, `dice`, `nt_xent` and [others](../configuration/features/loss_functions.md) work for all
  the features that they are documented for (0.18.3).
- **Faster LLM fine-tuning:** `trainer.packing` puts several short examples in one row (0.18.3).
- **Upload:** `ludwig upload hf_hub` uploads every type of model, not only LLMs (0.18.2).
- **Number encoders:** the bins of `ple` and `bins` follow the distribution of your data (0.18.4).
- **Training:** `model_soup: greedy` and `contrastive_pretrain_epochs` have an effect (0.18.4).
- **torchao:** quantization works with torchao 0.17 and later, with adapters too (0.18.0).

## Upgrade notes

Find the version that you use now, and read the notes of all later ones. The
[release notes](https://github.com/ludwig-ai/ludwig/releases) have all changes.

### From 0.18.3

- **Train models with the `corn` loss again.** They learned the classes in the order of their frequency. Their predictions
  could also be a class that does not exist, and their probabilities did not add up to 1.
- **Train models with `calibration` again if they were trained on a GPU.** The calibration was not saved with the model.
- **Options that had no effect are used now** when you train again: `robust_lambda`, `confidence_penalty`,
  `class_similarities` and `unique` of the softmax losses, `class_weights` of `next_token_softmax_cross_entropy`, and
  `calibration` and `mc_dropout_samples` of decoders. Remove them from your config if you do not want them. Models that are
  already trained keep their predictions, except with `mc_dropout_samples`, which averages them now.
- **`robust_lambda`** has to be between 0 and 1.
- **Training with several workers** no longer fails at the first evaluation.

### From 0.18.2 or earlier

- **Run predictions on Ray again.** They could be assigned to the wrong rows.
- **Upgrade servers that untrusted clients can reach**, because of
  [security fixes](https://github.com/ludwig-ai/ludwig/security/advisories). `ludwig serve` accepts 256 rows per request,
  unless you change `--max_batch_rows`.
- **Do not compare LLM metrics** such as `loss` and `perplexity` with those of earlier versions. They were computed at the
  wrong positions.
- **Check models that you trained further with `model_resume_path`.** If the dataset had changed, the weights were applied
  to other categories.
- **Train again** if you trained several times on datasets that contain images or audio instead of paths, or if `set` or
  `bag` features use `lowercase: true`.

### From 0.18.1 or earlier

- **Evaluate again if you use `sample_ratio` or `sample_size` with `split: test`.** The test split could contain rows of
  the training.

### From 0.18.0 or earlier

- **Train models with `dpo`, `kto` or `orpo` again.** They ignored the preferences. KTO needs `label_column` instead of
  `rejected_column`, and a `batch_size` of at least 2.
- **`executor: {type: optuna}` uses Optuna.** It was replaced with Ray Tune. Use `type: ray` for the old behaviour.

### From 0.17 or earlier

- **`type: grpo` needs `grpo_reward_function`.** It ran the DPO training before.
- **`eval_batch_size` is the same as `batch_size`** if you do not set it. Use `auto` to tune it as before.
- **`avg_precision_weighted` and `avg_recall_weighted`** have other values on imbalanced data. They were the accuracy.
