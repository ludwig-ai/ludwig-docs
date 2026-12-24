# Anomaly Features

!!! note "Ludwig 0.18.3 or later"

    In earlier versions, training a model with an `anomaly` output feature fails.

The `anomaly` output feature type enables **unsupervised anomaly detection** using the
[Deep SVDD](https://proceedings.mlr.press/v80/ruff18a.html) (Deep Support Vector Data Description) objective.

Instead of predicting a label, the model learns a compact representation of "normal" data in a latent
hypersphere. At inference time, each sample is scored by its squared distance to the centre of that
hypersphere: samples far from the centre are flagged as anomalies.

```
anomaly_score = ||z - c||²
```

where `z` is the output of the decoder's fully connected layers and `c` is the hypersphere centre: the mean of `z` over
the training set before the training, without the rows that are labeled as anomalies.

This makes Ludwig's anomaly feature a natural fit for multimodal anomaly detection: use any combination
of tabular, image, text, or audio input features with the ECD combiner, and the anomaly decoder will
find a joint hypersphere in the fused latent space.

## Minimal config

```yaml
input_features:
  - name: temperature
    type: number
  - name: vibration
    type: number
  - name: log_message
    type: text

output_features:
  - name: anomaly_score
    type: anomaly
```

Train with only normal (non-anomalous) samples. After training, `ludwig predict` returns the score of each sample and
whether it is an anomaly.

## Labels

The column of the output feature has the labels `0` (normal), `1` (anomaly) and `-1` (unlabeled). Missing values are
unlabeled, and so are all rows if the dataset does not have the column. `deep_sad` learns to keep labeled anomalies away from the
centre, and the other losses leave them out.
Evaluation needs them for all metrics but `loss`, and ignores unlabeled rows.

## Output columns

| Column | Description |
|--------|-------------|
| `NAME_anomaly_score` | Squared distance to the hypersphere centre (higher = more anomalous) |
| `NAME_predictions` | Whether the score reaches the threshold |

## Threshold

| Parameter | Default | Description |
|-----------|---------|-------------|
| `threshold` | `auto` | Score from which on a sample is an anomaly. `auto` chooses it after the training. |
| `threshold_percentile` | `95.0` | With `auto`, the percentile of the scores of the validation set that becomes the threshold. Rows labeled as anomalies are left out. Without a validation set, the training set is used. |

## Metrics

| Metric | Description |
|--------|-------------|
| `loss` | Value of the loss. The default validation metric, because it needs no labels. |
| `anomaly_auroc` | Area under the ROC curve: the probability that an anomaly has a higher score than a normal sample |
| `f1_max` | Best F1 score that any threshold reaches |

If your validation set has labeled anomalies, set `validation_metric: anomaly_auroc` in the `trainer` section.

## Decoder parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `type` | `anomaly` | Must be `anomaly` |
| `num_fc_layers` | `1` | Number of fully connected layers. Without any, a model with only numbers as inputs has nothing to train. |
| `fc_output_size` | `256` | Size of these layers |
| `fc_use_bias` | `false` | Whether these layers have a bias. With one, the model can map all inputs to the centre. |

## Loss

The anomaly feature uses the **Deep SVDD** loss: the mean squared distance of all training samples to
the centre of the hypersphere. The objective pushes normal-sample representations toward the centre.

Optional auxiliary loss functions:

| Loss | Description |
|------|-------------|
| `deep_svdd` | Deep SVDD (default). `nu` is the share of training samples allowed outside the hypersphere (default `0.1`). `nu: 0` pulls all samples to the centre. |
| `deep_sad` | [Deep SAD](https://arxiv.org/abs/1906.02694) — semi-supervised, uses a small set of labelled anomalies during training |
| `drocc` | [DROCC](https://arxiv.org/abs/2002.12718) — also requires that slightly perturbed samples are farther from the centre |

```yaml
output_features:
  - name: anomaly_score
    type: anomaly
    loss:
      type: drocc
      perturbation_strength: 0.1   # size of the perturbations, relative to the combiner output
      num_perturbation_steps: 5    # steps to find the perturbation that looks the most normal
```

## Avoiding collapse

The loss is lowest if all samples have the same score, which is useless. Models with bias parameters, which most encoders
and combiners have, can learn that, and **the training loss does not show it**. In our tests with synthetic data, a
transformer combiner separated all anomalies after 5 epochs, but did worse than guessing in some runs of 60 epochs.

- If all output features are anomaly features and the config has no combiner, Ludwig uses `concat`, which cannot collapse
  by itself.
- Ludwig logs a warning before the training if the encoders or the combiner have trainable bias parameters.
- For such models, check `anomaly_auroc` on a validation set with some labeled anomalies, freeze pretrained encoders
  (`trainable: false`), or use `deep_sad` with a few labeled anomalies.
- `drocc` perturbs the output of the combiner. It protects the layers of the decoder, but not the encoders and the
  combiner.

## Example: anomaly detection on sensor data

```yaml
model_type: ecd

input_features:
  - name: sensor_a
    type: number
  - name: sensor_b
    type: number
  - name: sensor_c
    type: number

output_features:
  - name: anomaly
    type: anomaly

trainer:
  epochs: 20
  learning_rate: 0.001

combiner:
  type: concat
```

Train on a dataset containing only normal sensor readings. Evaluate by scoring held-out normal and
anomalous samples — anomalous samples should have noticeably higher scores.

## Notes

- The hypersphere centre does not change during the training. This is the standard Deep SVDD protocol.
- Use the ECD model type. The `anomaly` output feature is not supported with `llm`.
- For best results, normalise numeric input features (`preprocessing: normalization: zscore`).
