{% from './macros/includes.md' import render_fields, render_yaml %}

The top-level `preprocessing` section specifies dataset splitting (train, validation, test), sample ratio (undersampling the minority class or oversampling the majority class) and dataset balancing.

{% set preprocessing = get_preprocessing_schema() %}
{{ render_yaml(preprocessing, parent="preprocessing") }}

# Dataset Splitting

Data splitting is an important aspect of machine learning to train and evaluate
machine learning models.

Ludwig supports splitting data into train, validation, and test sets, and this
is configured using the top-level `preprocessing` section of the Ludwig config.

There is no set guideline or metric for how the data should be split; it may
depend on the size of your data or the type of problem.

There are a few different methods that Ludwig uses to split data. Each of these
methods is specified under the `split` subsection.

The following splitting methods are currently supported by Ludwig:

## Random Split

By default, Ludwig will randomly split the data into train, validation, and test
sets according to split probabilities, which by default are: `[0.7, 0.1, 0.2]`.

{% set random_split = get_split_schema("random") %}
{{ render_yaml(random_split, parent="split") }}

However, you can specify different splitting probabilities if you'd like by setting
the probabilities for each of the 3 datasets (so that they sum up to 1)

## Fixed Split

If you have a column denoting pre-defined splits (train, validation and test) that you want to use across experiments, Ludwig supports using fixed dataset splits.

The following config is an example that would perform fixed splitting using a column named `split` in the dataset:

{% set fixed_split = get_split_schema("fixed") %}
{{ render_yaml(fixed_split, parent="split") }}

Within the data itself, we would ensure that there is a column called `split` with the following
values for each row in the column based on the split we want to map that row to:

- `0`: train
- `1`: validation
- `2`: test

!!! note

    Your dataset must contain a train split. However, the validation and test splits
    are encouraged, but optional.

## Stratified Split

Sometimes you may want to split your data according to a particular column's distribution to maintain the same representation of this distribution across all your data subsets. This may
be particularly useful when you have more than one class and your dataset is imbalanced.

In order to perform stratified splitting, you specify the name of the column you want to perform stratified splitting on and the split probabilities.

The following config is an example that would perform stratified splitting for a column `color`:

{% set stratify_split = get_split_schema("stratify") %}
{{ render_yaml(stratify_split, parent="split", updates={"column": "color"}) }}

This helps ensure that the distribution of the values in `color` are
roughly the same across data subsets.

Validation and test sets are optional: a probability of `0`, as in
`probabilities: [0.8, 0.2, 0.0]`, gives an empty split. Small datasets work too,
even when a split has fewer rows than there are values in the column. Each split
then gets the same share of every value as far as its number of rows allows, and
a value that occurs in a single row always goes to the training set. Before
Ludwig 0.18.7, both cases stopped with an error.

## Datetime Split

Another common use case is splitting a column according to a datetime column
where you may want to have the data split in a temporal order.

This is useful for situations like
[backtesting](https://en.wikipedia.org/wiki/Backtesting) where a user wants to
make sure that a model trained on historical data would have performed well on
unseen future data.

If we were to use a uniformly random split strategy in these cases, then the
model may not generalize well if the data distribution is subject to change over
time. Splitting the training from the test data along the time dimension is one
way to avoid this false sense of confidence, by showing how well the model
should do on unseen data from the future.

For datetime-based splitting, we order the data by date (ascending) and then
split according to the `split_probabilities`. For example, if
`split_probabilities: [0.7, 0.1, 0.2]`, then the earliest _70%_ of the data will
be used for training, the middle _10%_ used for validation, and the last _20%_
used for testing.

The split reads dates the same way date features do, so the column can hold
dates written in any format (`2023-06-25`, `6/25/2023`, `25 Jun 2023` and mixed
formats), numeric timestamps in seconds, milliseconds, microseconds or
nanoseconds, and date or datetime values from Parquet or pandas. Dates with a
time zone are compared in UTC, and dates without one are taken to be in UTC.
Rows without a date are dropped, and a value that is not a date stops the split
with an error that shows it. Before Ludwig 0.18.6, dates like `6/25/2023` could be
sorted in the wrong order, and timestamps or mixed formats stopped the split.

The following config shows how to specify this type of splitting using a
datetime column named `created_ts`:

{% set datetime_split = get_split_schema("datetime") %}
{{ render_yaml(datetime_split, parent="split", updates={"column": "created_ts"}) }}

### Split sizes

Sizes are close to the probabilities but not always exact:

- **Local backend:** each split gets its probability times the number of rows,
  rounded down, and the last split with a probability above `0` also gets the
  rows left over. With 99 rows and `[0.7, 0.1, 0.2]`, that's 69, 9 and 21 rows.
- **Ray backend:** the data is split along whole partitions, so each split is
  within one partition of its share. With 14 partitions and `[0.7, 0.1, 0.2]`,
  that's 10, 1 and 3 partitions (71%, 7%, 21%).

Rows that share the same date can end up in two splits. Probabilities should sum
to `1`: this isn't checked, and the two backends handle other sums differently.

## Hash Split

Hash splitting deterministically assigns each sample to a split based on a hash
of a provided "key" column. This is a useful alternative to random splitting when
such a key is available for a couple of reasons:

- **To prevent data leakage**:
  For example, imagine you are predicting which users are likely to churn in a given month. If a user
  appears in both the train and test splits, then it may seem that your model is generalizing better than it actually is. In these cases,
  hashing on the user ID column will ensure that every sample for a user is assigned to the same split.
- **To ensure consistent assignment of samples to splits as the underlying dataset evolves over time**:
  Though random splitting is determinstic between runs due to the use of a random seed, if the underlying
  dataset changes (e.g., new samples are added over time), then samples may move into different splits. Hashing on a primary
  key will ensure that all existing samples retain their original splits as new samples are added over time.

{% set hash_split = get_split_schema("hash") %}
{{ render_yaml(hash_split, parent="split", updates={"column": "user_id"}) }}

## Group Split

Like hash splitting, group splitting (since Ludwig 0.18.1) keeps all rows that share a value in the same split.
It also takes the size of the groups into account, so the splits come closer to the requested proportions when
there are few groups or their sizes differ a lot. The assignment depends on the random seed.

Rows without a value in the column form one group.

Use hash splitting instead when existing samples must keep their split as new ones are added.

{% set group_split = get_split_schema("group") %}
{{ render_yaml(group_split, parent="split", updates={"column": "user_id"}) }}

# Data Balancing

Users working with imbalanced datasets can specify an oversampling or
undersampling parameter which will balance the data during preprocessing.

!!! warning

    Dataset balancing is **only supported for binary output features** currently.
    We are working to add category support in a future release.

!!! note

    Specifying both oversampling and undersampling parameters simultaneously is
    not supported.

## Oversampling

In this example, Ludwig draws extra rows of the minority class, with replacement, until it has half as many rows
as the majority class. All original rows are kept, and a dataset that is already at or above the ratio is not changed.

```yaml
preprocessing:
  oversample_minority: 0.5
```

## Undersampling

In this example, Ludwig drops rows of the majority class until the minority class has 0.7 times as many rows.
A dataset that is already at or above the ratio is not changed.

```yaml
preprocessing:
  undersample_majority: 0.7
```

# Sample Ratio and Size

Sometimes users may want to train on a sample of their input training data (maybe
there's too much, and we only need 20%, or we want to try out ideas on a smaller
subset of our data). In order to achieve this, a user can specify a `sample_ratio` or a `sample_size`
to indicate the ratio of the dataset to use for training.

By default, the sample ratio is 1.0, so if not specified, all the data will be
used for training. For example, if you only want to use 30% of my input data,
you could specify a config like this:

```yaml
preprocessing:
  sample_ratio: 0.3
```

Furthermore, if you want to specify the exact number of samples to use for training,
you can use the `sample_size` parameter. For example, if you want to use 1000 samples for training,
you could specify a config like this:

```yaml
preprocessing:
  sample_size: 1000
```
!!! warning

    `sample_size` can only be used when `sample_ratio` is 1.0, which is the default value.

The dataset is sampled before it is split. To predict or evaluate with `split: test`, pass the whole dataset that you
trained on: Ludwig takes the same sample and splits it in the same way. Versions before 0.18.2 split the whole dataset
instead, so the test split contained rows that the model was trained on.

# Global Max Sequence Length

There are [many factors at play](https://www.youtube.com/watch?v=g68qlo9Izf0&t=2685s)
when it comes to fine-tuning LLMs efficiently on a single GPU.

One of the most important parameters in your control to keep GPU memory usage in
check is the choice of the maximum sequence length.

Ludwig provides 3 primary knobs to control max sequence lengths. `global_max_sequence_length` is one such knob.
It is used to control the maximum length sequence fed to the LLM's forward pass during training. It represents the
joint total of tokens from your input feature concatenated with the tokens of your output feature that will be fed
to the model during training for each row in your dataset.

To understand how this parameter, here is an example. Let's say you have an input text feature with a row that has 20 tokens and
an output text feature with a row that has 15 tokens. Then:

- If you set `global_max_sequence_length` to 35, your entire input + output sequence will be passed into the model during training
- If you set `global_max_sequence_length` to a value greater than the sum, say 40, it will also ensure that the entire sequence is passed to the model during training
- If you set `global_max_sequence_length` to 25, then only the first 20 input feature tokens and the first 5 output feature tokens will be passed into the model during training.

For datasets with variable length sequences (which is the case in majority of all real world tasets), this will adjust each row individually during training.

You can explore all 3 options for controlling max sequence lengths and their tradeoffs [here](../configuration/large_language_model.md#max-sequence-lengths)

!!! note

    This parameter only affects models trained using the `llm` model type.

# Feature-specific preprocessing

To configure feature-specific preprocessing, please check
[datatype-specific documentation](features/supported_data_types.md).

# Lazy Preprocessing for Audio and Image

Audio and image features support **lazy preprocessing** — decoding files on-the-fly per batch
during training instead of decoding everything upfront.  This is the default behaviour
(`lazy: true`) and is strongly recommended for large datasets.

Key benefits:

- **Bounded peak memory**: only `batch_size` decoded samples live in memory at once, regardless
  of dataset size.
- **Faster preprocessing**: the preprocessing phase only copies paths, not decoded tensors.
- **HuggingFace streaming support**: in-memory PIL Images and audio dicts (from `datasets.load_dataset`)
  are cached to a local directory so the same lazy path is used for training.

Configure lazy preprocessing per feature:

```yaml
input_features:
  - name: audio
    type: audio
    preprocessing:
      lazy: true              # default
      lazy_cache_dir: null    # default: ~/.cache/ludwig/lazy_media/<feature_name>/

  - name: image
    type: image
    preprocessing:
      lazy: true
      lazy_cache_dir: /fast/nvme/my_project/cache
```

For a full explanation of how lazy preprocessing works, the memory trade-offs, supported input
types (HF dicts, PIL Images, numpy arrays, raw bytes), and cache directory configuration, see
[Lazy Preprocessing for Audio and Image](../user_guide/datasets/data_preprocessing.md#lazy-preprocessing-for-audio-and-image)
in the User Guide.
