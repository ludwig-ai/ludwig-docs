{% from './macros/includes.md' import render_fields, render_yaml %}
{% set mv_details = "See [Missing Value Strategy](./input_features.md#missing-value-strategy) for details." %}
{% set details = {"missing_value_strategy": mv_details} %}

# Preprocessing

Sequence features are transformed into an integer valued matrix of size `n x l` (where `n` is the number of rows and `l`
is the minimum of the length of the longest sequence and a `max_sequence_length` parameter) and added to HDF5 with a
key that reflects the name of column in the dataset.
Each sequence in mapped to a list of integers internally. First, a tokenizer converts each sequence to a list of tokens
(default tokenization is done by splitting on spaces).
Next, a dictionary is constructed which maps each unique token to its frequency in the dataset column. Tokens are ranked
by frequency and a sequential integer ID is assigned from the most frequent to the most rare. Ludwig uses `<PAD>`,
`<UNK>`, `<SOS>`, and `<EOS>` special symbols for padding, unknown, start, and end, consistent with common NLP deep
learning practices. Special symbols can also be set manually in the preprocessing config.
The column name is added to the JSON file, with an associated dictionary containing

1. the mapping from integer to string (`idx2str`)
1. the mapping from string to id (`str2idx`)
1. the mapping from string to frequency (`str2freq`)
1. the maximum length of all sequences (`max_sequence_length`)
1. additional preprocessing information (how to fill missing values and what token to use to fill missing values)

{% set preprocessing = get_feature_preprocessing_schema("sequence") %}
{{ render_yaml(preprocessing, parent="preprocessing") }}

Parameters:

{{ render_fields(schema_class_to_fields(preprocessing), details=details) }}

Preprocessing parameters can also be defined once and applied to all sequence input features using the [Type-Global Preprocessing](../defaults.md#type-global-preprocessing) section.

# Input Features

Sequence features have several encoders and each of them has its own parameters.
Inputs are of size `b` while outputs are of size `b x h` where `b` is the batch size and `h` is the dimensionality of
the output of the encoder.
In case a representation for each element of the sequence is needed (for example for tagging them, or for using an
attention mechanism), one can specify the parameter `reduce_output` to be `null` and the output will be a `b x s x h`
tensor where `s` is the length of the sequence.
Some encoders, because of their inner workings, may require additional parameters to be specified in order to obtain one
representation for each element of the sequence.
For instance the `parallel_cnn` encoder by default pools and flattens the sequence dimension and then passes the
flattened vector through fully connected layers, so in order to obtain the full sequence tensor one has to specify
`reduce_output: null`.

The encoder parameters specified at the feature level are:

- **`tied`** (default `null`): name of another input feature to tie the weights of the encoder with. It needs to be the name of
a feature of the same type and with the same encoder parameters.

Example sequence feature entry in the input features list:

```yaml
name: sequence_column_name
type: sequence
tied: null
encoder:
    type: stacked_cnn
```

The available encoder parameters:

- **`type`** (default `parallel_cnn`): the name of the encoder to use to encode the sequence, one of `embed`,
`parallel_cnn`, `stacked_cnn`, `stacked_parallel_cnn`, `rnn`, `cnnrnn`, `transformer`, `mamba` and `passthrough`
(equivalent to `null` or `None`).

Encoder type and encoder parameters can also be defined once and applied to all sequence input features using the [Type-Global Encoder](../defaults.md#type-global-encoder) section.

## Encoders

### Embed Encoder

``` mermaid
graph LR
  A["12\n7\n43\n65\n23\n4\n1"] --> B["emb_12\nemb__7\nemb_43\nemb_65\nemb_23\nemb__4\nemb__1"];
  B --> C["Aggregation\n Reduce\n Operation"];
  C --> ...;
```
{ data-search-exclude }

The embed encoder simply maps each token in the input sequence to an embedding, creating a `b x s x h` tensor where `b`
is the batch size, `s` is the length of the sequence and `h` is the embedding size.
The tensor is reduced along the `s` dimension to obtain a single vector of size `h` for each element of the batch.
If you want to output the full `b x s x h` tensor, you can specify `reduce_output: null`.

{% set seq_encoder = get_encoder_schema("sequence", "embed") %}
{{ render_yaml(seq_encoder, parent="encoder") }}

Parameters:

{{ render_fields(schema_class_to_fields(seq_encoder, exclude=["type"])) }}

### Parallel CNN Encoder

``` mermaid
graph LR
  A["12\n7\n43\n65\n23\n4\n1"] --> C["emb_12\nemb__7\nemb_43\nemb_65\nemb_23\nemb__4\nemb__1"];
  C --> D1["1D Conv\n Width 2"] --> E1["Pool"];
  C --> D2["1D Conv\n Width 3"] --> E2["Pool"];
  C --> D3["1D Conv\n Width 4"] --> E3["Pool"];
  C --> D4["1D Conv\n Width 5"] --> E4["Pool"];
  E1 --> F["Concat"] --> G["Fully\n Connected\n Layers"] --> H["..."];
  E2 --> F;
  E3 --> F;
  E4 --> F;
```
{ data-search-exclude }

The parallel cnn encoder is inspired by
[Yoon Kim's Convolutional Neural Network for Sentence Classification](https://arxiv.org/abs/1408.5882).
It works by first mapping the input token sequence `b x s` (where `b` is the batch size and `s` is the length of the
sequence) into a sequence of embeddings, then it passes the embedding through a number of parallel 1d convolutional
layers with different filter size (by default 4 layers with filter size 2, 3, 4 and 5), followed by max pooling and
concatenation.
This single vector concatenating the outputs of the parallel convolutional layers is then passed through a stack of
fully connected layers and returned as a `b x h` tensor where `h` is the output size of the last fully connected layer.
If you want to output the full `b x s x h` tensor, you can specify `reduce_output: null`.

{% set seq_encoder = get_encoder_schema("sequence", "parallel_cnn") %}
{{ render_yaml(seq_encoder, parent="encoder") }}

Parameters:

{{ render_fields(schema_class_to_fields(seq_encoder, exclude=["type"])) }}

### Stacked CNN Encoder

``` mermaid
graph LR
  A["12\n7\n43\n65\n23\n4\n1"] --> B["emb_12\nemb__7\nemb_43\nemb_65\nemb_23\nemb__4\nemb__1"];
  B --> C["1D Conv Layers\n Different Widths"];
  C --> D["Fully\n Connected\n Layers"];
  D --> ...;
```
{ data-search-exclude }

The stacked cnn encoder is inspired by [Xiang Zhang at all's Character-level Convolutional Networks for Text Classification](https://arxiv.org/abs/1509.01626).
It works by first mapping the input token sequence `b x s` (where `b` is the batch size and `s` is the length of the
sequence) into a sequence of embeddings, then it passes the embedding through a stack of 1d convolutional layers with
different filter size (by default 6 layers with filter size 7, 7, 3, 3, 3 and 3), followed by an optional final pool and
by a flatten operation.
This single flatten vector is then passed through a stack of fully connected layers and returned as a `b x h` tensor
where `h` is the output size of the last fully connected layer.
If you want to output the full `b x s x h` tensor, you can specify the `pool_size` of all your `conv_layers` to be
`null`  and `reduce_output: null`, while if `pool_size` has a value different from `null` and `reduce_output: null` the
returned tensor will be of shape `b x s' x h`, where `s'` is width of the output of the last convolutional layer.

{% set seq_encoder = get_encoder_schema("sequence", "stacked_cnn") %}
{{ render_yaml(seq_encoder, parent="encoder") }}

Parameters:

{{ render_fields(schema_class_to_fields(seq_encoder, exclude=["type"])) }}

### Stacked Parallel CNN Encoder

``` mermaid
graph LR
  A["12\n7\n43\n65\n23\n4\n1"] --> C["emb_12\nemb__7\nemb_43\nemb_65\nemb_23\nemb__4\nemb__1"];
  C --> D1["1D Conv\n Width 2"] --> E["Concat"];
  C --> D2["1D Conv\n Width 3"] --> E;
  C --> D3["1D Conv\n Width 4"] --> E;
  C --> D4["1D Conv\n Width 5"] --> E;
  E --> F["..."];
  F --> G1["1D Conv\n Width 2"] --> H["Concat"];
  F --> G2["1D Conv\n Width 3"] --> H;
  F --> G3["1D Conv\n Width 4"] --> H;
  F --> G4["1D Conv\n Width 5"] --> H;
  H --> I["Pool"] --> J["Fully\n Connected\n Layers"] --> K["..."];
```
{ data-search-exclude }

The stacked parallel cnn encoder is a combination of the Parallel CNN and the Stacked CNN encoders where each layer of
the stack is composed of parallel convolutional layers.
It works by first mapping the input token sequence `b x s` (where `b` is the batch size and `s` is the length of the
sequence) into a sequence of embeddings, then it passes the embedding through a stack of several parallel 1d
convolutional layers with different filter size, followed by an optional final pool and by a flatten operation.
This single flattened vector is then passed through a stack of fully connected layers and returned as a `b x h` tensor
where `h` is the output size of the last fully connected layer.
If you want to output the full `b x s x h` tensor, you can specify `reduce_output: null`.

{% set seq_encoder = get_encoder_schema("sequence", "stacked_parallel_cnn") %}
{{ render_yaml(seq_encoder, parent="encoder") }}

Parameters:

{{ render_fields(schema_class_to_fields(seq_encoder, exclude=["type"])) }}

### RNN Encoder

``` mermaid
graph LR
  A["12\n7\n43\n65\n23\n4\n1"] --> B["emb_12\nemb__7\nemb_43\nemb_65\nemb_23\nemb__4\nemb__1"];
  B --> C["RNN Layers"];
  C --> D["Fully\n Connected\n Layers"];
  D --> ...;
```
{ data-search-exclude }

The rnn encoder works by first mapping the input token sequence `b x s` (where `b` is the batch size and `s` is the
length of the sequence) into a sequence of embeddings, then it passes the embedding through a stack of recurrent layers
(by default 1 layer), followed by a reduce operation that by default only returns the last output, but can perform other
reduce functions.
If you want to output the full `b x s x h` where `h` is the size of the output of the last rnn layer, you can specify
`reduce_output: null`.

{% set seq_encoder = get_encoder_schema("sequence", "rnn") %}
{{ render_yaml(seq_encoder, parent="encoder") }}

Parameters:

{{ render_fields(schema_class_to_fields(seq_encoder, exclude=["type"])) }}

### CNN RNN Encoder

``` mermaid
graph LR
  A["12\n7\n43\n65\n23\n4\n1"] --> B["emb_12\nemb__7\nemb_43\nemb_65\nemb_23\nemb__4\nemb__1"];
  B --> C1["CNN Layers"];
  C1 --> C2["RNN Layers"];
  C2 --> D["Fully\n Connected\n Layers"];
  D --> ...;
```
{ data-search-exclude }

The `cnnrnn` encoder works by first mapping the input token sequence `b x s` (where `b` is the batch size and `s` is
the length of the sequence) into a sequence of embeddings, then it passes the embedding through a stack of convolutional
layers (by default 2), that is followed by a stack of recurrent layers (by default 1), followed by a reduce operation
that by default only returns the last output, but can perform other reduce functions.
If you want to output the full `b x s x h` where `h` is the size of the output of the last rnn layer, you can specify
`reduce_output: null`.

{% set seq_encoder = get_encoder_schema("sequence", "cnnrnn") %}
{{ render_yaml(seq_encoder, parent="encoder") }}

Parameters:

{{ render_fields(schema_class_to_fields(seq_encoder, exclude=["type"])) }}

### Transformer Encoder

``` mermaid
graph LR
  A["12\n7\n43\n65\n23\n4\n1"] --> B["emb_12\nemb__7\nemb_43\nemb_65\nemb_23\nemb__4\nemb__1"];
  B --> C["Transformer\n Blocks"];
  C --> D["Fully\n Connected\n Layers"];
  D --> ...;
```
{ data-search-exclude }

The `transformer` encoder implements a stack of transformer blocks, replicating the architecture introduced in the
[Attention is all you need](https://arxiv.org/abs/1706.03762) paper, and adds am optional stack of fully connected
layers at the end.

The stacked transformer encoder supports Rotary Position Embeddings (RoPE) via the `use_rope`
parameter. When enabled, absolute positional embeddings are replaced with rotary embeddings that
encode relative position information directly in the attention computation. RoPE provides better
length generalization and is used by all modern LLMs (LLaMA, Mistral, etc.).

{% set seq_encoder = get_encoder_schema("sequence", "transformer") %}
{{ render_yaml(seq_encoder, parent="encoder") }}

Parameters:

{{ render_fields(schema_class_to_fields(seq_encoder, exclude=["type"])) }}

### Mamba Encoder

The Mamba encoder is inspired by selective state space models (Gu & Dao, "Mamba: Linear-Time
Sequence Modeling with Selective State Spaces", 2024). It uses gated depthwise convolution to
process sequences in linear time, making it suitable for very long sequences where transformer
attention is too expensive.

Unlike transformers which have O(n^2) attention complexity, Mamba processes sequences in O(n) time
and memory, making it practical for sequences of 10,000+ tokens.

{% set mamba_encoder = get_encoder_schema("sequence", "mamba") %}
{{ render_yaml(mamba_encoder, parent="encoder") }}

Parameters:

{{ render_fields(schema_class_to_fields(mamba_encoder, exclude=["type"])) }}

### Mamba-2 Encoder

[Mamba-2](https://arxiv.org/abs/2405.21060) (Dao & Gu, 2024) extends Mamba-1 with multi-head
structured state space duality (SSD). It is faster than Mamba-1 on modern hardware and supports
a wider range of sequence lengths. Uses pure-PyTorch kernels — no special CUDA installation required.

```yaml
input_features:
  - name: seq_feature
    type: sequence
    encoder:
      type: mamba2
      d_model: 256
      n_layers: 4
      num_heads: 8
      output_size: 256
      reduce_output: mean
```

{% set mamba2_seq_encoder = get_encoder_schema("sequence", "mamba2") %}
{{ render_yaml(mamba2_seq_encoder, parent="encoder") }}

Parameters:

{{ render_fields(schema_class_to_fields(mamba2_seq_encoder, exclude=["type"])) }}

### Jamba Encoder

[Jamba](https://arxiv.org/abs/2403.19887) (Lieber et al., 2024) alternates between Mamba-2 SSM
blocks and Transformer attention blocks. The ratio is controlled by `attention_every_k`.

```yaml
input_features:
  - name: seq_feature
    type: sequence
    encoder:
      type: jamba
      d_model: 256
      n_layers: 8
      attention_every_k: 4
      output_size: 256
      reduce_output: mean
```

{% set jamba_seq_encoder = get_encoder_schema("sequence", "jamba") %}
{{ render_yaml(jamba_seq_encoder, parent="encoder") }}

Parameters:

{{ render_fields(schema_class_to_fields(jamba_seq_encoder, exclude=["type"])) }}

# Output Features

Sequence output features can be used for either tagging (classifying each element of an input sequence) or
generation (generating a sequence by sampling from the model). Ludwig provides two sequence decoders named `tagger` and
`generator` respectively.

Example sequence output feature using default parameters:

```yaml
name: seq_column_name
type: sequence
reduce_input: null
dependencies: []
reduce_dependencies: sum
loss:
    type: softmax_cross_entropy
    confidence_penalty: 0
    robust_lambda: 0
    class_weights: 1
    class_similarities_temperature: 0
decoder:
    type: generator
```

Parameters:

- **`reduce_input`** (default `sum`): defines how to reduce an input that is not a vector, but a matrix or a higher order
tensor, on the first dimension (second if you count the batch dimension). Available values are: `sum`, `mean` or `avg`,
`max`, `concat` (concatenates along the sequence dimension), `last` (returns the last vector of the sequence dimension).
- **`dependencies`** (default `[]`): the output features this one is dependent on. For a detailed explanation refer to
[Output Feature Dependencies](output_features.md#output-feature-dependencies).
- **`reduce_dependencies`** (default `sum`): defines how to reduce the output of a dependent feature that is not a vector,
but a matrix or a higher order tensor, on the first dimension (second if you count the batch dimension). Available
values are: `sum`, `mean` or `avg`, `max`, `concat` (concatenates along the sequence dimension), `last` (returns the
last vector of the sequence dimension).
- **`loss`** (default `{type: softmax_cross_entropy, class_similarities_temperature: 0, class_weights: 1,
confidence_penalty: 0, robust_lambda: 0}`): is a dictionary containing a loss `type`. The only available
loss `type` for sequences is `softmax_cross_entropy`. See [Loss](#loss) for details.
- **`decoder`** (default: `{"type": "generator"}`): Decoder for the desired task. Options: `generator`, `transformer_generator`, `tagger`. See [Decoder](#decoders) for details.

Decoder type and decoder parameters can also be defined once and applied to all sequence output features using the [Type-Global Decoder](../defaults.md#type-global-decoder) section. Loss and loss related parameters can also be defined once in the same way.

## Decoders

### Generator

``` mermaid
graph LR
  A["Combiner Output"] --> B["Fully\n Connected\n Layers"];
  B --> C1["RNN"] --> C2["RNN"] --> C3["RNN"];
  GO(["GO"]) -.-o C1;
  C1 -.-o O1("Output");
  O1 -.-o C2;
  C2 -.-o O2("Output");
  O2 -.-o C3;
  C3 -.-o END(["END"]);
  subgraph DEC["DECODER.."]
  B
  C1
  C2
  C3
  end
```
{ data-search-exclude }

In the case of `generator` the decoder is a (potentially empty) stack of fully connected layers, followed by an rnn that
generates outputs feeding on its own previous predictions and generates a tensor of size `b x s' x c`, where `b` is the
batch size, `s'` is the length of the generated sequence and `c` is the number of classes, followed by a
softmax_cross_entropy.
During training teacher forcing is adopted, meaning the list of targets is provided as both inputs and outputs (shifted
by 1), while at evaluation time greedy decoding (generating one token at a time and feeding it as input for the next
step) is performed by beam search, using a beam of 1 by default.
In general a generator expects a `b x h` shaped input tensor, where `h` is a hidden dimension.
The `h` vectors are (after an optional stack of fully connected layers) fed into the rnn generator.
One exception is when the generator uses attention, as in that case the expected size of the input tensor is
`b x s x h`, which is the output of a sequence, text or time series input feature without reduced outputs or the output
of a sequence-based combiner.
If a `b x h` input is provided to a generator decoder using an rnn with attention instead, an error will be raised
during model building.

{% set decoder = get_decoder_schema("sequence", "generator") %}
{{ render_yaml(decoder, parent="decoder") }}

Parameters:

{{ render_fields(schema_class_to_fields(decoder, exclude=["type"])) }}

#### Scheduled sampling

By default the generator uses full teacher forcing: the decoder always receives the ground-truth
previous token during training, which creates a mismatch with inference (where it must feed on
its own predictions). Ludwig 0.15 exposes the scheduled-sampling curriculum from
[Bengio et al., NeurIPS 2015](https://arxiv.org/abs/1506.03099), which gradually replaces
teacher-forced inputs with sampled predictions as training progresses:

```yaml
decoder:
  type: generator
  cell_type: lstm
  teacher_forcing_decay: linear      # none | linear | exponential
  teacher_forcing_decay_rate: 0.01
```

`teacher_forcing_decay_rate` controls how quickly the teacher-forcing probability decays per
step. Set `teacher_forcing_decay: none` (the default) to disable the curriculum.

#### Beam search

Both the RNN-based `generator` and the `transformer_generator` decoders support length-normalized
beam search at inference:

```yaml
decoder:
  type: generator
  beam_width: 5
  beam_length_penalty: 0.8
```

`beam_width: 1` is equivalent to greedy decoding. `beam_length_penalty > 1` favours shorter
outputs; `< 1` favours longer ones (sequence score is divided by `length ** penalty`).

### Transformer Generator

The `transformer_generator` decoder replaces the autoregressive RNN with a stack of Transformer
decoder blocks trained with teacher forcing. It tends to scale much better to long output
sequences than the RNN decoder and benefits from mixed precision on GPU.

```yaml
output_features:
  - name: output_seq
    type: sequence
    decoder:
      type: transformer_generator
      d_model: 256
      num_layers: 2
      num_heads: 8
      ffn_size: 1024
      dropout: 0.1
      beam_width: 3
      beam_length_penalty: 1.0
```

{% set decoder = get_decoder_schema("sequence", "transformer_generator") %}
{{ render_yaml(decoder, parent="decoder") }}

Parameters:

{{ render_fields(schema_class_to_fields(decoder, exclude=["type"])) }}

!!! note
    `d_model` must be divisible by `num_heads`. The feed-forward width `ffn_size` is usually
    set to `4 * d_model`.

### Tagger

``` mermaid
graph LR
  A["emb[0]\n....\nemb[n]"] --> B["Fully\n Connected\n Layers"];
  B --> C["Projection\n....\nProjection"];
  C --> D["Softmax\n....\nSoftmax"];
  subgraph DEC["DECODER.."]
  B
  C
  D
  end
  subgraph COM["COMBINER OUT.."]
  A
  end
```
{ data-search-exclude }

In the case of `tagger` the decoder is a (potentially empty) stack of fully connected layers, followed by a projection
into a tensor of size `b x s x c`, where `b` is the batch size, `s` is the length of the sequence and `c` is the number
of classes, followed by a softmax_cross_entropy.
This decoder requires its input to be shaped as `b x s x h`, where `h` is a hidden dimension, which is the output of a
sequence, text or time series input feature without reduced outputs or the output of a sequence-based combiner.
If a `b x h` input is provided instead, an error will be raised during model building.

{% set decoder = get_decoder_schema("sequence", "tagger") %}
{{ render_yaml(decoder, parent="decoder") }}

Parameters:

{{ render_fields(schema_class_to_fields(decoder, exclude=["type"])) }}

## Loss

### Sequence Softmax Cross Entropy

{% set loss = get_loss_schema("sequence_softmax_cross_entropy") %}
{{ render_yaml(loss, parent="loss") }}

Parameters:

{{ render_fields(schema_class_to_fields(loss, exclude=["type"])) }}

## Metrics

The metrics that are calculated every epoch and are available for sequence features are:

- `sequence_accuracy` The rate at which the model predicted the correct sequence.
- `token_accuracy` The number of tokens correctly predicted divided by the total number of tokens in all sequences.
- `last_accuracy` Accuracy considering only the last element of the sequence. Useful to ensure special end-of-sequence
tokens are generated or tagged.
- `edit_distance` Levenshtein distance: the minimum number of single-token edits (insertions, deletions or substitutions)
required to change predicted sequence to ground truth.
- `perplexity` Perplexity is the inverse of the predicted probability of the ground truth sequence, normalized by the
number of tokens. The lower the perplexity, the higher the probability of predicting the true sequence. Values before
Ludwig 0.18.2 were wrong and cannot be compared.
- `loss` The value of the loss function.

You can set any of the above as `validation_metric` in the `training` section of the configuration if `validation_field`
names a sequence feature.
