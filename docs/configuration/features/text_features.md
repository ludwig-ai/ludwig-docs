{% from './macros/includes.md' import render_fields, render_yaml %}
{% set mv_details = "See [Missing Value Strategy](./input_features.md#missing-value-strategy) for details." %}
{% set details = {"missing_value_strategy": mv_details} %}

# Preprocessing

Text features are an extension of [sequence features](sequence_features.md). Text inputs are processed by a tokenizer
which maps the raw text input into a sequence of tokens. An integer id is assigned to each unique token. Using this
mapping, each text string is converted first to a sequence of tokens, and next to a sequence of integers.

The list of tokens and their integer representations (vocabulary) is stored in the metadata of the model. In the case of
a text output feature, this same mapping is used to post-process predictions to text.

{% set text_preprocessing = get_feature_preprocessing_schema("text") %}
{{ render_yaml(text_preprocessing, parent="preprocessing") }}

Parameters:

{{ render_fields(schema_class_to_fields(text_preprocessing), details=details) }}

Preprocessing parameters can also be defined once and applied to all text input features using the [Type-Global Preprocessing](../defaults.md#type-global-preprocessing) section.

!!! note
    If a text feature's encoder specifies a huggingface model, then the tokenizer for that model will be used
    automatically.

# Input Features

The encoder parameters specified at the feature level are:

- **`tied`** (default `null`): name of another input feature to tie the weights of the encoder with. It needs to be the name of
a feature of the same type and with the same encoder parameters.

Example text feature entry in the input features list:

```yaml
name: text_column_name
type: text
tied: null
encoder:
    type: bert
    trainable: true
```

Parameters:

- **`type`** (default `parallel_cnn`): encoder to use for the input text feature. The available encoders include encoders
used for [Sequence Features](sequence_features.md#input-features) as well as pre-trained text
encoders from the
face transformers library: `albert`, `auto_transformer`, `bert`, `camembert`,
`distilbert`, `electra`, `gpt`, `gpt2`, `longformer`, `modernbert`, `roberta`, `t5`, `mt5`, `xlm`,
`xlmroberta`, `xlnet`.

Encoder type and encoder parameters can also be defined once and applied to all text input features using
the [Type-Global Encoder](../defaults.md#type-global-encoder) section.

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

{% set text_encoder = get_encoder_schema("text", "embed") %}
{{ render_yaml(text_encoder, parent="encoder") }}

Parameters:

{{ render_fields(schema_class_to_fields(text_encoder, exclude=["type"])) }}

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

{% set text_encoder = get_encoder_schema("text", "parallel_cnn") %}
{{ render_yaml(text_encoder, parent="encoder") }}

Parameters:

{{ render_fields(schema_class_to_fields(text_encoder, exclude=["type"])) }}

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

{% set text_encoder = get_encoder_schema("text", "stacked_cnn") %}
{{ render_yaml(text_encoder, parent="encoder") }}

Parameters:

{{ render_fields(schema_class_to_fields(text_encoder, exclude=["type"])) }}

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

{% set text_encoder = get_encoder_schema("text", "stacked_parallel_cnn") %}
{{ render_yaml(text_encoder, parent="encoder") }}

Parameters:

{{ render_fields(schema_class_to_fields(text_encoder, exclude=["type"])) }}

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

{% set text_encoder = get_encoder_schema("text", "rnn") %}
{{ render_yaml(text_encoder, parent="encoder") }}

Parameters:

{{ render_fields(schema_class_to_fields(text_encoder, exclude=["type"])) }}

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

{% set text_encoder = get_encoder_schema("text", "cnnrnn") %}
{{ render_yaml(text_encoder, parent="encoder") }}

Parameters:

{{ render_fields(schema_class_to_fields(text_encoder, exclude=["type"])) }}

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

{% set text_encoder = get_encoder_schema("text", "transformer") %}
{{ render_yaml(text_encoder, parent="encoder") }}

Parameters:

{{ render_fields(schema_class_to_fields(text_encoder, exclude=["type"])) }}

### ModernBERT Encoder

The ModernBERT encoder (Warner et al., 2024) is the first major architectural upgrade to BERT, incorporating
Flash Attention 2, Rotary Position Embeddings (RoPE), GeGLU activations, and alternating local/global
attention patterns. It supports context lengths up to 8192 tokens (compared to BERT's 512), making it
suitable for longer documents without needing a specialized long-context model like Longformer.

ModernBERT matches or exceeds RoBERTa and DeBERTa on most NLU benchmarks while being significantly faster
due to Flash Attention and unpadding optimizations. It is the recommended default for new projects.

Default pretrained model: `answerdotai/ModernBERT-base`

{% set modernbert_encoder = get_encoder_schema("text", "modernbert") %}
{{ render_yaml(modernbert_encoder, parent="encoder") }}

Parameters:

{{ render_fields(schema_class_to_fields(modernbert_encoder, exclude=["type"])) }}

### TF-IDF Encoder

The `tf_idf` encoder computes Term Frequency-Inverse Document Frequency features for text input. This is a
non-neural baseline that produces sparse, interpretable features. It is useful for very small datasets where
pretrained transformers may overfit, or when you need a simple baseline for comparison.

The encoder supports n-gram features via `ngram_range` and document frequency filtering via `min_df` and
`max_df` parameters.

{% set tfidf_encoder = get_encoder_schema("text", "tf_idf") %}
{{ render_yaml(tfidf_encoder, parent="encoder") }}

Parameters:

{{ render_fields(schema_class_to_fields(tfidf_encoder, exclude=["type"])) }}

### Mamba-2 Encoder

[Mamba-2](https://arxiv.org/abs/2405.21060) (Dao & Gu, 2024) is a linear-time selective State
Space Model (SSM) encoder. It processes sequences in O(L) time instead of O(L²) for attention,
making it efficient for long texts. Ludwig's Mamba-2 encoder is a pure-PyTorch implementation
requiring no special CUDA kernels.

**When to use**: Long text sequences (>1k tokens) where Transformer attention becomes a
bottleneck. Mamba-2 is 2-4× faster than equivalent Transformer encoders on sequences >512 tokens.

```yaml
input_features:
  - name: article_text
    type: text
    encoder:
      type: mamba2
      d_model: 256        # Hidden width of each Mamba-2 block
      n_layers: 4         # Number of stacked Mamba-2 blocks
      num_heads: 8        # Number of SSD heads (d_model * expand_factor must be divisible by num_heads)
      d_conv: 4           # Width of the depthwise 1D convolution
      expand_factor: 2    # Inner expansion factor
      output_size: 256    # Output feature width
      reduce_output: mean # How to reduce the sequence dimension
```

{% set mamba2_text_encoder = get_encoder_schema("text", "mamba2") %}

{{ render_yaml(mamba2_text_encoder, parent="encoder") }}

Parameters:

{{ render_fields(schema_class_to_fields(mamba2_text_encoder, exclude=["type"])) }}

### Jamba Encoder

[Jamba](https://arxiv.org/abs/2403.19887) (Lieber et al., 2024) is a hybrid encoder that
interleaves Mamba-2 SSM blocks with Transformer attention blocks. Every `attention_every_k`-th
layer is a Transformer attention layer; the rest are Mamba-2 SSM layers. This gives better
stability and accuracy than pure Mamba while retaining much of the efficiency gain.

**When to use**: Long text where you want some of the efficiency of Mamba-2 but better
accuracy than pure SSM. The 1:3 default attention:SSM ratio is a good starting point.

```yaml
input_features:
  - name: article_text
    type: text
    encoder:
      type: jamba
      d_model: 256
      n_layers: 8          # Total layers (SSM + attention combined)
      attention_every_k: 4 # Every 4th layer is attention (1:3 ratio)
      num_heads: 8
      ffn_size: 1024       # Feed-forward size inside attention blocks
      d_conv: 4
      expand_factor: 2
      output_size: 256
      reduce_output: mean
```

{% set jamba_text_encoder = get_encoder_schema("text", "jamba") %}

{{ render_yaml(jamba_text_encoder, parent="encoder") }}

Parameters:

{{ render_fields(schema_class_to_fields(jamba_text_encoder, exclude=["type"])) }}

### Huggingface encoders

All huggingface-based text encoders are configured with the following parameters:

- `pretrained_model_name_or_path` (default is the huggingface default model path for the specified encoder, i.e. `bert-base-uncased` for BERT). This can be either the name of a model or a path where it was downloaded. For details on the variants available refer to the [Hugging Face documentation](https://huggingface.co/docs/transformers/index#supported-models).
- `reduce_output` (default `cls_pooled`): defines how to reduce the output tensor along the `s` sequence length dimension if the rank of the tensor is greater than 2. Available values are: `cls_pooled` (only for models with a token that represents the whole text), `sum`, `mean` or `avg`, `max`, `concat` (concatenates along the first dimension), `last` (returns the last vector of the first dimension), `attention` (learns the weight of each token) and `null` (which does not reduce and returns the full tensor).
- `trainable` (default `false`): if `true` the weights of the encoder will be trained, otherwise they will be kept frozen.

!!! note
    Any hyperparameter of any huggingface encoder can be overridden. Check the
    [huggingface documentation](https://huggingface.co/docs/transformers/index#supported-models) for which parameters are used for which models.

    ```yaml
    name: text_column_name
    type: text
    encoder:
      type: bert
      use_pretrained: false
      num_attention_heads: 16 # Instead of 12
    ```

{% set hf_classes = get_hf_text_encoder_schemas() %}
{% for hf_encoder in hf_classes %}

#### {{ hf_encoder.module_name() }}

{{ schema_class_long_description(hf_encoder) }}

{{ render_yaml(hf_encoder, parent="encoder", updates={"pretrained_model_name_or_path": "bert"}) }}

Parameters:

{{ render_fields(schema_class_to_fields(hf_encoder, exclude=["type"])) }}
{% endfor %}

## LLM Encoders

``` mermaid
graph LR
  A["12\n7\n43\n65\n23\n4\n1"] --> B["Pretrained\n LLM"];
  B --> C["Last\n Hidden\n State"];
  C --> ...;
```
{ data-search-exclude }

The LLM encoder processes text with a pretrained LLM (ex. `llama-2-7b`) passes the last hidden state of the LLM forward to the combiner. Like the [LLM model type](../large_language_model.md), adapter-based fine-tuning and quantization can be configured, and any combiner or decoder parameters will be bundled with the adapter weights.

Example config:

```yaml
encoder:
  type: llm
  base_model: meta-llama/Llama-2-7b-hf
  adapter:
    type: lora
  quantization:
    bits: 4
```

Parameters:

### Base Model

The `base_model` parameter specifies the pretrained large language model to serve
as the foundation of your custom LLM.

More information about the `base_model` parameter can be found [here](../large_language_model.md#base-model)

### Adapter

{% set adapter_classes = get_adapter_schemas() %}
{% for adapter in adapter_classes %}

### {{ adapter.name() }}

{{ adapter.description() }}

{{ render_yaml(adapter, parent="adapter") }}

{{ render_fields(schema_class_to_fields(adapter, exclude=["type"])) }}
{% endfor %}

More information about the adapter config can be found [here](../large_language_model.md#adapter).

### Quantization

!!! attention

    Quantized fine-tuning currently requires using `adapter: lora`. In-context
    learning does not have this restriction.

!!! attention

    Quantization is currently only supported with `backend: local`.

{% set quantization = get_quantization_schema() %}
{{ render_yaml(quantization, parent="quantization") }}

{{ render_fields(schema_class_to_fields(quantization)) }}

More information about quantization parameters can be found [here](../large_language_model.md#quantization).

### Model Parameters

More information about the model initialization parameters can be found [here](../large_language_model.md#model-parameters).

# Output Features

Text output features are a special case of [Sequence Features](sequence_features.md#output-features), so all options
of sequence features are available for text features as well.

Text output features can be used for either tagging (classifying each token of an input sequence) or text
generation (generating text by repeatedly sampling from the model). There are two decoders available for these tasks
named `tagger` and `generator` respectively.

Example text output feature using default parameters:

```yaml
name: text_column_name
type: text
reduce_input: null
dependencies: []
reduce_dependencies: sum
loss:
    type: sequence_softmax_cross_entropy
    confidence_penalty: 0
    robust_lambda: 0
    class_weights: null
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
- **`loss`** (default `{type: sequence_softmax_cross_entropy}`): is a dictionary containing a loss `type`. Others are
`next_token_softmax_cross_entropy`, `sparsemax` and `entmax15`. See [Loss](#loss) for details.
- **`decoder`** (default: `{"type": "generator"}`): Decoder for the desired task. Options: `generator`, `tagger`. See [Decoder](#decoders) for details.

Decoder type and decoder parameters can also be defined once and applied to all text output features using
the [Type-Global Decoder](../defaults.md#type-global-decoder) section. Loss and loss related parameters can
also be defined once in the same way.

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

In the case of `generator` the decoder is a (potentially empty) stack of fully connected layers, followed by an RNN that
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
If a `b x h` input is provided to a generator decoder using an RNN with attention instead, an error will be raised
during model building.

{% set decoder = get_decoder_schema("text", "generator") %}
{{ render_yaml(decoder, parent="decoder") }}

Parameters:

{{ render_fields(schema_class_to_fields(decoder, exclude=["type"])) }}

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

{% set decoder = get_decoder_schema("text", "tagger") %}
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

The metrics available for text features are the same as for [Sequence Features](sequence_features.md#metrics):

- `sequence_accuracy` The rate at which the model predicted the correct sequence.
- `token_accuracy` The number of tokens correctly predicted divided by the total number of tokens in all sequences.
  Padding doesn't count, in this and the other metrics.
- `perplexity` Perplexity is the inverse of the predicted probability of the ground truth sequence, normalized by the
number of tokens. The lower the perplexity, the higher the probability of predicting the true sequence. Values before
Ludwig 0.18.2 were wrong and cannot be compared.
- `next_token_perplexity` The same as `perplexity`, only for LLMs.
- `loss` The value of the loss function.

You can set any of the above as `validation_metric` in the `training` section of the configuration if `validation_field`
names a sequence feature.

For LLMs, `ludwig evaluate` generates a response for each prompt. `sequence_accuracy` and `token_accuracy`
compare it with the expected response. `loss`, `perplexity` and
`next_token_perplexity` measure how likely the model finds the expected response instead. During training, all metrics are
computed from the most likely next token after each token of the expected response, so accuracies are usually higher than in
`ludwig evaluate`.

!!! warning

    Before Ludwig 0.18.3, these metrics compared tokens at the wrong positions for LLMs: `perplexity` and the accuracies
    everywhere, `loss` and `next_token_perplexity` in `ludwig evaluate`. Do not compare them with values of later versions.
