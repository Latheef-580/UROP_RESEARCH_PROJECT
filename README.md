# Flickr30K Image Captioning with Vision Transformer and Spatial Attention

A PyTorch research project comparing two image-captioning architectures on Flickr30K: a **Vision Transformer (ViT) with spatial attention and an LSTM decoder**, and a **Vision Transformer with spatial attention and a Transformer decoder**. Both notebooks implement end-to-end dataset preparation, feature extraction, training, evaluation, attention visualization, ablation studies and automatic research-report generation.

## 1. Project objectives

- Generate natural-language captions describing the contents of an image.
- Investigate the effectiveness of spatial attention over pretrained ViT patch features.
- Compare recurrent (LSTM) and Transformer-based caption decoders and their respective baselines.
- Evaluate caption quality using BLEU-1 through BLEU-4, METEOR, ROUGE-L and CIDEr.
- Visualize image regions attended to during caption generation and analyze common captioning errors.
- Maintain reproducible, image-disjoint experiments with saved configurations, checkpoints and predictions.

## 2. Repository structure

```text
.
├── Flickr30K_ViT_Spatial_Attention_LSTM_Main.ipynb
├── Flickr30K_ViT_Spatial_Attention_Transformer_Main.ipynb
└── README.md
```

| Notebook | Description |
| --- | --- |
| [ViT + Spatial Attention + LSTM](Flickr30K_ViT_Spatial_Attention_LSTM_Main.ipynb) | Autoregressive LSTMCell decoder with word-dependent additive spatial attention; includes global-pooling and dot-product attention baselines. |
| [ViT + Spatial Attention + Transformer](Flickr30K_ViT_Spatial_Attention_Transformer_Main.ipynb) | Transformer decoder with an explicit learned image-conditioned spatial gate; includes pooled-global and native cross-attention baselines. |

## 3. Dataset

The project uses the [Flickr30K Kaggle mirror](https://www.kaggle.com/datasets/hsankesara/flickr-image-dataset), downloaded automatically with KaggleHub:

```python
import kagglehub

dataset_path = kagglehub.dataset_download("hsankesara/flickr-image-dataset")
```

The notebooks locate image files and caption annotations (`results.csv`), match valid image-caption pairs and use the Karpathy image-disjoint split whenever its annotations are available. Flickr30K generally provides five human-written descriptions per image. The following counts come from the saved outputs in both supplied notebooks:

| Split | Images | Captions |
| --- | ---: | ---: |
| Training | 29,000 | 144,999 |
| Validation | 1,014 | 5,070 |
| Test | 1,000 | 5,000 |
| **Total** | **31,014** | **155,069** |

If the Karpathy annotations cannot be downloaded, the notebooks can use a seeded 90/5/5 image-disjoint fallback. Such results are explicitly labeled and must not be treated as Karpathy benchmark results.

### Preprocessing

- Resize images to 224 × 224 pixels using bicubic interpolation, convert to tensors and apply ImageNet normalization.
- Lowercase and tokenize captions using regular expressions.
- Build vocabulary exclusively from training captions (minimum frequency 2; maximum configured vocabulary size 12,000).
- Use special tokens `<pad>` (0), `<unk>` (1), `<bos>` (2) and `<eos>` (3).
- Limit caption sequences to 32 tokens including beginning/end markers; pad batches and ignore padding in the loss.
- Rotate the training caption selected per image across epochs; use all available validation captions and all test references for evaluation.

## 4. Model architectures

### Shared visual encoder: pretrained ViT-S/16

Both notebooks use the `timm` model `vit_small_patch16_224.augreg_in21k_ft_in1k`. A 224 × 224 image is divided into 16 × 16 patches, yielding a 14 × 14 grid of 196 patch tokens. The class token is excluded; each patch is represented by a 384-dimensional embedding. The encoder is frozen, and its features are cached in disk-backed float16 arrays to avoid repeatedly running the encoder during decoder training. This is **not end-to-end ViT fine-tuning**.

### Architecture A: ViT + additive spatial attention + LSTM

```mermaid
flowchart TD
    A[Input image] --> B[Frozen ViT-S/16]
    B --> C[196 patch embeddings]
    C --> D[Visual projection]
    D --> E[Mean-pooled initial hidden and cell states]
    D --> F[Additive spatial attention]
    E --> G[LSTMCell decoder]
    F --> G
    H[Previous word embedding] --> G
    G --> I[Vocabulary projection]
    I --> J[Next caption token]
    J --> H
    G -->|Hidden state for next step| F
```

The LSTM initializes its hidden and cell states from mean-pooled visual features. At each decoding step, additive (Bahdanau-style) attention combines each projected patch with the previous hidden state:

$$
e_{t,i}=v^T\tanh(W_v p_i+W_h h_{t-1}),\qquad
\alpha_{t,i}=\operatorname{softmax}_i(e_{t,i})
$$

$$
c_t=\sum_i \alpha_{t,i}p_i
$$

The visual context vector is concatenated with the previous word embedding and passed into the LSTMCell. A linear output layer predicts the next vocabulary token. Attention weights provide a separate spatial distribution for each word-generation step.

### Architecture B: ViT + spatial attention + Transformer

```mermaid
flowchart TD
    A[Input image] --> B[Frozen ViT-S/16]
    B --> C[196 patch embeddings]
    C --> D[Visual projection]
    D --> E[Learned spatial patch gate]
    E --> F[Visual memory]
    G[Caption tokens and positional embeddings] --> H[Causal self-attention]
    H --> I[Multi-head visual cross-attention]
    F --> I
    I --> J[Feed-forward network]
    J --> K[Vocabulary projection]
    K --> L[Next caption token]
```

The proposed Transformer variant learns an image-conditioned score for each projected patch:

$$
s_i=v^T\tanh(Wp_i+b)+b_s
$$

For visualization, the scores are normalized using softmax. For the actual feature gating operation, the notebook uses bounded sigmoid gates:

$$
g_i=0.5+\sigma(s_i),\qquad \tilde p_i=g_i p_i
$$

The gated patches form the visual memory of a two-layer Transformer decoder. Each decoder block contains causal multi-head self-attention, visual cross-attention, a feed-forward network, residual connections and layer normalization. Learned positional embeddings preserve the order of caption tokens. Unlike the LSTM's word-dependent additive attention, the explicit spatial gate is image-conditioned; the Transformer's cross-attention supplies token-dependent visual attention.

## 5. Controlled experiments

| Decoder | Experiment ID | Visual context |
| --- | --- | --- |
| LSTM | `vit_global_lstm` | Mean-pooled global features |
| LSTM | `vit_dotattn_lstm` | Scaled dot-product spatial attention |
| LSTM | `vit_additive_spatial_lstm` | Proposed additive spatial attention |
| Transformer | `vit_global_transformer` | Mean-pooled global features |
| Transformer | `vit_crossattn_transformer` | Direct patch-level cross-attention |
| Transformer | `vit_spatial_transformer` | Proposed explicit spatial gate plus cross-attention |

Within each notebook, the three variants share the same frozen visual encoder, dataset splits, vocabulary and decoder-family training protocol. The baseline comparisons isolate the visual-context strategy within each decoder family. Comparisons across decoder families are descriptive; the notebooks do not establish a parameter-matched or multi-seed cross-family experiment.

## 6. Technology stack and requirements

- Python, PyTorch, torchvision and timm
- KaggleHub, NumPy, pandas and Pillow
- Matplotlib, tqdm and requests
- NLTK, rouge-score and pycocoevalcap for caption evaluation; tabulate for report tables
- Google Colab with a CUDA-capable GPU (Tesla T4 recommended), internet access and sufficient disk space for the multi-GB dataset and feature cache

The first code cell installs the additional dependencies:

```python
%pip -q install -U kagglehub timm nltk pycocoevalcap rouge-score tabulate
```

In a fresh Colab runtime, PyTorch and torchvision are already provided. Avoid replacing the compatible CUDA/PyTorch installation unnecessarily. The notebooks use `/content` paths and optional Google Drive integration, so local Jupyter execution would require adapting the paths and environment.

## 7. How to run

1. Open either `.ipynb` file in [Google Colab](https://colab.research.google.com/).
2. Select **Runtime → Change runtime type → T4 GPU** (or another available CUDA GPU).
3. Review the `Config` dataclass in the imports/configuration section before executing it.
4. Select **Runtime → Run all**. The notebook downloads the dataset and weights, prepares the splits and vocabulary, caches visual features, trains the selected variants, evaluates captions and saves research artifacts.
5. To run the other architecture, open the other notebook and repeat the steps. If the same local feature cache is available, the LSTM notebook is configured to reuse the Transformer notebook's cache.
6. Download the generated results ZIP using the instructions printed in the final packaging cell.

### Configuration options

Edit the corresponding defaults in the `Config` class **before** running the configuration cell and all subsequent cells:

| Option | Default | Purpose |
| --- | --- | --- |
| `run_baselines` | `True` | Train all three variants in the selected notebook; set `False` for the proposed model only. |
| `fast_dev_run` | `False` | Set `True` for a reduced debugging run (1,200 train / 100 validation / 100 test images). Do not publish these as full benchmark results. |
| `save_to_drive` | `False` | Set `True` to save outputs and checkpoints to Google Drive. The large cache remains local. |
| `resume` | `True` | Resume compatible training checkpoints when available. |
| `run_test_evaluation` | `True` | Generate and score held-out test captions. |
| `allow_random_split_fallback` | `True` | Allow a clearly labeled fallback if Karpathy annotations cannot be downloaded. |

If changing experiment settings, use a separate project output directory or remove incompatible checkpoints before starting a new run. The full six-model workload across both notebooks requires substantial compute; a debug run is recommended to validate the environment first.

## 8. Training configuration

| Hyperparameter | Value |
| --- | --- |
| Random seed | 42 |
| Input resolution | 224 × 224 |
| ViT patch count / feature dimension | 196 / 384 |
| Training / validation batch size | 64 / 128 |
| Feature extraction batch size | 48 |
| Maximum epochs per model | 12 |
| Early-stopping patience | 4 |
| Optimizer | AdamW |
| Initial learning rate | 0.0003 |
| Learning-rate scheduler | Cosine annealing |
| Weight decay | 0.01 |
| Dropout | 0.1 |
| Gradient clipping | 1.0 |
| Label smoothing | 0.1 |
| Automatic mixed precision | Enabled on CUDA |
| LSTM embedding / hidden / attention dimensions | 384 / 384 / 256 |
| Transformer model dimension / layers / heads | 384 / 2 / 6 |
| Transformer FFN / spatial scoring hidden dimension | 1,536 / 192 |
| Beam size / length penalty | 3 / 0.7 |

Both decoders use ground-truth previous tokens during training (teacher forcing) and next-token cross-entropy loss with padding ignored. Best checkpoints are selected by validation loss, not test performance. Last checkpoints include training state for resumption; best checkpoints are loaded for evaluation. The notebooks train experiments sequentially to limit GPU memory usage.

## 9. Evaluation and recorded results

The notebooks evaluate greedy-generated captions against all available human references on the same sorted held-out test image list. BLEU measures n-gram precision with a brevity penalty, METEOR measures word-level alignment, ROUGE-L uses longest common subsequences, and CIDEr measures consensus with reference captions using weighted n-grams. The notebooks use NLTK for BLEU and METEOR, `rouge-score` for ROUGE-L and `pycocoevalcap` for CIDEr. Scores below are the raw values displayed in the saved notebook outputs, not percentages.

### Held-out test results — greedy decoding (1,000 images)

| Model | BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 | METEOR | ROUGE-L | CIDEr |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ViT + Global LSTM | 0.5278 | 0.3623 | 0.2423 | 0.1600 | 0.3557 | 0.4144 | 0.3194 |
| ViT + Dot Attention LSTM | 0.5904 | 0.4161 | 0.2848 | 0.1929 | 0.3792 | 0.4346 | 0.3602 |
| ViT + Additive Spatial LSTM (proposed) | 0.5810 | 0.4094 | 0.2811 | 0.1921 | 0.3765 | 0.4338 | 0.3620 |
| ViT + Global Transformer | 0.6013 | 0.4131 | 0.2777 | 0.1855 | 0.3655 | 0.4240 | 0.3262 |
| ViT + Direct Cross-Attention Transformer | **0.6689** | **0.4888** | **0.3487** | **0.2481** | **0.4229** | 0.4707 | **0.4949** |
| ViT + Spatial Transformer (proposed) | 0.6651 | 0.4865 | 0.3468 | 0.2479 | 0.4216 | **0.4719** | 0.4937 |

### Greedy vs. beam search — proposed models on matched 100-image test subsets

| Model | Decoding | BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 | METEOR | ROUGE-L | CIDEr |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Spatial LSTM | Greedy | 0.5821 | 0.4086 | 0.2783 | 0.1947 | 0.3743 | 0.4310 | 0.3465 |
| Spatial LSTM | Beam | 0.6293 | 0.4456 | 0.3085 | 0.2127 | 0.3889 | 0.4569 | 0.3918 |
| Spatial Transformer | Greedy | 0.6664 | 0.4819 | 0.3400 | 0.2343 | 0.4292 | 0.4743 | 0.5085 |
| Spatial Transformer | Beam | 0.6673 | 0.4885 | 0.3557 | 0.2551 | 0.4180 | 0.4702 | 0.5291 |

### Interpretation

- Both proposed models outperform their corresponding global-pooling baseline on all seven recorded test metrics.
- The proposed additive LSTM achieves the highest CIDEr among LSTM variants, while the dot-attention LSTM is slightly better on the other six metrics.
- The direct cross-attention Transformer achieves the highest BLEU, METEOR and CIDEr scores across the six variants. The proposed spatial Transformer achieves the highest ROUGE-L, but does not uniformly outperform native cross-attention.
- Beam search improves BLEU-4 and CIDEr for both proposed models on the matched subset. It does not improve every Transformer metric.
- The Transformer global baseline's recorded training diagnostics flag validation-loss spikes in epochs 5–7; its selected checkpoint is from epoch 3. Results should be interpreted with this training instability in mind.

These are results embedded in the uploaded notebooks. They have not been independently reproduced for this README. The beam scores use only 100 images and should not be compared directly against the 1,000-image greedy scores as though they were the same experiment. Small score differences do not by themselves demonstrate statistical significance.

## 10. Explainability and error analysis

The notebooks generate visual comparisons of predicted and reference captions, training/validation loss curves, metric comparison plots and attention heatmaps over the 14 × 14 image-patch grid. The LSTM visualizes per-word additive attention; the Transformer visualizes its explicit spatial gate and per-word cross-attention. These maps indicate model attention patterns, not definitive causal explanations.

Error analysis flags repeated words, short captions, low reference overlap and candidate unsupported object nouns. Such flags are heuristic indicators, not verified hallucination labels. Paired per-image differences and bootstrap summaries of sentence-level BLEU-4 help investigate the effect of each proposed attention mechanism.

## 11. Generated outputs

Each notebook creates its own project directory under `/content` (or Google Drive when enabled):

```text
Flickr30K_ViT_Spatial_Attention_LSTM_Research/
Flickr30K_ViT_Spatial_Transformer_Research/
```

The following structure is generated inside each project directory:

```text
outputs/
├── checkpoints/                    # Per-experiment best.pt and last.pt
├── figures/                        # Dataset plots, loss curves, metric plots,
│                                   # qualitative examples and attention maps
├── results/
│   ├── split_summary.csv
│   ├── vocabulary.json
│   ├── experiment_manifest.json
│   ├── training_diagnostics.json
│   ├── validation_model_selection.csv
│   ├── test_metrics_all_models.csv
│   ├── greedy_vs_beam_matched_subset.csv
│   ├── error_analysis_summary.csv
│   ├── paired_bootstrap_sentence_bleu4.csv
│   ├── FINAL_RESULTS_TABLE.csv
│   ├── output_inventory.csv
│   └── ...                         # Predictions, split lists and histories
└── reports/                        # Generated Markdown research report
                                    # and pip_freeze.txt
```

The final packaging cell produces a results-only ZIP and a full-artifacts ZIP including checkpoints. The image corpus and large feature cache are excluded from both ZIPs and can be regenerated. With `save_to_drive=False`, Colab runtime resets can remove local outputs; download or persist important artifacts before disconnecting.

## 12. Limitations and future work

- The frozen encoder limits adaptation to Flickr30K; fine-tuning could be investigated separately.
- Full runs require considerable GPU compute and disk space.
- The proposed attention mechanisms do not consistently outperform their stronger attention baselines; repeated runs across seeds and parameter-matched experiments would strengthen the conclusions.
- Automatic caption metrics do not fully measure factual accuracy, fluency or semantic grounding; human evaluation would complement them.
- Future directions include selective ViT fine-tuning, pretrained language decoders, larger datasets, human evaluation and systematic hyperparameter studies.

## 13. References

- [Flickr30K dataset — Kaggle mirror](https://www.kaggle.com/datasets/hsankesara/flickr-image-dataset)
- [Karpathy caption datasets and splits](https://cs.stanford.edu/people/karpathy/deepimagesent/)
- [An Image Is Worth 16x16 Words: Transformers for Image Recognition at Scale](https://arxiv.org/abs/2010.11929)
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- [Show, Attend and Tell: Neural Image Caption Generation with Visual Attention](https://arxiv.org/abs/1502.03044)
- [CIDEr: Consensus-based Image Description Evaluation](https://arxiv.org/abs/1411.5726)
- [Pretrained timm ViT-S/16 model card](https://huggingface.co/timm/vit_small_patch16_224.augreg_in21k_ft_in1k)
- [COCO Caption Evaluation implementation](https://github.com/allenai/pycocoevalcap)

No project license is specified in the supplied notebooks. Review the dataset, pretrained model and dependency terms before redistribution.
