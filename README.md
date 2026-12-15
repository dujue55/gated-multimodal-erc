# Gated Multimodal Emotion Recognition in Conversation

**Why this matters.** Many systems that listen to people, such as voice assistants, customer service lines or health apps, need to understand how a person feels in order to respond well. The words alone are often not enough. For example, "Great, thank you" looks positive as text, but said in a sharp voice it can express anger. Since speech and text can agree in one turn and disagree in the next, it is worth asking whether a model should decide for each sentence how much to rely on each of them. Emotions also build up during a conversation, so one sentence on its own is often not enough to recognise them.

**Questions.** On IEMOCAP:

1. Do text and speech complement each other?
2. Does a learned way of combining them beat a simple 50/50 average?
3. Which fusion strategy is more effective for combining text and speech, and does adaptive weighting provide additional benefits?
4. Do the previous turns of the conversation help?

**Findings.**
- Every fusion method beats the better single modality.
- Most of the gain over a fixed 50/50 average comes from letting the model learn the combination at all: plain
  concatenation is about 3 points better than the average (14/15 and 15/15 fold-seed pairs).
- Whether the input-dependent gate adds to that depends on the speech encoder. With emotion2vec it is not clearly
  better than concatenation (+0.4 points, better in 7 of 15 pairs). With WavLM it is (+2.1 points, 15 of 15), and it
  also beats concatenation followed by a projection, which has more parameters (+1.7 points, 13 of 15).
- Removing the conversation context costs about 6 points with either encoder.

![Test macro-F1 of all fusion methods with both speech encoders, and paired gate-minus-concatenation differences](figures/results.png)

| Setting | emotion2vec | WavLM | Trainable parameters |
|---|---|---|---|
| Text only | 0.701 ± 0.003 | (same) | 0.82 M |
| Speech only | 0.708 ± 0.005 | 0.673 ± 0.008 | 0.82 M |
| Fixed 0.5 average | 0.737 ± 0.007 | 0.730 ± 0.007 | 0.82 M |
| Static gate (one learned weight per dimension) | 0.738 ± 0.008 | 0.731 ± 0.011 | 0.82 M |
| Concatenation | 0.767 ± 0.002 | 0.759 ± 0.004 | 1.41 M |
| Concatenation + projection to 768 | 0.764 ± 0.006 | 0.764 ± 0.002 | 2.00 M |
| Input-dependent gate | **0.771 ± 0.006** | **0.781 ± 0.001** | 1.71 M |

Ablations of the input-dependent gate:

| Setting | emotion2vec | WavLM |
|---|---|---|
| Full model | 0.771 ± 0.006 | 0.781 ± 0.001 |
| Current utterance only (no context) | 0.712 ± 0.011 | 0.716 ± 0.006 |
| No gate penalty | 0.775 ± 0.006 | 0.777 ± 0.004 |

*Test macro-F1, leave-one-session-out on IEMOCAP, four classes. Mean ± standard deviation over three seeds (each seed
averaged over the five folds). Bold: best fusion method for each encoder. UAR and accuracy are in
`results/summary.csv` and follow the same pattern.*

## Per emotion

![F1 per emotion for single modalities and the gate, and per-emotion gain of the gate over concatenation](figures/per_emotion.png)

- **The two modalities are strong on different emotions.** Text is better than either speech encoder for happy
  (F1 0.758 vs. 0.730 and 0.648), and speech is better for angry (0.754 with emotion2vec, 0.735 with WavLM, vs. 0.718
  with text). This is the complementarity that fusion uses: every fusion method in the main table beats all single
  modalities on all four emotions.
- **Neutral is the hardest class for every model** (F1 at most 0.705). Most mistakes on the other three emotions are
  predictions of neutral.
- **With WavLM, the gate's gain over concatenation is spread over all four emotions** (happy +2.9 points, better in
  14 of 15 fold-seed pairs; neutral +2.2, 13/15; sad +2.0, 10/15; angry +1.4, 11/15). With emotion2vec it shows only
  for happy (+1.5, 12/15).

Per-emotion F1 for every setting is in `results/per_class_f1.csv` (per fold: `results/per_class_f1_per_fold.csv`).

## Setup

- **Features:** frozen encoders, one vector per utterance. Text: BERT. Speech: emotion2vec or WavLM.
- **Model:** text and speech vectors are fused, then a GRU reads the target utterance and up to three preceding turns.
  All models share the same GRU and classifier and differ only in the fusion:
  - *Fixed average:* 0.5 · text + 0.5 · speech.
  - *Static gate:* g · text + (1 − g) · speech with one learned weight g per dimension, the same for every input.
  - *Input-dependent gate:* the same mix, but g is computed from the two vectors of each utterance.
  - *Concatenation:* [text; speech], 1536 inputs to the GRU; *+ projection:* mapped back to 768 first.
- **Evaluation:** each IEMOCAP session is held out once for testing. The epoch is chosen on validation dialogues from
  the training sessions; the test session is used once. Before training, the notebook checks that the WavLM weights
  are loaded correctly and that the cached WavLM features match freshly extracted ones.

## What this means

The earlier conclusion that "a learned gate combines text and speech better than equal weighting" was true but
misleading: equal weighting is a weak baseline, because the BERT and speech vectors are added dimension by dimension
although their dimensions do not correspond. Concatenation, which keeps both vectors intact, recovers most of the gap.

The gate does change with the input. For a given dimension, its weight varies across utterances with a standard
deviation of about 0.17, although its average over all dimensions stays near 0.5 for every emotion. This input
dependence helps clearly with WavLM features and hardly with emotion2vec features. A plausible reason, not tested here,
is that emotion2vec is already trained for emotion, so there is less to gain from choosing per utterance how much to
trust it.

The static gate barely moved away from 0.5 during training (the spread of its weights across dimensions is about
0.005), so it behaved like the fixed average. It therefore does not show whether a well-trained fixed weighting would
match the gate; concatenation with a projection is the stronger fixed-combination baseline here.

## Limitations and next steps

- One dataset of acted dialogues, with human transcripts instead of speech recognition output.
- emotion2vec was pre-trained, without labels, on audio that includes IEMOCAP.
- Three seeds per setting; the gate penalty changes results by less than half a point in either direction.
- The context ablation removes the preceding turns but does not test whether their order matters.
- Next: degrade or remove one modality at test time to see whether the gate shifts toward the other one (the
  motivation for an input-dependent gate, not yet tested); shuffle the order of the context turns; add a second
  dataset such as MELD.

## Files

| File | Content |
|---|---|
| `notebooks/main-experiment.ipynb` | Full run on Kaggle: data checks, training, results |
| `src/` | Data loading, model, training and feature extraction |
| `tests/` | Checks for ordering, splits, padding, fusion variants and training |
| `results/`, `figures/` | Results from the notebook run and the scripts that draw the figures |

The notebook runs on Kaggle with a GPU (*Save & Run All*, about 2.5 hours for all 17 settings). IEMOCAP is available from
[USC SAIL](https://sail.usc.edu/iemocap/) on request and is not included.

## References

- C. Busso et al. *IEMOCAP: Interactive emotional dyadic motion capture database.* Language Resources and
  Evaluation 42, 335-359 (2008).
- J. Devlin, M.-W. Chang, K. Lee, K. Toutanova. *BERT: Pre-training of Deep Bidirectional Transformers for Language
  Understanding.* NAACL 2019.
- Z. Ma et al. *emotion2vec: Self-Supervised Pre-Training for Speech Emotion Representation.* Findings of ACL 2024.
- S. Chen et al. *WavLM: Large-Scale Self-Supervised Pre-Training for Full Stack Speech Processing.* IEEE Journal of
  Selected Topics in Signal Processing 16(6), 1505-1518 (2022).
