# Gated Multimodal Emotion Recognition in Conversation

**Why this matters.** Many systems that listen to people, such as voice assistants, customer service lines or health apps, need to understand how a person feels in order to respond well. The words alone are often not enough. For example, "Great, thank you" looks positive as text, but said in a sharp voice it can express anger. Since speech and text can agree in one turn and disagree in the next, it is worth asking whether a model should decide for each utterance how much to rely on each of them. Emotions also build up during a conversation, so one utterance on its own is often not enough to recognise them.

**Questions.** On IEMOCAP:

1. Do text and speech complement each other?
2. Does a learned way of combining them beat a simple 50/50 average?
3. Which fusion method is most effective for combining text and speech, and does adaptive weighting provide additional benefits?
4. Do the previous turns of the conversation help?

**Findings.**

1. Every fusion method beats both single modalities.
2. Most of the gain over the fixed average comes from learning the combination at all: concatenation is about
   3 points better than the fixed average (better in 14 of 15 fold-seed pairs with emotion2vec, 15 of 15 with WavLM).
3. Whether the adaptive gate adds to that depends on the speech encoder. With emotion2vec it is not clearly better
   than concatenation (+0.4 points, better in 7 of 15 pairs). With WavLM it is (+2.1 points, 15 of 15), and it also
   beats concatenation + projection, which has more parameters (+1.7 points, 13 of 15).
4. Removing the previous turns costs about 6 points with either speech encoder.

## Fusion methods

All models share the same encoders, GRU and classifier and differ only in how the text vector and the speech vector
of each utterance are combined:

| Name | Combination | Learned? | Same for every utterance? |
|---|---|---|---|
| Fixed average | 0.5 · text + 0.5 · speech | No | Yes |
| Static gate | g · text + (1 − g) · speech, one weight g per dimension | Yes, g is a parameter | Yes |
| Concatenation | [text; speech], 1536 inputs to the GRU | Yes, in the GRU's input weights | Yes |
| Concatenation + projection | [text; speech] mapped back to 768 by a linear layer | Yes, in the linear layer | Yes |
| Adaptive gate | g · text + (1 − g) · speech, g computed by a small network from the text and speech vectors of the utterance | Yes, the small network | **No** |

All weights, including those of the adaptive gate's small network, are learned together from the emotion labels and
are fixed after training. What differs is that the adaptive gate applies these fixed weights to each utterance's
vectors to compute g, so g changes from utterance to utterance.

## Results

Table 1 compares the five fusion methods with the single modalities. Every fusion method is better than both single
modalities. Concatenation and concatenation + projection, which learn a combination that is the same for every
utterance, gain about 3 points over the fixed average. The adaptive gate is the best method with both speech encoders,
but its margin over the concatenation methods differs: about 0.4 to 0.7 points with emotion2vec and about 1.7 to 2.1
points with WavLM. Figure 1 shows that this difference is consistent across folds and seeds only with WavLM.

*Table 1. Test macro-F1 of the single modalities and the five fusion methods (leave-one-session-out on IEMOCAP, four
emotions). Mean ± standard deviation over three seeds; each seed is first averaged over the five folds. Bold: best,
underlined: second best for each speech encoder. Text only does not use a speech encoder, so its result is the same in
both columns.*

| Method | emotion2vec | WavLM | Parameters |
|:---|---:|---:|---:|
| Text only | 0.701 ± 0.003 | 0.701 ± 0.003 | 0.82 M |
| Speech only | 0.708 ± 0.005 | 0.673 ± 0.008 | 0.82 M |
| Fixed average | 0.737 ± 0.007 | 0.730 ± 0.007 | 0.82 M |
| Static gate | 0.738 ± 0.008 | 0.731 ± 0.011 | 0.82 M |
| Concatenation | <ins>0.767 ± 0.002</ins> | 0.759 ± 0.004 | 1.41 M |
| Concatenation + projection | 0.764 ± 0.006 | <ins>0.764 ± 0.002</ins> | 2.00 M |
| Adaptive gate | **0.771 ± 0.006** | **0.781 ± 0.001** | 1.71 M |

<p align="center"><img src="figures/gate_vs_concat.png" width="600" alt="Dot plot of the macro-F1 difference between the adaptive gate and the two concatenation methods for each fold and seed, with both speech encoders"></p>

*Figure 1. Macro-F1 of the adaptive gate minus that of concatenation and of concatenation + projection, in percentage
points. Each dot is one fold and seed (15 per comparison); the black line is the mean. The number above each group is
the count of pairs in which the adaptive gate is better.*

Table 2 removes one part of the adaptive gate at a time. Without the previous turns, macro-F1 drops by about 6 points
with both speech encoders. Removing the penalty that keeps the gate weights near 0.5 changes the result by less than
half a point, upward with emotion2vec and downward with WavLM.

*Table 2. Ablations of the adaptive gate. Test macro-F1, reported as in Table 1.*

| Setting | emotion2vec | WavLM |
|:---|---:|---:|
| Adaptive gate (full model) | 0.771 ± 0.006 | 0.781 ± 0.001 |
| Without previous turns | 0.712 ± 0.011 | 0.716 ± 0.006 |
| Without gate penalty | 0.775 ± 0.006 | 0.777 ± 0.004 |

UAR and accuracy follow the same pattern as macro-F1 and are in `results/summary.csv`.

## Per emotion

Figure 2a shows that text and speech are strong on different emotions. Text is better than either speech encoder for
happy (F1 0.758 vs. 0.730 with emotion2vec and 0.648 with WavLM), while speech is better for angry (0.754 and 0.735 vs.
0.718). Every fusion method in Table 1 is better than all single modalities on all four emotions. Neutral is the
hardest emotion for every model (F1 at most 0.705), and about two thirds of the mistakes on the other three emotions are
predictions of neutral.

Figure 2b shows where the adaptive gate gains over concatenation. With WavLM the gain is spread over all four emotions:
happy +2.9 points (better in 14 of 15 pairs), neutral +2.2 (13 of 15), sad +2.0 (10 of 15) and angry +1.4 (11 of 15).
With emotion2vec it appears only for happy (+1.5, 12 of 15).

![Two panels: F1 per emotion for text only, speech only and the adaptive gate; and per-emotion F1 difference between the adaptive gate and concatenation for each fold and seed](figures/per_emotion.png)

*Figure 2. (a) Test F1 per emotion, mean ± standard deviation over three seeds. Open markers: single modalities;
filled markers: adaptive gate. The vertical axis starts at 0.60. (b) F1 of the adaptive gate minus that of
concatenation for each emotion, in percentage points. Each dot is one fold and seed; the black line is the mean.*

F1 per emotion for every method is in `results/per_class_f1.csv` (per fold: `results/per_class_f1_per_fold.csv`).

## Setup

- **Features:** frozen encoders, one vector per utterance (one speaker turn). Text: BERT. Speech: emotion2vec or WavLM.
- **Model:** the text and speech vectors are combined by one of the fusion methods above; a GRU then reads the current
  utterance and up to three previous turns, and a classifier predicts the emotion of the current utterance.
- **Evaluation:** each IEMOCAP session is held out once for testing. The epoch is chosen on validation dialogues from
  the training sessions; the test session is used once. Before training, the notebook checks that the WavLM weights
  are loaded correctly and that the cached WavLM features match freshly extracted ones.
- **Names in the result files:** Fixed Fusion = fixed average, Concat Fusion = concatenation, Concat+Proj Fusion =
  concatenation + projection, Gated Fusion = adaptive gate; E2V = emotion2vec.

## What this means

Earlier versions of this project compared the adaptive gate only with the fixed average and concluded that "a learned
gate combines text and speech better than equal weighting". That is true but misleading: the fixed average is a weak
baseline, because the BERT and speech vectors are added dimension by dimension although their dimensions do not
correspond. Concatenation, which keeps both vectors intact, recovers most of the gap.

The adaptive gate does change with the input: for a given dimension, its weight varies across utterances with a
standard deviation of about 0.17, although its average over all dimensions stays near 0.5 for every emotion. This
input dependence helps clearly with WavLM and hardly with emotion2vec. A plausible reason, not tested here, is that
emotion2vec is already trained for emotion, so there is less to gain from deciding per utterance how much to trust it.

The static gate barely moved away from 0.5 during training (the spread of its weights across dimensions is about
0.005), so it behaved like the fixed average. It therefore does not show whether a well-trained fixed weighting would
match the adaptive gate; concatenation + projection is the stronger fixed baseline here.

## Limitations and next steps

- One dataset of acted dialogues, with human transcripts instead of speech recognition output.
- emotion2vec was pre-trained, without labels, on audio that includes IEMOCAP.
- Three seeds per setting; the gate penalty changes results by less than half a point in either direction.
- The ablation without previous turns does not test whether their order matters.
- Next: degrade or remove one modality at test time to see whether the adaptive gate shifts toward the other one
  (the motivation for adaptive weighting, not yet tested); shuffle the order of the previous turns; add a second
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
