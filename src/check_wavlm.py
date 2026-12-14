"""Checks for the WavLM features, run before any training.

Loading microsoft/wavlm-base-plus prints a warning that the weight-norm parameters of the
positional convolution (encoder.pos_conv_embed.conv) were not used and were newly initialised.
With some torch / transformers versions this is only a renaming issue and the weights are in
fact loaded; with others the layer stays random. The cached features were extracted earlier,
so both the current loading and the cache need checking:

  1. weights : compare the loaded positional-convolution weight with the checkpoint.
  2. cache   : re-extract features for random utterances with the same, checked model and
               compare them with the cache (direction and scale).

These checks run automatically before the first training run (trainer.run_setting).
To run them by hand, after the corpus and the feature stores are loaded:

    from check_wavlm import run_checks
    run_checks(utterances, stores['wavlm'], DEVICE)   # raises if a check fails
"""

import numpy as np
import torch

from features import WAVLM_MODEL_ID, extract_one, load_extractor

# Pass thresholds. GPU kernels and library versions can change the features slightly, so the
# cache test allows small differences; a model with random positional weights gives
# differences far larger than these.
WEIGHT_ATOL = 1e-5
MIN_COSINE = 0.999
MAX_REL_L2 = 0.02
NORM_RATIO_RANGE = (0.98, 1.02)


def _checkpoint_state_dict(model_id=WAVLM_MODEL_ID):
    from huggingface_hub import hf_hub_download
    for name in ('model.safetensors', 'pytorch_model.bin'):
        try:
            path = hf_hub_download(model_id, name)
        except Exception:
            continue
        if name.endswith('.safetensors'):
            from safetensors.torch import load_file
            return load_file(path)
        return torch.load(path, map_location='cpu')
    raise FileNotFoundError(f'no checkpoint file found for {model_id}')


def _find(state, suffix):
    keys = [k for k in state if k.endswith(suffix)]
    if len(keys) != 1:
        raise KeyError(f'expected one key ending in {suffix}, found {keys}')
    return state[keys[0]]


def _effective_weight(conv):
    """The convolution weight that is actually used in the forward pass."""
    if hasattr(conv, 'parametrizations'):           # torch.nn.utils.parametrizations.weight_norm
        return conv.weight.detach()
    # Old-style torch.nn.utils.weight_norm: weight = g * v / ||v||, norm over all dims but 2
    return torch._weight_norm(conv.weight_v, conv.weight_g, 2).detach()


@torch.no_grad()
def check_weights(model):
    """Max absolute difference between the loaded positional convolution and the checkpoint."""
    loaded = _effective_weight(model.encoder.pos_conv_embed.conv).cpu().float()
    state = _checkpoint_state_dict()
    g = _find(state, 'pos_conv_embed.conv.weight_g').float()
    v = _find(state, 'pos_conv_embed.conv.weight_v').float()
    return (loaded - torch._weight_norm(v, g, 2)).abs().max().item()


def compare_features(new, old):
    """Compare re-extracted features with cached ones, both arrays [N, D].

    cosine     : direction (per utterance)
    rel_l2     : ||new - old|| / ||old|| (per utterance), catches changes of scale too
    norm_ratio : ||new|| / ||old|| (per utterance)
    max_abs    : largest absolute difference over all values
    """
    new, old = np.asarray(new, dtype=np.float64), np.asarray(old, dtype=np.float64)
    norm_new, norm_old = np.linalg.norm(new, axis=1), np.linalg.norm(old, axis=1)
    return {
        'cosine': (new * old).sum(axis=1) / (norm_new * norm_old),
        'rel_l2': np.linalg.norm(new - old, axis=1) / norm_old,
        'norm_ratio': norm_new / norm_old,
        'max_abs': float(np.abs(new - old).max()),
    }


def features_match(stats):
    return (stats['cosine'].min() >= MIN_COSINE
            and stats['rel_l2'].max() <= MAX_REL_L2
            and NORM_RATIO_RANGE[0] <= stats['norm_ratio'].min()
            and stats['norm_ratio'].max() <= NORM_RATIO_RANGE[1])


def run_checks(utterances, store, device, n=20, seed=0):
    """Check the WavLM weights and the cache with one loaded model. Raises if either fails."""
    extractor = load_extractor('wavlm', device)

    weight_diff = check_weights(extractor['model'])
    weights_ok = weight_diff <= WEIGHT_ATOL
    print(f'1. positional conv weight: max |loaded - checkpoint| = {weight_diff:.2e} -> '
          f'{"OK" if weights_ok else "FAILED: the layer is not loaded"}')

    rng = np.random.RandomState(seed)
    chosen = [utterances[i] for i in rng.choice(len(utterances), size=n, replace=False)]
    new = np.stack([extract_one(extractor, 'wavlm', u, device) for u in chosen])
    old = np.stack([store.speech[u['utt_id']] for u in chosen])
    stats = compare_features(new, old)
    cache_ok = features_match(stats)
    print(f'2. cache vs re-extracted ({n} utterances): '
          f'cosine min {stats["cosine"].min():.5f}, '
          f'relative L2 max {stats["rel_l2"].max():.4f}, '
          f'norm ratio {stats["norm_ratio"].min():.4f} to {stats["norm_ratio"].max():.4f}, '
          f'max abs diff {stats["max_abs"]:.4f} -> {"OK" if cache_ok else "FAILED"}')

    if not (weights_ok and cache_ok):
        raise RuntimeError('WavLM check failed: do not train on these features (see above)')
    print('WavLM checks passed.')
    return {'weight_diff': weight_diff, **stats}
