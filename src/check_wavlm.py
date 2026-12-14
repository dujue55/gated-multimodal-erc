"""Checks for the WavLM features.

Loading microsoft/wavlm-base-plus prints a warning that the weight-norm parameters of the
positional convolution (encoder.pos_conv_embed.conv) were not used and were newly initialised.
With some torch / transformers versions this is only a renaming issue and the weights are in
fact loaded; with others the layer stays random. The cached features were extracted earlier,
so both the current loading and the cache need checking:

  1. check_weights : compare the loaded positional-convolution weight with the checkpoint.
  2. check_cache   : re-extract features for random utterances and compare with the cache.

Usage in the notebook (after the corpus and the feature stores are loaded):

    from check_wavlm import check_weights, check_cache
    check_weights()
    check_cache(utterances, stores['wavlm'], DEVICE)
"""

import numpy as np
import torch

from features import WAVLM_MODEL_ID, extract_one, load_extractor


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
def check_weights(device=torch.device('cpu')):
    """True if the loaded positional convolution matches the checkpoint."""
    model = load_extractor('wavlm', device)['model']
    conv = model.encoder.pos_conv_embed.conv
    loaded = _effective_weight(conv).cpu().float()

    state = _checkpoint_state_dict()
    g = _find(state, 'pos_conv_embed.conv.weight_g').float()
    v = _find(state, 'pos_conv_embed.conv.weight_v').float()
    expected = torch._weight_norm(v, g, 2)

    max_diff = (loaded - expected).abs().max().item()
    ok = torch.allclose(loaded, expected, atol=1e-5)
    print(f'positional conv weight: max |loaded - checkpoint| = {max_diff:.2e} -> '
          f'{"loaded correctly" if ok else "NOT LOADED (random weights)"}')
    return ok


def check_cache(utterances, store, device, n=20, seed=0):
    """Re-extract WavLM features for n random utterances and compare with the cache.

    Returns the cosine similarities. Values close to 1 mean the cache matches the current
    extractor; clearly lower values mean the cache was made with different weights.
    """
    rng = np.random.RandomState(seed)
    chosen = [utterances[i] for i in rng.choice(len(utterances), size=n, replace=False)]
    extractor = load_extractor('wavlm', device)
    sims = []
    for u in chosen:
        new = extract_one(extractor, 'wavlm', u, device)
        old = store.speech[u['utt_id']]
        sims.append(float(np.dot(new, old) / (np.linalg.norm(new) * np.linalg.norm(old))))
    sims = np.array(sims)
    print(f'cache vs re-extracted, cosine similarity over {n} utterances: '
          f'min {sims.min():.4f}, mean {sims.mean():.4f}')
    return sims
