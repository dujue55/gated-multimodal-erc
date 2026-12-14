import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence

FUSIONS = ('text', 'speech', 'gated', 'static', 'fixed', 'concat', 'concat_proj')


class EmotionModel(nn.Module):
    """Utterance features -> (fusion) -> GRU over the context -> classifier.

    All variants share the GRU and the classifier head; they differ only in the input:
      text   : text features only
      speech : speech features only
      gated  : g * text + (1 - g) * speech, with a per-dimension gate g in (0, 1) computed
               from the two features of each utterance (changes from input to input)
      static : the same mix, but g is one learned vector shared by all inputs
               (tests whether the gate needs to depend on the input)
      fixed  : 0.5 * text + 0.5 * speech (no learned weights)
      concat : [text; speech], the two vectors side by side (2 * 768 inputs to the GRU)
      concat_proj : [text; speech] mapped back to 768 by a linear layer, so the GRU input
               has the same size as in the other fusions
    """

    def __init__(self, fusion, text_dim=768, speech_dim=768, hidden_size=256, num_classes=4,
                 dropout=0.3):
        super().__init__()
        if fusion not in FUSIONS:
            raise ValueError(f'fusion must be one of {FUSIONS}')
        self.fusion = fusion

        if fusion in ('gated', 'static', 'fixed'):
            # Map speech features to the text dimension so the two can be mixed
            self.speech_proj = nn.Linear(speech_dim, text_dim) if speech_dim != text_dim else nn.Identity()
            input_dim = text_dim
        elif fusion == 'concat':
            input_dim = text_dim + speech_dim
        elif fusion == 'concat_proj':
            self.concat_proj = nn.Linear(text_dim + speech_dim, text_dim)
            input_dim = text_dim
        else:
            input_dim = text_dim if fusion == 'text' else speech_dim

        if fusion == 'gated':
            self.gate = nn.Sequential(
                nn.Linear(2 * text_dim, text_dim // 2),
                nn.ReLU(),
                nn.LayerNorm(text_dim // 2),
                nn.Linear(text_dim // 2, text_dim),
                nn.Sigmoid(),
            )
        elif fusion == 'static':
            # sigmoid(0) = 0.5, so training starts from the fixed average
            self.gate_logit = nn.Parameter(torch.zeros(text_dim))

        self.gru = nn.GRU(input_dim, hidden_size, batch_first=True)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, num_classes),
        )

    def forward(self, F_t, F_s, lengths):
        """F_t, F_s: [B, L, D] padded sequences; lengths: [B]. Returns (logits, gate or None)."""
        gate = None
        if self.fusion == 'text':
            x = F_t
        elif self.fusion == 'speech':
            x = F_s
        elif self.fusion == 'concat':
            x = torch.cat((F_t, F_s), dim=-1)
        elif self.fusion == 'concat_proj':
            x = self.concat_proj(torch.cat((F_t, F_s), dim=-1))
        else:
            F_s = self.speech_proj(F_s)
            if self.fusion == 'gated':
                gate = self.gate(torch.cat((F_t, F_s), dim=-1))   # [B, L, D], weight of text
                x = gate * F_t + (1 - gate) * F_s
            elif self.fusion == 'static':
                gate = torch.sigmoid(self.gate_logit).expand_as(F_t)   # same for every input
                x = gate * F_t + (1 - gate) * F_s
            else:
                x = 0.5 * F_t + 0.5 * F_s

        # Packing makes the GRU stop at each sequence's true length, so padding never
        # reaches the final hidden state.
        packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, h_n = self.gru(packed)
        return self.classifier(h_n[-1]), gate


def count_parameters(model):
    """Trainable parameters (the frozen encoders are not part of the model)."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)