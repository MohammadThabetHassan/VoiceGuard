"""W2V-BERT 2.0 (facebook/w2v-bert-2.0) as a detector: 16 kHz waveform in, (real, fake) logits out."""

from __future__ import annotations

import torch
from torch import nn


class MelInput(nn.Module):
    """The input features of W2V-BERT computed from the waveform, as SeamlessM4TFeatureExtractor does.

    25 ms frames, 80 mel bands, each band levelled over the frames that hold sound, two frames a
    step. The detector was trained with exactly this step, so it must not be swapped for another.
    """

    def __init__(self) -> None:
        super().__init__()
        from transformers import SeamlessM4TFeatureExtractor

        ref = SeamlessM4TFeatureExtractor(
            feature_size=80, num_mel_bins=80, sampling_rate=16000, stride=2, padding_value=1
        )
        bank = torch.tensor(ref.mel_filters, dtype=torch.float32)
        window = torch.tensor(ref.window, dtype=torch.float32)
        self.register_buffer("bank", bank, persistent=False)
        self.register_buffer("window", window, persistent=False)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = x.float() * 32768
        # A dead flat end is padding behind a short piece, not sound.
        n = x.shape[-1] - (x.diff(dim=-1).flip(-1) != 0).float().argmax(-1)
        frames = x.unfold(-1, 400, 160)
        frames = frames - frames.mean(-1, keepdim=True)
        frames = torch.cat([frames[..., :1] * 0.03, frames[..., 1:] - 0.97 * frames[..., :-1]], -1)
        power = torch.fft.rfft(frames * self.window, 512).abs() ** 2
        mel = (power @ self.bank).clamp_min(torch.finfo(torch.float32).eps).log()

        used = ((n - 400).div(160, rounding_mode="floor") + 1).clamp(2, mel.shape[1])
        keep = torch.arange(mel.shape[1], device=x.device)[None] < used[:, None]
        w = keep[..., None].float()
        count = w.sum(1, keepdim=True)
        mean = (mel * w).sum(1, keepdim=True) / count
        var = ((mel - mean) ** 2 * w).sum(1, keepdim=True) / (count - 1).clamp_min(1)
        mel = torch.where(w > 0, (mel - mean) / (var + 1e-7).sqrt(), torch.ones_like(mel))
        steps = mel.shape[1] // 2
        return mel[:, : 2 * steps].reshape(len(mel), steps, 160), keep[:, 1 : 2 * steps : 2]


class W2VBertDetector(nn.Module):
    """All backbone layers weighted, then attentive mean and spread over time, then two logits."""

    def __init__(self, backbone_config: dict) -> None:
        super().__init__()
        from transformers import Wav2Vec2BertConfig, Wav2Vec2BertModel

        cfg = Wav2Vec2BertConfig(**backbone_config)
        cfg.layerdrop, cfg.apply_spec_augment, cfg.mask_time_prob = 0.0, False, 0.0
        d = cfg.hidden_size
        self.mel = MelInput()
        self.backbone = Wav2Vec2BertModel(cfg)
        self.layer_weights = nn.Parameter(torch.zeros(cfg.num_hidden_layers + 1))
        self.norm = nn.LayerNorm(d)
        self.att = nn.Sequential(nn.Linear(d, 128), nn.Tanh(), nn.Linear(128, d))
        self.head = nn.Sequential(
            nn.LayerNorm(2 * d), nn.Linear(2 * d, 256), nn.GELU(), nn.Dropout(0.2), nn.Linear(256, 2)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats, keep = self.mel(x)
        out = self.backbone(feats, attention_mask=keep.long(), output_hidden_states=True)
        weights = torch.softmax(self.layer_weights, 0)
        y = self.norm(sum(a * h for a, h in zip(weights, out.hidden_states, strict=True)))
        e = self.att(y).masked_fill(~keep[..., None], -1e4).softmax(1)
        mean = (e * y).sum(1)
        std = ((e * y**2).sum(1) - mean**2).clamp_min(1e-6).sqrt()
        return self.head(torch.cat([mean, std], -1))
