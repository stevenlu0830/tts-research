"""WavLM-Large + ECAPA-TDNN speaker embeddings: the SIM model of seed-tts-eval.

This is the speaker-verification model behind the SIM numbers in VALL-E, NaturalSpeech, Seed-TTS,
F5-TTS and CosyVoice (UniSpeech `wavlm_large_finetune.pth`, VoxCeleb1-O EER 0.43%). Upstream loads
its WavLM backbone through s3prl and torch.hub; this version rebuilds it as a transformers
`WavLMModel`, which the authors of the copy below verified to give bit-identical embeddings.

Copied from the Hugging Face Open TTS Leaderboard (Apache-2.0),
https://github.com/huggingface/open-tts-leaderboard/blob/main/transformers/score_similarity.py
(the `wavlm_seed_tts` backend); its ECAPA-TDNN head is transcribed from microsoft/UniSpeech (MIT).
Changes, listed in third_party/README.md: kept only the WavLM-Large backend, pinned the mirror's
revision, and `embed()` takes one 16 kHz waveform instead of a batch.
"""

import hashlib

import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from transformers import WavLMConfig, WavLMModel

# Verbatim mirror of the UniSpeech checkpoint, pinned by revision and by the official file's digest.
CHECKPOINT_REPO = "bezzam/wavlm_large_finetune_seed_tts_eval"
CHECKPOINT_REVISION = "f127f699a44abb1c6e05f03522bd1b8c48be3184"
CHECKPOINT_FILE = "wavlm_large_finetune.pth"
CHECKPOINT_SHA256 = "51f07e3b94d9e0262a6a675ef5a087be3dd09e8c62e9d886827f44f82fe7f94b"
# Config only; every weight comes from the checkpoint above.
BACKBONE_CONFIG_REPO = "microsoft/wavlm-large"
BACKBONE_CONFIG_REVISION = "c1423ed94bb01d80a3f5ce5bc39f6026a0f4828c"
SAMPLE_RATE = 16000


class Res2Conv1dReluBn(nn.Module):
    """in_channels == out_channels == channels."""

    def __init__(self, channels, kernel_size=1, stride=1, padding=0, dilation=1, bias=True, scale=4):
        super().__init__()
        assert channels % scale == 0, f"{channels} % {scale} != 0"
        self.scale = scale
        self.width = channels // scale
        self.nums = scale if scale == 1 else scale - 1

        self.convs = nn.ModuleList(
            nn.Conv1d(self.width, self.width, kernel_size, stride, padding, dilation, bias=bias)
            for _ in range(self.nums)
        )
        self.bns = nn.ModuleList(nn.BatchNorm1d(self.width) for _ in range(self.nums))

    def forward(self, x):
        out = []
        spx = torch.split(x, self.width, 1)
        for i in range(self.nums):
            sp = spx[i] if i == 0 else sp + spx[i]
            # Order: conv -> relu -> bn
            sp = self.convs[i](sp)
            sp = self.bns[i](F.relu(sp))
            out.append(sp)
        if self.scale != 1:
            out.append(spx[self.nums])
        return torch.cat(out, dim=1)


class Conv1dReluBn(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=1, stride=1, padding=0, dilation=1, bias=True):
        super().__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, stride, padding, dilation, bias=bias)
        self.bn = nn.BatchNorm1d(out_channels)

    def forward(self, x):
        return self.bn(F.relu(self.conv(x)))


class SE_Connect(nn.Module):
    """The SE connection of the 1D case."""

    def __init__(self, channels, se_bottleneck_dim=128):
        super().__init__()
        self.linear1 = nn.Linear(channels, se_bottleneck_dim)
        self.linear2 = nn.Linear(se_bottleneck_dim, channels)

    def forward(self, x):
        out = x.mean(dim=2)
        out = F.relu(self.linear1(out))
        out = torch.sigmoid(self.linear2(out))
        return x * out.unsqueeze(2)


class SE_Res2Block(nn.Module):
    """SE-Res2Block of the ECAPA-TDNN architecture."""

    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, dilation, scale, se_bottleneck_dim):
        super().__init__()
        self.Conv1dReluBn1 = Conv1dReluBn(in_channels, out_channels, kernel_size=1, stride=1, padding=0)
        self.Res2Conv1dReluBn = Res2Conv1dReluBn(out_channels, kernel_size, stride, padding, dilation, scale=scale)
        self.Conv1dReluBn2 = Conv1dReluBn(out_channels, out_channels, kernel_size=1, stride=1, padding=0)
        self.SE_Connect = SE_Connect(out_channels, se_bottleneck_dim)

        self.shortcut = None
        if in_channels != out_channels:
            self.shortcut = nn.Conv1d(in_channels=in_channels, out_channels=out_channels, kernel_size=1)

    def forward(self, x):
        residual = x
        if self.shortcut:
            residual = self.shortcut(x)

        x = self.Conv1dReluBn1(x)
        x = self.Res2Conv1dReluBn(x)
        x = self.Conv1dReluBn2(x)
        x = self.SE_Connect(x)

        return x + residual


class AttentiveStatsPool(nn.Module):
    """Attentive weighted mean and standard deviation pooling."""

    def __init__(self, in_dim, attention_channels=128, global_context_att=False):
        super().__init__()
        self.global_context_att = global_context_att

        # Conv1d with stride == 1 rather than Linear, so inputs need no transpose.
        in_channels = in_dim * 3 if global_context_att else in_dim
        self.linear1 = nn.Conv1d(in_channels, attention_channels, kernel_size=1)  # W and b in the paper
        self.linear2 = nn.Conv1d(attention_channels, in_dim, kernel_size=1)      # V and k in the paper

    def forward(self, x):
        if self.global_context_att:
            context_mean = torch.mean(x, dim=-1, keepdim=True).expand_as(x)
            context_std = torch.sqrt(torch.var(x, dim=-1, keepdim=True) + 1e-10).expand_as(x)
            x_in = torch.cat((x, context_mean, context_std), dim=1)
        else:
            x_in = x

        # DON'T use ReLU here — upstream found it hard to converge.
        alpha = torch.tanh(self.linear1(x_in))
        alpha = torch.softmax(self.linear2(alpha), dim=2)
        mean = torch.sum(alpha * x, dim=2)
        residuals = torch.sum(alpha * (x**2), dim=2) - mean**2
        std = torch.sqrt(residuals.clamp(min=1e-9))
        return torch.cat([mean, std], dim=1)


class WavLMEcapaTdnn(nn.Module):
    """ECAPA-TDNN over a softmax-weighted sum of WavLM-Large's 25 hidden states.

    Equivalent to upstream's `ECAPA_TDNN_SMALL(feat_dim=1024, feat_type='wavlm_large')`, with the
    s3prl front end replaced by `wavlm` (an HF `WavLMModel`). Head parameter names match the
    checkpoint; the backbone lives under `wavlm.*` and is loaded separately.
    """

    def __init__(self, wavlm, feat_dim=1024, channels=512, emb_dim=256):
        super().__init__()
        self.wavlm = wavlm
        self.feat_num = 1 + wavlm.config.num_hidden_layers  # 25 for WavLM-Large
        self.feature_weight = nn.Parameter(torch.zeros(self.feat_num))

        self.instance_norm = nn.InstanceNorm1d(feat_dim)
        self.channels = [channels] * 4 + [1536]

        self.layer1 = Conv1dReluBn(feat_dim, self.channels[0], kernel_size=5, padding=2)
        self.layer2 = SE_Res2Block(self.channels[0], self.channels[1], kernel_size=3, stride=1, padding=2, dilation=2, scale=8, se_bottleneck_dim=128)
        self.layer3 = SE_Res2Block(self.channels[1], self.channels[2], kernel_size=3, stride=1, padding=3, dilation=3, scale=8, se_bottleneck_dim=128)
        self.layer4 = SE_Res2Block(self.channels[2], self.channels[3], kernel_size=3, stride=1, padding=4, dilation=4, scale=8, se_bottleneck_dim=128)

        self.conv = nn.Conv1d(channels * 3, self.channels[-1], kernel_size=1)
        self.pooling = AttentiveStatsPool(self.channels[-1], attention_channels=128, global_context_att=False)
        self.bn = nn.BatchNorm1d(self.channels[-1] * 2)
        self.linear = nn.Linear(self.channels[-1] * 2, emb_dim)

    def get_feat(self, wav):
        with torch.no_grad():
            hidden_states = self.wavlm(wav, output_hidden_states=True).hidden_states
        x = torch.stack(hidden_states, dim=0)  # (25, B, T, C)
        norm_weights = F.softmax(self.feature_weight, dim=-1).view(-1, 1, 1, 1)
        x = (norm_weights * x).sum(dim=0)      # (B, T, C)
        x = torch.transpose(x, 1, 2) + 1e-6    # (B, C, T)
        return self.instance_norm(x)

    def forward(self, wav):
        x = self.get_feat(wav)

        out1 = self.layer1(x)
        out2 = self.layer2(out1)
        out3 = self.layer3(out2)
        out4 = self.layer4(out3)

        out = torch.cat([out2, out3, out4], dim=1)
        out = F.relu(self.conv(out))
        out = self.bn(self.pooling(out))
        return self.linear(out)


def _convert_wavlm_backbone_state_dict(orig, target_keys):
    """Remap original-WavLM (`feature_extract.model.*`) parameter names onto HF `WavLMModel` ones.

    Same correspondence as transformers' `convert_wavlm_original_pytorch_checkpoint_to_pytorch.py`,
    spelled out explicitly so an unknown name fails loudly. `target_keys` (the destination key set)
    picks the weight-norm spelling and is used to assert exact coverage.
    """
    prefix = "feature_extract.model."
    # torch >= 2.1 `nn.utils.parametrizations.weight_norm` stores weight_g/weight_v as
    # `parametrizations.weight.original0/1`; older `nn.utils.weight_norm` uses `weight_g`/`weight_v`.
    parametrized = "encoder.pos_conv_embed.conv.parametrizations.weight.original0" in target_keys
    pos_conv_g = "parametrizations.weight.original0" if parametrized else "weight_g"
    pos_conv_v = "parametrizations.weight.original1" if parametrized else "weight_v"

    def convert(key):
        # Feature encoder: Sequential(conv, dropout, Sequential(transpose, layer_norm, transpose), gelu)
        if key.startswith("feature_extractor.conv_layers."):
            rest = key[len("feature_extractor.conv_layers.") :]
            layer_id, sub = rest.split(".", 1)
            if sub == "0.weight":
                return f"feature_extractor.conv_layers.{layer_id}.conv.weight"
            if sub.startswith("2.1."):
                return f"feature_extractor.conv_layers.{layer_id}.layer_norm.{sub[len('2.1.'):]}"
            return None
        if key.startswith("layer_norm."):
            return f"feature_projection.layer_norm.{key[len('layer_norm.'):]}"
        if key.startswith("post_extract_proj."):
            return f"feature_projection.projection.{key[len('post_extract_proj.'):]}"
        if key == "mask_emb":
            return "masked_spec_embed"
        if key.startswith("encoder.pos_conv.0."):
            suffix = key[len("encoder.pos_conv.0.") :]
            mapped = {"bias": "bias", "weight_g": pos_conv_g, "weight_v": pos_conv_v}.get(suffix)
            return f"encoder.pos_conv_embed.conv.{mapped}" if mapped else None
        if key.startswith("encoder.layer_norm."):
            return key
        if key.startswith("encoder.layers."):
            rest = key[len("encoder.layers.") :]
            layer_id, sub = rest.split(".", 1)
            out = f"encoder.layers.{layer_id}."
            for src, dst in (
                ("self_attn.q_proj.", "attention.q_proj."),
                ("self_attn.k_proj.", "attention.k_proj."),
                ("self_attn.v_proj.", "attention.v_proj."),
                ("self_attn.out_proj.", "attention.out_proj."),
                ("self_attn.grep_linear.", "attention.gru_rel_pos_linear."),
                ("self_attn.relative_attention_bias.", "attention.rel_attn_embed."),
                ("self_attn_layer_norm.", "layer_norm."),
                ("final_layer_norm.", "final_layer_norm."),
                ("fc1.", "feed_forward.intermediate_dense."),
                ("fc2.", "feed_forward.output_dense."),
            ):
                if sub.startswith(src):
                    return out + dst + sub[len(src) :]
            if sub == "self_attn.grep_a":
                return out + "attention.gru_rel_pos_const"
            return None
        return None

    converted, unmapped = {}, []
    for key, value in orig.items():
        if not key.startswith(prefix):
            continue
        mapped = convert(key[len(prefix) :])
        if mapped is None:
            unmapped.append(key)
        else:
            converted[mapped] = value

    if unmapped:
        raise RuntimeError(f"Unmapped WavLM backbone keys in checkpoint: {sorted(unmapped)[:10]}")
    missing = sorted(target_keys - converted.keys())
    unexpected = sorted(converted.keys() - target_keys)
    if missing or unexpected:
        raise RuntimeError(
            f"WavLM backbone key mismatch after conversion — missing {len(missing)}: {missing[:10]}; "
            f"unexpected {len(unexpected)}: {unexpected[:10]}"
        )
    return converted


def _checkpoint_path():
    """Local path to `wavlm_large_finetune.pth`, downloaded once and digest-checked."""
    path = hf_hub_download(CHECKPOINT_REPO, CHECKPOINT_FILE, revision=CHECKPOINT_REVISION)
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            digest.update(chunk)
    if digest.hexdigest() != CHECKPOINT_SHA256:
        raise RuntimeError(f"Checksum mismatch for {CHECKPOINT_REPO}/{CHECKPOINT_FILE}; do not trust its SIM numbers.")
    return path


class WavLMSeedTtsEmbedder:
    """seed-tts-eval's SIM model, one clip per forward pass.

    No batching: instance norm and attentive pooling take time-axis statistics, so padding would
    shift the embeddings of shorter clips. Upstream also embeds one clip at a time.
    """

    name = "wavlm_large_finetune+ecapa_tdnn"

    def __init__(self, device):
        self.device = device

        config = WavLMConfig.from_pretrained(BACKBONE_CONFIG_REPO, revision=BACKBONE_CONFIG_REVISION)
        config.apply_spec_augment = False
        config.layerdrop = 0.0  # eval() already disables it; make it explicit
        backbone = WavLMModel(config)

        state_dict = torch.load(_checkpoint_path(), map_location="cpu", weights_only=True)["model"]
        backbone.load_state_dict(
            _convert_wavlm_backbone_state_dict(state_dict, set(backbone.state_dict())), strict=True
        )

        self.model = WavLMEcapaTdnn(backbone, feat_dim=config.hidden_size)
        # `loss_calculator.*` is the training-time AM-softmax speaker classifier; inference only
        # needs the 256-d embedding the head produces, so it has no counterpart here.
        head = {
            k: v
            for k, v in state_dict.items()
            if not k.startswith("feature_extract.") and not k.startswith("loss_calculator.")
        }
        missing, unexpected = self.model.load_state_dict(head, strict=False)
        # The backbone (`wavlm.*`) is already loaded, so it is the only expected "missing" group.
        stray = [k for k in missing if not k.startswith("wavlm.")]
        if stray or unexpected:
            raise RuntimeError(f"ECAPA head key mismatch — missing {stray[:10]}; unexpected {list(unexpected)[:10]}")

        self.model.to(device=device, dtype=torch.float32).eval()
        # Shortest input whose conv front end yields the 2 frames the time-axis statistics need.
        self.min_samples = 720

    def embed(self, speech):
        """One 16 kHz float waveform (numpy) -> unit-length 256-d embedding (CPU tensor)."""
        wav = torch.from_numpy(speech).float().unsqueeze(0)
        # WavLM-Large was pre-trained on layer-normalized waveforms (`WavLMConfig.normalize` is
        # True for the large model), which is what s3prl applies before the forward pass.
        wav = F.layer_norm(wav, wav.shape)
        wav = wav.to(device=self.device)
        with torch.no_grad():
            embedding = self.model(wav)
        return F.normalize(embedding, dim=-1).float().cpu()[0]
