"""
Earth-observation foundation-model (EOFM) image encoders for SIT-FUSE: Prithvi-EO-2.0 and DOFA.

One plain ViT reads the official checkpoints by key, so timm, torchgeo, terratorch and loralib are not needed.

  prithvi  six reflectance bands, 1x16x16 patch embedding, single frame, no time / location coordinates
  dofa     any bands; the patch embedding is generated from their central wavelengths (um)

Modes: "frozen" (no encoder parameter is trained) and "lora" (low-rank updates of the attention query and value
projections of the last blocks; the pretrained weights stay fixed).

Model config section (encoder_type: eofm):
  eofm:
    family: prithvi              # prithvi | dofa
    variant: 300M-TL             # prithvi: 300M-TL | 100M-TL | tiny-TL; dofa: large | base
    weights: /path/file.pt       # official checkpoint
    pretrained: true             # false: random initialisation (architecture-only control)
    input_size: 224              # tiles are resized to this
    feature_blocks: null         # 0-based blocks tapped for the decoder; default: four evenly spaced
    wavelengths: null            # dofa: central wavelength (um) of every input channel
    band_matrix: null            # optional (encoder inputs x data channels) linear band mapping
    mode: frozen                 # frozen | lora
    lora: {r: 8, alpha: 16, dropout: 0.05, last_n: 6}
    decoder_dim: 256
    fusion_dim: 256
    tile_chunk: 64               # tiles per encoder pass (inference)

Download the checkpoints (skips files already there):
  python -m sit_fuse.models.encoders.eofm_encoder --out DIR --models prithvi:300M-TL dofa:large

Credits. The Prithvi / SIT-FUSE coupling, the LoRA set-up and the multi-level decoder idea follow Ruoyan Gong
(Lehigh University), https://github.com/ryG02/Prithvi_SIT-FUSE. Prithvi-EO-2.0: IBM / NASA, Apache-2.0,
https://huggingface.co/ibm-nasa-geospatial. DOFA: Xiong et al., https://arxiv.org/abs/2403.15356, code MIT
(https://github.com/zhu-xlab/DOFA), weights CC-BY-4.0 (https://huggingface.co/earthflow/DOFA).
"""
import argparse
import hashlib
import json
import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

SPECS = {
    ("prithvi", "300M-TL"): dict(dim=1024, depth=24, heads=16, repo="ibm-nasa-geospatial/Prithvi-EO-2.0-300M-TL",
                                 file="Prithvi_EO_V2_300M_TL.pt"),
    ("prithvi", "100M-TL"): dict(dim=768, depth=12, heads=12, repo="ibm-nasa-geospatial/Prithvi-EO-2.0-100M-TL",
                                 file="Prithvi_EO_V2_100M_TL.pt"),
    ("prithvi", "tiny-TL"): dict(dim=192, depth=12, heads=3, repo="ibm-nasa-geospatial/Prithvi-EO-2.0-tiny-TL",
                                 file="Prithvi_EO_V2_tiny_TL.pt"),
    ("dofa", "large"): dict(dim=1024, depth=24, heads=16, repo="earthflow/DOFA", file="DOFA_ViT_large_e100.pth"),
    ("dofa", "base"): dict(dim=768, depth=12, heads=12, repo="earthflow/DOFA", file="DOFA_ViT_base_e100.pth"),
}
PATCH = 16
LORA = {"r": 8, "alpha": 16, "dropout": 0.05, "last_n": 6}
PRITHVI_BANDS = 6


def spec_of(cfg):
    key = (str(cfg.get("family", "")).lower(), str(cfg.get("variant", "")))
    if key not in SPECS:
        raise ValueError(f"eofm: unknown family / variant {key}; known: {sorted(SPECS)}")
    return SPECS[key]


# --------------------------------------------------------------------------------------------- position embeddings
def _sincos_1d(dim, pos):
    omega = 1.0 / 10000 ** (torch.arange(dim // 2, dtype=torch.float64) / (dim / 2.0))
    a = pos.double().reshape(-1, 1) * omega
    return torch.cat([a.sin(), a.cos()], dim=1)


def sincos_pos_embed(family, dim, n):
    """(1, 1 + n * n, dim) fixed embedding with a zero class-token row. Prithvi: 6/16 width, 6/16 height, 4/16 time
    (frame 0); DOFA: half width, half height (MAE layout)."""
    r, c = torch.meshgrid(torch.arange(n), torch.arange(n), indexing="ij")
    if family == "prithvi":
        e = [_sincos_1d(dim // 16 * 6, c), _sincos_1d(dim // 16 * 6, r),
             _sincos_1d(dim // 16 * 4, torch.zeros(n * n))]
    else:
        e = [_sincos_1d(dim // 2, c), _sincos_1d(dim // 2, r)]
    return torch.cat([torch.zeros(1, dim, dtype=torch.float64), torch.cat(e, dim=1)]).float().unsqueeze(0)


# ----------------------------------------------------------------------------------------------------- transformer
class LoRAQV(nn.Module):
    """Low-rank update of the query and value parts of a fused qkv projection (added to its output)."""

    def __init__(self, dim, r, alpha, dropout):
        super().__init__()
        self.scale, self.drop = float(alpha) / r, nn.Dropout(dropout)
        self.a_q, self.a_v = nn.Linear(dim, r, bias=False), nn.Linear(dim, r, bias=False)
        self.b_q, self.b_v = nn.Linear(r, dim, bias=False), nn.Linear(r, dim, bias=False)
        for m in (self.a_q, self.a_v):
            nn.init.kaiming_uniform_(m.weight, a=math.sqrt(5))
        for m in (self.b_q, self.b_v):                     # zero update at the start: the pretrained encoder
            nn.init.zeros_(m.weight)

    def forward(self, x):
        x = self.drop(x)
        q, v = self.b_q(self.a_q(x)), self.b_v(self.a_v(x))
        return self.scale * torch.cat([q, torch.zeros_like(q), v], dim=-1)


class Attention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.qkv, self.proj = nn.Linear(dim, 3 * dim), nn.Linear(dim, dim)
        self.lora = None

    def forward(self, x):
        B, N, D = x.shape
        qkv = self.qkv(x)
        if self.lora is not None:
            qkv = qkv + self.lora(x)
        q, k, v = qkv.reshape(B, N, 3, self.heads, D // self.heads).permute(2, 0, 3, 1, 4).unbind(0)
        return self.proj(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, N, D))


class Mlp(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(dim, 4 * dim), nn.Linear(4 * dim, dim)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


class Block(nn.Module):
    def __init__(self, dim, heads, eps):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(dim, eps=eps), nn.LayerNorm(dim, eps=eps)
        self.attn, self.mlp = Attention(dim, heads), Mlp(dim)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


# ------------------------------------------------------------------------------------------------- patch embeddings
class PrithviPatchEmbed(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.proj = nn.Conv3d(PRITHVI_BANDS, dim, kernel_size=(1, PATCH, PATCH), stride=(1, PATCH, PATCH))

    def forward(self, x):
        return self.proj(x.unsqueeze(2)).flatten(2).transpose(1, 2)


class _WeightGenerator(nn.Module):
    def __init__(self, wv, out, dim):
        super().__init__()
        layer = nn.TransformerEncoderLayer(d_model=wv, nhead=4, activation="gelu", norm_first=False, dropout=0.0)
        self.transformer_encoder = nn.TransformerEncoder(layer, num_layers=1, enable_nested_tensor=False)
        self.fc_weight, self.fc_bias = nn.Linear(wv, out), nn.Linear(wv, dim)
        self.weight_tokens = nn.Parameter(torch.randn(128, wv) * 0.02)
        self.bias_token = nn.Parameter(torch.randn(1, wv) * 0.02)

    def forward(self, w):
        t = self.transformer_encoder(torch.cat([self.weight_tokens, w, self.bias_token], dim=0))
        return self.fc_weight(t[self.weight_tokens.shape[0]:-1] + w), self.fc_bias(t[-1])


class _FCRes(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.w1, self.w2 = nn.Linear(n, n), nn.Linear(n, n)

    def forward(self, x):
        return x + F.relu(self.w2(F.relu(self.w1(x))))


class DOFAPatchEmbed(nn.Module):
    """Patch embedding whose kernel for each channel is generated from its central wavelength."""
    WV = 128

    def __init__(self, dim, wavelengths):
        super().__init__()
        self.dim = dim
        self.weight_generator = _WeightGenerator(self.WV, PATCH * PATCH * dim, dim)
        self.fclayer = _FCRes(self.WV)
        for m in [*self.weight_generator.modules(), *self.fclayer.modules()]:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.constant_(m.bias, 0.01)
        self.register_buffer("waves", _sincos_1d(self.WV, torch.tensor(wavelengths, dtype=torch.float64) * 1000.0)
                             .float(), persistent=False)

    def forward(self, x):
        with torch.autocast(device_type=x.device.type, enabled=False):       # generated weights in fp32
            weight, bias = self.weight_generator(self.fclayer(self.waves.float()))
        weight = weight.view(-1, PATCH, PATCH, self.dim).permute(3, 0, 1, 2) * 0.01
        return F.conv2d(x, weight, bias.view(-1) * 0.01, stride=PATCH, padding=1).flatten(2).transpose(1, 2)


# ---------------------------------------------------------------------------------------------------------- encoder
class EOFMEncoder(nn.Module):
    """x (B, C, H, W), z-scored channels -> list of token grids (B, dim, n, n), one per tapped block."""

    def __init__(self, cfg, in_chans):
        super().__init__()
        s = spec_of(cfg)
        self.family, self.dim, self.depth = str(cfg["family"]).lower(), s["dim"], s["depth"]
        self.input_size = int(cfg.get("input_size") or 224)
        if self.input_size % PATCH:
            raise ValueError(f"eofm.input_size must be a multiple of {PATCH}")
        self.grid = self.input_size // PATCH
        d = self.depth
        self.taps = [int(i) for i in (cfg.get("feature_blocks") or [d // 4 - 1, d // 2 - 1, 3 * d // 4 - 1, d - 1])]
        if not self.taps or sorted(set(self.taps)) != self.taps or self.taps[0] < 0 or self.taps[-1] >= d:
            raise ValueError(f"eofm.feature_blocks must be increasing block numbers in 0..{d - 1}: {self.taps}")

        m = cfg.get("band_matrix")
        if m is not None:
            m = torch.tensor(m, dtype=torch.float32)
            if m.ndim != 2 or m.shape[1] != int(in_chans):
                raise ValueError(f"eofm.band_matrix is {tuple(m.shape)}; expected (encoder inputs, {in_chans})")
            in_chans = m.shape[0]
        self.register_buffer("band_matrix", m, persistent=False)
        if self.family == "prithvi":
            if int(in_chans) != PRITHVI_BANDS:
                raise ValueError(f"Prithvi takes {PRITHVI_BANDS} channels, got {in_chans} (use delete_chans / band_matrix)")
            self.patch_embed = PrithviPatchEmbed(self.dim)
        else:
            w = [float(v) for v in (cfg.get("wavelengths") or [])]
            if len(w) != int(in_chans):
                raise ValueError(f"eofm.wavelengths has {len(w)} values for {in_chans} channels")
            if not all(0.2 <= v <= 20.0 for v in w):
                raise ValueError("eofm.wavelengths are in micrometres")
            self.patch_embed = DOFAPatchEmbed(self.dim, w)
        self.cls_token = nn.Parameter(torch.randn(1, 1, self.dim) * 0.02)
        self.register_buffer("pos_embed", sincos_pos_embed(self.family, self.dim, self.grid))
        eps = 1e-5 if self.family == "prithvi" else 1e-6
        self.blocks = nn.ModuleList([Block(self.dim, s["heads"], eps) for _ in range(self.depth)])
        self.norm = nn.LayerNorm(self.dim, eps=eps)
        for mod in self.blocks.modules():
            if isinstance(mod, nn.Linear):
                nn.init.xavier_uniform_(mod.weight)
                nn.init.zeros_(mod.bias)

        self.requires_grad_(False)
        self.mode, self.first_trainable = str(cfg.get("mode", "frozen")).lower(), self.depth
        if self.mode == "lora":
            L = {**LORA, **(cfg.get("lora") or {})}
            n = int(L["last_n"])
            if not 1 <= n <= self.depth or int(L["r"]) < 1:
                raise ValueError(f"eofm.lora: last_n must be 1..{self.depth} and r >= 1")
            self.first_trainable = self.depth - n
            for b in self.blocks[self.first_trainable:]:
                b.attn.lora = LoRAQV(self.dim, int(L["r"]), float(L["alpha"]), float(L["dropout"]))
        elif self.mode != "frozen":
            raise ValueError(f"eofm.mode is {self.mode!r}; use frozen or lora")

    def _resize_pos(self, p):
        n = int(round(math.sqrt(p.shape[1] - 1)))
        if n == self.grid:
            return p
        g = p[:, 1:].transpose(1, 2).reshape(1, self.dim, n, n)
        g = F.interpolate(g, size=(self.grid, self.grid), mode="bicubic", align_corners=False)
        return torch.cat([p[:, :1], g.flatten(2).transpose(1, 2)], dim=1)

    def load_pretrained(self, path):
        """Official checkpoint -> encoder. Every used parameter must be present with the right shape (DOFA files
        without a final norm get an identity instead)."""
        sd = torch.load(path, map_location="cpu", weights_only=True)
        for k in ("model", "state_dict"):
            if isinstance(sd.get(k), dict):
                sd = sd[k]
        if any(k.startswith("encoder.") for k in sd):
            sd = {k[len("encoder."):]: v for k, v in sd.items() if k.startswith("encoder.")}
        own = {k: v for k, v in self.state_dict().items() if ".lora." not in k and k != "pos_embed"}
        if self.family == "dofa" and "norm.weight" not in sd:
            print("eofm: checkpoint has no final norm; the last tapped block is used unnormalised")
            self.norm = nn.Identity()
            own = {k: v for k, v in own.items() if not k.startswith("norm.")}
        missing = [k for k in [*own, *(["pos_embed"] if self.family == "dofa" else [])] if k not in sd]
        wrong = [k for k in own if k in sd and tuple(sd[k].shape) != tuple(own[k].shape)]
        if missing or wrong:
            raise ValueError(f"{path} does not match the encoder: missing {missing[:5]}, wrong shape {wrong[:5]}")
        self.load_state_dict({k: sd[k].float() for k in own}, strict=False)
        if self.family == "dofa":                          # not the fixed sin-cos table: read it from the file
            self.pos_embed.copy_(self._resize_pos(sd["pos_embed"].float()))
        print(f"eofm: {len(own)} pretrained tensors loaded from {path}", flush=True)
        return self

    def forward(self, x):
        with torch.no_grad():                              # nothing before the first LoRA block is trained
            if self.band_matrix is not None:
                x = torch.einsum("oc,bchw->bohw", self.band_matrix.to(x.dtype), x)
            if tuple(x.shape[-2:]) != (self.input_size, self.input_size):
                x = F.interpolate(x.float(), size=(self.input_size, self.input_size), mode="bilinear",
                                  align_corners=False)
            x = self.patch_embed(x) + self.pos_embed[:, 1:]
            x = torch.cat([(self.cls_token + self.pos_embed[:, :1]).expand(x.shape[0], -1, -1), x], dim=1)
        out = []
        for i, b in enumerate(self.blocks):
            if i > self.taps[-1]:
                break
            with torch.set_grad_enabled(torch.is_grad_enabled() and i >= self.first_trainable):
                x = b(x)
            if i in self.taps:
                f = self.norm(x) if i == self.depth - 1 else x
                out.append(f[:, 1:].transpose(1, 2).reshape(x.shape[0], self.dim, self.grid, self.grid))
        return out


# ------------------------------------------------------------------------------------------- weights and provenance
def describe(cfg, in_chans):
    """Check the config and the weight file and return what was used (written as encoder/eofm.json)."""
    s = spec_of(cfg)
    d = {"family": cfg["family"], "variant": cfg["variant"], "hf_repo": s["repo"], "file": s["file"],
         "pretrained": bool(cfg.get("pretrained", True)), "mode": cfg.get("mode", "frozen"),
         "in_chans": int(in_chans), "eofm": cfg}
    if d["pretrained"]:
        p = cfg.get("weights")
        if not p or not os.path.exists(p):
            raise FileNotFoundError(f"eofm.weights {p} not found; download it with python -m "
                                    f"sit_fuse.models.encoders.eofm_encoder --out DIR "
                                    f"--models {cfg['family']}:{cfg['variant']}")
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for b in iter(lambda: f.read(1 << 22), b""):
                h.update(b)
        d.update(weights=str(p), sha256=h.hexdigest(), bytes=os.path.getsize(p))
    return d


def write_provenance(cfg, in_chans, path):
    d = describe(cfg, in_chans)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(d, f, indent=1)
    return d


def main(argv=None):
    p = argparse.ArgumentParser(description="Download the official EOFM checkpoints")
    p.add_argument("--out", required=True)
    p.add_argument("--models", nargs="+", required=True, help="family:variant, e.g. prithvi:300M-TL dofa:large")
    p.add_argument("--revision", default=None, help="Hugging Face commit to pin")
    a = p.parse_args(argv)
    todo = [(m, spec_of(dict(zip(("family", "variant"), m.split(":", 1))))) for m in a.models]
    from huggingface_hub import hf_hub_download
    for m, s in todo:
        f = os.path.join(a.out, s["file"])
        if os.path.exists(f):
            print(f"{m}: {f} exists, not downloaded")
            continue
        print(f"{m}: {hf_hub_download(s['repo'], s['file'], revision=a.revision, local_dir=a.out)}")


if __name__ == "__main__":
    main()
