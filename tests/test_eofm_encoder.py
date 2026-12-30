"""EOFM encoder: shapes, which parameters LoRA trains, zero update at the start, config errors."""
import pytest
import torch

from sit_fuse.models.encoders.eofm_encoder import EOFMEncoder

P = {"family": "prithvi", "variant": "tiny-TL", "input_size": 64}


def test_token_grids_and_band_matrix():
    enc = EOFMEncoder(dict(P, band_matrix=[[1.0, 0.0]] * 6), 2).eval()
    out = enc(torch.randn(3, 2, 32, 32))
    assert [tuple(f.shape) for f in out] == [(3, 192, 4, 4)] * 4


def test_lora_starts_at_the_pretrained_encoder_and_trains_only_lora():
    torch.manual_seed(0)
    enc = EOFMEncoder(dict(P, mode="lora", lora={"last_n": 2, "dropout": 0.0}), 6)
    names = [n for n, p in enc.named_parameters() if p.requires_grad]
    assert names and all(".lora." in n and n.startswith(("blocks.10", "blocks.11")) for n in names)
    x = torch.randn(2, 6, 64, 64)
    a = enc(x)[-1]
    for b in enc.blocks:
        b.attn.lora = None
    assert torch.equal(a, enc(x)[-1])


def test_frozen_has_no_trainable_parameter():
    assert not any(p.requires_grad for p in EOFMEncoder(P, 6).parameters())


@pytest.mark.parametrize("cfg, n", [(P, 5), ({"family": "dofa", "variant": "base", "wavelengths": [0.5]}, 2),
                                    (dict(P, mode="full"), 6), (dict(P, feature_blocks=[3, 12]), 6)])
def test_bad_configs(cfg, n):
    with pytest.raises(ValueError):
        EOFMEncoder(cfg, n)
