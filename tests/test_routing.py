"""The masked-delta forward on a synthetic PEFT-style layer (CPU, no model)."""
import torch
from torch import nn

from twlr.routing import RoutingContext, install_routing, restore_routing


class _LoraLinear(nn.Module):
    """Minimal stand-in for peft.tuners.lora.Linear: base + per-adapter A/B with scaling."""

    def __init__(self, d, r, adapters):
        super().__init__()
        self.base_layer = nn.Linear(d, d)
        self.lora_A = nn.ModuleDict({a: nn.Linear(d, r, bias=False) for a in adapters})
        self.lora_B = nn.ModuleDict({a: nn.Linear(r, d, bias=False) for a in adapters})
        for a in adapters:
            nn.init.normal_(self.lora_B[a].weight, std=0.1)
        self.scaling = {a: 1.0 for a in adapters}
        self.active_adapters = list(adapters)

    def forward(self, x):                      # plain PEFT accumulation
        out = self.base_layer(x)
        for a in self.active_adapters:
            out = out + self.lora_B[a](self.lora_A[a](x)) * self.scaling[a]
        return out


class _Transformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.transformer_blocks = nn.ModuleList([nn.Module()])
        blk = self.transformer_blocks[0]
        blk.attn = nn.Module()
        blk.attn.to_q = _LoraLinear(8, 2, ["a", "b"])            # image stream
        blk.attn.add_q_proj = _LoraLinear(8, 2, ["a", "b"])      # text stream
        blk.other = nn.Linear(8, 8)                              # not adapted


class _Pipe:
    def __init__(self):
        self.transformer = _Transformer()


def test_null_control_equals_plain_accumulation():
    torch.manual_seed(0)
    pipe = _Pipe()
    layer = pipe.transformer.transformer_blocks[0].attn.to_q
    x = torch.randn(1, 6, 8)
    ref = layer(x)
    ctx = RoutingContext()
    ctx.null_w = 1.0
    h = install_routing(pipe, ctx)
    assert len(h) == 2
    out = layer(x)
    restore_routing(h)
    assert torch.equal(out, ref)
    assert torch.equal(layer(x), ref)              # restored


def test_exclusive_masks_give_single_adapter_equivalence():
    torch.manual_seed(1)
    pipe = _Pipe()
    layer = pipe.transformer.transformer_blocks[0].attn.to_q
    x = torch.randn(1, 6, 8)
    base = layer.base_layer(x)
    da = layer.lora_B["a"](layer.lora_A["a"](x))
    db = layer.lora_B["b"](layer.lora_A["b"](x))
    img = {"a": torch.tensor([1, 1, 1, 0, 0, 0.]).unsqueeze(-1),
           "b": torch.tensor([0, 0, 0, 1, 1, 0.]).unsqueeze(-1)}
    txt = {"a": torch.zeros(4, 1), "b": torch.zeros(4, 1)}
    ctx = RoutingContext()
    ctx.set_masks(img, txt)
    h = install_routing(pipe, ctx)
    out = layer(x)
    restore_routing(h)
    assert torch.allclose(out[:, :3], (base + da)[:, :3])        # a's tokens: only a's update
    assert torch.allclose(out[:, 3:5], (base + db)[:, 3:5])      # b's tokens: only b's update
    assert torch.allclose(out[:, 5], base[:, 5])                 # unowned token: base only


def test_text_mask_is_cropped_to_sequence_and_unrouted_adapter_adds_nothing():
    torch.manual_seed(2)
    pipe = _Pipe()
    layer = pipe.transformer.transformer_blocks[0].attn.add_q_proj
    x = torch.randn(1, 4, 8)
    base = layer.base_layer(x)
    da = layer.lora_B["a"](layer.lora_A["a"](x))
    ctx = RoutingContext()
    ctx.set_masks({"a": torch.ones(1024, 1)}, {"a": torch.tensor([1, 0, 1, 0, 1, 1, 1, 1.]).unsqueeze(-1)})
    h = install_routing(pipe, ctx)
    out = layer(x)
    restore_routing(h)
    expect = base + da * torch.tensor([1, 0, 1, 0.]).view(1, 4, 1)
    assert torch.allclose(out, expect)                           # b has no mask: no update at all


def test_scope_limits_which_layers_are_wrapped():
    pipe = _Pipe()
    ctx = RoutingContext()
    assert len(install_routing(pipe, ctx, scope="attn")) == 2
    assert len(install_routing(pipe, ctx, scope="ffn")) == 0
