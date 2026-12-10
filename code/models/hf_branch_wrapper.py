import math

import torch
import torch.nn as nn


class WaveAct(nn.Module):
    def __init__(self):
        super().__init__()
        self.w1 = nn.Parameter(torch.ones(1), requires_grad=True)
        self.w2 = nn.Parameter(torch.ones(1), requires_grad=True)

    def forward(self, x):
        return self.w1 * torch.sin(x) + self.w2 * torch.cos(x)


class MultiScaleFourierFeatures(nn.Module):
    def __init__(self, in_dim, mapping_size=16, scales=(1.0, 2.0, 4.0, 8.0)):
        super().__init__()
        self.in_dim = in_dim
        self.mapping_size = mapping_size
        self.scales = tuple(scales)

        for idx, scale in enumerate(self.scales):
            B = (2.0 * math.pi * scale) * torch.randn(in_dim, mapping_size)
            self.register_buffer(f"B_{idx}", B)

    @property
    def out_dim(self):
        return 2 * self.mapping_size * len(self.scales)

    def forward(self, coords):
        feats = []
        for idx in range(len(self.scales)):
            B = getattr(self, f"B_{idx}")
            proj = torch.matmul(coords, B)
            feats.append(torch.sin(proj))
            feats.append(torch.cos(proj))
        return torch.cat(feats, dim=-1)


class HFBranchWrapper(nn.Module):
    def __init__(
        self,
        base_model,
        in_dim=2,
        out_dim=1,
        hf_mapping_size=16,
        hf_scales=(1.0, 2.0, 4.0, 8.0),
        hf_hidden_dim=64,
        gate_init=-2.0,
    ):
        super().__init__()
        self.base_model = base_model

        self.hf_encoder = MultiScaleFourierFeatures(
            in_dim=in_dim,
            mapping_size=hf_mapping_size,
            scales=hf_scales,
        )

        self.hf_mlp = nn.Sequential(
            nn.Linear(self.hf_encoder.out_dim, hf_hidden_dim),
            WaveAct(),
            nn.Linear(hf_hidden_dim, hf_hidden_dim),
            WaveAct(),
            nn.Linear(hf_hidden_dim, out_dim),
        )

        self.hf_gate_logit = nn.Parameter(
            torch.tensor(gate_init, dtype=torch.float32)
        )

    def forward(self, x, t):
        coords = torch.cat([x, t], dim=-1)
        leading_shape = coords.shape[:-1]
        coords_flat = coords.reshape(-1, coords.shape[-1])

        output_base = self.base_model(x, t)
        output_hf = self.hf_mlp(self.hf_encoder(coords_flat))
        output_hf = output_hf.reshape(*leading_shape, -1)
        if output_base.shape != output_hf.shape:
            raise RuntimeError(
                f"HFBranchWrapper shape mismatch: "
                f"base={tuple(output_base.shape)}, hf={tuple(output_hf.shape)}, "
                f"x={tuple(x.shape)}, t={tuple(t.shape)}"
            )
        gate = torch.sigmoid(self.hf_gate_logit)

        return output_base + gate * output_hf


if __name__ == "__main__":
    class DummyBase(nn.Module):
        def forward(self, x, t):
            return x + t

    device = "cuda" if torch.cuda.is_available() else "cpu"

    base = DummyBase().to(device)
    model = HFBranchWrapper(base_model=base, in_dim=2, out_dim=1).to(device)

    x = torch.rand(10, 1).to(device)
    t = torch.rand(10, 1).to(device)
    y = model(x, t)

    print(y.shape)

    x_seq = torch.rand(10, 7, 1).to(device)
    t_seq = torch.rand(10, 7, 1).to(device)
    y_seq = model(x_seq, t_seq)

    print(y_seq.shape)
