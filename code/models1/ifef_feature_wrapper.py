import math

import torch
import torch.nn as nn


class IFeFFeatureWrapper(nn.Module):
    """IFeF-style latent RFF residual adaptation.

    This component is not the complete IFeF-PINN training algorithm.
    """

    def __init__(
        self,
        base_model,
        feature_dim,
        num_features,
        sigma,
        rff_seed,
        out_dim=1,
        use_gate=False,
        gate_init=-2.0,
    ):
        super().__init__()
        if feature_dim <= 0:
            raise ValueError('feature_dim must be positive.')
        if num_features <= 0:
            raise ValueError('num_features must be positive.')
        if sigma < 0:
            raise ValueError('sigma must be non-negative.')

        self.base_model = base_model
        self.feature_dim = feature_dim
        self.num_features = num_features
        self.sigma = sigma
        self.rff_seed = rff_seed
        self.use_gate = use_gate
        self.gate_init = gate_init

        if use_gate:
            self.gate_logit = nn.Parameter(
                torch.tensor(float(gate_init), dtype=torch.float32)
            )
        else:
            self.register_parameter('gate_logit', None)

        generator = torch.Generator(device='cpu')
        generator.manual_seed(rff_seed)
        W = torch.randn(
            feature_dim,
            num_features,
            generator=generator,
            device='cpu',
        ) * sigma
        self.register_buffer('W', W)




        with torch.random.fork_rng(devices=[]):
            self.coefficient_head = nn.Linear(
                2 * num_features,
                out_dim,
                bias=False,
            )
        nn.init.zeros_(self.coefficient_head.weight)

    def gate_value(self):
        if not self.use_gate:
            return None
        return torch.sigmoid(self.gate_logit)

    def forward(self, x, t):


        if not hasattr(self.base_model, 'forward_with_features'):
            raise AttributeError(
                f'{type(self.base_model).__name__} must implement '
                'forward_with_features() for IFeF-style adaptation.'
            )
        base_pred, hidden = self.base_model.forward_with_features(x, t)
        if hidden.shape[-1] != self.feature_dim:
            raise RuntimeError(
                'IFeFFeatureWrapper feature mismatch: '
                f'expected {self.feature_dim}, got {hidden.shape[-1]}.'
            )

        projections = hidden @ self.W
        phi = math.sqrt(2.0 / self.num_features) * torch.cat(
            [torch.cos(projections), torch.sin(projections)],
            dim=-1,
        )
        fourier_correction = self.coefficient_head(phi)
        if base_pred.shape != fourier_correction.shape:
            raise RuntimeError(
                'IFeFFeatureWrapper shape mismatch: '
                f'base={tuple(base_pred.shape)}, '
                f'correction={tuple(fourier_correction.shape)}.'
            )
        if self.use_gate:
            fourier_correction = (
                torch.sigmoid(self.gate_logit)
                * fourier_correction
            )
        return base_pred + fourier_correction
