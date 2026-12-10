import argparse
import json
import os
import random
from itertools import chain

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.optim import LBFGS, Adam
from tqdm import tqdm

from util import *
from model_dict import get_model
from models.hf_branch_wrapper import HFBranchWrapper

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


seed = 0
np.random.seed(seed)
random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
step_size = 1e-4
sequence_step_size = 1e-2
num_step = 7
seq_diff = int(1e-2 / sequence_step_size)

PHYSICAL_TIME_SCALE = 500.0
DIFFUSION_COEFFICIENT = 5.0e-4
POROSITY = 0.29
BULK_DENSITY = 2880.0
FREUNDLICH_K = 3.5e-4
FREUNDLICH_N = 0.874
RETARDATION_EPS = 1.0e-6

SOLUTION_BASE = 0.6
LOW_FREQUENCY_AMPLITUDE = 0.1
LOW_FREQUENCY = 1.0
HIGH_FREQUENCY_AMPLITUDE = 0.15
HIGH_FREQUENCY = 8.0

RETARDATION_MULTIPLIER = (
    (1.0 - POROSITY)
    / POROSITY
    * BULK_DENSITY
    * FREUNDLICH_K
    * FREUNDLICH_N
)

parser = argparse.ArgumentParser('Training Point Optimization')
parser.add_argument(
    '--model',
    type=str,
    required=True,
    choices=('QRes', 'KAN', 'PINNsFormer', 'PINNMamba'),
)
parser.add_argument('--device', type=str, default='cuda:0')
parser.add_argument('--use_hf_branch', action='store_true')
parser.add_argument('--hf_mapping_size', type=int, default=16)
parser.add_argument('--hf_hidden_dim', type=int, default=64)
parser.add_argument('--hf_gate_init', type=float, default=-2.0)
parser.add_argument('--use_learnable_hard', action='store_true')
parser.add_argument(
    '--reference_participation',
    type=float,
    default=0.5,
    help=(
        'Reference participation coefficient alpha in '
        'u = g + q_psi * (alpha + N_theta).'
    )
)
parser.add_argument('--constraint_hidden_dim', type=int, default=32)
parser.add_argument('--constraint_num_layers', type=int, default=3)
parser.add_argument('--max_iter', type=int, default=1000)
parser.add_argument('--seq_weight', type=float, default=0.1)
args = parser.parse_args()
participation_tag = (
    f'participation{args.reference_participation:g}'
)
device = args.device
model_tag = args.model + ('_HF' if args.use_hf_branch else '')


def is_sequence_model(model_name):
    return model_name in ('PINNsFormer', 'PINNMamba')


def is_mamba_model(model_name):
    return model_name == 'PINNMamba'


plot_step_size = sequence_step_size if is_sequence_model(args.model) else step_size


def to_tensor(array, requires_grad=True):
    return torch.tensor(array, dtype=torch.float32, requires_grad=requires_grad).to(device)


def init_weights(m):
    if isinstance(m, nn.Linear):
        torch.nn.init.xavier_uniform_(m.weight)
        if m.bias is not None:
            m.bias.data.fill_(0.01)

FEASIBLE_ENVELOPE_CALIBRATION = 10.0


class ConstraintEnvelopeNet(nn.Module):
    def __init__(self, hidden_dim=32, num_layers=3):
        super().__init__()
        layers = []
        in_dim = 2
        for _ in range(max(num_layers, 1)):
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(nn.Tanh())
            in_dim = hidden_dim
        layers.append(nn.Linear(in_dim, 1))
        self.net = nn.Sequential(*layers)
        self.apply(init_weights)

    def raw_s(self, x, t):
        return self.net(torch.cat([x, t], dim=-1))

    def zero_initial_component(self, x, t):
        return (
            self.raw_s(x, t)
            - self.raw_s(x, torch.zeros_like(t))
        )

    def forward(self, x, t, create_graph=True):
        del create_graph

        w = self.zero_initial_component(x, t)

        x0 = torch.zeros_like(x)
        x1 = torch.ones_like(x)

        w0 = self.zero_initial_component(x0, t)

        w1 = self.zero_initial_component(x1, t)

        projected_envelope = (
            w
            - (1.0 - x) * w0
            - x * w1
        )

        return (
            FEASIBLE_ENVELOPE_CALIBRATION
            * projected_envelope
        )


def exact_solution_torch(x, t):
    low_component = (
        LOW_FREQUENCY_AMPLITUDE
        * torch.exp(-t)
        * torch.sin(LOW_FREQUENCY * pi * x)
    )
    high_component = (
        HIGH_FREQUENCY_AMPLITUDE
        * t
        * torch.exp(-t)
        * torch.sin(HIGH_FREQUENCY * pi * x)
    )
    return (
        SOLUTION_BASE
        + low_component
        + high_component
    )


def g_fn(x):
    return (
        SOLUTION_BASE
        + LOW_FREQUENCY_AMPLITUDE
        * torch.sin(LOW_FREQUENCY * pi * x)
    )


def retardation_factor(u):
    return (
        1.0
        + RETARDATION_MULTIPLIER
        * torch.pow(u, FREUNDLICH_N - 1.0)
    )


def source_fn(x, t):
    exp_term = torch.exp(-t)

    low_sine = torch.sin(LOW_FREQUENCY * pi * x)
    high_sine = torch.sin(HIGH_FREQUENCY * pi * x)

    low_component = (
        LOW_FREQUENCY_AMPLITUDE
        * exp_term
        * low_sine
    )
    high_component = (
        HIGH_FREQUENCY_AMPLITUDE
        * t
        * exp_term
        * high_sine
    )
    u_exact = (
        SOLUTION_BASE
        + low_component
        + high_component
    )
    u_exact_t = (
        -LOW_FREQUENCY_AMPLITUDE
        * exp_term
        * low_sine
        + HIGH_FREQUENCY_AMPLITUDE
        * (1.0 - t)
        * exp_term
        * high_sine
    )
    u_exact_xx = (
        -LOW_FREQUENCY_AMPLITUDE
        * (LOW_FREQUENCY * pi) ** 2
        * exp_term
        * low_sine
        - HIGH_FREQUENCY_AMPLITUDE
        * (HIGH_FREQUENCY * pi) ** 2
        * t
        * exp_term
        * high_sine
    )
    retardation_exact = retardation_factor(u_exact)
    return (
        u_exact_t
        - (
            PHYSICAL_TIME_SCALE
            * DIFFUSION_COEFFICIENT
            / retardation_exact
        )
        * u_exact_xx
    )


def model_u(x, t, create_graph=True):
    """
    u(x,t)
    = g(x)
    + q_psi(x,t) * (alpha + N_theta(x,t))

    q_psi:
        calibrated projected feasible envelope

    alpha:
        reference participation coefficient
    """
    raw = model(x, t)
    if not args.use_learnable_hard:
        return raw

    feasible_envelope = constraint_net(
        x,
        t,
        create_graph=create_graph
    )
    return (
        g_fn(x)
        + feasible_envelope
        * (
            args.reference_participation
            + raw
        )
    )


def compute_pde_terms(x, t, create_graph=True):
    pred = model_u(x, t, create_graph=create_graph)
    u_t = torch.autograd.grad(
        pred,
        t,
        grad_outputs=torch.ones_like(pred),
        retain_graph=True,
        create_graph=True
    )[0]
    u_x = torch.autograd.grad(
        pred,
        x,
        grad_outputs=torch.ones_like(pred),
        retain_graph=True,
        create_graph=True
    )[0]
    u_xx = torch.autograd.grad(
        u_x,
        x,
        grad_outputs=torch.ones_like(u_x),
        retain_graph=True,
        create_graph=True
    )[0]


    pred_for_retardation = torch.clamp(pred, min=RETARDATION_EPS)
    retardation = retardation_factor(pred_for_retardation)
    forcing = source_fn(x, t)
    residual = (
        u_t
        - (
            PHYSICAL_TIME_SCALE
            * DIFFUSION_COEFFICIENT
            / retardation
        )
        * u_xx
        - forcing
    )
    clamp_fraction = torch.mean((pred < RETARDATION_EPS).float())
    return pred, u_t, u_x, u_xx, residual, clamp_fraction


def compute_monitor_metrics():
    pred_res, _, _, _, residual, clamp_fraction = compute_pde_terms(
        x_res,
        t_res,
        create_graph=True
    )
    pred_left = model_u(x_left, t_left, create_graph=True)
    pred_upper = model_u(x_upper, t_upper, create_graph=True)
    pred_lower = model_u(x_lower, t_lower, create_graph=True)

    loss_res = torch.mean(residual ** 2)
    left_target = torch.full_like(pred_lower, SOLUTION_BASE)
    right_target = torch.full_like(pred_upper, SOLUTION_BASE)
    loss_bc_left = torch.mean((pred_lower - left_target) ** 2)
    loss_bc_right = torch.mean((pred_upper - right_target) ** 2)
    loss_bc = loss_bc_left + loss_bc_right
    if pred_left.dim() == 3:
        loss_ic = torch.mean((pred_left[:, 0:1, :] - g_fn(x_left[:, 0:1, :])) ** 2)
        hard_ic_max = (pred_left[:, 0:1, :] - g_fn(x_left[:, 0:1, :])).abs().max()
    else:
        loss_ic = torch.mean((pred_left - g_fn(x_left)) ** 2)
        hard_ic_max = (pred_left - g_fn(x_left)).abs().max()
    hard_left_bc_max = (pred_lower - left_target).abs().max()
    hard_right_bc_max = (pred_upper - right_target).abs().max()

    if args.use_learnable_hard:
        feasible_envelope_res = constraint_net(
            x_res,
            t_res,
            create_graph=True
        )

        feasible_envelope_abs_mean = (
            feasible_envelope_res
            .abs()
            .mean()
        )

        feasible_envelope_abs_max = (
            feasible_envelope_res
            .abs()
            .max()
        )
    else:
        feasible_envelope_abs_mean = torch.zeros(
            1,
            device=device
        ).squeeze()

        feasible_envelope_abs_max = torch.zeros(
            1,
            device=device
        ).squeeze()

    return {
        'loss_res': loss_res.detach().item(),
        'loss_ic': loss_ic.detach().item(),
        'loss_bc': loss_bc.detach().item(),
        'loss_bc_left': loss_bc_left.detach().item(),
        'loss_bc_right': loss_bc_right.detach().item(),
        'hard_ic_max': hard_ic_max.detach().item(),
        'hard_left_bc_max': hard_left_bc_max.detach().item(),
        'hard_right_bc_max': hard_right_bc_max.detach().item(),
        'retardation_clamp_fraction': clamp_fraction.detach().item(),
        'feasible_envelope_abs_mean':
            feasible_envelope_abs_mean.detach().item(),
        'feasible_envelope_abs_max':
            feasible_envelope_abs_max.detach().item(),
        'prediction_min': pred_res.detach().min().item(),
        'prediction_max': pred_res.detach().max().item(),
    }


def verify_manufactured_solution():
    x_check = torch.linspace(
        0.0,
        1.0,
        37,
        device=device
    ).reshape(-1, 1)
    t_check = torch.linspace(
        0.0,
        1.0,
        31,
        device=device
    ).reshape(-1, 1)
    x_grid, t_grid = torch.meshgrid(
        x_check.squeeze(-1),
        t_check.squeeze(-1),
        indexing='ij'
    )
    x_grid = (
        x_grid.reshape(-1, 1)
        .detach()
        .requires_grad_(True)
    )
    t_grid = (
        t_grid.reshape(-1, 1)
        .detach()
        .requires_grad_(True)
    )
    u_exact = exact_solution_torch(x_grid, t_grid)
    u_t = torch.autograd.grad(
        u_exact,
        t_grid,
        grad_outputs=torch.ones_like(u_exact),
        retain_graph=True,
        create_graph=True
    )[0]
    u_x = torch.autograd.grad(
        u_exact,
        x_grid,
        grad_outputs=torch.ones_like(u_exact),
        retain_graph=True,
        create_graph=True
    )[0]
    u_xx = torch.autograd.grad(
        u_x,
        x_grid,
        grad_outputs=torch.ones_like(u_x),
        retain_graph=True,
        create_graph=True
    )[0]
    exact_residual = (
        u_t
        - (
            PHYSICAL_TIME_SCALE
            * DIFFUSION_COEFFICIENT
            / retardation_factor(u_exact)
        )
        * u_xx
        - source_fn(x_grid, t_grid)
    )
    max_error = exact_residual.abs().max().detach().item()
    print(
        'Manufactured solution max residual: '
        f'{max_error:.6e}'
    )
    if max_error > 1.0e-5:
        raise RuntimeError(
            'Manufactured source function is inconsistent '
            'with the declared PDE.'
        )


def preflight_hard_constraints():
    if not args.use_learnable_hard:
        return

    print('Running hard-constraint preflight check...')
    print(
        'reference_participation='
        f'{args.reference_participation:g}'
    )
    print(
        'feasible_envelope_calibration='
        f'{FEASIBLE_ENVELOPE_CALIBRATION:g}'
    )
    with torch.enable_grad():
        pred_left = model_u(x_left, t_left, create_graph=True)
        pred_upper = model_u(x_upper, t_upper, create_graph=True)
        pred_lower = model_u(x_lower, t_lower, create_graph=True)

        if pred_left.dim() == 3:
            hard_ic_max = (pred_left[:, 0:1, :] - g_fn(x_left[:, 0:1, :])).abs().max().detach().item()
        else:
            hard_ic_max = (pred_left - g_fn(x_left)).abs().max().detach().item()
        hard_left_bc_max = (pred_lower - SOLUTION_BASE).abs().max().detach().item()
        hard_right_bc_max = (pred_upper - SOLUTION_BASE).abs().max().detach().item()
    print(
        'Preflight | max|u(x,0)-g(x)|: {:.6e}, '
        'max|u(0,t)-0.6|: {:.6e}, max|u(1,t)-0.6|: {:.6e}'.format(
            hard_ic_max,
            hard_left_bc_max,
            hard_right_bc_max
        )
    )
    del pred_left, pred_upper, pred_lower
    torch.cuda.empty_cache()


res, b_left, _, b_upper, b_lower = get_data([0, 1], [0, 1], 101, 101)
res_test, _, _, _, _ = get_data([0, 1], [0, 1], 101, 101)

if is_sequence_model(args.model):
    res = make_time_sequence(res, num_step=num_step, step=sequence_step_size)
    b_left = make_time_sequence(b_left, num_step=num_step, step=sequence_step_size)
    b_upper = make_time_sequence(b_upper, num_step=num_step, step=sequence_step_size)
    b_lower = make_time_sequence(b_lower, num_step=num_step, step=sequence_step_size)

res = to_tensor(res, requires_grad=True)
b_left = to_tensor(b_left, requires_grad=True)
b_upper = to_tensor(b_upper, requires_grad=False)
b_lower = to_tensor(b_lower, requires_grad=False)

x_res, t_res = res[:, ..., 0:1], res[:, ..., 1:2]
x_left, t_left = b_left[:, ..., 0:1], b_left[:, ..., 1:2]
x_upper, t_upper = b_upper[:, ..., 0:1], b_upper[:, ..., 1:2]
x_lower, t_lower = b_lower[:, ..., 0:1], b_lower[:, ..., 1:2]

pi = torch.tensor(np.pi, dtype=torch.float32, requires_grad=False).to(device)

if args.model == 'KAN':
    base_model = get_model(args).Model(
        width=[2, 5, 5, 1],
        grid=5,
        k=3,
        grid_eps=1.0,
        noise_scale_base=0.25,
        device=device
    ).to(device)
elif args.model == 'QRes':
    base_model = get_model(args).Model(in_dim=2, hidden_dim=256, out_dim=1, num_layer=4).to(device)
    base_model.apply(init_weights)
elif args.model in (
    'PINNsFormer',
):
    base_model = get_model(args).Model(in_dim=2, hidden_dim=32, out_dim=1, num_layer=1).to(device)

    base_model.apply(init_weights)
elif args.model == 'PINNMamba':
    base_model = get_model(args).Model(in_dim=2, hidden_dim=32, out_dim=1, num_layer=1).to(device)
else:
    base_model = get_model(args).Model(in_dim=2, hidden_dim=512, out_dim=1, num_layer=4).to(device)
    base_model.apply(init_weights)

if args.use_hf_branch:
    model = HFBranchWrapper(
        base_model=base_model,
        in_dim=2,
        out_dim=1,
        hf_mapping_size=args.hf_mapping_size,
        hf_scales=(1.0, 2.0, 4.0, 8.0),
        hf_hidden_dim=args.hf_hidden_dim,
        gate_init=args.hf_gate_init,
    ).to(device)
else:
    model = base_model

if args.model == 'PINNMamba':
    model.apply(init_weights)

constraint_net = None
optim_params = model.parameters()
if args.use_learnable_hard:
    constraint_net = ConstraintEnvelopeNet(
        hidden_dim=args.constraint_hidden_dim,
        num_layers=args.constraint_num_layers
    ).to(device)
    optim_params = chain(model.parameters(), constraint_net.parameters())

optim = LBFGS(optim_params, line_search_fn='strong_wolfe')

n_params = get_n_params(model)
if constraint_net is not None:
    n_params += get_n_params(constraint_net)

print(model)
if constraint_net is not None:
    print(constraint_net)
print(n_params)
if args.use_learnable_hard:
    print(
        'reference_participation:',
        args.reference_participation
    )
    print(
        'feasible_envelope_calibration:',
        FEASIBLE_ENVELOPE_CALIBRATION
    )
    print(
        'constraint_hidden_dim:',
        args.constraint_hidden_dim
    )
    print(
        'constraint_num_layers:',
        args.constraint_num_layers
    )

verify_manufactured_solution()
preflight_hard_constraints()

loss_track = []

for i in tqdm(range(args.max_iter)):
    last_seq_loss = [None]

    def closure():
        pred_res, _, _, _, residual, _ = compute_pde_terms(
            x_res,
            t_res,
            create_graph=True
        )
        loss_res = torch.mean(residual ** 2)

        if is_mamba_model(args.model):

            loss_seq = torch.mean(
                (
                    pred_res[101:10201, 0:num_step - seq_diff, :]
                    - pred_res[0:10100, seq_diff:num_step, :]
                ) ** 2
            )
            last_seq_loss[0] = loss_seq.detach().item()

        if args.use_learnable_hard:
            loss = loss_res
        else:
            pred_left = model_u(x_left, t_left, create_graph=True)
            pred_upper = model_u(x_upper, t_upper, create_graph=True)
            pred_lower = model_u(x_lower, t_lower, create_graph=True)

            left_target = torch.full_like(pred_lower, SOLUTION_BASE)
            right_target = torch.full_like(pred_upper, SOLUTION_BASE)
            loss_bc_left = torch.mean((pred_lower - left_target) ** 2)
            loss_bc_right = torch.mean((pred_upper - right_target) ** 2)
            loss_bc = loss_bc_left + loss_bc_right
            if is_sequence_model(args.model):
                loss_ic = torch.mean((pred_left[:, 0:1, :] - g_fn(x_left[:, 0:1, :])) ** 2)
            else:
                loss_ic = torch.mean((pred_left - g_fn(x_left)) ** 2)
            loss = loss_res + loss_ic + 10.0 * loss_bc

        if is_mamba_model(args.model):
            loss = loss + args.seq_weight / num_step * loss_seq

        optim.zero_grad()
        loss.backward()
        return loss

    optim.step(closure)

    if i == 0 or (i + 1) % 20 == 0:
        with torch.enable_grad():
            metrics = compute_monitor_metrics()

        loss_track.append([
            metrics['loss_res'],
            metrics['loss_ic'],
            metrics['loss_bc'],
            metrics['loss_bc_left'],
            metrics['loss_bc_right'],
            metrics['hard_ic_max'],
            metrics['hard_left_bc_max'],
            metrics['hard_right_bc_max'],
            metrics['retardation_clamp_fraction'],
            metrics['feasible_envelope_abs_mean'],
            metrics['feasible_envelope_abs_max'],
            metrics['prediction_min'],
            metrics['prediction_max'],
        ])

        print(
            'Step {:4d} | Loss Res: {:4f}, '
            'Loss_IC: {:4f}, Loss_BC: {:4f} '
            '(left: {:4f}, right: {:4f}), '
            'hard_ic_max: {:.4e}, '
            'hard_left_bc_max: {:.4e}, '
            'hard_right_bc_max: {:.4e}, '
            'retardation_clamp_fraction: {:.4e}, '
            'feasible_env_mean: {:.4e}, '
            'feasible_env_max: {:.4e}, '
            'prediction_range: [{:.4e}, {:.4e}]'.format(
                i + 1,
                loss_track[-1][0],
                loss_track[-1][1],
                loss_track[-1][2],
                loss_track[-1][3],
                loss_track[-1][4],
                loss_track[-1][5],
                loss_track[-1][6],
                loss_track[-1][7],
                loss_track[-1][8],
                loss_track[-1][9],
                loss_track[-1][10],
                loss_track[-1][11],
                loss_track[-1][12],
            )
        )
        if is_mamba_model(args.model):
            print('  Loss_Seq: {:.6e}'.format(last_seq_loss[0]))
        del metrics
        torch.cuda.empty_cache()

if len(loss_track) == 0 or (i + 1) % 20 != 0:
    with torch.enable_grad():
        metrics = compute_monitor_metrics()
    loss_track.append([
        metrics['loss_res'],
        metrics['loss_ic'],
        metrics['loss_bc'],
        metrics['loss_bc_left'],
        metrics['loss_bc_right'],
        metrics['hard_ic_max'],
        metrics['hard_left_bc_max'],
        metrics['hard_right_bc_max'],
        metrics['retardation_clamp_fraction'],
        metrics['feasible_envelope_abs_mean'],
        metrics['feasible_envelope_abs_max'],
        metrics['prediction_min'],
        metrics['prediction_max'],
    ])
    del metrics
    torch.cuda.empty_cache()

last_loss_res = loss_track[-1][0]
last_loss_ic = loss_track[-1][1]
last_loss_bc = loss_track[-1][2]
if args.use_learnable_hard:
    train_loss = last_loss_res
else:
    train_loss = last_loss_res + last_loss_ic + 10 * last_loss_bc

print('Loss Res: {:4f}, Loss_IC: {:4f}, Loss_BC: {:4f}'.format(
    last_loss_res,
    last_loss_ic,
    last_loss_bc,
))
print(
    'Final Monitor | Loss_BC_left: {:4f}, '
    'Loss_BC_right: {:4f}, '
    'hard_ic_max: {:.4e}, '
    'hard_left_bc_max: {:.4e}, '
    'hard_right_bc_max: {:.4e}, '
    'retardation_clamp_fraction: {:.4e}, '
    'feasible_env_mean: {:.4e}, '
    'feasible_env_max: {:.4e}, '
    'prediction_range: [{:.4e}, {:.4e}]'.format(
        loss_track[-1][3],
        loss_track[-1][4],
        loss_track[-1][5],
        loss_track[-1][6],
        loss_track[-1][7],
        loss_track[-1][8],
        loss_track[-1][9],
        loss_track[-1][10],
        loss_track[-1][11],
        loss_track[-1][12],
    )
)
if loss_track[-1][8] > 0.0:
    print(
        'WARNING: retardation_clamp_fraction remains above zero; '
        'the model is still predicting nonphysical negative concentration.'
    )
if is_mamba_model(args.model):
    train_loss += args.seq_weight / num_step * last_seq_loss[0]
    print('Loss Seq: {:.6e}'.format(last_seq_loss[0]))
print('Train Loss: {:4f}'.format(train_loss))

if not os.path.exists('./results/diffusion_sorption/'):
    os.makedirs('./results/diffusion_sorption/')

constraint_tag = (
    f'learnable_hard_{participation_tag}'
    if args.use_learnable_hard
    else 'soft'
)

seq_tag = (
    f'_seq{args.seq_weight:g}'
    if is_mamba_model(args.model)
    else ''
)

ckpt_path = (
    f'./results/diffusion_sorption/'
    f'forced_diffusion_sorption_{model_tag}_{constraint_tag}_'
    f'{num_step}_{plot_step_size}'
    f'{seq_tag}_point.pt'
)
if args.use_learnable_hard:
    torch.save(
        {
            'model_state_dict': model.state_dict(),
            'constraint_net_state_dict': constraint_net.state_dict(),
            'reference_participation': args.reference_participation,
            'feasible_envelope_calibration': FEASIBLE_ENVELOPE_CALIBRATION,
            'constraint_hidden_dim': args.constraint_hidden_dim,
            'constraint_num_layers': args.constraint_num_layers,
            'args': vars(args),
        },
        ckpt_path
    )
else:
    torch.save(model.state_dict(), ckpt_path)

with open(ckpt_path + '.meta.json', 'w', encoding='utf-8') as f:
    json.dump({
        'model': args.model,
        'use_hf_branch': args.use_hf_branch,
        'use_learnable_hard': args.use_learnable_hard,
        'reference_participation': (
            args.reference_participation
            if args.use_learnable_hard
            else None
        ),
        'feasible_envelope_calibration': (
            FEASIBLE_ENVELOPE_CALIBRATION
            if args.use_learnable_hard
            else None
        ),
        'constraint_hidden_dim': (
            args.constraint_hidden_dim
            if args.use_learnable_hard
            else None
        ),
        'constraint_num_layers': (
            args.constraint_num_layers
            if args.use_learnable_hard
            else None
        ),
        'seq_weight': args.seq_weight,
    }, f, indent=2)

if is_sequence_model(args.model):
    res_test = make_time_sequence(res_test, num_step=num_step, step=sequence_step_size)

res_test = to_tensor(res_test, requires_grad=False)
x_test, t_test = res_test[:, ..., 0:1], res_test[:, ..., 1:2]

if args.use_learnable_hard:
    with torch.enable_grad():
        pred = model_u(x_test, t_test, create_graph=False)[:, 0:1]
else:
    with torch.no_grad():
        pred = model_u(x_test, t_test, create_graph=False)[:, 0:1]
pred = pred.detach().cpu().numpy()
pred = np.asarray(pred, dtype=np.float64)
pred = pred.reshape(101, 101)


def u_ana(x, t):
    x = np.asarray(x, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64)
    return (
        SOLUTION_BASE
        + LOW_FREQUENCY_AMPLITUDE
        * np.exp(-t)
        * np.sin(LOW_FREQUENCY * np.pi * x)
        + HIGH_FREQUENCY_AMPLITUDE
        * t
        * np.exp(-t)
        * np.sin(HIGH_FREQUENCY * np.pi * x)
    )


res_test, _, _, _, _ = get_data([0, 1], [0, 1], 101, 101)
res_test = np.asarray(res_test, dtype=np.float64)

u = u_ana(res_test[:, 0], res_test[:, 1]).reshape(101, 101)
u = np.asarray(u, dtype=np.float64)

rl1 = np.sum(np.abs(u - pred)) / np.sum(np.abs(u))
rl2 = np.sqrt(np.sum((u - pred) ** 2) / np.sum(u ** 2))
centered_true = u - SOLUTION_BASE
centered_pred = pred - SOLUTION_BASE
centered_relative_l2 = np.sqrt(
    np.sum((centered_true - centered_pred) ** 2)
    / np.sum(centered_true ** 2)
)

high_true = (
    HIGH_FREQUENCY_AMPLITUDE
    * res_test[:, 1]
    * np.exp(-res_test[:, 1])
    * np.sin(HIGH_FREQUENCY * np.pi * res_test[:, 0])
).reshape(101, 101)
known_low_part = (
    SOLUTION_BASE
    + LOW_FREQUENCY_AMPLITUDE
    * np.exp(-res_test[:, 1])
    * np.sin(LOW_FREQUENCY * np.pi * res_test[:, 0])
).reshape(101, 101)
high_pred = pred - known_low_part
high_frequency_relative_l2 = np.sqrt(
    np.sum((high_true - high_pred) ** 2)
    / np.sum(high_true ** 2)
)

print('relative L1 error: {:4f}'.format(rl1))
print('relative L2 error: {:4f}'.format(rl2))
print(
    'centered relative L2 error: '
    '{:4f}'.format(centered_relative_l2)
)
print(
    'high-frequency relative L2 error: '
    '{:4f}'.format(high_frequency_relative_l2)
)

plt.figure(figsize=(4, 3))
plt.imshow(pred, extent=[0, 1, 1, 0], aspect='auto')
plt.xlabel('x')
plt.ylabel('t')
plt.title('Predicted diffusion-sorption solution')
plt.colorbar()
plt.tight_layout()
pred_path = (
    f'./results/diffusion_sorption/'
    f'forced_diffusion_sorption_{model_tag}_{constraint_tag}_'
    f'{num_step}_{plot_step_size}_pred.pdf'
)
plt.savefig(pred_path, bbox_inches='tight')

plt.figure(figsize=(4, 3))
plt.imshow(u, extent=[0, 1, 1, 0], aspect='auto')
plt.xlabel('x')
plt.ylabel('t')
plt.title('Exact diffusion-sorption solution')
plt.colorbar()
plt.tight_layout()
plt.savefig(
    f'./results/diffusion_sorption/'
    f'forced_diffusion_sorption_exact_{model_tag}.pdf',
    bbox_inches='tight'
)

plt.figure(figsize=(4, 3))
plt.imshow(np.abs(pred - u), extent=[0, 1, 1, 0], aspect='auto')
plt.xlabel('x')
plt.ylabel('t')
plt.title('Absolute error')
plt.colorbar()
plt.tight_layout()
error_path = (
    f'./results/diffusion_sorption/'
    f'forced_diffusion_sorption_{model_tag}_{constraint_tag}_'
    f'{num_step}_{plot_step_size}_error.pdf'
)
plt.savefig(error_path, bbox_inches='tight')
