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
from model_dict1 import get_model
from models1.ifef_feature_wrapper import IFeFFeatureWrapper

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

parser = argparse.ArgumentParser('Training Point Optimization')
parser.add_argument(
    '--model',
    type=str,
    required=True,
    choices=('QRes', 'KAN', 'PINNsFormer', 'PINNMamba'),
)
parser.add_argument('--device', type=str, default='cuda:0')
parser.add_argument('--force_amp', type=float, default=0.1)
parser.add_argument('--use_ifef_fe', action='store_true')
parser.add_argument(
    '--ifef_num_features',
    type=int,
    choices=(64, 128, 256, 512),
    default=64,
)
parser.add_argument(
    '--ifef_sigma',
    type=float,
    choices=(0.5, 1.0, 2.0, 4.0),
    default=1.0,
)
parser.add_argument('--ifef_seed', type=int, default=0)
parser.add_argument(
    '--ifef_use_gate',
    action='store_true',
    help=(
        'Apply a learnable sigmoid gate to the '
        'IFeF residual correction.'
    )
)
parser.add_argument(
    '--ifef_gate_init',
    type=float,
    default=-2.0,
    help='Initial logit of the IFeF residual gate.'
)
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
if args.ifef_use_gate and not args.use_ifef_fe:
    raise ValueError(
        '--ifef_use_gate requires --use_ifef_fe.'
    )
participation_tag = (
    f'participation{args.reference_participation:g}'
)
device = args.device
force_amp = args.force_amp
if args.use_ifef_fe:
    if args.ifef_use_gate:
        model_tag = args.model + '_IFeF_FE_Gated'
    else:
        model_tag = args.model + '_IFeF_FE'
else:
    model_tag = args.model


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
        depth = max(num_layers, 1)
        for _ in range(depth):
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(nn.Tanh())
            in_dim = hidden_dim
        layers.append(nn.Linear(in_dim, 1))
        self.net = nn.Sequential(*layers)
        self.apply(init_weights)

    def raw_s(self, x, t):
        return self.net(torch.cat([x, t], dim=-1))

    def initial_projection(self, x, t, create_graph):
        s = self.raw_s(x, t)
        t0 = torch.zeros_like(t).requires_grad_(True)
        s0 = self.raw_s(x, t0)
        s_t0 = torch.autograd.grad(
            s0,
            t0,
            grad_outputs=torch.ones_like(s0),
            retain_graph=True,
            create_graph=create_graph
        )[0]
        return s - s0 - t * s_t0

    def forward(self, x, t, create_graph=True):
        w = self.initial_projection(
            x,
            t,
            create_graph=create_graph
        )

        x0 = torch.zeros_like(x)
        x1 = torch.ones_like(x)

        w0 = self.initial_projection(
            x0,
            t,
            create_graph=create_graph
        )

        w1 = self.initial_projection(
            x1,
            t,
            create_graph=create_graph
        )

        projected_envelope = (
            w
            - (1.0 - x) * w0
            - x * w1
        )

        feasible_envelope = (
            FEASIBLE_ENVELOPE_CALIBRATION
            * projected_envelope
        )

        return feasible_envelope


def g_fn(x):
    return torch.sin(pi * x) + 0.5 * torch.sin(3.0 * pi * x)


def forcing_term(x):
    return 16.0 * force_amp * pi ** 2 * torch.sin(2.0 * pi * x)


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
    u_t = torch.autograd.grad(
        pred,
        t,
        grad_outputs=torch.ones_like(pred),
        retain_graph=True,
        create_graph=True
    )[0]
    u_tt = torch.autograd.grad(
        u_t,
        t,
        grad_outputs=torch.ones_like(u_t),
        retain_graph=True,
        create_graph=True
    )[0]
    residual = u_tt - 4.0 * u_xx - forcing_term(x)
    return pred, u_t, residual


def compute_monitor_metrics():
    pred_res, _, residual = compute_pde_terms(x_res, t_res, create_graph=True)
    pred_left = model_u(x_left, t_left, create_graph=True)
    pred_upper = model_u(x_upper, t_upper, create_graph=True)
    pred_lower = model_u(x_lower, t_lower, create_graph=True)

    ui_t = torch.autograd.grad(
        pred_left,
        t_left,
        grad_outputs=torch.ones_like(pred_left),
        retain_graph=True,
        create_graph=True
    )[0]

    loss_res = torch.mean(residual ** 2)
    loss_bc = torch.mean(pred_upper ** 2) + torch.mean(pred_lower ** 2)
    if pred_left.dim() == 3:
        loss_ic_1 = torch.mean((pred_left[:, 0:1, :] - g_fn(x_left[:, 0:1, :])) ** 2)
        loss_ic_2 = torch.mean(ui_t[:, 0:1, :] ** 2)
        ut0 = ui_t[:, 0:1, :]
        hard_ic_max = (pred_left[:, 0:1, :] - g_fn(x_left[:, 0:1, :])).abs().max()
    else:
        loss_ic_1 = torch.mean((pred_left - g_fn(x_left)) ** 2)
        loss_ic_2 = torch.mean(ui_t ** 2)
        ut0 = ui_t
        hard_ic_max = (pred_left - g_fn(x_left)).abs().max()
    loss_ic = loss_ic_1 + loss_ic_2

    hard_ut0_max = ut0.abs().max()
    hard_bc_max = torch.max(pred_upper.abs().max(), pred_lower.abs().max())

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
        'loss_ic_1': loss_ic_1.detach().item(),
        'loss_ic_2': loss_ic_2.detach().item(),
        'loss_bc': loss_bc.detach().item(),
        'hard_ic_max': hard_ic_max.detach().item(),
        'hard_ut0_max': hard_ut0_max.detach().item(),
        'hard_bc_max': hard_bc_max.detach().item(),
        'feasible_envelope_abs_mean':
            feasible_envelope_abs_mean.detach().item(),
        'feasible_envelope_abs_max':
            feasible_envelope_abs_max.detach().item(),
    }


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

        ui_t = torch.autograd.grad(
            pred_left,
            t_left,
            grad_outputs=torch.ones_like(pred_left),
            retain_graph=False,
            create_graph=False
        )[0]

        if pred_left.dim() == 3:
            ut0 = ui_t[:, 0:1, :]
            hard_ic_max = (pred_left[:, 0:1, :] - g_fn(x_left[:, 0:1, :])).abs().max().detach().item()
        else:
            ut0 = ui_t
            hard_ic_max = (pred_left - g_fn(x_left)).abs().max().detach().item()
        hard_ut0_max = ut0.abs().max().detach().item()
        hard_bc_max = torch.max(pred_upper.abs().max(), pred_lower.abs().max()).detach().item()
    print(
        'Preflight | max|u(x,0)-g(x)|: {:.6e}, max|u_t(x,0)|: {:.6e}, max|u(0,t)|/|u(1,t)|: {:.6e}'.format(
            hard_ic_max,
            hard_ut0_max,
            hard_bc_max
        )
    )
    del pred_left, pred_upper, pred_lower, ui_t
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


    base_model.apply(init_weights)
else:
    base_model = get_model(args).Model(in_dim=2, hidden_dim=512, out_dim=1, num_layer=4).to(device)
    base_model.apply(init_weights)

if args.use_ifef_fe:
    with torch.random.fork_rng(devices=[]):
        model = IFeFFeatureWrapper(
            base_model=base_model,
            feature_dim=base_model.feature_dim,
            num_features=args.ifef_num_features,
            sigma=args.ifef_sigma,
            rff_seed=args.ifef_seed,
            out_dim=1,
            use_gate=args.ifef_use_gate,
            gate_init=args.ifef_gate_init,
        )
    model = model.to(device)
else:
    model = base_model

if args.use_ifef_fe:
    with torch.no_grad():
        sample_count = min(8, x_res.shape[0])
        initial_difference = (
            model(x_res[:sample_count], t_res[:sample_count])
            - base_model(x_res[:sample_count], t_res[:sample_count])
        ).abs().max().item()
    print(
        'IFeF initial max |wrapped-base|:',
        f'{initial_difference:.6e}'
    )
    assert initial_difference < 1e-7, (
        'Zero-initialized IFeF coefficient head must preserve the '
        f'backbone output; got max difference {initial_difference}.'
    )
    if args.ifef_use_gate:
        expected_gate = torch.sigmoid(
            torch.tensor(args.ifef_gate_init)
        ).item()
        actual_gate = model.gate_value().detach().item()
        assert abs(expected_gate - actual_gate) < 1e-7, (
            'IFeF gate initialization mismatch: '
            f'expected {expected_gate}, got {actual_gate}.'
        )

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
if args.use_ifef_fe:
    print('IFeF-style latent RFF residual adaptation')
    print('IFeF feature dimension:', model.feature_dim)
    print('IFeF number of random projections K:', model.num_features)
    print('IFeF expanded dimension 2K:', 2 * model.num_features)
    print('IFeF sigma:', model.sigma)
    print('IFeF seed:', model.rff_seed)
    print('IFeF gated residual:', model.use_gate)
    if model.use_gate:
        print('IFeF gate init logit:', model.gate_init)
        print(
            'IFeF initial sigmoid gate:',
            model.gate_value().detach().item()
        )
    print(
        'IFeF trainable coefficient parameters:',
        sum(p.numel() for p in model.coefficient_head.parameters()
            if p.requires_grad)
    )
    print('IFeF fixed RFF buffer elements:', model.W.numel())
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

preflight_hard_constraints()

loss_track = []

for i in tqdm(range(args.max_iter)):
    last_seq_loss = [None]

    def closure():
        pred_res, _, residual = compute_pde_terms(x_res, t_res, create_graph=True)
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

            ui_t = torch.autograd.grad(
                pred_left,
                t_left,
                grad_outputs=torch.ones_like(pred_left),
                retain_graph=True,
                create_graph=True
            )[0]
            loss_bc = torch.mean(pred_upper ** 2) + torch.mean(pred_lower ** 2)
            if args.model in (
                'PINNsFormer',
            ):

                loss_ic_1 = torch.mean((pred_left[:, 0:1, :] - g_fn(x_left[:, 0:1, :])) ** 2)
                loss_ic_2 = torch.mean(ui_t[:, 0:1, :] ** 2)
            elif args.model == 'PINNMamba':

                loss_ic_1 = torch.mean((pred_left[:, 0:1, :] - g_fn(x_left[:, 0:1, :])) ** 2)
                loss_ic_2 = torch.mean(ui_t ** 2)
            else:
                loss_ic_1 = torch.mean((pred_left - g_fn(x_left)) ** 2)
                loss_ic_2 = torch.mean(ui_t ** 2)
            loss_ic = loss_ic_1 + loss_ic_2
            loss = loss_res + loss_ic + 10 * loss_bc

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
            metrics['loss_ic_1'],
            metrics['loss_ic_2'],
            metrics['hard_ic_max'],
            metrics['hard_ut0_max'],
            metrics['hard_bc_max'],
            metrics['feasible_envelope_abs_mean'],
            metrics['feasible_envelope_abs_max'],
        ])

        print(
            'Step {:4d} | Loss Res: {:4f}, '
            'Loss_IC1: {:4f}, Loss_IC2: {:4f}, '
            'Loss_BC: {:4f}, '
            'hard_ic_max: {:.4e}, '
            'hard_ut0_max: {:.4e}, '
            'hard_bc_max: {:.4e}, '
            'feasible_env_mean: {:.4e}, '
            'feasible_env_max: {:.4e}'.format(
                i + 1,
                loss_track[-1][0],
                loss_track[-1][3],
                loss_track[-1][4],
                loss_track[-1][2],
                loss_track[-1][5],
                loss_track[-1][6],
                loss_track[-1][7],
                loss_track[-1][8],
                loss_track[-1][9],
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
        metrics['loss_ic_1'],
        metrics['loss_ic_2'],
        metrics['hard_ic_max'],
        metrics['hard_ut0_max'],
        metrics['hard_bc_max'],
        metrics['feasible_envelope_abs_mean'],
        metrics['feasible_envelope_abs_max'],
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
    'Final Monitor | Loss_IC1: {:4f}, '
    'Loss_IC2: {:4f}, '
    'hard_ic_max: {:.4e}, '
    'hard_ut0_max: {:.4e}, '
    'hard_bc_max: {:.4e}, '
    'feasible_env_mean: {:.4e}, '
    'feasible_env_max: {:.4e}'.format(
        loss_track[-1][3],
        loss_track[-1][4],
        loss_track[-1][5],
        loss_track[-1][6],
        loss_track[-1][7],
        loss_track[-1][8],
        loss_track[-1][9],
    )
)
if is_mamba_model(args.model):
    train_loss += args.seq_weight / num_step * last_seq_loss[0]
    print('Loss Seq: {:.6e}'.format(last_seq_loss[0]))
print('Train Loss: {:4f}'.format(train_loss))
if args.use_ifef_fe and args.ifef_use_gate:
    print(
        'Final IFeF gate logit:',
        model.gate_logit.detach().item()
    )
    print(
        'Final IFeF sigmoid gate:',
        model.gate_value().detach().item()
    )

if not os.path.exists('./results/forced_wave/'):
    os.makedirs('./results/forced_wave/')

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
    f'./results/forced_wave/'
    f'forced_wave_{model_tag}_amp_{force_amp}_'
    f'{constraint_tag}_'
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
            'force_amp': args.force_amp,
            'ifef_use_gate': (
                args.ifef_use_gate
                if args.use_ifef_fe
                else None
            ),
            'ifef_gate_init': (
                args.ifef_gate_init
                if args.use_ifef_fe and args.ifef_use_gate
                else None
            ),
            'ifef_final_gate_logit': (
                model.gate_logit.detach().item()
                if args.use_ifef_fe and args.ifef_use_gate
                else None
            ),
            'ifef_final_gate_value': (
                model.gate_value().detach().item()
                if args.use_ifef_fe and args.ifef_use_gate
                else None
            ),
            'args': vars(args),
        },
        ckpt_path
    )
else:
    torch.save(model.state_dict(), ckpt_path)

with open(ckpt_path + '.meta.json', 'w', encoding='utf-8') as f:
    json.dump({
        'model': args.model,
        'use_ifef_fe': args.use_ifef_fe,
        'ifef_component': (
            'IFeF-style latent RFF residual adaptation'
            if args.use_ifef_fe else None
        ),
        'ifef_num_features': (
            args.ifef_num_features if args.use_ifef_fe else None
        ),
        'ifef_sigma': (
            args.ifef_sigma if args.use_ifef_fe else None
        ),
        'ifef_seed': (
            args.ifef_seed if args.use_ifef_fe else None
        ),
        'ifef_use_gate': (
            args.ifef_use_gate
            if args.use_ifef_fe
            else None
        ),
        'ifef_gate_init': (
            args.ifef_gate_init
            if args.use_ifef_fe and args.ifef_use_gate
            else None
        ),
        'ifef_final_gate_logit': (
            model.gate_logit.detach().item()
            if args.use_ifef_fe and args.ifef_use_gate
            else None
        ),
        'ifef_final_gate_value': (
            model.gate_value().detach().item()
            if args.use_ifef_fe and args.ifef_use_gate
            else None
        ),
        'force_amp': args.force_amp,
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
        np.sin(np.pi * x) * np.cos(2 * np.pi * t)
        + 0.5 * np.sin(3 * np.pi * x) * np.cos(6 * np.pi * t)
        + force_amp
        * np.sin(2.0 * np.pi * x)
        * (1.0 - np.cos(4.0 * np.pi * t))
    )


res_test, _, _, _, _ = get_data([0, 1], [0, 1], 101, 101)
res_test = np.asarray(res_test, dtype=np.float64)

u = u_ana(res_test[:, 0], res_test[:, 1]).reshape(101, 101)
u = np.asarray(u, dtype=np.float64)

rl1 = np.sum(np.abs(u - pred)) / np.sum(np.abs(u))
rl2 = np.sqrt(np.sum((u - pred) ** 2) / np.sum(u ** 2))

print('relative L1 error: {:4f}'.format(rl1))
print('relative L2 error: {:4f}'.format(rl2))

plt.figure(figsize=(4, 3))
plt.imshow(pred, extent=[0, 1, 1, 0], aspect='auto')
plt.xlabel('x')
plt.ylabel('t')
plt.title('Predicted u(x,t)')
plt.colorbar()
plt.tight_layout()
pred_path = (
    f'./results/forced_wave/'
    f'forced_wave_{model_tag}_amp_{force_amp}_'
    f'{constraint_tag}_'
    f'{num_step}_{plot_step_size}_pred.pdf'
)
plt.savefig(pred_path, bbox_inches='tight')

plt.figure(figsize=(4, 3))
plt.imshow(u, extent=[0, 1, 1, 0], aspect='auto')
plt.xlabel('x')
plt.ylabel('t')
plt.title('Exact u(x,t)')
plt.colorbar()
plt.tight_layout()
plt.savefig(
    f'./results/forced_wave/forced_wave_exact_amp_{force_amp}.pdf',
    bbox_inches='tight'
)

plt.figure(figsize=(4, 3))
plt.imshow(pred - u, extent=[0, 1, 1, 0], aspect='auto', cmap='coolwarm', vmin=-0.3, vmax=0.3)
plt.xlabel('x')
plt.ylabel('t')
plt.title('Absolute Error')
plt.colorbar()
plt.tight_layout()
error_path = (
    f'./results/forced_wave/'
    f'forced_wave_{model_tag}_amp_{force_amp}_'
    f'{constraint_tag}_'
    f'{num_step}_{plot_step_size}_error.pdf'
)
plt.savefig(error_path, bbox_inches='tight')
