import torch
import torch.nn as nn
import os
import matplotlib.pyplot as plt
import random
import numpy as np
from itertools import chain
from torch.optim import LBFGS
from tqdm import tqdm
import argparse
import csv
import json
import torch.nn.functional as F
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

parser = argparse.ArgumentParser('Training Point Optimization')
parser.add_argument(
    '--model',
    type=str,
    required=True,
    choices=('QRes', 'KAN', 'PINNsFormer', 'PINNMamba'),
)
parser.add_argument('--device', type=str, default='cuda:0')
parser.add_argument('--force_amp', type=float, default=0.1)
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
parser.add_argument(
    '--constraint_hidden_dim',
    type=int,
    default=32
)
parser.add_argument(
    '--constraint_num_layers',
    type=int,
    default=3
)
parser.add_argument('--max_iter', type=int, default=1000)
parser.add_argument('--seq_weight', type=float, default=0.1)
parser.add_argument(
    '--enable_grad_diagnostics',
    action='store_true',
    help='Compute and save gradient cosine similarities.'
)
parser.add_argument(
    '--grad_diag_interval',
    type=int,
    default=20,
    help='Outer LBFGS iteration interval for gradient diagnostics.'
)
parser.add_argument(
    '--grad_diag_start',
    type=int,
    default=0,
    help='First outer LBFGS iteration used for gradient diagnostics.'
)
args = parser.parse_args()




FEASIBLE_ENVELOPE_CALIBRATION = 10.0

participation_tag = (
    f'participation{args.reference_participation:g}'
)
if not np.isfinite(args.reference_participation):
    raise ValueError(
        'reference_participation must be finite, '
        f'got {args.reference_participation}'
    )
device = args.device
force_amp = args.force_amp
model_tag = args.model + ('_HF' if args.use_hf_branch else '')


def is_sequence_model(model_name):
    return model_name in ('PINNsFormer', 'PINNMamba')


def is_mamba_model(model_name):
    return model_name == 'PINNMamba'


def to_tensor(array, requires_grad=True):
    return torch.tensor(array, dtype=torch.float32, requires_grad=requires_grad).to(device)

plot_step_size = sequence_step_size if is_sequence_model(args.model) else step_size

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


def init_weights(m):
    if isinstance(m, nn.Linear):
        torch.nn.init.xavier_uniform_(m.weight)
        if m.bias is not None:
            m.bias.data.fill_(0.01)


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


def initial_condition_g(x):
    return torch.sin(pi * x) + 0.5 * torch.sin(3.0 * pi * x)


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
        initial_condition_g(x)
        + feasible_envelope
        * (
            args.reference_participation
            + raw
        )
    )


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
    base_model = get_model(args).Model(
        in_dim=2,
        hidden_dim=256,
        out_dim=1,
        num_layer=4
    ).to(device)
    base_model.apply(init_weights)
elif is_sequence_model(args.model):
    base_model = get_model(args).Model(
        in_dim=2,
        hidden_dim=32,
        out_dim=1,
        num_layer=1
    ).to(device)
    if not is_mamba_model(args.model):
        base_model.apply(init_weights)
else:
    base_model = get_model(args).Model(
        in_dim=2,
        hidden_dim=512,
        out_dim=1,
        num_layer=4
    ).to(device)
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

if is_mamba_model(args.model):
    model.apply(init_weights)

constraint_net = None
optim_params = model.parameters()
if args.use_learnable_hard:
    constraint_net = ConstraintEnvelopeNet(
        hidden_dim=args.constraint_hidden_dim,
        num_layers=args.constraint_num_layers
    ).to(device)
    optim_params = chain(model.parameters(), constraint_net.parameters())
else:
    constraint_net = None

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

loss_track = []
grad_cos_records = []
diverged = False
diverged_step = None
pi = torch.tensor(np.pi, dtype=torch.float32, requires_grad=False).to(device)


def forcing_term(x):
    return 16.0 * force_amp * pi ** 2 * torch.sin(2.0 * pi * x)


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
    if is_mamba_model(args.model):
        loss_ic_1 = torch.mean((pred_left[:, 0:1, :] - initial_condition_g(x_left[:, 0:1, :])) ** 2)
        loss_ic_2 = (
            torch.mean(ui_t[:, 0:1, :] ** 2)
            if args.use_learnable_hard
            else torch.mean(ui_t ** 2)
        )
        ut0 = ui_t[:, 0:1, :]
        hard_ic_max = (pred_left[:, 0:1, :] - initial_condition_g(x_left[:, 0:1, :])).abs().max()
    elif pred_left.dim() == 3:
        loss_ic_1 = torch.mean((pred_left[:, 0:1, :] - initial_condition_g(x_left[:, 0:1, :])) ** 2)
        loss_ic_2 = torch.mean(ui_t[:, 0:1, :] ** 2)
        ut0 = ui_t[:, 0:1, :]
        hard_ic_max = (pred_left[:, 0:1, :] - initial_condition_g(x_left[:, 0:1, :])).abs().max()
    else:
        loss_ic_1 = torch.mean((pred_left - initial_condition_g(x_left)) ** 2)
        loss_ic_2 = torch.mean(ui_t ** 2)
        ut0 = ui_t
        hard_ic_max = (pred_left - initial_condition_g(x_left)).abs().max()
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
        'loss_ic_1_monitor': loss_ic_1.detach().item(),
        'loss_ic_2_monitor': loss_ic_2.detach().item(),
        'loss_bc_monitor': loss_bc.detach().item(),
        'hard_ic_max': hard_ic_max.detach().item(),
        'hard_ut0_max': hard_ut0_max.detach().item(),
        'hard_bc_max': hard_bc_max.detach().item(),
        'feasible_envelope_abs_mean': feasible_envelope_abs_mean.detach().item(),
        'feasible_envelope_abs_max': feasible_envelope_abs_max.detach().item(),
    }


def get_trainable_params():
    params = [
        p for p in model.parameters()
        if p.requires_grad
    ]
    if constraint_net is not None:
        params.extend(
            p for p in constraint_net.parameters()
            if p.requires_grad
        )
    return params


def compute_gradient_objectives():
    pred_res, _, residual = compute_pde_terms(
        x_res,
        t_res,
        create_graph=True
    )
    objectives = {
        'RES': torch.mean(residual ** 2)
    }

    if is_mamba_model(args.model):
        loss_seq = torch.mean(
            (
                pred_res[101:10201, 0:num_step - seq_diff, :]
                - pred_res[0:10100, seq_diff:num_step, :]
            ) ** 2
        )
        objectives['SEQ'] = (
            args.seq_weight / num_step
        ) * loss_seq

    if not args.use_learnable_hard:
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

        loss_bc = (
            torch.mean(pred_upper ** 2)
            + torch.mean(pred_lower ** 2)
        )
        if is_mamba_model(args.model):
            loss_ic_1 = torch.mean(
                (
                    pred_left[:, 0:1, :]
                    - initial_condition_g(x_left[:, 0:1, :])
                ) ** 2
            )
            loss_ic_2 = torch.mean(ui_t ** 2)
        elif is_sequence_model(args.model):
            loss_ic_1 = torch.mean(
                (
                    pred_left[:, 0:1, :]
                    - initial_condition_g(x_left[:, 0:1, :])
                ) ** 2
            )
            loss_ic_2 = torch.mean(ui_t[:, 0:1, :] ** 2)
        else:
            loss_ic_1 = torch.mean(
                (pred_left - initial_condition_g(x_left)) ** 2
            )
            loss_ic_2 = torch.mean(ui_t ** 2)

        objectives['IC'] = loss_ic_1 + loss_ic_2
        objectives['BC'] = 10.0 * loss_bc

    return objectives


def flatten_objective_gradient(loss, params, retain_graph=True):
    grads = torch.autograd.grad(
        loss,
        params,
        retain_graph=retain_graph,
        create_graph=False,
        allow_unused=True
    )
    flat_parts = []
    for param, grad in zip(params, grads):
        if grad is None:
            flat_parts.append(torch.zeros_like(param).reshape(-1))
        else:
            flat_parts.append(grad.detach().reshape(-1))
    return torch.cat(flat_parts, dim=0)


def safe_gradient_cosine(g_a, g_b):
    norm_a = torch.linalg.vector_norm(g_a)
    norm_b = torch.linalg.vector_norm(g_b)
    norm_a_value = norm_a.item()
    norm_b_value = norm_b.item()
    if norm_a_value < 1e-12 or norm_b_value < 1e-12:
        return float('nan'), norm_a_value, norm_b_value
    cosine = F.cosine_similarity(
        g_a,
        g_b,
        dim=0,
        eps=1e-12
    ).item()
    return cosine, norm_a_value, norm_b_value


def compute_gradient_diagnostics(step):
    optim.zero_grad(set_to_none=True)
    params = get_trainable_params()
    objectives = compute_gradient_objectives()
    objective_names = list(objectives.keys())
    flat_grads = {}

    for index, name in enumerate(objective_names):
        flat_grads[name] = flatten_objective_gradient(
            objectives[name],
            params,
            retain_graph=index < len(objective_names) - 1
        )

    if args.use_learnable_hard:
        pair_names = [('RES', 'SEQ')]
    else:
        pair_names = [
            ('RES', 'IC'),
            ('RES', 'BC'),
            ('RES', 'SEQ'),
            ('IC', 'BC'),
            ('IC', 'SEQ'),
            ('BC', 'SEQ'),
        ]

    records = []
    for loss_a, loss_b in pair_names:
        if loss_a not in flat_grads or loss_b not in flat_grads:
            continue
        cosine, norm_a, norm_b = safe_gradient_cosine(
            flat_grads[loss_a],
            flat_grads[loss_b]
        )
        if not np.isfinite(cosine):
            print(
                f'[GradDiag Warning] step={step}, '
                f'pair={loss_a}-{loss_b}, '
                f'norm_a={norm_a:.6e}, norm_b={norm_b:.6e}'
            )
        records.append({
            'step': step,
            'pair': f'{loss_a}-{loss_b}',
            'loss_a': loss_a,
            'loss_b': loss_b,
            'cosine': cosine,
            'grad_norm_a': norm_a,
            'grad_norm_b': norm_b,
            'model': args.model,
            'force_amp': force_amp,
            'use_hf_branch': int(args.use_hf_branch),
            'use_learnable_hard': int(args.use_learnable_hard),
            'reference_participation': (
                args.reference_participation
                if args.use_learnable_hard else ''
            ),
            'seq_weight': args.seq_weight,
        })

    del objectives
    del flat_grads
    optim.zero_grad(set_to_none=True)
    return records


def find_non_finite_parameters():
    names = []
    for name, param in model.named_parameters():
        if not torch.isfinite(param).all():
            names.append(name)
    if constraint_net is not None:
        for name, param in constraint_net.named_parameters():
            if not torch.isfinite(param).all():
                names.append(f'constraint_net.{name}')
    return names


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
        pred_upper = model_u(x_upper, t_upper, create_graph=False)
        pred_lower = model_u(x_lower, t_lower, create_graph=False)

        ui_t = torch.autograd.grad(
            pred_left,
            t_left,
            grad_outputs=torch.ones_like(pred_left),
            retain_graph=False,
            create_graph=False
        )[0]

        if pred_left.dim() == 3:
            ut0 = ui_t[:, 0:1, :]
            hard_ic_max = (
                pred_left[:, 0:1, :] - initial_condition_g(x_left[:, 0:1, :])
            ).abs().max().detach().item()
        else:
            ut0 = ui_t
            hard_ic_max = (pred_left - initial_condition_g(x_left)).abs().max().detach().item()
        hard_ut0_max = ut0.abs().max().detach().item()
        hard_bc_max = torch.max(
            pred_upper.abs().max(),
            pred_lower.abs().max()
        ).detach().item()
    print(
        'Preflight | max|u(x,0)-g(x)|: {:.6e}, max|u_t(x,0)|: {:.6e}, max|u(0,t)|/|u(1,t)|: {:.6e}'.format(
            hard_ic_max,
            hard_ut0_max,
            hard_bc_max
        )
    )
    del pred_left, pred_upper, pred_lower, ui_t
    torch.cuda.empty_cache()


preflight_hard_constraints()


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
            if is_mamba_model(args.model):
                loss_ic_1 = torch.mean(
                    (
                        pred_left[:, 0:1, :]
                        - initial_condition_g(x_left[:, 0:1, :])
                    ) ** 2
                )
                loss_ic_2 = torch.mean(ui_t ** 2)
            elif is_sequence_model(args.model):
                loss_ic_1 = torch.mean(
                    (
                        pred_left[:, 0:1, :]
                        - initial_condition_g(x_left[:, 0:1, :])
                    ) ** 2
                )
                loss_ic_2 = torch.mean(ui_t[:, 0:1, :] ** 2)
            else:
                loss_ic_1 = torch.mean((pred_left - initial_condition_g(x_left)) ** 2)
                loss_ic_2 = torch.mean(ui_t ** 2)
            loss_ic = loss_ic_1 + loss_ic_2
            loss = loss_res + loss_ic + 10 * loss_bc

        if is_mamba_model(args.model):
            loss = loss + args.seq_weight / num_step * loss_seq

        optim.zero_grad()
        loss.backward()
        return loss

    optim.step(closure)

    should_run_grad_diag = (
        args.enable_grad_diagnostics
        and i >= args.grad_diag_start
        and (
            i == args.grad_diag_start
            or (i + 1) % args.grad_diag_interval == 0
        )
    )
    if should_run_grad_diag:
        with torch.enable_grad():
            new_records = compute_gradient_diagnostics(i + 1)
        grad_cos_records.extend(new_records)
        print(
            f'Gradient diagnostics collected '
            f'at outer step {i + 1}.'
        )
        del new_records
        torch.cuda.empty_cache()

    if i == 0 or (i + 1) % 20 == 0:
        with torch.enable_grad():
            metrics = compute_monitor_metrics()

        if args.use_learnable_hard:
            train_loss = metrics['loss_res']
        else:
            train_loss = metrics['loss_res'] + metrics['loss_ic'] + 10 * metrics['loss_bc_monitor']

        if is_mamba_model(args.model):
            if last_seq_loss[0] is None:
                raise RuntimeError(
                    'PINNMamba sequence loss was not computed inside the LBFGS closure.'
                )
            seq_term_value = args.seq_weight / num_step * last_seq_loss[0]
            train_loss += seq_term_value
        else:
            seq_term_value = 0.0

        finite_losses = all(
            np.isfinite(value)
            for value in (
                train_loss,
                metrics['loss_res'],
                metrics['loss_ic'],
                metrics['loss_bc_monitor'],
                seq_term_value,
            )
        )
        non_finite_parameters = find_non_finite_parameters()

        if not finite_losses or non_finite_parameters:
            diverged = True
            diverged_step = i + 1
            print(f"[DIVERGED] model={model_tag} step={diverged_step}")
            print(
                "loss={} loss_res={} loss_ic={} loss_bc={}".format(
                    train_loss,
                    metrics['loss_res'],
                    metrics['loss_ic'],
                    metrics['loss_bc_monitor']
                )
            )
            print(f"non_finite_parameters={non_finite_parameters}")
            del metrics
            torch.cuda.empty_cache()
            break

        loss_track.append([
            metrics['loss_res'],
            metrics['loss_ic'],
            metrics['loss_bc_monitor'],
            metrics['loss_ic_1_monitor'],
            metrics['loss_ic_2_monitor'],
            metrics['hard_ic_max'],
            metrics['hard_ut0_max'],
            metrics['hard_bc_max'],
            metrics['feasible_envelope_abs_mean'],
            metrics['feasible_envelope_abs_max'],
        ])

        print(
            'Step {:4d} | Loss Res: {:4f}, Loss_IC1: {:4f}, Loss_IC2: {:4f}, '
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
            print(
                '  Loss_Seq: {:.6e}, Weighted_Loss_Seq: {:.6e}, '
                'TotalTrain: {:.6e}'.format(
                    last_seq_loss[0],
                    seq_term_value,
                    train_loss,
                )
            )
        del metrics
        torch.cuda.empty_cache()

if not diverged and (len(loss_track) == 0 or (i + 1) % 20 != 0):
    with torch.enable_grad():
        metrics = compute_monitor_metrics()

    loss_track.append([
        metrics['loss_res'],
        metrics['loss_ic'],
        metrics['loss_bc_monitor'],
        metrics['loss_ic_1_monitor'],
        metrics['loss_ic_2_monitor'],
        metrics['hard_ic_max'],
        metrics['hard_ut0_max'],
        metrics['hard_bc_max'],
        metrics['feasible_envelope_abs_mean'],
        metrics['feasible_envelope_abs_max'],
    ])

    del metrics
    torch.cuda.empty_cache()

os.makedirs('./results/forced_wave/', exist_ok=True)
constraint_tag = (
    f'learnable_hard_{participation_tag}'
    if args.use_learnable_hard
    else 'soft'
)

grad_seq_tag = (
    f'_seq{args.seq_weight:g}'
    if is_mamba_model(args.model)
    else ''
)
grad_cos_path = (
    f'./results/forced_wave/'
    f'grad_cos_forced_wave_{model_tag}_amp_{force_amp}_'
    f'{constraint_tag}{grad_seq_tag}.csv'
)
if args.enable_grad_diagnostics and grad_cos_records:
    with open(
        grad_cos_path,
        'w',
        newline='',
        encoding='utf-8'
    ) as csv_file:
        fieldnames = [
            'step',
            'pair',
            'loss_a',
            'loss_b',
            'cosine',
            'grad_norm_a',
            'grad_norm_b',
            'model',
            'force_amp',
            'use_hf_branch',
            'use_learnable_hard',
            'reference_participation',
            'seq_weight',
        ]
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(grad_cos_records)
    print(f'Saved gradient diagnostics to: {grad_cos_path}')

status_path = (
    f'./results/forced_wave/'
    f'forced_wave_{model_tag}_amp_{force_amp}_'
    f'{constraint_tag}_status.txt'
)

with open(status_path, 'w', encoding='utf-8') as f:
    f.write(f"status: {'Diverged' if diverged else 'Converged'}\n")
    f.write(f'model: {args.model}\n')
    f.write(f'use_hf_branch: {args.use_hf_branch}\n')
    f.write(f'use_learnable_hard: {args.use_learnable_hard}\n')
    f.write(f'seq_weight: {args.seq_weight}\n')
    if args.use_learnable_hard:
        f.write(
            'reference_participation: '
            f'{args.reference_participation}\n'
        )
        f.write(
            'feasible_envelope_calibration: '
            f'{FEASIBLE_ENVELOPE_CALIBRATION}\n'
        )
        f.write(
            'constraint_hidden_dim: '
            f'{args.constraint_hidden_dim}\n'
        )
        f.write(
            'constraint_num_layers: '
            f'{args.constraint_num_layers}\n'
        )
    f.write(f'model_tag: {model_tag}\n')
    f.write(f'seed: {seed}\n')
    if diverged:
        f.write(f'diverged_step: {diverged_step}\n')
    f.write('optimizer: LBFGS\n')
    f.write('line_search: strong_wolfe\n')
    f.write('lbfgs_lr: default\n')
    f.write('loss_weights: residual=1, initial=1, boundary=10\n')
    f.write(
        'reason: {}\n'.format(
            'non-finite loss or model parameters'
            if diverged
            else 'all training steps remained finite'
        )
    )

if diverged:
    print(f'Training diverged at step {diverged_step}.')
    raise SystemExit(1)

print(
    'Loss Res: {:4f}, Loss_IC: {:4f}, Loss_BC: {:4f}'.format(
        loss_track[-1][0],
        loss_track[-1][1],
        loss_track[-1][2]
    )
)
print(
    'Final Monitor | '
    'Loss_IC1: {:4f}, '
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
if args.use_learnable_hard:
    final_train_loss = loss_track[-1][0]
else:
    final_train_loss = loss_track[-1][0] + loss_track[-1][1] + 10 * loss_track[-1][2]
if is_mamba_model(args.model):
    if last_seq_loss[0] is None:
        raise RuntimeError('Final PINNMamba sequence loss is unavailable.')
    final_seq_term = args.seq_weight / num_step * last_seq_loss[0]
    final_train_loss += final_seq_term
    print('Loss Seq: {:.6e}'.format(last_seq_loss[0]))
    print('Weighted Loss Seq: {:.6e}'.format(final_seq_term))
print('Train Loss: {:4f}'.format(final_train_loss))

seq_tag = (
    f'_seq{args.seq_weight:g}'
    if is_mamba_model(args.model)
    else ''
)

ckpt_path = (
    f'./results/forced_wave/'
    f'forced_wave_{model_tag}_amp_{force_amp}_'
    f'{constraint_tag}_{num_step}_{plot_step_size}'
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
            'use_hf_branch': args.use_hf_branch,
            'hf_mapping_size': args.hf_mapping_size,
            'hf_hidden_dim': args.hf_hidden_dim,
            'hf_gate_init': args.hf_gate_init,
            'args': vars(args),
        },
        ckpt_path
    )
else:
    torch.save(model.state_dict(), ckpt_path)

with open(
    ckpt_path + '.meta.json',
    'w',
    encoding='utf-8'
) as f:
    json.dump(
        {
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
            'force_amp': args.force_amp,
            'seq_weight': args.seq_weight,
        },
        f,
        indent=2
    )


res_test_vis, _, _, _, _ = get_data([0, 1], [0, 1], 101, 101)
if is_sequence_model(args.model):
    res_test_vis = make_time_sequence(res_test_vis, num_step=num_step, step=sequence_step_size)

res_test_vis = to_tensor(res_test_vis, requires_grad=False)
x_test, t_test = res_test_vis[:, ..., 0:1], res_test_vis[:, ..., 1:2]

if args.use_learnable_hard:
    with torch.enable_grad():
        pred_t = model_u(x_test, t_test, create_graph=False)
else:
    with torch.no_grad():
        pred_t = model_u(x_test, t_test, create_graph=False)

if pred_t.dim() == 3:
    pred_t = pred_t[:, 0, 0]
else:
    pred_t = pred_t[:, 0]

pred = pred_t.detach().cpu().numpy()
pred = np.asarray(pred, dtype="float64").reshape(101, 101)



res_test_exact, _, _, _, _ = get_data([0, 1], [0, 1], 101, 101)
res_test_exact = to_tensor(res_test_exact, requires_grad=False)
x_exact = res_test_exact[:, 0:1]
t_exact = res_test_exact[:, 1:2]

u_torch = (
    torch.sin(pi * x_exact) * torch.cos(2.0 * pi * t_exact)
    + 0.5 * torch.sin(3.0 * pi * x_exact) * torch.cos(6.0 * pi * t_exact)
    + force_amp
    * torch.sin(2.0 * pi * x_exact)
    * (1.0 - torch.cos(4.0 * pi * t_exact))
)

u = u_torch.detach().cpu().numpy()
u = np.asarray(u, dtype="float64").reshape(101, 101)

print("DEBUG pred:", type(pred), pred.dtype, pred.shape)
print("DEBUG exact:", type(u), u.dtype, u.shape)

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
    f'{constraint_tag}_{num_step}_{plot_step_size}_pred.pdf'
)
plt.savefig(
    pred_path,
    bbox_inches='tight'
)

plt.figure(figsize=(4, 3))
plt.imshow(u, extent=[0, 1, 1, 0], aspect='auto')
plt.xlabel('x')
plt.ylabel('t')
plt.title('Exact u(x,t)')
plt.colorbar()
plt.tight_layout()
exact_path = (
    f'./results/forced_wave/'
    f'forced_wave_exact_amp_{force_amp}.pdf'
)
plt.savefig(
    exact_path,
    bbox_inches='tight'
)

plt.figure(figsize=(4, 3))
plt.imshow(pred - u, extent=[0, 1, 1, 0], aspect='auto', cmap='coolwarm', vmin=-0.3, vmax=0.3)
plt.xlabel('x')
plt.ylabel('t')
plt.title('Error')
plt.colorbar()
plt.tight_layout()
error_path = (
    f'./results/forced_wave/'
    f'forced_wave_{model_tag}_amp_{force_amp}_'
    f'{constraint_tag}_{num_step}_{plot_step_size}_error.pdf'
)
plt.savefig(
    error_path,
    bbox_inches='tight'
)
