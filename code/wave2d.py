import os
import random
import argparse
import csv
import json
import time
from itertools import chain

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

from torch.optim import LBFGS
from tqdm import tqdm

from util import *
from model_dict import get_model
from models.hf_branch_wrapper import HFBranchWrapper


seed = 0
np.random.seed(seed)
random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)

eval_nx = 81
eval_ny = 81
eval_nt = 101







TRAIN_NX = int(os.environ.get('WAVE2D_TRAIN_NX', '11'))
TRAIN_NY = int(os.environ.get('WAVE2D_TRAIN_NY', '11'))
TRAIN_NT = int(os.environ.get('WAVE2D_TRAIN_NT', '51'))

if min(TRAIN_NX, TRAIN_NY, TRAIN_NT) < 2:
    raise ValueError('All training-grid dimensions must be at least 2')

NUM_STEP = 7
STEP_SIZE = 1e-2
TRAIN_TIME_SPACING = 1.0 / (TRAIN_NT - 1)

SEQ_DIFF = int(
    round(
        TRAIN_TIME_SPACING
        / STEP_SIZE
    )
)

CONSTRAINT_HIDDEN_DIM = 32
CONSTRAINT_NUM_LAYERS = 3


parser = argparse.ArgumentParser('Training Point Optimization')
parser.add_argument(
    '--model',
    type=str,
    required=True,
    choices=('QRes', 'KAN', 'PINNsFormer', 'PINNMamba'),
)
parser.add_argument('--max_iter', type=int, default=1000)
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
parser.add_argument('--seq_weight', type=float, default=0.1)
parser.add_argument('--time_horizon', type=float, default=1.0)
parser.add_argument('--domain_lx', type=float, default=1.0)
parser.add_argument('--domain_ly', type=float, default=1.0)
parser.add_argument('--wave_speed', type=float, default=1.0)
parser.add_argument('--high_wavenumber', type=int, default=3)
parser.add_argument(
    '--time_horizon_schedule',
    type=str,
    default=None,
    help='Optional comma-separated continuation schedule, e.g. 1,2,3,4,5.',
)
parser.add_argument(
    '--extra_eval_nt',
    type=int,
    default=None,
    help='Optional second evaluation time-grid size.',
)
parser.add_argument('--output_root', type=str, default='./results/wave2d')
parser.add_argument('--run_name', type=str, default=None)
args = parser.parse_args()
eval_batch_size = 4096
if not np.isfinite(args.reference_participation):
    raise ValueError(
        'reference_participation must be finite, '
        f'got {args.reference_participation}'
    )
if args.time_horizon <= 0 or args.domain_lx <= 0 or args.domain_ly <= 0:
    raise ValueError('time_horizon and domain lengths must be positive')
if args.wave_speed <= 0 or args.high_wavenumber < 1:
    raise ValueError('wave_speed must be positive and high_wavenumber >= 1')
if args.time_horizon_schedule:
    time_horizon_schedule = [
        float(value.strip())
        for value in args.time_horizon_schedule.split(',')
    ]
    if (
        any(value <= 0 for value in time_horizon_schedule)
        or time_horizon_schedule[-1] != args.time_horizon
    ):
        raise ValueError(
            'time_horizon_schedule must be positive and end at time_horizon'
        )
    if args.max_iter % len(time_horizon_schedule) != 0:
        raise ValueError('max_iter must be divisible by the number of stages')
else:
    time_horizon_schedule = [args.time_horizon]
if args.extra_eval_nt is not None and args.extra_eval_nt < 2:
    raise ValueError('extra_eval_nt must be at least 2')
device = args.device
model_tag = args.model + ('_HF' if args.use_hf_branch else '')
step_size = STEP_SIZE
num_step = NUM_STEP
seq_diff = SEQ_DIFF

train_nx = TRAIN_NX
train_ny = TRAIN_NY
train_nt = TRAIN_NT


def is_sequence_model(model_name):
    return model_name in ('PINNsFormer', 'PINNMamba')


def is_mamba_model(model_name):
    return model_name == 'PINNMamba'


if is_sequence_model(args.model):
    if not np.isclose(
        SEQ_DIFF * STEP_SIZE,
        TRAIN_TIME_SPACING,
        rtol=1e-6,
        atol=1e-9,
    ):
        raise ValueError(
            'Training time grid is not aligned with '
            f'STEP_SIZE: grid_spacing={TRAIN_TIME_SPACING}, '
            f'STEP_SIZE={STEP_SIZE}, SEQ_DIFF={SEQ_DIFF}'
        )

    if NUM_STEP <= SEQ_DIFF:
        raise ValueError(
            f'NUM_STEP={NUM_STEP} must be greater than '
            f'SEQ_DIFF={SEQ_DIFF}.'
        )


assert np.isclose(
    STEP_SIZE,
    1e-2
), 'The fixed sequence alignment requires STEP_SIZE=0.01.'


def build_residual_points(x_grid, y_grid, t_grid):
    t_mesh, x_mesh, y_mesh = np.meshgrid(t_grid, x_grid, y_grid, indexing='ij')
    return np.stack(
        [x_mesh.reshape(-1), y_mesh.reshape(-1), t_mesh.reshape(-1)],
        axis=-1,
    )


def build_boundary_points(x_grid, y_grid, t_grid, side):
    if side == 'left':
        t_mesh, y_mesh = np.meshgrid(t_grid, y_grid, indexing='ij')
        x_mesh = np.zeros_like(y_mesh)
    elif side == 'right':
        t_mesh, y_mesh = np.meshgrid(t_grid, y_grid, indexing='ij')
        x_mesh = np.ones_like(y_mesh)
    elif side == 'bottom':
        t_mesh, x_mesh = np.meshgrid(t_grid, x_grid, indexing='ij')
        y_mesh = np.zeros_like(x_mesh)
    elif side == 'top':
        t_mesh, x_mesh = np.meshgrid(t_grid, x_grid, indexing='ij')
        y_mesh = np.ones_like(x_mesh)
    else:
        raise ValueError(f'Unknown side: {side}')

    return np.stack(
        [x_mesh.reshape(-1), y_mesh.reshape(-1), t_mesh.reshape(-1)],
        axis=-1,
    )


def build_initial_plane(x_grid, y_grid):
    x_mesh, y_mesh = np.meshgrid(x_grid, y_grid, indexing='ij')
    t_mesh = np.zeros_like(x_mesh)
    return np.stack(
        [x_mesh.reshape(-1), y_mesh.reshape(-1), t_mesh.reshape(-1)],
        axis=-1,
    )


def initial_condition(x, y):
    return (
        torch.sin(pi * x)
        + 0.5 * torch.sin(float(args.high_wavenumber) * pi * x)
    ) * torch.sin(pi * y)


def u_ana(x, y, t):
    physical_t = args.time_horizon * t
    low_omega = (
        args.wave_speed
        * np.pi
        * np.sqrt(args.domain_lx ** -2 + args.domain_ly ** -2)
    )
    high_omega = (
        args.wave_speed
        * np.pi
        * np.sqrt(
            (args.high_wavenumber / args.domain_lx) ** 2
            + args.domain_ly ** -2
        )
    )
    return (
        np.sin(np.pi * x)
        * np.sin(np.pi * y)
        * np.cos(low_omega * physical_t)
        + 0.5
        * np.sin(args.high_wavenumber * np.pi * x)
        * np.sin(np.pi * y)
        * np.cos(high_omega * physical_t)
    )


def init_weights(m):
    if isinstance(m, nn.Linear):
        torch.nn.init.xavier_uniform_(m.weight)
        if m.bias is not None:
            m.bias.data.fill_(0.01)





FEASIBLE_ENVELOPE_CALIBRATION = 10.0


class ConstraintEnvelopeNet2D(nn.Module):
    """
    Learnable projected envelope q_psi(x,y,t).

    q(x,y,0)   = 0
    q_t(x,y,0) = 0
    q(0,y,t)   = 0
    q(1,y,t)   = 0
    q(x,0,t)   = 0
    q(x,1,t)   = 0
    """

    def __init__(
        self,
        hidden_dim=CONSTRAINT_HIDDEN_DIM,
        num_layers=CONSTRAINT_NUM_LAYERS
    ):
        super().__init__()

        layers = []
        in_dim = 3
        for _ in range(num_layers):
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(nn.Tanh())
            in_dim = hidden_dim
        layers.append(nn.Linear(in_dim, 1))

        self.net = nn.Sequential(*layers)
        self.apply(init_weights)

    def raw(self, x, y, t):
        inputs = torch.cat([x, y, t], dim=-1)
        return self.net(inputs)

    def project_initial_conditions(self, x, y, t, create_graph=True):
        s_current = self.raw(x, y, t)
        t_zero = torch.zeros_like(t, requires_grad=True)
        s_zero = self.raw(x, y, t_zero)
        s_t_zero = torch.autograd.grad(
            s_zero,
            t_zero,
            grad_outputs=torch.ones_like(s_zero),
            retain_graph=True,
            create_graph=create_graph,
            allow_unused=False,
        )[0]
        return s_current - s_zero - t * s_t_zero

    def project_x_boundaries(self, x, y, t, create_graph=True):
        w_current = self.project_initial_conditions(
            x,
            y,
            t,
            create_graph=create_graph,
        )
        x_zero = torch.zeros_like(x)
        x_one = torch.ones_like(x)
        w_left = self.project_initial_conditions(
            x_zero,
            y,
            t,
            create_graph=create_graph,
        )
        w_right = self.project_initial_conditions(
            x_one,
            y,
            t,
            create_graph=create_graph,
        )
        return w_current - (1.0 - x) * w_left - x * w_right

    def forward(self, x, y, t, create_graph=True):
        wx_current = self.project_x_boundaries(
            x,
            y,
            t,
            create_graph=create_graph,
        )
        y_zero = torch.zeros_like(y)
        y_one = torch.ones_like(y)
        wx_bottom = self.project_x_boundaries(
            x,
            y_zero,
            t,
            create_graph=create_graph,
        )
        wx_top = self.project_x_boundaries(
            x,
            y_one,
            t,
            create_graph=create_graph,
        )
        projected_envelope = (
            wx_current
            - (1.0 - y) * wx_bottom
            - y * wx_top
        )
        feasible_envelope = (
            FEASIBLE_ENVELOPE_CALIBRATION
            * projected_envelope
        )
        return feasible_envelope


x_grid = np.linspace(0.0, 1.0, train_nx)
y_grid = np.linspace(0.0, 1.0, train_ny)
t_grid = np.linspace(0.0, 1.0, train_nt)

res = build_residual_points(x_grid, y_grid, t_grid)
b_left = build_boundary_points(x_grid, y_grid, t_grid, 'left')
b_right = build_boundary_points(x_grid, y_grid, t_grid, 'right')
b_bottom = build_boundary_points(x_grid, y_grid, t_grid, 'bottom')
b_top = build_boundary_points(x_grid, y_grid, t_grid, 'top')
ic_plane = build_initial_plane(x_grid, y_grid)

if is_sequence_model(args.model):
    res = make_time_sequence(
        res,
        num_step=num_step,
        step=step_size
    )
    b_left = make_time_sequence(
        b_left,
        num_step=num_step,
        step=step_size
    )
    b_right = make_time_sequence(
        b_right,
        num_step=num_step,
        step=step_size
    )
    b_bottom = make_time_sequence(
        b_bottom,
        num_step=num_step,
        step=step_size
    )
    b_top = make_time_sequence(
        b_top,
        num_step=num_step,
        step=step_size
    )
    ic_plane = make_time_sequence(
        ic_plane,
        num_step=num_step,
        step=step_size
    )
res = torch.tensor(res, dtype=torch.float32, requires_grad=True).to(device)

if args.use_learnable_hard:
    b_left = None
    b_right = None
    b_bottom = None
    b_top = None
    ic_plane = None

    x_left = y_left = t_left = None
    x_right = y_right = t_right = None
    x_bottom = y_bottom = t_bottom = None
    x_top = y_top = t_top = None
    x_ic = y_ic = t_ic = None
else:
    b_left = torch.tensor(b_left, dtype=torch.float32, requires_grad=False).to(device)
    b_right = torch.tensor(b_right, dtype=torch.float32, requires_grad=False).to(device)
    b_bottom = torch.tensor(b_bottom, dtype=torch.float32, requires_grad=False).to(device)
    b_top = torch.tensor(b_top, dtype=torch.float32, requires_grad=False).to(device)
    ic_plane = torch.tensor(ic_plane, dtype=torch.float32, requires_grad=True).to(device)

    x_left, y_left, t_left = b_left[..., 0:1], b_left[..., 1:2], b_left[..., 2:3]
    x_right, y_right, t_right = b_right[..., 0:1], b_right[..., 1:2], b_right[..., 2:3]
    x_bottom, y_bottom, t_bottom = b_bottom[..., 0:1], b_bottom[..., 1:2], b_bottom[..., 2:3]
    x_top, y_top, t_top = b_top[..., 0:1], b_top[..., 1:2], b_top[..., 2:3]
    x_ic, y_ic, t_ic = ic_plane[..., 0:1], ic_plane[..., 1:2], ic_plane[..., 2:3]

x_res, y_res, t_res = res[..., 0:1], res[..., 1:2], res[..., 2:3]


if args.model == 'KAN':
    base_model = get_model(args).Model(
        width=[3, 5, 5, 1],
        grid=5,
        k=3,
        grid_eps=1.0,
        noise_scale_base=0.25,
        device=device
    ).to(device)
elif args.model == 'QRes':
    base_model = get_model(args).Model(
        in_dim=3,
        hidden_dim=256,
        out_dim=1,
        num_layer=4
    ).to(device)
    base_model.apply(init_weights)
elif args.model in (
    'PINNsFormer',
):
    base_model = get_model(args).Model(
        in_dim=3,
        hidden_dim=32,
        out_dim=1,
        num_layer=1
    ).to(device)

    base_model.apply(init_weights)
elif args.model == 'PINNMamba':
    base_model = get_model(args).Model(
        in_dim=3,
        hidden_dim=32,
        out_dim=1,
        num_layer=1
    ).to(device)
else:
    base_model = get_model(args).Model(
        in_dim=3,
        hidden_dim=512,
        out_dim=1,
        num_layer=4
    ).to(device)
    base_model.apply(init_weights)

if args.use_hf_branch:
    model = HFBranchWrapper(
        base_model=base_model,
        in_dim=3,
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
optim_params = list(model.parameters())

if args.use_learnable_hard:
    constraint_net = ConstraintEnvelopeNet2D(
        hidden_dim=CONSTRAINT_HIDDEN_DIM,
        num_layers=CONSTRAINT_NUM_LAYERS,
    ).to(device)
    optim_params = list(chain(model.parameters(), constraint_net.parameters()))

optim = LBFGS(optim_params, line_search_fn='strong_wolfe')

n_params = get_n_params(model)
if constraint_net is not None:
    n_params += get_n_params(constraint_net)

print(model)
if constraint_net is not None:
    print(constraint_net)
print(n_params)
print('Training grid:', TRAIN_NX, TRAIN_NY, TRAIN_NT)
print('num_step:', NUM_STEP)
print('step_size:', STEP_SIZE)
print('training_time_spacing:', TRAIN_TIME_SPACING)
print('seq_diff:', SEQ_DIFF)
print('Physical domain:', args.domain_lx, args.domain_ly)
print('Time horizon:', args.time_horizon)
print('Time horizon schedule:', time_horizon_schedule)
print('Wave speed:', args.wave_speed)
print('High wavenumber:', args.high_wavenumber)

if args.use_learnable_hard:
    print('reference_participation:', args.reference_participation)
    print(
        'feasible_envelope_calibration:',
        FEASIBLE_ENVELOPE_CALIBRATION
    )
    print('constraint_hidden_dim:', CONSTRAINT_HIDDEN_DIM)
    print('constraint_num_layers:', CONSTRAINT_NUM_LAYERS)

loss_track = []
pi = torch.tensor(np.pi, dtype=torch.float32, requires_grad=False).to(device)

if device.startswith('cuda'):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize(device)
training_start = time.perf_counter()


def model_raw(x, y, t):
    spatial = torch.cat((x, y), dim=-1)
    return model(spatial, t)


def compose_learnable_hard(
    x,
    y,
    raw,
    feasible_envelope
):
    """
    Construct the strictly feasible prediction:

        u(x,y,t)
        = g(x,y)
        + q_psi(x,y,t)
          * (alpha + N_theta(x,y,t))

    q_psi is the calibrated projected feasible envelope.
    alpha is the reference participation coefficient.
    """
    return (
        initial_condition(x, y)
        + feasible_envelope
        * (
            args.reference_participation
            + raw
        )
    )


def model_u(x, y, t, create_graph=True, return_envelope=False):
    raw = model_raw(x, y, t)

    if not args.use_learnable_hard:
        if return_envelope:
            return raw, None
        return raw

    feasible_envelope = constraint_net(
        x,
        y,
        t,
        create_graph=create_graph,
    )
    pred = compose_learnable_hard(x, y, raw, feasible_envelope)

    if return_envelope:
        return pred, feasible_envelope
    return pred


iterations_per_stage = args.max_iter // len(time_horizon_schedule)
active_time_horizon = time_horizon_schedule[0]

for i in tqdm(range(args.max_iter)):
    stage_index = min(i // iterations_per_stage, len(time_horizon_schedule) - 1)
    if i % iterations_per_stage == 0:
        active_time_horizon = time_horizon_schedule[stage_index]


        optim = LBFGS(optim_params, line_search_fn='strong_wolfe')
        print(
            f'Continuation stage {stage_index + 1}/'
            f'{len(time_horizon_schedule)}: T={active_time_horizon:g}'
        )
    last_loss_values = [None]
    last_seq_loss = [None]

    def closure():
        pred_res = model_u(x_res, y_res, t_res, create_graph=True)

        u_x = torch.autograd.grad(
            pred_res,
            x_res,
            grad_outputs=torch.ones_like(pred_res),
            retain_graph=True,
            create_graph=True
        )[0]
        u_xx = torch.autograd.grad(
            u_x,
            x_res,
            grad_outputs=torch.ones_like(u_x),
            retain_graph=True,
            create_graph=True
        )[0]
        u_y = torch.autograd.grad(
            pred_res,
            y_res,
            grad_outputs=torch.ones_like(pred_res),
            retain_graph=True,
            create_graph=True
        )[0]
        u_yy = torch.autograd.grad(
            u_y,
            y_res,
            grad_outputs=torch.ones_like(u_y),
            retain_graph=True,
            create_graph=True
        )[0]
        u_t = torch.autograd.grad(
            pred_res,
            t_res,
            grad_outputs=torch.ones_like(pred_res),
            retain_graph=True,
            create_graph=True
        )[0]
        u_tt = torch.autograd.grad(
            u_t,
            t_res,
            grad_outputs=torch.ones_like(u_t),
            retain_graph=True,
            create_graph=True
        )[0]

        if (
            active_time_horizon == 1.0
            and args.wave_speed == 1.0
            and args.domain_lx == 1.0
            and args.domain_ly == 1.0
        ):

            pde_residual = u_tt - u_xx - u_yy
        else:
            pde_residual = (
                u_tt / (active_time_horizon ** 2)
                - (args.wave_speed ** 2)
                * (
                    u_xx / (args.domain_lx ** 2)
                    + u_yy / (args.domain_ly ** 2)
                )
            )
        loss_res = torch.mean(pde_residual ** 2)

        if is_mamba_model(args.model):
            pred_grid = pred_res.view(
                TRAIN_NT,
                TRAIN_NX * TRAIN_NY,
                NUM_STEP,
                1
            )
            loss_seq = torch.mean(
                (
                    pred_grid[1:, :, 0:NUM_STEP - SEQ_DIFF, :]
                    - pred_grid[:-1, :, SEQ_DIFF:NUM_STEP, :]
                ) ** 2
            )
            last_seq_loss[0] = loss_seq.detach().item()

        if args.use_learnable_hard:
            loss_ic = torch.tensor(0.0, device=device)
            loss_bc = torch.tensor(0.0, device=device)
            loss = loss_res
        else:
            pred_left = model_u(x_left, y_left, t_left, create_graph=True)
            pred_right = model_u(x_right, y_right, t_right, create_graph=True)
            pred_bottom = model_u(x_bottom, y_bottom, t_bottom, create_graph=True)
            pred_top = model_u(x_top, y_top, t_top, create_graph=True)
            pred_ic = model_u(x_ic, y_ic, t_ic, create_graph=True)

            loss_bc = (
                torch.mean(pred_left ** 2)
                + torch.mean(pred_right ** 2)
                + torch.mean(pred_bottom ** 2)
                + torch.mean(pred_top ** 2)
            )

            ui_t = torch.autograd.grad(
                pred_ic,
                t_ic,
                grad_outputs=torch.ones_like(pred_ic),
                retain_graph=True,
                create_graph=True
            )[0]

            if args.model in (
                'PINNsFormer',
            ):

                loss_ic_1 = torch.mean(
                    (
                        pred_ic[:, 0:1, :]
                        - initial_condition(x_ic[:, 0:1, :], y_ic[:, 0:1, :])
                    ) ** 2
                )
                loss_ic_2 = torch.mean(ui_t[:, 0:1, :] ** 2)
            elif args.model == 'PINNMamba':

                loss_ic_1 = torch.mean(
                    (
                        pred_ic[:, 0:1, :]
                        - initial_condition(x_ic[:, 0:1, :], y_ic[:, 0:1, :])
                    ) ** 2
                )
                loss_ic_2 = torch.mean(ui_t ** 2)
            else:
                loss_ic_1 = torch.mean(
                    (
                        pred_ic
                        - initial_condition(x_ic, y_ic)
                    ) ** 2
                )
                loss_ic_2 = torch.mean(ui_t ** 2)
            loss_ic = loss_ic_1 + loss_ic_2

            loss = loss_res + loss_ic + 10 * loss_bc

        if is_mamba_model(args.model):
            loss = loss + args.seq_weight / NUM_STEP * loss_seq

        last_loss_values[0] = [
            loss_res.detach().item(),
            loss_ic.detach().item(),
            loss_bc.detach().item(),
        ]

        optim.zero_grad()
        loss.backward()
        return loss

    optim.step(closure)

    if last_loss_values[0] is not None:
        loss_track.append(last_loss_values[0])

    if (i + 1) % 20 == 0:
        print(
            'Step {:4d} | Loss Res: {:4f}, Loss_IC: {:4f}, Loss_BC: {:4f}'.format(
                i + 1,
                loss_track[-1][0],
                loss_track[-1][1],
                loss_track[-1][2],
            )
        )
        if is_mamba_model(args.model):
            print('  Loss_Seq: {:.6e}'.format(last_seq_loss[0]))

if device.startswith('cuda'):
    torch.cuda.synchronize(device)
training_seconds = time.perf_counter() - training_start
peak_memory_allocated = (
    torch.cuda.max_memory_allocated(device)
    if device.startswith('cuda')
    else 0
)
peak_memory_reserved = (
    torch.cuda.max_memory_reserved(device)
    if device.startswith('cuda')
    else 0
)

print(
    'Loss Res: {:4f}, Loss_IC: {:4f}, Loss_BC: {:4f}'.format(
        loss_track[-1][0],
        loss_track[-1][1],
        loss_track[-1][2],
    )
)
if args.use_learnable_hard:
    final_train_loss = loss_track[-1][0]
else:
    final_train_loss = (
        loss_track[-1][0]
        + loss_track[-1][1]
        + 10.0 * loss_track[-1][2]
    )
if is_mamba_model(args.model):
    final_train_loss += args.seq_weight / NUM_STEP * last_seq_loss[0]
    print('Loss Seq: {:.6e}'.format(last_seq_loss[0]))
print('Train Loss: {:4f}'.format(final_train_loss))

run_name = args.run_name
if run_name is None:
    variant_tag = 'sfml' if args.use_learnable_hard else 'base'
    run_name = (
        f'T{args.time_horizon:g}_k{args.high_wavenumber}_'
        f'L{args.domain_lx:g}x{args.domain_ly:g}_{variant_tag}'
    )
run_dir = os.path.join(args.output_root, run_name)
os.makedirs(run_dir, exist_ok=True)

constraint_tag = (
    f'learnable_hard_participation{args.reference_participation:g}'
    if args.use_learnable_hard
    else 'soft'
)
checkpoint_tag = f'{model_tag}_{constraint_tag}'
if is_mamba_model(args.model):
    checkpoint_tag += f'_seq{args.seq_weight:g}'
ckpt_path = os.path.join(run_dir, f'2dwave_{checkpoint_tag}_point.pt')

if args.use_learnable_hard:
    torch.save(
        {
            'model_state_dict': model.state_dict(),
            'constraint_net_state_dict': constraint_net.state_dict(),
            'reference_participation': args.reference_participation,
            'feasible_envelope_calibration': FEASIBLE_ENVELOPE_CALIBRATION,
            'constraint_hidden_dim': CONSTRAINT_HIDDEN_DIM,
            'constraint_num_layers': CONSTRAINT_NUM_LAYERS,
            'train_nx': TRAIN_NX,
            'train_ny': TRAIN_NY,
            'train_nt': TRAIN_NT,
            'num_step': NUM_STEP,
            'step_size': STEP_SIZE,
            'time_horizon': args.time_horizon,
            'time_horizon_schedule': time_horizon_schedule,
            'domain_lx': args.domain_lx,
            'domain_ly': args.domain_ly,
            'wave_speed': args.wave_speed,
            'high_wavenumber': args.high_wavenumber,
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

with open(ckpt_path + '.meta.json', 'w', encoding='utf-8') as f:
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
                CONSTRAINT_HIDDEN_DIM
                if args.use_learnable_hard
                else None
            ),
            'constraint_num_layers': (
                CONSTRAINT_NUM_LAYERS
                if args.use_learnable_hard
                else None
            ),
            'train_nx': TRAIN_NX,
            'train_ny': TRAIN_NY,
            'train_nt': TRAIN_NT,
            'num_step': NUM_STEP,
            'step_size': STEP_SIZE,
            'eval_nx': eval_nx,
            'eval_ny': eval_ny,
            'eval_nt': eval_nt,
            'seq_weight': args.seq_weight,
            'time_horizon': args.time_horizon,
            'time_horizon_schedule': time_horizon_schedule,
            'domain_lx': args.domain_lx,
            'domain_ly': args.domain_ly,
            'wave_speed': args.wave_speed,
            'high_wavenumber': args.high_wavenumber,
            'training_seconds': training_seconds,
            'peak_memory_allocated_bytes': peak_memory_allocated,
            'peak_memory_reserved_bytes': peak_memory_reserved,
        },
        f,
        indent=2
    )


if args.model == 'PINNMamba':
    model.eval()
    if constraint_net is not None:
        constraint_net.eval()


def predict_batched(x_flat, y_flat, t_flat):
    outputs = []
    total = x_flat.shape[0]

    for start in range(0, total, eval_batch_size):
        end = min(start + eval_batch_size, total)
        coords = np.stack(
            [
                x_flat[start:end],
                y_flat[start:end],
                t_flat[start:end],
            ],
            axis=-1,
        )

        if is_sequence_model(args.model):
            coords = make_time_sequence(
                coords,
                num_step=num_step,
                step=step_size
            )

        inputs = torch.tensor(coords, dtype=torch.float32, requires_grad=False).to(device)
        x = inputs[..., 0:1]
        y = inputs[..., 1:2]
        t = inputs[..., 2:3]

        if args.use_learnable_hard:
            with torch.enable_grad():
                pred = model_u(x, y, t, create_graph=False)
                if is_sequence_model(args.model):
                    pred = pred[:, 0:1]
                pred = pred.reshape(-1)
        else:
            with torch.no_grad():
                pred = model_u(x, y, t, create_graph=False)
                if is_sequence_model(args.model):
                    pred = pred[:, 0:1]
                pred = pred.reshape(-1)

        outputs.append(pred.cpu().detach().numpy())

    return np.concatenate(outputs, axis=0)


eval_x = np.linspace(0.0, 1.0, eval_nx)
eval_y = np.linspace(0.0, 1.0, eval_ny)
eval_t = np.linspace(0.0, 1.0, eval_nt)
x_mesh, y_mesh, t_mesh = np.meshgrid(eval_x, eval_y, eval_t, indexing='ij')

x_flat = x_mesh.reshape(-1)
y_flat = y_mesh.reshape(-1)
t_flat = t_mesh.reshape(-1)

pred_flat = predict_batched(x_flat, y_flat, t_flat)
pred = pred_flat.reshape(eval_nx, eval_ny, eval_nt)
u = u_ana(x_mesh, y_mesh, t_mesh)

rl1 = np.sum(np.abs(u.reshape(-1) - pred_flat)) / np.sum(np.abs(u.reshape(-1)))
rl2 = np.sqrt(np.sum((u.reshape(-1) - pred_flat) ** 2) / np.sum(u.reshape(-1) ** 2))

print('relative L1 error: {:4f}'.format(rl1))
print('relative L2 error: {:4f}'.format(rl2))

spatial_squared_error = np.sum((pred - u) ** 2, axis=(0, 1))
spatial_squared_truth = np.sum(u ** 2, axis=(0, 1))
error_vs_time = np.sqrt(
    spatial_squared_error / np.maximum(spatial_squared_truth, 1e-24)
)
physical_eval_t = args.time_horizon * eval_t
with open(os.path.join(run_dir, 'error_vs_time.csv'), 'w', newline='', encoding='utf-8') as f:
    writer = csv.writer(f)
    writer.writerow(('physical_time', 'relative_l2'))
    writer.writerows(zip(physical_eval_t, error_vs_time))

plt.figure(figsize=(4.5, 3.2))
plt.plot(physical_eval_t, error_vs_time, linewidth=1.5)
plt.xlabel('Time')
plt.ylabel('Relative L2 error')
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(run_dir, 'error_vs_time.pdf'), bbox_inches='tight')
plt.close()

metrics = {
    'relative_l1': float(rl1),
    'relative_l2': float(rl2),
    'training_seconds': training_seconds,
    'peak_memory_allocated_bytes': peak_memory_allocated,
    'peak_memory_reserved_bytes': peak_memory_reserved,
    'train_grid': [TRAIN_NX, TRAIN_NY, TRAIN_NT],
    'eval_grid': [eval_nx, eval_ny, eval_nt],
    'time_horizon': args.time_horizon,
    'domain_lengths': [args.domain_lx, args.domain_ly],
    'wave_speed': args.wave_speed,
    'high_wavenumber': args.high_wavenumber,
    'variant': 'sfml' if args.use_learnable_hard else 'base',
}
with open(os.path.join(run_dir, 'metrics.json'), 'w', encoding='utf-8') as f:
    json.dump(metrics, f, indent=2)

if args.extra_eval_nt is not None and args.extra_eval_nt != eval_nt:
    extra_t = np.linspace(0.0, 1.0, args.extra_eval_nt)
    extra_x_mesh, extra_y_mesh, extra_t_mesh = np.meshgrid(
        eval_x,
        eval_y,
        extra_t,
        indexing='ij',
    )
    extra_pred_flat = predict_batched(
        extra_x_mesh.reshape(-1),
        extra_y_mesh.reshape(-1),
        extra_t_mesh.reshape(-1),
    )
    extra_truth = u_ana(extra_x_mesh, extra_y_mesh, extra_t_mesh)
    extra_pred = extra_pred_flat.reshape(eval_nx, eval_ny, args.extra_eval_nt)
    extra_l1 = np.sum(np.abs(extra_truth.reshape(-1) - extra_pred_flat)) / np.sum(
        np.abs(extra_truth.reshape(-1))
    )
    extra_l2 = np.sqrt(
        np.sum((extra_truth.reshape(-1) - extra_pred_flat) ** 2)
        / np.sum(extra_truth.reshape(-1) ** 2)
    )
    extra_squared_error = np.sum(
        (extra_pred - extra_truth) ** 2,
        axis=(0, 1),
    )
    extra_squared_truth = np.sum(extra_truth ** 2, axis=(0, 1))
    extra_error_vs_time = np.sqrt(
        extra_squared_error / np.maximum(extra_squared_truth, 1e-24)
    )
    extra_physical_t = args.time_horizon * extra_t
    extra_tag = f'{eval_nx}x{eval_ny}x{args.extra_eval_nt}'
    with open(
        os.path.join(run_dir, f'error_vs_time_{extra_tag}.csv'),
        'w',
        newline='',
        encoding='utf-8',
    ) as f:
        writer = csv.writer(f)
        writer.writerow(('physical_time', 'relative_l2'))
        writer.writerows(zip(extra_physical_t, extra_error_vs_time))
    plt.figure(figsize=(4.5, 3.2))
    plt.plot(extra_physical_t, extra_error_vs_time, linewidth=1.5)
    plt.xlabel('Time')
    plt.ylabel('Relative L2 error')
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(
        os.path.join(run_dir, f'error_vs_time_{extra_tag}.pdf'),
        bbox_inches='tight',
    )
    plt.close()
    with open(
        os.path.join(run_dir, f'metrics_eval_{extra_tag}.json'),
        'w',
        encoding='utf-8',
    ) as f:
        json.dump(
            {
                'relative_l1': float(extra_l1),
                'relative_l2': float(extra_l2),
                'eval_grid': [eval_nx, eval_ny, args.extra_eval_nt],
            },
            f,
            indent=2,
        )

t_idx = eval_nt // 2
t_val = physical_eval_t[t_idx]
pred_slice = pred[:, :, t_idx]
u_slice = u[:, :, t_idx]
err_slice = pred_slice - u_slice

plt.figure(figsize=(4, 3))
plt.imshow(
    pred_slice.T,
    extent=[0, args.domain_lx, 0, args.domain_ly],
    origin='lower',
    aspect='auto'
)
plt.xlabel('x')
plt.ylabel('y')
plt.title(f'Predicted u(x,y,t={t_val:.2f})')
plt.colorbar()
plt.tight_layout()
plt.savefig(
    os.path.join(run_dir, f'2dwave_{checkpoint_tag}_{NUM_STEP}_{STEP_SIZE}_pred.pdf'),
    bbox_inches='tight'
)
plt.close()

plt.figure(figsize=(4, 3))
plt.imshow(
    u_slice.T,
    extent=[0, args.domain_lx, 0, args.domain_ly],
    origin='lower',
    aspect='auto'
)
plt.xlabel('x')
plt.ylabel('y')
plt.title(f'Exact u(x,y,t={t_val:.2f})')
plt.colorbar()
plt.tight_layout()
plt.savefig(
    os.path.join(run_dir, f'2dwave_exact_{model_tag}.pdf'),
    bbox_inches='tight'
)
plt.close()

plt.figure(figsize=(4, 3))
plt.imshow(
    err_slice.T,
    extent=[0, args.domain_lx, 0, args.domain_ly],
    origin='lower',
    aspect='auto',
    cmap='coolwarm'
)
plt.xlabel('x')
plt.ylabel('y')
plt.title(f'Error (t={t_val:.2f})')
plt.colorbar()
plt.tight_layout()
plt.savefig(
    os.path.join(run_dir, f'2dwave_{checkpoint_tag}_{NUM_STEP}_{STEP_SIZE}_error.pdf'),
    bbox_inches='tight'
)
plt.close()
