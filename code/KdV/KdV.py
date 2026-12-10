import argparse
import json
import os
import random
import sys
from itertools import chain

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from scipy.io import loadmat
from torch.optim import LBFGS
from tqdm import tqdm

curr_dir = os.path.dirname(os.path.abspath(__file__))
project_dir = os.path.dirname(curr_dir)
if project_dir not in sys.path:
    sys.path.insert(0, project_dir)

from util import get_n_params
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
seq_diff = 1
X_MIN, X_MAX = -1.0, 1.0
T_MIN, T_MAX = 0.0, 1.0
TRAIN_NX, TRAIN_NT = 101, 101
FEASIBLE_ENVELOPE_CALIBRATION = 10.0

parser = argparse.ArgumentParser('1D KdV forward problem')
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
parser.add_argument('--reference_participation', type=float, default=0.5)
parser.add_argument('--constraint_hidden_dim', type=int, default=32)
parser.add_argument('--constraint_num_layers', type=int, default=3)
parser.add_argument('--max_iter', type=int, default=1000)
parser.add_argument('--seq_weight', type=float, default=0.1)
parser.add_argument('--bc_weight', type=float, default=10.0)
parser.add_argument('--test_batch_size', type=int, default=4096)
parser.add_argument('--eval_only', action='store_true',
                    help='Load a checkpoint and skip optimization.')
parser.add_argument('--checkpoint', type=str, default=None,
                    help='Checkpoint used with --eval_only; defaults to this configuration\'s output path.')
args = parser.parse_args()

device = args.device
model_tag = args.model + ('_HF' if args.use_hf_branch else '')
participation_tag = f'participation{args.reference_participation:g}'
pi = torch.tensor(np.pi, dtype=torch.float32, device=device)


def is_sequence_model(model_name):
    return model_name in ('PINNsFormer', 'PINNMamba')


def is_mamba_model(model_name):
    return model_name == 'PINNMamba'


plot_step_size = sequence_step_size if is_sequence_model(args.model) else step_size


def to_tensor(array, requires_grad=True):
    return torch.tensor(
        array, dtype=torch.float32, device=device, requires_grad=requires_grad
    )


def init_weights(module):
    if isinstance(module, nn.Linear):
        nn.init.xavier_uniform_(module.weight)
        if module.bias is not None:
            module.bias.data.fill_(0.01)


def periodic_value_projection(value, value_left, value_right, x):
    """Project a scalar function so that f(-1,t) = f(1,t), for x in [-1,1]."""
    blend = 0.5 * (x + 1.0)
    return value - blend * (value_right - value_left)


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
        s_xt = self.raw_s(x, t)
        t_zero = torch.zeros_like(t)
        s_x0 = self.raw_s(x, t_zero)
        return s_xt - s_x0

    def forward(self, x, t, create_graph=True):
        del create_graph
        value = self.zero_initial_component(x, t)
        x_left = -torch.ones_like(x)
        x_right = torch.ones_like(x)
        value_left = self.zero_initial_component(x_left, t)
        value_right = self.zero_initial_component(x_right, t)
        periodic_value = periodic_value_projection(
            value=value,
            value_left=value_left,
            value_right=value_right,
            x=x,
        )
        return FEASIBLE_ENVELOPE_CALIBRATION * periodic_value


def g_fn(x):
    return torch.cos(pi * x)


def model_u(x, t, create_graph=True):
    raw = model(x, t)
    if not args.use_learnable_hard:
        return raw

    x_left = -torch.ones_like(x)
    x_right = torch.ones_like(x)
    raw_left = model(x_left, t)
    raw_right = model(x_right, t)
    periodic_raw = periodic_value_projection(
        value=raw,
        value_left=raw_left,
        value_right=raw_right,
        x=x,
    )
    feasible_envelope = constraint_net(x, t, create_graph=create_graph)
    return g_fn(x) + feasible_envelope * (
        args.reference_participation + periodic_raw
    )


def compute_pde_terms(x, t, create_graph=True):
    pred = model_u(x, t, create_graph=create_graph)
    u_t = torch.autograd.grad(
        pred, t, grad_outputs=torch.ones_like(pred), retain_graph=True,
        create_graph=True
    )[0]
    u_x = torch.autograd.grad(
        pred, x, grad_outputs=torch.ones_like(pred), retain_graph=True,
        create_graph=True
    )[0]
    u_xx = torch.autograd.grad(
        u_x, x, grad_outputs=torch.ones_like(u_x), retain_graph=True,
        create_graph=True
    )[0]
    u_xxx = torch.autograd.grad(
        u_xx, x, grad_outputs=torch.ones_like(u_xx), retain_graph=True,
        create_graph=True
    )[0]
    residual = u_t + pred * u_x + 0.0025 * u_xxx
    return pred, u_t, u_x, u_xxx, residual


def make_sequence(points):
    sequence = np.repeat(points[:, None, :], num_step, axis=1)
    sequence[:, :, 1] += sequence_step_size * np.arange(num_step)[None, :]
    return sequence


def build_training_data():
    x_values = np.linspace(X_MIN, X_MAX, TRAIN_NX)
    t_values = np.linspace(T_MIN, T_MAX, TRAIN_NT)
    x_mesh, t_mesh = np.meshgrid(x_values, t_values)
    residual_points = np.column_stack((x_mesh.ravel(), t_mesh.ravel()))
    initial_points = np.column_stack((x_values, np.zeros_like(x_values)))
    boundary_t = t_values.copy()
    periodic_left_points = np.column_stack(
        (np.full_like(boundary_t, X_MIN), boundary_t)
    )
    periodic_right_points = np.column_stack(
        (np.full_like(boundary_t, X_MAX), boundary_t)
    )
    if is_sequence_model(args.model):
        residual_points = make_sequence(residual_points)
        initial_points = make_sequence(initial_points)
        periodic_left_points = make_sequence(periodic_left_points)
        periodic_right_points = make_sequence(periodic_right_points)
    return (residual_points, initial_points, periodic_left_points,
            periodic_right_points, len(x_values), len(t_values))


def load_kdv_reference():
    curr_dir = os.path.dirname(os.path.abspath(__file__))
    kdv_mat_path = os.path.join(curr_dir, 'KdV.mat')
    if not os.path.isfile(kdv_mat_path):
        raise FileNotFoundError(f'KdV reference file not found: {kdv_mat_path}')
    mat_data = loadmat(kdv_mat_path)
    missing = [key for key in ('x', 'tt', 'uu') if key not in mat_data]
    if missing:
        raise KeyError(f'KdV.mat is missing required keys: {missing}')
    x_star = np.asarray(mat_data['x']).flatten()
    t_star = np.asarray(mat_data['tt']).flatten()
    exact_u = np.real(np.asarray(mat_data['uu']))
    expected = (len(t_star), len(x_star))
    if exact_u.shape == expected:
        true_grid = exact_u
    elif exact_u.shape == expected[::-1]:
        true_grid = exact_u.T
    else:
        raise ValueError(
            f'uu shape {exact_u.shape} does not match {expected} or {expected[::-1]}.'
        )
    dx_tol = max(1e-8, 1.5 * (X_MAX - X_MIN) / max(len(x_star), 1))
    if (x_star.min() < X_MIN - dx_tol or x_star.max() > X_MAX + dx_tol
            or abs(x_star.min() - X_MIN) > dx_tol
            or abs(x_star.max() - X_MAX) > dx_tol):
        raise ValueError(
            f'Unexpected x range [{x_star.min()}, {x_star.max()}], expected [-1,1].'
        )
    if (abs(t_star.min() - T_MIN) > 1e-8
            or abs(t_star.max() - T_MAX) > 1e-8):
        raise ValueError(
            f'Unexpected t range [{t_star.min()}, {t_star.max()}], expected [0,1].'
        )
    if true_grid.shape != expected or not np.all(np.isfinite(true_grid)):
        raise ValueError('KdV reference solution is malformed or non-finite.')
    X_test, T_test = np.meshgrid(x_star, t_star)
    test_points = np.column_stack((X_test.reshape(-1), T_test.reshape(-1)))
    true_flat = true_grid.reshape(-1, 1)
    return x_star, t_star, true_grid, test_points, true_flat


(residual_np, initial_np, periodic_left_np, periodic_right_np,
 train_nx, train_nt) = build_training_data()
res = to_tensor(residual_np, requires_grad=True)
initial_points = to_tensor(initial_np, requires_grad=True)
periodic_left_points = to_tensor(periodic_left_np, requires_grad=True)
periodic_right_points = to_tensor(periodic_right_np, requires_grad=True)
x_res, t_res = res[..., 0:1], res[..., 1:2]
x_initial, t_initial = initial_points[..., 0:1], initial_points[..., 1:2]
x_periodic_left = periodic_left_points[..., 0:1]
t_periodic = periodic_left_points[..., 1:2]
x_periodic_right = periodic_right_points[..., 0:1]

if args.model == 'KAN':
    base_model = get_model(args).Model(
        width=[2, 5, 5, 1], grid=5, k=3, grid_eps=1.0,
        noise_scale_base=0.25, device=device
    ).to(device)
elif args.model == 'QRes':
    base_model = get_model(args).Model(
        in_dim=2, hidden_dim=256, out_dim=1, num_layer=4
    ).to(device)
    base_model.apply(init_weights)
elif args.model == 'PINNsFormer':
    base_model = get_model(args).Model(
        in_dim=2, hidden_dim=32, out_dim=1, num_layer=1
    ).to(device)
    base_model.apply(init_weights)
elif args.model == 'PINNMamba':
    base_model = get_model(args).Model(
        in_dim=2, hidden_dim=32, out_dim=1, num_layer=1
    ).to(device)
else:
    base_model = get_model(args).Model(
        in_dim=2, hidden_dim=512, out_dim=1, num_layer=4
    ).to(device)
    base_model.apply(init_weights)

if args.use_hf_branch:
    model = HFBranchWrapper(
        base_model=base_model, in_dim=2, out_dim=1,
        hf_mapping_size=args.hf_mapping_size,
        hf_scales=(1.0, 2.0, 4.0, 8.0),
        hf_hidden_dim=args.hf_hidden_dim, gate_init=args.hf_gate_init,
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
        num_layers=args.constraint_num_layers,
    ).to(device)
    optim_params = chain(model.parameters(), constraint_net.parameters())

optim = LBFGS(optim_params, line_search_fn='strong_wolfe')

results_dir = './results/kdv/'
os.makedirs(results_dir, exist_ok=True)
constraint_tag = (
    f'learnable_hard_{participation_tag}' if args.use_learnable_hard else 'soft'
)
seq_tag = f'_seq{args.seq_weight:g}' if is_mamba_model(args.model) else ''
ckpt_path = os.path.join(
    results_dir,
    f'kdv_{model_tag}_{constraint_tag}_{num_step}_{plot_step_size}{seq_tag}_point.pt'
)

if args.eval_only:
    load_path = args.checkpoint or ckpt_path
    if not os.path.isfile(load_path):
        raise FileNotFoundError(f'Checkpoint not found: {load_path}')
    checkpoint = torch.load(load_path, map_location=device)
    if args.use_learnable_hard:
        model.load_state_dict(checkpoint['model_state_dict'])
        constraint_net.load_state_dict(checkpoint['constraint_net_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    print(f'Loaded checkpoint: {load_path}')
    args.max_iter = 0


def periodic_projection_unit_check():
    check_t = torch.rand(32, 1, device=device)
    projected_left = periodic_value_projection(
        value=torch.sin(check_t), value_left=torch.sin(check_t),
        value_right=torch.cos(check_t), x=-torch.ones_like(check_t)
    )
    projected_right = periodic_value_projection(
        value=torch.cos(check_t), value_left=torch.sin(check_t),
        value_right=torch.cos(check_t), x=torch.ones_like(check_t)
    )
    assert torch.allclose(projected_left, projected_right, atol=1e-6, rtol=1e-6)


def preflight_hard_constraints():
    periodic_projection_unit_check()
    if not args.use_learnable_hard:
        return
    with torch.enable_grad():
        if is_sequence_model(args.model):
            random_x = 2.0 * torch.rand(32, num_step, 1, device=device) - 1.0
            zero_t = torch.zeros_like(random_x)
            random_t = torch.rand(32, num_step, 1, device=device)
        else:
            random_x = 2.0 * torch.rand(32, 1, device=device) - 1.0
            zero_t = torch.zeros_like(random_x)
            random_t = torch.rand(32, 1, device=device)
        pred_initial = model_u(random_x, zero_t, create_graph=True)
        pred_boundary_left = model_u(-torch.ones_like(random_t), random_t, True)
        pred_boundary_right = model_u(torch.ones_like(random_t), random_t, True)
        hard_ic_max = (pred_initial - g_fn(random_x)).abs().max().item()
        hard_periodic_max = (
            pred_boundary_left - pred_boundary_right
        ).abs().max().item()
    print(f'max initial violation: {hard_ic_max:.6e}')
    print(f'max periodic violation: {hard_periodic_max:.6e}')
    print(
        'Preflight | max|u(x,0)-cos(pi*x)|: {:.6e}, '
        'max|u(-1,t)-u(1,t)|: {:.6e}'.format(
            hard_ic_max, hard_periodic_max
        )
    )


def constraint_losses():
    pred_initial = model_u(x_initial, t_initial, create_graph=True)
    pred_boundary_left = model_u(x_periodic_left, t_periodic, True)
    pred_boundary_right = model_u(x_periodic_right, t_periodic, True)
    if pred_initial.dim() == 3:
        pred_initial = pred_initial[:, 0:1, :]
        target_initial = g_fn(x_initial[:, 0:1, :])
    else:
        target_initial = g_fn(x_initial)
    loss_ic = torch.mean((pred_initial - target_initial) ** 2)
    loss_bc = torch.mean((pred_boundary_left - pred_boundary_right) ** 2)
    return loss_ic, loss_bc, pred_initial, target_initial, pred_boundary_left, pred_boundary_right


def compute_monitor_metrics():
    _, _, _, _, residual = compute_pde_terms(x_res, t_res, create_graph=True)
    (loss_ic, loss_bc, pred_initial, target_initial,
     pred_boundary_left, pred_boundary_right) = constraint_losses()
    if args.use_learnable_hard:
        envelope = constraint_net(x_res, t_res, create_graph=True)
        envelope_mean = envelope.abs().mean()
        envelope_max = envelope.abs().max()
    else:
        envelope_mean = torch.zeros((), device=device)
        envelope_max = torch.zeros((), device=device)
    return {
        'loss_res': torch.mean(residual ** 2).detach().item(),
        'loss_ic': loss_ic.detach().item(),
        'loss_bc': loss_bc.detach().item(),
        'hard_ic_max': (pred_initial - target_initial).abs().max().detach().item(),
        'hard_periodic_max': (
            pred_boundary_left - pred_boundary_right
        ).abs().max().detach().item(),
        'feasible_envelope_abs_mean': envelope_mean.detach().item(),
        'feasible_envelope_abs_max': envelope_max.detach().item(),
    }


print(model)
if constraint_net is not None:
    print(constraint_net)
print('parameters:', get_n_params(model) + (
    get_n_params(constraint_net) if constraint_net is not None else 0
))
preflight_hard_constraints()

loss_track = []
last_seq_loss = [0.0]
iteration = -1
for iteration in tqdm(range(args.max_iter)):
    def closure():
        pred_res, _, _, _, residual = compute_pde_terms(
            x_res, t_res, create_graph=True
        )
        loss_res = torch.mean(residual ** 2)
        if args.use_learnable_hard:
            loss = loss_res
        else:
            loss_ic, loss_bc, *_ = constraint_losses()
            loss = loss_res + loss_ic + args.bc_weight * loss_bc
        if is_mamba_model(args.model):

            if train_nt <= seq_diff:
                raise ValueError('Not enough time rows for sequence consistency loss.')
            loss_seq = torch.mean((
                pred_res[train_nx:, :num_step - seq_diff, :]
                - pred_res[:-train_nx, seq_diff:, :]
            ) ** 2)
            last_seq_loss[0] = loss_seq.detach().item()
            loss = loss + args.seq_weight / num_step * loss_seq
        optim.zero_grad()
        loss.backward()
        return loss

    optim.step(closure)
    if iteration == 0 or (iteration + 1) % 20 == 0:
        with torch.enable_grad():
            metrics = compute_monitor_metrics()
        loss_track.append(metrics)
        print(
            'Step {:4d} | Loss Res: {:.4e}, Loss IC: {:.4e}, Loss BC: {:.4e}, '
            'hard_ic_max: {:.4e}, hard_periodic_max: {:.4e}, '
            'feasible_env_mean: {:.4e}, feasible_env_max: {:.4e}'.format(
                iteration + 1, metrics['loss_res'], metrics['loss_ic'],
                metrics['loss_bc'], metrics['hard_ic_max'],
                metrics['hard_periodic_max'],
                metrics['feasible_envelope_abs_mean'],
                metrics['feasible_envelope_abs_max']
            )
        )
        if is_mamba_model(args.model):
            print(f'  Loss Seq: {last_seq_loss[0]:.6e}')

if args.eval_only:
    print('Optimization skipped (--eval_only).')
else:
    if not loss_track or (iteration + 1) % 20 != 0:
        with torch.enable_grad():
            loss_track.append(compute_monitor_metrics())
    last_metrics = loss_track[-1]
    train_loss = last_metrics['loss_res']
    if not args.use_learnable_hard:
        train_loss += last_metrics['loss_ic'] + args.bc_weight * last_metrics['loss_bc']
    if is_mamba_model(args.model):
        train_loss += args.seq_weight / num_step * last_seq_loss[0]
    print('Train Loss: {:.6e}'.format(train_loss))

if not args.eval_only:
    if args.use_learnable_hard:
        torch.save({
            'model_state_dict': model.state_dict(),
            'constraint_net_state_dict': constraint_net.state_dict(),
            'reference_participation': args.reference_participation,
            'feasible_envelope_calibration': FEASIBLE_ENVELOPE_CALIBRATION,
            'constraint_hidden_dim': args.constraint_hidden_dim,
            'constraint_num_layers': args.constraint_num_layers,
            'args': vars(args),
        }, ckpt_path)
    else:
        torch.save(model.state_dict(), ckpt_path)
    with open(ckpt_path + '.meta.json', 'w', encoding='utf-8') as meta_file:
        json.dump(vars(args), meta_file, indent=2)


def predict_reference_points(test_points):
    predictions = []
    batch_size = max(1, args.test_batch_size)




    for module in model.modules():
        module.training = False
    if constraint_net is not None:
        constraint_net.eval()
    for start in range(0, len(test_points), batch_size):
        batch = test_points[start:start + batch_size]
        if is_sequence_model(args.model):
            sequence = make_sequence(batch)
            sequence_tensor = to_tensor(sequence, requires_grad=False)
            x_batch = sequence_tensor[..., 0:1]
            t_batch = sequence_tensor[..., 1:2]
            with torch.no_grad():
                batch_pred = model_u(
                    x_batch, t_batch, create_graph=False
                )[:, 0:1, :]
        else:
            batch_tensor = to_tensor(batch, requires_grad=False)
            with torch.no_grad():
                batch_pred = model_u(
                    batch_tensor[:, 0:1], batch_tensor[:, 1:2],
                    create_graph=False
                )
        predictions.append(batch_pred.detach().cpu().numpy())
    return np.concatenate(predictions, axis=0).astype(np.float64).reshape(-1, 1)


x_star, t_star, true_grid, test_points, true_flat = load_kdv_reference()
pred_flat = predict_reference_points(test_points)
nt_test, nx_test = len(t_star), len(x_star)
pred_grid = pred_flat.reshape(nt_test, nx_test)
relative_l1 = np.sum(np.abs(true_flat - pred_flat)) / np.sum(np.abs(true_flat))
relative_l2 = np.sqrt(
    np.sum((true_flat - pred_flat) ** 2) / np.sum(true_flat ** 2)
)
max_abs_error = np.max(np.abs(true_flat - pred_flat))
print(f'relative L1 error: {relative_l1:.6e}')
print(f'relative L2 error: {relative_l2:.6e}')
print(f'max absolute error: {max_abs_error:.6e}')


def save_field(field, title, filename, cmap=None):
    plt.figure(figsize=(5, 3))
    plt.imshow(
        field, extent=[x_star.min(), x_star.max(), t_star.max(), t_star.min()],
        aspect='auto', cmap=cmap
    )
    plt.xlabel('x')
    plt.ylabel('t')
    plt.title(title)
    plt.colorbar()
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, filename), bbox_inches='tight')
    plt.close()


file_stem = f'kdv_{model_tag}_{constraint_tag}_{num_step}_{plot_step_size}'
save_field(pred_grid, 'Predicted KdV solution', f'{file_stem}_pred.pdf')
save_field(true_grid, 'Exact KdV solution', f'kdv_exact_{model_tag}.pdf')
save_field(np.abs(pred_grid - true_grid), 'Absolute error',
           f'{file_stem}_error.pdf', cmap='magma')
