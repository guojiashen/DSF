import os
import copy
import math
import random
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from tqdm import tqdm
from sklearn.model_selection import train_test_split
from torch.optim.lr_scheduler import ReduceLROnPlateau, OneCycleLR

try:
    from torch_geometric.loader import DataLoader
except Exception:
    from torch_geometric.data import DataLoader
from torch_geometric.data import Data

from GNN_models_smoothl1_multiround import (
    GNN_enhanced_model_Unweighted,
    GNN_enhanced_model_Weighted
)


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
print(f"使用设备: {device}")


# =========================================================
# 0. Reproducibility
# =========================================================

def set_random_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# =========================================================
# 1. Graph and data utilities
# =========================================================

def get_edge_index_and_weight(adj_matrix, weighted_graph=True, threshold=0.0, normalize_edge_weight=False):
    if isinstance(adj_matrix, torch.Tensor):
        A = adj_matrix.detach().cpu().numpy()
    else:
        A = np.asarray(adj_matrix)

    A = np.nan_to_num(A, nan=0.0)
    row, col = np.where(np.abs(A) > threshold)
    edge_index = torch.tensor(np.vstack([row, col]), dtype=torch.long, device=device)

    if weighted_graph:
        edge_weight = A[row, col].astype(np.float32)
        if normalize_edge_weight:
            max_abs = np.max(np.abs(edge_weight)) + 1e-8
            edge_weight = edge_weight / max_abs
        edge_weight = torch.tensor(edge_weight, dtype=torch.float32, device=device)
    else:
        edge_weight = None

    return edge_index, edge_weight


def estimate_true_derivative_from_states(timeseries, delt_t, method='central'):
    T = len(timeseries)
    deriv = np.zeros_like(timeseries, dtype=np.float32)

    if method == 'forward':
        deriv[:-1] = (timeseries[1:] - timeseries[:-1]) / delt_t
        deriv[-1] = deriv[-2]
    elif method == 'central':
        deriv[1:-1] = (timeseries[2:] - timeseries[:-2]) / (2.0 * delt_t)
        deriv[0] = (timeseries[1] - timeseries[0]) / delt_t
        deriv[-1] = (timeseries[-1] - timeseries[-2]) / delt_t
    else:
        raise ValueError("method 必须是 'forward' 或 'central'")

    return deriv.astype(np.float32)


def _safe_eval(expr, env):
    """用于符号表达式生成导数监督。表达式来自你自己的 SR 结果。"""
    allowed = {
        'np': np,
        'sin': np.sin,
        'cos': np.cos,
        'tan': np.tan,
        'exp': np.exp,
        'log': np.log,
        'log1p': np.log1p,
        'sqrt': np.sqrt,
        'abs': abs,
        'tanh': np.tanh,
        'pow': pow,
        'minimum': np.minimum,
        'maximum': np.maximum,
        'pi': np.pi,
        'e': np.e,
    }
    allowed.update(env)
    return eval(expr, {"__builtins__": {}}, allowed)


def build_symbolic_derivative_from_expressions(timeseries, adj_matrix, expressions, dimension):
    expr_x = expressions.get('expression_x', None)
    expr_y = expressions.get('expression_y', None)
    expr_z = expressions.get('expression_z', None)
    expr_inter = expressions.get('expression_inter', None)

    A = np.nan_to_num(np.asarray(adj_matrix), nan=0.0)
    T, N, D = timeseries.shape
    sym_deriv = np.zeros((T, N, dimension), dtype=np.float32)

    for t in tqdm(range(T), desc="生成符号导数监督"):
        current_state = timeseries[t]
        for i in range(N):
            x = float(current_state[i, 0])
            y = float(current_state[i, 1]) if dimension >= 2 else 0.0
            z = float(current_state[i, 2]) if dimension >= 3 else 0.0

            dx_auto = _safe_eval(expr_x, {'x': x, 'y': y, 'z': z}) if expr_x is not None else 0.0
            dy_auto = _safe_eval(expr_y, {'x': x, 'y': y, 'z': z}) if (dimension >= 2 and expr_y is not None) else 0.0
            dz_auto = _safe_eval(expr_z, {'x': x, 'y': y, 'z': z}) if (dimension >= 3 and expr_z is not None) else 0.0

            inter_sum = 0.0
            if expr_inter is not None:
                for j in range(N):
                    if A[i, j] != 0:
                        x_1 = x
                        x_2 = float(current_state[j, 0])
                        y_1 = y
                        y_2 = float(current_state[j, 1]) if dimension >= 2 else 0.0
                        z_1 = z
                        z_2 = float(current_state[j, 2]) if dimension >= 3 else 0.0
                        inter_val = _safe_eval(
                            expr_inter,
                            {
                                'x_1': x_1, 'x_2': x_2,
                                'y_1': y_1, 'y_2': y_2,
                                'z_1': z_1, 'z_2': z_2,
                            }
                        )
                        inter_sum += A[i, j] * inter_val

            sym_deriv[t, i, 0] = dx_auto + inter_sum
            if dimension >= 2:
                sym_deriv[t, i, 1] = dy_auto
            if dimension >= 3:
                sym_deriv[t, i, 2] = dz_auto

    return sym_deriv.astype(np.float32)


def build_state_loss_weight(timeseries, mode='none'):
    if mode == 'none' or mode is None:
        return None

    x = np.abs(timeseries).astype(np.float32)

    if mode == 'inverse_magnitude':
        w = 1.0 / (x + 1.0)
    elif mode == 'log_inverse_magnitude':
        w = 1.0 / (np.log1p(x) + 1.0)
    else:
        raise ValueError(f"未知 mode: {mode}")

    w = w / (w.mean() + 1e-8)
    return w.astype(np.float32)


def build_graph_dataset(
    timeseries,
    edge_index,
    edge_weight,
    dimension,
    true_deriv=None,
    sym_deriv=None,
    state_loss_weight=None,
    true_deriv_loss_weight=None,
    sym_deriv_loss_weight=None,
    rollout_steps=1
):
    """将连续时间序列构造成 PyG 图样本。"""
    T, N, D = timeseries.shape
    dataset = []

    max_t = T - rollout_steps
    if max_t <= 0:
        raise ValueError(f"时间序列长度 T={T} 必须大于 rollout_steps={rollout_steps}")

    for t in range(max_t):
        future_y_np = np.stack([timeseries[t + k + 1] for k in range(rollout_steps)], axis=0)
        data = Data(
            x=torch.tensor(timeseries[t], dtype=torch.float32),
            y=torch.tensor(timeseries[t + 1], dtype=torch.float32),
            future_y=torch.tensor(future_y_np, dtype=torch.float32),
            edge_index=edge_index.detach().cpu()
        )

        if edge_weight is not None:
            data.edge_attr = edge_weight.detach().cpu()
        if true_deriv is not None:
            data.true_deriv = torch.tensor(true_deriv[t], dtype=torch.float32)
        if sym_deriv is not None:
            data.sym_deriv = torch.tensor(sym_deriv[t], dtype=torch.float32)
        if state_loss_weight is not None:
            data.state_loss_weight = torch.tensor(state_loss_weight[t], dtype=torch.float32)
        if true_deriv_loss_weight is not None:
            data.true_deriv_loss_weight = torch.tensor(true_deriv_loss_weight[t], dtype=torch.float32)
        if sym_deriv_loss_weight is not None:
            data.sym_deriv_loss_weight = torch.tensor(sym_deriv_loss_weight[t], dtype=torch.float32)

        dataset.append(data)

    return dataset


def split_dataset(dataset, test_size=0.2):
    idx = np.arange(len(dataset))
    train_idx, test_idx = train_test_split(idx, shuffle=False, test_size=test_size)
    train_dataset = [dataset[i] for i in train_idx]
    test_dataset = [dataset[i] for i in test_idx]
    return train_dataset, test_dataset


# =========================================================
# 2. Multi-round paths and model I/O
# =========================================================

def get_model_paths(model_name, round_id, base_model_dir="../Model_parameters", enhanced_model_dir="../Enhanced-Model-parameters"):
    round_id = int(round_id)
    if round_id == 0:
        return {
            'state_dict': f"{base_model_dir}/{model_name}_round0_model_state_dict.pth",
            'full_model': f"{base_model_dir}/{model_name}_round0_dyn_model.pth",
            'legacy_state_dict': f"{base_model_dir}/{model_name}_model_state_dict.pth",
            'legacy_full_model': f"{base_model_dir}/{model_name}_dyn_model.pth",
        }

    return {
        'state_dict': f"{enhanced_model_dir}/{model_name}_round{round_id}_enhanced_model_state_dict.pth",
        'full_model': f"{enhanced_model_dir}/{model_name}_round{round_id}_enhanced_model.pth",
        'legacy_state_dict': f"{enhanced_model_dir}/{model_name}_enhanced_model_state_dict.pth" if round_id == 1 else None,
        'legacy_full_model': f"{enhanced_model_dir}/{model_name}_enhanced_model.pth" if round_id == 1 else None,
    }


def save_model_bundle(model, state_dict_path, final_model_path, legacy_state_dict_path=None, legacy_final_model_path=None):
    os.makedirs(os.path.dirname(state_dict_path), exist_ok=True)
    torch.save(model.state_dict(), state_dict_path)
    torch.save(model, final_model_path)

    if legacy_state_dict_path is not None:
        os.makedirs(os.path.dirname(legacy_state_dict_path), exist_ok=True)
        torch.save(model.state_dict(), legacy_state_dict_path)
    if legacy_final_model_path is not None:
        os.makedirs(os.path.dirname(legacy_final_model_path), exist_ok=True)
        torch.save(model, legacy_final_model_path)


def load_model_bundle(model_path):
    return torch.load(model_path, map_location=device, weights_only=False)


def find_existing_model_path(model_name, round_id, base_model_dir="../Model_parameters", enhanced_model_dir="../Enhanced-Model-parameters"):
    paths = get_model_paths(model_name, round_id, base_model_dir, enhanced_model_dir)
    candidates = [paths['full_model'], paths.get('legacy_full_model')]
    for p in candidates:
        if p is not None and os.path.exists(p):
            return p
    return None


def print_loss_config(loss_config, title="当前损失配置"):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)
    for k, v in loss_config.items():
        print(f"{k}: {v}")
    print("=" * 70 + "\n")


def normalize_round0_loss_mode(mode):
    """
    统一 round0/base loss 模式名称。

    可选：
        'state' / 'state_only'                 -> 只用状态一步预测损失
        'true_deriv' / 'deriv' / 'derivative'  -> 只用真值导数损失
        'state_true_deriv' / 'both'            -> 状态损失 + 真值导数损失

    round_id > 0 时，会在上述 round0/base loss 的基础上自动追加
    sym_deriv_on=True，即“符号回归公式回灌导数损失”。
    """
    mode = str(mode).strip().lower()
    mode = mode.replace('-', '_').replace('+', '_').replace(' ', '_')

    if mode in ['state', 'state_only', 'state_loss']:
        return True, False, 'state'
    if mode in ['true_deriv', 'deriv', 'derivative', 'true_deriv_only', 'deriv_only', 'derivative_only']:
        return False, True, 'true_deriv'
    if mode in ['state_true_deriv', 'state_deriv', 'state_derivative', 'both', 'state_and_deriv', 'state_and_true_deriv']:
        return True, True, 'state_true_deriv'

    raise ValueError(
        "未知 round0_loss_mode: {}。可选: 'state', 'true_deriv', 'state_true_deriv'。".format(mode)
    )


def build_round_loss_config(
    round_id,
    round0_loss_mode='state',
    round0_state_weight_coef=1.0,
    round0_true_deriv_weight_coef=1.0,
    symbolic_feedback_weight_coef=1.0,
    force_symbolic_feedback_after_round0=True
):
    """
    构造多轮训练损失配置。

    设计原则：
        round0: 可选择 state / true_deriv / state+true_deriv；
        round>=1: 继承 round0 的 base loss，并额外加入符号回归公式生成的 sym_deriv loss。

    注意：
        - true_deriv_on=True 时，需要 true_deriv_external，或由状态序列自动差分估计；
        - sym_deriv_on=True 时，需要 sym_deriv_external，或 build_sym_deriv_from_expr=True 并提供 expression_*。
    """
    state_on, true_deriv_on, normalized_mode = normalize_round0_loss_mode(round0_loss_mode)
    round_id = int(round_id)
    sym_on = bool(force_symbolic_feedback_after_round0 and round_id > 0)

    return {
        'round0_loss_mode': normalized_mode,
        'state_on': bool(state_on),
        'true_deriv_on': bool(true_deriv_on),
        'sym_deriv_on': bool(sym_on),
        'state_weight_coef': float(round0_state_weight_coef) if state_on else 0.0,
        'true_deriv_weight_coef': float(round0_true_deriv_weight_coef) if true_deriv_on else 0.0,
        'sym_deriv_weight_coef': float(symbolic_feedback_weight_coef) if sym_on else 0.0,
    }


# =========================================================
# 3. Dynamic symbolic loss coefficient network
# =========================================================

class SymDerivCoefNet(torch.nn.Module):
    """
    epoch 级别拟合 sym_deriv_weight_coef。

    输入特征：
    [log(Train OneStep), log(Train SymDeriv), log(Valid OneStep),
     log(Valid SymDeriv), log(Current SymDeriv Coef), epoch_ratio]

    输出：log(SymDeriv Coef)。
    """
    def __init__(self, input_dim=6, hidden=16, coef_min=1e-12, coef_max=1e8):
        super().__init__()
        self.coef_min = float(coef_min)
        self.coef_max = float(coef_max)
        self.log_coef_min = float(np.log(self.coef_min))
        self.log_coef_max = float(np.log(self.coef_max))

        self.fc1 = torch.nn.Linear(input_dim, hidden)
        self.fc2 = torch.nn.Linear(hidden, hidden)
        self.out = torch.nn.Linear(hidden, 1)

    def reset_to_coef(self, coef):
        coef = float(np.clip(coef, self.coef_min, self.coef_max))
        log_coef = float(np.log(coef))
        ratio = (log_coef - self.log_coef_min) / (self.log_coef_max - self.log_coef_min)
        ratio = float(np.clip(ratio, 1e-6, 1.0 - 1e-6))
        bias = float(np.log(ratio / (1.0 - ratio)))

        with torch.no_grad():
            self.out.weight.zero_()
            self.out.bias.fill_(bias)

    def forward(self, x):
        h = torch.tanh(self.fc1(x))
        h = torch.tanh(self.fc2(h))
        ratio = torch.sigmoid(self.out(h)).squeeze(-1)
        log_coef = self.log_coef_min + ratio * (self.log_coef_max - self.log_coef_min)
        return log_coef


def build_sym_coef_feature(train_one_step, train_sym_deriv, valid_one_step, valid_sym_deriv,
                           current_sym_coef, epoch, total_epochs):
    eps = 1e-12
    epoch_ratio = float(epoch + 1) / float(max(1, total_epochs))
    feature = [
        np.log(max(float(train_one_step), eps)),
        np.log(max(float(train_sym_deriv), eps)),
        np.log(max(float(valid_one_step), eps)),
        np.log(max(float(valid_sym_deriv), eps)),
        np.log(max(float(current_sym_coef), eps)),
        epoch_ratio
    ]
    return torch.tensor(feature, dtype=torch.float32, device=device).view(1, -1)


def calc_sym_deriv_coef_target(train_one_step, train_sym_deriv, coef_min=1e-12, coef_max=1e8):
    eps = 1e-12
    target_coef = float(train_one_step) / (float(train_sym_deriv) + eps)
    target_coef = float(np.clip(target_coef, coef_min, coef_max))
    return target_coef


def measure_train_sym_coef_initial(model, data_loader, loss_config,
                                   multistep_on, multistep_weight_coef,
                                   rollout_steps, rollout_decay,
                                   loss_type='smooth_l1', smooth_l1_beta=1.0):
    """
    为动态 SymDeriv 系数估计初值。

    这里不再只用 state_loss 作为参照，而是使用当前启用的 round0/base loss：
        base = state_coef * state_loss
             + true_deriv_coef * true_deriv_loss
             + multistep_coef * multistep_loss

    这样 round0_loss_mode='true_deriv' 时也能得到合理的符号损失初始权重。
    """
    model.eval()
    train_base = 0.0
    train_sym = 0.0
    n_batch = 0

    eval_loss_config = copy.deepcopy(loss_config)
    eval_loss_config['sym_deriv_weight_coef'] = 1.0

    with torch.no_grad():
        for ginput in data_loader:
            ginput = ginput.to(device)
            _, state_loss, multistep_loss, true_d_loss, sym_d_loss = model.loss(
                ginput,
                state_on=eval_loss_config['state_on'],
                true_deriv_on=eval_loss_config['true_deriv_on'],
                sym_deriv_on=eval_loss_config['sym_deriv_on'],
                state_weight_coef=eval_loss_config['state_weight_coef'],
                true_deriv_weight_coef=eval_loss_config['true_deriv_weight_coef'],
                sym_deriv_weight_coef=eval_loss_config['sym_deriv_weight_coef'],
                multistep_on=multistep_on,
                multistep_weight_coef=multistep_weight_coef,
                rollout_steps=rollout_steps,
                rollout_decay=rollout_decay,
                loss_type=loss_type,
                smooth_l1_beta=smooth_l1_beta
            )
            base_loss = torch.tensor(0.0, device=ginput.x.device)
            if eval_loss_config.get('state_on', False):
                base_loss = base_loss + eval_loss_config['state_weight_coef'] * state_loss
            if bool(multistep_on):
                base_loss = base_loss + multistep_weight_coef * multistep_loss
            if eval_loss_config.get('true_deriv_on', False):
                base_loss = base_loss + eval_loss_config['true_deriv_weight_coef'] * true_d_loss

            train_base += base_loss.item()
            train_sym += sym_d_loss.item()
            n_batch += 1

    return train_base / max(1, n_batch), train_sym / max(1, n_batch)

def get_effective_loss_config(loss_config, epoch, sym_warmup_epochs=0, sym_warmup_start_ratio=0.0):
    """对符号导数损失进行 warm-up，避免增强训练初期破坏状态预测能力。"""
    cfg = copy.deepcopy(loss_config)
    if cfg.get('sym_deriv_on', False) and sym_warmup_epochs > 0:
        if epoch < sym_warmup_epochs:
            ramp = sym_warmup_start_ratio + (1.0 - sym_warmup_start_ratio) * float(epoch + 1) / float(sym_warmup_epochs)
            ramp = float(np.clip(ramp, 0.0, 1.0))
            cfg['sym_deriv_weight_coef'] = cfg['sym_deriv_weight_coef'] * ramp
    return cfg


# =========================================================
# 4. Training strategy
# =========================================================

def default_train_strategy(round_id, dimension):
    """
    更充分且相对稳健的默认训练策略。

    round_id=0: 初次训练，可用状态损失、真值导数损失或二者结合。
    round_id>=1: 增强训练，继承 round0/base loss，并追加符号公式回灌导数损失。
    训练不使用 early stopping；会完整跑满 total_epochs，并在监控指标刷新时保存最佳模型。
    """
    round_id = int(round_id)
    if round_id == 0:
        return {
            'batch_size': 256,
            'total_epochs': 1500,
            'init_lr': 5e-4,
            'weight_decay': 1e-8,
            'patience': None,  # 不使用 early stopping；保留字段仅兼容旧调用
            'min_delta': 1e-15,
            'scheduler': 'onecycle',
            'onecycle_final_div_factor': 1e5,
            'onecycle_pct_start': 0.20,
            'grad_clip': 1.0,
            'monitor_metric': 'valid_total',
            'sym_warmup_epochs': 0,
            'sym_warmup_start_ratio': 0.0,
        }

    if round_id == 1:
        return {
            'batch_size': 256,
            'total_epochs': 5000,
            'init_lr': 2e-5,
            'weight_decay': 1e-8,
            'patience': None,
            'min_delta': 1e-15,
            'scheduler': 'plateau',
            'plateau_factor': 0.5,
            'plateau_patience': 30,
            'min_lr': 1e-10,
            'grad_clip': 1.0,
            'monitor_metric': 'valid_state',
            'sym_warmup_epochs': 200,
            'sym_warmup_start_ratio': 0.0,
        }

    return {
        'batch_size': 256,
        'total_epochs': 800,
        'init_lr': 5e-5,
        'weight_decay': 1e-8,
        'patience': None,  # 不使用 early stopping；保留字段仅兼容旧调用
        'min_delta': 1e-15,
        'scheduler': 'plateau',
        'plateau_factor': 0.5,
        'plateau_patience': 25,
        'min_lr': 5e-7,
        'grad_clip': 1.0,
        'monitor_metric': 'valid_total',
        'sym_warmup_epochs': 60,
        'sym_warmup_start_ratio': 0.10,
    }


def merge_strategy(defaults, overrides):
    strategy = copy.deepcopy(defaults)
    for k, v in overrides.items():
        if v is not None:
            strategy[k] = v
    return strategy


def monitor_value_from_metrics(metrics, monitor_metric='valid_state'):
    if monitor_metric == 'valid_state':
        return metrics['valid_state']
    if monitor_metric == 'valid_total':
        return metrics['valid_total']
    if monitor_metric == 'valid_state_plus_multistep':
        return metrics['valid_state'] + metrics['valid_multi']
    raise ValueError(f"未知 monitor_metric: {monitor_metric}")


# =========================================================
# 5. Symbolic-regression CSV export
# =========================================================

def export_symbolic_regression_csv(
    model,
    Timeseries,
    adj_matrix,
    Dimension,
    model_name,
    round_id,
    csv_dir="../csv-for-expression",
    weighted_graph=True,
    sample_size=5000,
    seed=42,
    filename_suffix=None
):
    """
    导出当前 round 模型的自治项和交互项，用于下一轮符号回归。

    输出示例：
        round0 模型 -> {model_name}_round0_for_symbolic_regression.csv
        round1 增强 -> {model_name}_round1_for_symbolic_regression.csv
        round2 增强 -> {model_name}_round2_for_symbolic_regression.csv

    第三次训练时，应先对 round1 或 round2 的 CSV 做符号回归，得到新的表达式，
    再通过 round_id=2/3、continue_from_round=1/2 继续训练。
    """
    os.makedirs(csv_dir, exist_ok=True)
    model.eval()

    A = np.nan_to_num(np.asarray(adj_matrix), nan=0.0)
    num_steps, num_nodes, _ = Timeseries.shape

    edge_pairs = []
    for i in range(num_nodes):
        for j in range(num_nodes):
            if i != j and A[i, j] != 0:
                edge_pairs.append((i, j))

    if len(edge_pairs) == 0:
        raise ValueError("邻接矩阵中找不到有效边。")

    rng = np.random.default_rng(seed)
    actual_sample_size = min(num_steps, int(sample_size))
    indices = np.sort(rng.choice(np.arange(num_steps), size=actual_sample_size, replace=False))

    results = []
    with torch.no_grad():
        for t_idx in tqdm(indices, desc=f"导出 round{round_id} 符号回归 CSV"):
            current_state = torch.tensor(Timeseries[t_idx], dtype=torch.float32, device=device)

            for node1_idx, node2_idx in edge_pairs:
                auto_vals = [
                    model.node_fncs[d](current_state[node1_idx:node1_idx + 1]).item()
                    for d in range(Dimension)
                ]

                x_i = current_state[node1_idx:node1_idx + 1]
                x_j = current_state[node2_idx:node2_idx + 1]

                if getattr(model, 'message_use_full_state', False):
                    msg_input = torch.cat([x_i[:, :Dimension], x_j[:, :Dimension]], dim=1)
                else:
                    msg_input = torch.stack([x_i[:, 0], x_j[:, 0]], dim=1)

                if weighted_graph and getattr(model, 'edge_weight_as_feature', False):
                    ew = torch.tensor([[A[node1_idx, node2_idx]]], dtype=torch.float32, device=device)
                    msg_input = torch.cat([msg_input, ew], dim=1)

                g_raw = model.msg_fnc(msg_input).view(-1)[0].item()
                weight_val = float(A[node1_idx, node2_idx])
                inter_val = g_raw * weight_val if weighted_graph else g_raw

                res = {
                    'round_id': int(round_id),
                    'time_index': int(t_idx),
                    'node1_id': int(node1_idx),
                    'node2_id': int(node2_idx),
                    'node1_x': current_state[node1_idx, 0].item(),
                    'node2_x': current_state[node2_idx, 0].item(),
                    'autonomous_x': auto_vals[0],
                    'g_raw': g_raw,
                    'weight': weight_val,
                    'interaction': inter_val
                }

                if Dimension >= 2:
                    res.update({
                        'node1_y': current_state[node1_idx, 1].item(),
                        'node2_y': current_state[node2_idx, 1].item(),
                        'autonomous_y': auto_vals[1]
                    })
                if Dimension >= 3:
                    res.update({
                        'node1_z': current_state[node1_idx, 2].item(),
                        'node2_z': current_state[node2_idx, 2].item(),
                        'autonomous_z': auto_vals[2]
                    })

                results.append(res)

    df = pd.DataFrame(results)
    df = df.drop_duplicates().reset_index(drop=True)

    if filename_suffix is None:
        filename = f"{model_name}_round{round_id}_for_symbolic_regression.csv"
    else:
        filename = f"{model_name}_round{round_id}_{filename_suffix}_for_symbolic_regression.csv"

    save_path = os.path.join(csv_dir, filename)
    df.to_csv(save_path, index=False)
    print(f"CSV 文件已生成: {save_path}")
    print(f"CSV 形状: {df.shape}")
    return save_path



# =========================================================
# 5.5 Prediction metric utilities
# =========================================================

def get_dimension_labels(dimension):
    """兼容 1 维、3 维以及更高维数据的维度标签。"""
    base_labels = ['X', 'Y', 'Z']
    dimension = int(dimension)
    if dimension <= len(base_labels):
        return base_labels[:dimension]
    return base_labels + [f'Dim{idx}' for idx in range(len(base_labels), dimension)]


def _safe_r2_score_np(y_true, y_pred, eps=1e-12):
    """numpy 版本 R2。若真实值方差过小，则返回 nan，避免除零误导。"""
    y_true = np.asarray(y_true, dtype=np.float64).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    ss_res = float(np.sum((y_pred - y_true) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    if ss_tot <= eps:
        return float('nan')
    return 1.0 - ss_res / ss_tot


def compute_rollout_prediction_metrics(pred_trajectory, true_trajectory):
    """
    计算闭环 rollout 预测指标。

    输入形状：
        pred_trajectory: [H, N, D]
        true_trajectory: [H, N, D]

    H: 多步闭环预测步数
    N: 节点数
    D: 状态维度，兼容 D=1 和 D=3
    """
    pred_trajectory = np.asarray(pred_trajectory, dtype=np.float64)
    true_trajectory = np.asarray(true_trajectory, dtype=np.float64)

    if pred_trajectory.shape != true_trajectory.shape:
        raise ValueError(
            f"预测轨迹和真实轨迹形状不一致: pred={pred_trajectory.shape}, true={true_trajectory.shape}"
        )
    if pred_trajectory.ndim != 3:
        raise ValueError(
            f"轨迹数组应为 [H, N, D] 三维形状，当前形状为: {pred_trajectory.shape}"
        )

    H, N, D = pred_trajectory.shape
    error_matrix = pred_trajectory - true_trajectory
    abs_error = np.abs(error_matrix)
    sq_error = error_matrix ** 2

    step_mae = np.mean(abs_error, axis=(1, 2))
    step_mse = np.mean(sq_error, axis=(1, 2))
    step_rmse = np.sqrt(step_mse)

    step_mae_per_dim = np.mean(abs_error, axis=1)
    step_mse_per_dim = np.mean(sq_error, axis=1)
    step_rmse_per_dim = np.sqrt(step_mse_per_dim)

    rollout_mae = float(np.mean(abs_error))
    rollout_mse = float(np.mean(sq_error))
    rollout_rmse = float(np.sqrt(rollout_mse))
    rollout_r2 = float(_safe_r2_score_np(true_trajectory, pred_trajectory))

    mae_per_dim = np.mean(abs_error, axis=(0, 1))
    mse_per_dim = np.mean(sq_error, axis=(0, 1))
    rmse_per_dim = np.sqrt(mse_per_dim)
    r2_per_dim = np.array([
        _safe_r2_score_np(true_trajectory[:, :, d], pred_trajectory[:, :, d])
        for d in range(D)
    ], dtype=np.float64)

    cumulative_error_per_dim = np.cumsum(step_mae_per_dim, axis=0)
    avg_cumulative_error = np.mean(cumulative_error_per_dim, axis=1)

    one_step_mae = float(step_mae[0])
    one_step_mse = float(step_mse[0])
    one_step_rmse = float(step_rmse[0])
    one_step_r2 = float(_safe_r2_score_np(true_trajectory[0], pred_trajectory[0]))

    one_step_mae_per_dim = step_mae_per_dim[0]
    one_step_mse_per_dim = step_mse_per_dim[0]
    one_step_rmse_per_dim = step_rmse_per_dim[0]
    one_step_r2_per_dim = np.array([
        _safe_r2_score_np(true_trajectory[0, :, d], pred_trajectory[0, :, d])
        for d in range(D)
    ], dtype=np.float64)

    final_step_mae = float(step_mae[-1])
    final_step_mse = float(step_mse[-1])
    final_step_rmse = float(step_rmse[-1])
    final_step_r2 = float(_safe_r2_score_np(true_trajectory[-1], pred_trajectory[-1]))

    l2_error = np.linalg.norm(error_matrix, axis=2)
    ade = float(np.mean(l2_error))
    fde = float(np.mean(l2_error[-1]))

    return {
        'H': int(H),
        'N': int(N),
        'D': int(D),
        'error_matrix': error_matrix,
        'step_mae': step_mae,
        'step_mse': step_mse,
        'step_rmse': step_rmse,
        'step_mae_per_dim': step_mae_per_dim,
        'step_mse_per_dim': step_mse_per_dim,
        'step_rmse_per_dim': step_rmse_per_dim,
        'rollout_mae': rollout_mae,
        'rollout_mse': rollout_mse,
        'rollout_rmse': rollout_rmse,
        'rollout_r2': rollout_r2,
        'mae_per_dim': mae_per_dim,
        'mse_per_dim': mse_per_dim,
        'rmse_per_dim': rmse_per_dim,
        'r2_per_dim': r2_per_dim,
        'cumulative_error_per_dim': cumulative_error_per_dim,
        'avg_cumulative_error': avg_cumulative_error,
        'one_step_mae': one_step_mae,
        'one_step_mse': one_step_mse,
        'one_step_rmse': one_step_rmse,
        'one_step_r2': one_step_r2,
        'one_step_mae_per_dim': one_step_mae_per_dim,
        'one_step_mse_per_dim': one_step_mse_per_dim,
        'one_step_rmse_per_dim': one_step_rmse_per_dim,
        'one_step_r2_per_dim': one_step_r2_per_dim,
        'final_step_mae': final_step_mae,
        'final_step_mse': final_step_mse,
        'final_step_rmse': final_step_rmse,
        'final_step_r2': final_step_r2,
        'ade': ade,
        'fde': fde,
    }


def _fmt_float(value, digits=6):
    """统一打印浮点数；nan/inf 也保持可读。"""
    try:
        value = float(value)
    except Exception:
        return str(value)
    if np.isnan(value):
        return 'nan'
    if np.isinf(value):
        return 'inf' if value > 0 else '-inf'
    return f"{value:.{digits}f}"

# =========================================================
# 6. Main universal training function
# =========================================================

def Decouple_universal_model(
    Timeseries,
    adj_matrix,
    Dimension,
    delt_t,
    model_name,

    weighted_graph=True,
    normalize_edge_weight=False,
    message_use_full_state=False,
    edge_weight_as_feature=False,

    expression_x=None,
    expression_y=None,
    expression_z=None,
    expression_inter=None,

    true_deriv_external=None,
    sym_deriv_external=None,
    estimate_true_deriv_from_states=False,
    estimate_true_deriv_method='central',
    build_sym_deriv_from_expr=False,

    loss_config=None,

    # Round0/base loss interface.
    # round0_loss_mode 可选: 'state', 'true_deriv', 'state_true_deriv'.
    # round_id>0 时默认使用 round0/base loss + symbolic feedback derivative loss.
    round0_loss_mode='state',
    round0_state_weight_coef=1.0,
    round0_true_deriv_weight_coef=1.0,
    symbolic_feedback_weight_coef=1.0,
    force_symbolic_feedback_after_round0=True,

    loss_type='smooth_l1',
    smooth_l1_beta=1.0,

    multistep_on=False,
    multistep_weight_coef=1.0,
    rollout_steps=1,
    rollout_decay=1.0,

    trian=False,
    prediction=True,
    get_csv_regression=True,
    compare=False,
    compare_rounds=None,

    # Prediction metric interface. Only affects prediction/compare evaluation, not training.
    prediction_steps=200,
    prediction_start_index=0,

    # New round interface
    round_id=0,
    continue_from_round=None,
    first_train=None,
    use_initial_model=None,

    hidden=128,
    msg_dim=1,
    batch_size=None,
    total_epochs=None,
    init_lr=None,
    patience=None,
    test_size=0.2,
    min_delta=None,
    weight_decay=None,
    grad_clip=None,
    monitor_metric=None,
    scheduler=None,
    sym_warmup_epochs=None,
    sym_warmup_start_ratio=None,

    use_sym_coef_net=False,
    sym_coef_min=1e-12,
    sym_coef_max=1e8,

    state_loss_weight_mode='none',

    base_model_dir="../Model_parameters",
    enhanced_model_dir="../Enhanced-Model-parameters",
    csv_dir="../csv-for-expression",
    csv_export_sample_size=5000,
    csv_export_seed=42,
    save_legacy_names=True,
    random_seed=42
):
    """
    round_id 语义：
        round_id=0: 初次训练，从随机初始化开始，保存 round0 模型；
                    loss 可由 round0_loss_mode 选择 state / true_deriv / state_true_deriv。
        round_id=1: 第一次增强训练，默认从 round0 加载，保存 round1 模型；
                    loss = round0/base loss + 符号回归公式回灌导数损失。
        round_id=2: 第二次增强训练/第三次总训练，默认从 round1 加载，保存 round2 模型；
                    loss 仍然 = round0/base loss + 当前 expression_* 对应的符号回灌导数损失。
        round_id=k: 从 round(k-1) 继续增强训练。

    continue_from_round:
        None      -> 默认 round_id-1；
        0/1/2/... -> 明确指定从哪个 round 的模型继续训练。

    训练控制：
        不使用 early stopping；始终完整跑满 total_epochs。
        每当 monitor_metric 刷新最优值时，立即覆盖保存最佳模型。

    预测评估接口：
        prediction_steps: 多步闭环 rollout 预测步数，默认 200；
        prediction_start_index: 测试集中的 rollout 起点索引，默认 0。
        这两个参数只影响 prediction=True 和 compare=True 的指标输出，不影响训练。
    """
    set_random_seed(random_seed)

    if first_train is not None:
        round_id = 0 if bool(first_train) else max(1, int(round_id))
    round_id = int(round_id)

    if continue_from_round is None and round_id > 0:
        continue_from_round = round_id - 1

    strategy = merge_strategy(
        default_train_strategy(round_id=round_id, dimension=Dimension),
        {
            'batch_size': batch_size,
            'total_epochs': total_epochs,
            'init_lr': init_lr,
            'patience': patience,
            'min_delta': min_delta,
            'weight_decay': weight_decay,
            'grad_clip': grad_clip,
            'monitor_metric': monitor_metric,
            'scheduler': scheduler,
            'sym_warmup_epochs': sym_warmup_epochs,
            'sym_warmup_start_ratio': sym_warmup_start_ratio,
        }
    )

    edge_index, edge_weight = get_edge_index_and_weight(
        adj_matrix=adj_matrix,
        weighted_graph=weighted_graph,
        normalize_edge_weight=normalize_edge_weight
    )

    Timeseries = np.asarray(Timeseries, dtype=np.float32)
    num_steps, num_nodes, origin_num_features = Timeseries.shape

    print('---------------------------------------------------------')
    print('时间序列形状：', Timeseries.shape)
    print('邻接矩阵形状：', adj_matrix.shape)
    print('维度：', Dimension)
    print('步长：', delt_t)
    print('训练轮次 round_id：', round_id)
    print('继续训练来源 continue_from_round：', continue_from_round)
    print('损失函数：', loss_type, '| smooth_l1_beta =', smooth_l1_beta)
    print('图类型：', 'Weighted' if weighted_graph else 'Unweighted')
    print('边数：', edge_index.shape[1])
    if edge_weight is not None:
        print('边权统计：min={:.6f}, max={:.6f}, mean={:.6f}'.format(
            edge_weight.min().item(), edge_weight.max().item(), edge_weight.mean().item()
        ))
    print('训练策略：')
    for k, v in strategy.items():
        print(f'  {k}: {v}')
    print('---------------------------------------------------------')

    if loss_config is None:
        loss_config = build_round_loss_config(
            round_id=round_id,
            round0_loss_mode=round0_loss_mode,
            round0_state_weight_coef=round0_state_weight_coef,
            round0_true_deriv_weight_coef=round0_true_deriv_weight_coef,
            symbolic_feedback_weight_coef=symbolic_feedback_weight_coef,
            force_symbolic_feedback_after_round0=force_symbolic_feedback_after_round0
        )
    else:
        # 兼容旧接口：如果用户手动传 loss_config，就尊重手动配置；
        # 但在 round>0 且 force_symbolic_feedback_after_round0=True 时，自动确保启用符号回灌项。
        loss_config = copy.deepcopy(loss_config)
        if round_id > 0 and force_symbolic_feedback_after_round0:
            loss_config['sym_deriv_on'] = True
            loss_config['sym_deriv_weight_coef'] = float(
                loss_config.get('sym_deriv_weight_coef', symbolic_feedback_weight_coef)
            )

    print_loss_config(loss_config)

    true_deriv = None
    sym_deriv = None

    if true_deriv_external is not None:
        true_deriv = np.asarray(true_deriv_external, dtype=np.float32)
        print("已加载外部真值导数，形状:", true_deriv.shape)
    elif estimate_true_deriv_from_states:
        true_deriv = estimate_true_derivative_from_states(Timeseries, delt_t, method=estimate_true_deriv_method)
        print("已由状态估计真值导数，形状:", true_deriv.shape)
    elif bool(loss_config.get('true_deriv_on', False)):
        true_deriv = estimate_true_derivative_from_states(Timeseries, delt_t, method=estimate_true_deriv_method)
        print("true_deriv_on=True，但未提供外部导数；已自动由状态序列差分估计真值导数，形状:", true_deriv.shape)

    if bool(loss_config.get('sym_deriv_on', False)) and sym_deriv_external is None and not build_sym_deriv_from_expr:
        if any(expr is not None for expr in [expression_x, expression_y, expression_z, expression_inter]):
            build_sym_deriv_from_expr = True
            print("sym_deriv_on=True，检测到 expression_*，自动启用 build_sym_deriv_from_expr。")

    if sym_deriv_external is not None:
        sym_deriv = np.asarray(sym_deriv_external, dtype=np.float32)
        print("已加载外部符号导数，形状:", sym_deriv.shape)
    elif build_sym_deriv_from_expr:
        exprs = {
            'expression_x': expression_x,
            'expression_y': expression_y,
            'expression_z': expression_z,
            'expression_inter': expression_inter
        }
        sym_deriv = build_symbolic_derivative_from_expressions(Timeseries, adj_matrix, exprs, Dimension)
        print("已由表达式生成符号导数，形状:", sym_deriv.shape)

    if bool(loss_config.get('true_deriv_on', False)) and true_deriv is None:
        raise ValueError(
            "loss_config['true_deriv_on']=True，但没有提供 true_deriv_external，也无法由状态序列估计真值导数。"
        )

    if bool(loss_config.get('sym_deriv_on', False)) and sym_deriv is None:
        raise ValueError(
            "loss_config['sym_deriv_on']=True，但没有提供 sym_deriv_external，也没有设置 build_sym_deriv_from_expr=True 或提供 expression_*。"
        )

    state_loss_weight = build_state_loss_weight(Timeseries, mode=state_loss_weight_mode)

    print("正在构建图数据集...")
    dataset = build_graph_dataset(
        timeseries=Timeseries,
        edge_index=edge_index,
        edge_weight=edge_weight,
        dimension=Dimension,
        true_deriv=true_deriv,
        sym_deriv=sym_deriv,
        state_loss_weight=state_loss_weight,
        rollout_steps=rollout_steps
    )

    train_dataset, test_dataset = split_dataset(dataset, test_size=test_size)
    trainloader = DataLoader(train_dataset, batch_size=strategy['batch_size'], shuffle=True)
    testloader = DataLoader(test_dataset, batch_size=strategy['batch_size'], shuffle=False)

    model_class = GNN_enhanced_model_Weighted if weighted_graph else GNN_enhanced_model_Unweighted

    if round_id == 0:
        model = model_class(
            n_f=Dimension,
            msg_dim=msg_dim,
            doublendim=Dimension * 2,
            delt_t=delt_t,
            hidden=hidden,
            first_trian=True,
            message_use_full_state=message_use_full_state,
            **({'edge_weight_as_feature': edge_weight_as_feature} if weighted_graph else {})
        ).to(device)
        print("初始化 round0 模型。")
    else:
        src_path = find_existing_model_path(model_name, continue_from_round, base_model_dir, enhanced_model_dir)
        if src_path is None:
            raise FileNotFoundError(
                f"找不到 round{continue_from_round} 模型。请先训练/保存上一轮模型。"
            )
        model = load_model_bundle(src_path).to(device)
        model.first_trian = False
        print(f"成功加载 round{continue_from_round} 模型用于继续增强训练: {src_path}")

    target_paths = get_model_paths(model_name, round_id, base_model_dir, enhanced_model_dir)
    state_dict_path = target_paths['state_dict']
    final_model_path = target_paths['full_model']
    legacy_state_dict_path = target_paths['legacy_state_dict'] if save_legacy_names else None
    legacy_final_model_path = target_paths['legacy_full_model'] if save_legacy_names else None

    # -----------------------------
    # Training
    # -----------------------------
    if trian:
        opt = torch.optim.Adam(
            model.parameters(),
            lr=strategy['init_lr'],
            weight_decay=strategy['weight_decay']
        )

        scheduler_type = str(strategy['scheduler']).lower()
        if scheduler_type == 'onecycle':
            sched = OneCycleLR(
                opt,
                max_lr=strategy['init_lr'],
                steps_per_epoch=max(1, len(trainloader)),
                epochs=strategy['total_epochs'],
                final_div_factor=strategy.get('onecycle_final_div_factor', 1e5),
                pct_start=strategy.get('onecycle_pct_start', 0.2)
            )
        elif scheduler_type == 'plateau':
            sched = ReduceLROnPlateau(
                opt,
                mode='min',
                factor=strategy.get('plateau_factor', 0.5),
                patience=strategy.get('plateau_patience', 30),
                min_lr=strategy.get('min_lr', 1e-6)
            )
        else:
            sched = None

        use_sym_coef_net_flag = (
            round_id > 0
            and bool(loss_config.get('sym_deriv_on', False))
            and bool(use_sym_coef_net)
        )
        sym_coef_net = None
        sym_coef_opt = None
        sym_coef_features = []
        sym_coef_targets = []

        if use_sym_coef_net_flag:
            init_train_base, init_train_sym = measure_train_sym_coef_initial(
                model=model,
                data_loader=trainloader,
                loss_config=loss_config,
                multistep_on=multistep_on,
                multistep_weight_coef=multistep_weight_coef,
                rollout_steps=rollout_steps,
                rollout_decay=rollout_decay,
                loss_type=loss_type,
                smooth_l1_beta=smooth_l1_beta
            )
            init_sym_coef = calc_sym_deriv_coef_target(
                init_train_base,
                init_train_sym,
                coef_min=sym_coef_min,
                coef_max=sym_coef_max
            )
            loss_config['sym_deriv_weight_coef'] = init_sym_coef

            sym_coef_net = SymDerivCoefNet(
                input_dim=6,
                hidden=16,
                coef_min=sym_coef_min,
                coef_max=sym_coef_max
            ).to(device)
            sym_coef_net.reset_to_coef(init_sym_coef)
            sym_coef_opt = torch.optim.Adam(sym_coef_net.parameters(), lr=1e-3, weight_decay=1e-6)

            print("\n" + "=" * 70)
            print("启用神经网络动态拟合 SymDeriv Coef")
            print("SymDeriv Coef 初值 = Train BaseLoss / Train SymDeriv")
            print(f"Initial Train BaseLoss : {init_train_base:.6e}")
            print(f"Initial Train SymDeriv : {init_train_sym:.6e}")
            print(f"Initial SymDeriv Coef  : {loss_config['sym_deriv_weight_coef']:.6e}")
            print("=" * 70 + "\n")

        train_losses = []
        valid_losses = []
        best_monitor = float('inf')
        best_epoch = None

        print(f"开始训练任务: {model_name} | round{round_id}")

        for epoch in range(strategy['total_epochs']):
            model.train()
            train_total = train_state = train_multi = train_true = train_sym = 0.0

            effective_loss_config = get_effective_loss_config(
                loss_config,
                epoch=epoch,
                sym_warmup_epochs=strategy.get('sym_warmup_epochs', 0),
                sym_warmup_start_ratio=strategy.get('sym_warmup_start_ratio', 0.0)
            )

            pbar = tqdm(trainloader, desc=f"Round {round_id} | Epoch {epoch + 1}/{strategy['total_epochs']}", leave=False)
            for ginput in pbar:
                ginput = ginput.to(device)
                opt.zero_grad()

                total_loss, state_loss, multistep_loss, true_d_loss, sym_d_loss = model.loss(
                    ginput,
                    state_on=effective_loss_config['state_on'],
                    true_deriv_on=effective_loss_config['true_deriv_on'],
                    sym_deriv_on=effective_loss_config['sym_deriv_on'],
                    state_weight_coef=effective_loss_config['state_weight_coef'],
                    true_deriv_weight_coef=effective_loss_config['true_deriv_weight_coef'],
                    sym_deriv_weight_coef=effective_loss_config['sym_deriv_weight_coef'],
                    multistep_on=multistep_on,
                    multistep_weight_coef=multistep_weight_coef,
                    rollout_steps=rollout_steps,
                    rollout_decay=rollout_decay,
                    loss_type=loss_type,
                    smooth_l1_beta=smooth_l1_beta
                )

                if torch.isnan(total_loss) or torch.isinf(total_loss):
                    continue

                total_loss.backward()
                if strategy.get('grad_clip', None) is not None and strategy['grad_clip'] > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=strategy['grad_clip'])
                opt.step()

                if scheduler_type == 'onecycle' and sched is not None:
                    sched.step()

                train_total += total_loss.item()
                train_state += state_loss.item()
                train_multi += multistep_loss.item()
                train_true += true_d_loss.item()
                train_sym += sym_d_loss.item()

                pbar.set_postfix({
                    "Tot": f"{total_loss.item():.3e}",
                    "S1": f"{state_loss.item():.3e}",
                    "SM": f"{multistep_loss.item():.3e}",
                    "Td": f"{true_d_loss.item():.3e}",
                    "Sd": f"{sym_d_loss.item():.3e}",
                    "Sc": f"{effective_loss_config.get('sym_deriv_weight_coef', 0.0):.1e}",
                })

            model.eval()
            valid_total = valid_state = valid_multi = valid_true = valid_sym = 0.0
            with torch.no_grad():
                for ginput in testloader:
                    ginput = ginput.to(device)
                    v_total, v_state, v_multi, v_true, v_sym = model.loss(
                        ginput,
                        state_on=effective_loss_config['state_on'],
                        true_deriv_on=effective_loss_config['true_deriv_on'],
                        sym_deriv_on=effective_loss_config['sym_deriv_on'],
                        state_weight_coef=effective_loss_config['state_weight_coef'],
                        true_deriv_weight_coef=effective_loss_config['true_deriv_weight_coef'],
                        sym_deriv_weight_coef=effective_loss_config['sym_deriv_weight_coef'],
                        multistep_on=multistep_on,
                        multistep_weight_coef=multistep_weight_coef,
                        rollout_steps=rollout_steps,
                        rollout_decay=rollout_decay,
                        loss_type=loss_type,
                        smooth_l1_beta=smooth_l1_beta
                    )
                    valid_total += v_total.item()
                    valid_state += v_state.item()
                    valid_multi += v_multi.item()
                    valid_true += v_true.item()
                    valid_sym += v_sym.item()

            metrics = {
                'train_total': train_total / max(1, len(trainloader)),
                'train_state': train_state / max(1, len(trainloader)),
                'train_multi': train_multi / max(1, len(trainloader)),
                'train_true': train_true / max(1, len(trainloader)),
                'train_sym': train_sym / max(1, len(trainloader)),
                'valid_total': valid_total / max(1, len(testloader)),
                'valid_state': valid_state / max(1, len(testloader)),
                'valid_multi': valid_multi / max(1, len(testloader)),
                'valid_true': valid_true / max(1, len(testloader)),
                'valid_sym': valid_sym / max(1, len(testloader)),
            }

            # base loss = round0/base loss，不包含符号回灌项；
            # round>=1 的 total = base loss + sym loss。
            metrics['train_base'] = 0.0
            metrics['valid_base'] = 0.0
            if effective_loss_config.get('state_on', False):
                metrics['train_base'] += effective_loss_config['state_weight_coef'] * metrics['train_state']
                metrics['valid_base'] += effective_loss_config['state_weight_coef'] * metrics['valid_state']
            if bool(multistep_on):
                metrics['train_base'] += multistep_weight_coef * metrics['train_multi']
                metrics['valid_base'] += multistep_weight_coef * metrics['valid_multi']
            if effective_loss_config.get('true_deriv_on', False):
                metrics['train_base'] += effective_loss_config['true_deriv_weight_coef'] * metrics['train_true']
                metrics['valid_base'] += effective_loss_config['true_deriv_weight_coef'] * metrics['valid_true']

            train_losses.append(metrics['train_total'])
            valid_losses.append(metrics['valid_total'])

            if use_sym_coef_net_flag:
                coef_feature = build_sym_coef_feature(
                    train_one_step=metrics['train_base'],
                    train_sym_deriv=metrics['train_sym'],
                    valid_one_step=metrics['valid_base'],
                    valid_sym_deriv=metrics['valid_sym'],
                    current_sym_coef=loss_config['sym_deriv_weight_coef'],
                    epoch=epoch,
                    total_epochs=strategy['total_epochs']
                )
                target_sym_coef = calc_sym_deriv_coef_target(
                    metrics['train_base'],
                    metrics['train_sym'],
                    coef_min=sym_coef_min,
                    coef_max=sym_coef_max
                )
                target_log_coef = torch.tensor([np.log(target_sym_coef)], dtype=torch.float32, device=device)

                sym_coef_features.append(coef_feature.detach())
                sym_coef_targets.append(target_log_coef.detach())

                history_x = torch.cat(sym_coef_features[-100:], dim=0)
                history_y = torch.cat(sym_coef_targets[-100:], dim=0)

                sym_coef_net.train()
                for _ in range(20):
                    pred_log_coef = sym_coef_net(history_x)
                    coef_fit_loss = torch.mean((pred_log_coef - history_y) ** 2)
                    sym_coef_opt.zero_grad()
                    coef_fit_loss.backward()
                    torch.nn.utils.clip_grad_norm_(sym_coef_net.parameters(), max_norm=1.0)
                    sym_coef_opt.step()

                sym_coef_net.eval()
                with torch.no_grad():
                    next_log_coef = sym_coef_net(coef_feature).item()
                    next_sym_coef = float(np.exp(next_log_coef))
                    next_sym_coef = float(np.clip(next_sym_coef, sym_coef_min, sym_coef_max))

                loss_config['sym_deriv_weight_coef'] = next_sym_coef

            monitor = monitor_value_from_metrics(metrics, strategy['monitor_metric'])

            if scheduler_type == 'plateau' and sched is not None:
                sched.step(monitor)

            improved = monitor < best_monitor - strategy['min_delta']
            if improved:
                best_monitor = monitor
                best_epoch = epoch + 1
                save_model_bundle(
                    model,
                    state_dict_path=state_dict_path,
                    final_model_path=final_model_path,
                    legacy_state_dict_path=legacy_state_dict_path,
                    legacy_final_model_path=legacy_final_model_path
                )

            if (epoch + 1) % 10 == 0 or epoch == 0 or improved:
                print(f"\n--- Round {round_id} | Epoch {epoch + 1:04d} ---")
                print(f"Train Total     : {metrics['train_total']:.6e}")
                print(f"Valid Total     : {metrics['valid_total']:.6e}")
                print(f"Train BaseLoss  : {metrics['train_base']:.6e}")
                print(f"Train OneStep   : {metrics['train_state']:.6e}")
                print(f"Train MultiStep : {metrics['train_multi']:.6e}")
                print(f"Train TrueDeriv : {metrics['train_true']:.6e}")
                print(f"Train SymDeriv  : {metrics['train_sym']:.6e}")
                print(f"Valid BaseLoss  : {metrics['valid_base']:.6e}")
                print(f"Valid OneStep   : {metrics['valid_state']:.6e}")
                print(f"Valid SymDeriv  : {metrics['valid_sym']:.6e}")
                print(f"Monitor         : {monitor:.6e} ({strategy['monitor_metric']})")
                print(f"Best Monitor    : {best_monitor:.6e} (epoch {best_epoch})")
                print(f"Saved Best      : {improved}")
                if bool(loss_config.get('sym_deriv_on', False)):
                    print(f"Base Sym Coef   : {loss_config['sym_deriv_weight_coef']:.6e}")
                    print(f"Eff. Sym Coef   : {effective_loss_config['sym_deriv_weight_coef']:.6e}")
                print(f"LR              : {opt.param_groups[0]['lr']:.3e}")

        print(f"\n[Training Finished] round{round_id} 已完整训练 {epoch + 1} 个 epoch；未使用 early stopping。")
        if best_epoch is not None:
            print(f"最佳模型来自 epoch {best_epoch}，{strategy['monitor_metric']} = {best_monitor:.6e}")

        # If training ended before any improvement due to unusual numerical cases, save current model.
        if not os.path.exists(final_model_path):
            print("警告：训练期间未保存最佳模型，保存当前模型。")
            save_model_bundle(
                model,
                state_dict_path=state_dict_path,
                final_model_path=final_model_path,
                legacy_state_dict_path=legacy_state_dict_path,
                legacy_final_model_path=legacy_final_model_path
            )

        plt.figure(figsize=(10, 5))
        plt.plot(train_losses, label='Train Total Loss')
        plt.plot(valid_losses, label='Valid Total Loss')
        plt.yscale('symlog')
        plt.title(f"Training Curve - {model_name} - round{round_id}")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()

    # -----------------------------
    # Load current round model for prediction/export/compare
    # -----------------------------
    current_model_path = find_existing_model_path(model_name, round_id, base_model_dir, enhanced_model_dir)
    if current_model_path is not None:
        model = load_model_bundle(current_model_path).to(device)
        print(f"成功加载 round{round_id} 模型: {current_model_path}")
    else:
        print(f"警告: 未找到 round{round_id} 模型文件，使用当前内存模型继续。")

    # -----------------------------
    # Prediction
    # -----------------------------
    if prediction:
        model.eval()
        X_all = Timeseries[:-1]
        y_all = Timeseries[1:]
        split_idx = int(len(X_all) * (1 - test_size))
        X_test = X_all[split_idx:]
        y_test = y_all[split_idx:]

        pred_start_idx = int(prediction_start_index)
        if pred_start_idx < 0:
            raise ValueError(f"prediction_start_index 必须 >= 0，当前为 {prediction_start_index}")
        if pred_start_idx >= len(X_test):
            raise ValueError(
                f"prediction_start_index={pred_start_idx} 超出测试集范围，测试集长度为 {len(X_test)}"
            )

        requested_steps = int(prediction_steps)
        if requested_steps <= 0:
            raise ValueError(f"prediction_steps 必须为正整数，当前为 {prediction_steps}")

        steps_to_plot = min(requested_steps, len(X_test) - pred_start_idx)
        print('预测起点 prediction_start_index:', pred_start_idx)
        print('多步闭环预测步数 prediction_steps:', steps_to_plot, '| requested:', requested_steps)

        true_trajectory = y_test[pred_start_idx:pred_start_idx + steps_to_plot]
        pred_trajectory = []
        current_input = torch.tensor(X_test[pred_start_idx], dtype=torch.float32, device=device)

        with torch.no_grad():
            for _ in range(steps_to_plot):
                output = model(current_input, edge_index, edge_weight=edge_weight) if edge_weight is not None else model(current_input, edge_index)
                next_pos = torch.cat(output[:Dimension], dim=1)
                pred_trajectory.append(next_pos.cpu().numpy())
                current_input = next_pos

        pred_trajectory = np.array(pred_trajectory)
        dim_labels = get_dimension_labels(Dimension)

        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        axes = axes.flatten()
        for i in range(min(4, pred_trajectory.shape[1])):
            for d in range(Dimension):
                axes[i].plot(true_trajectory[:, i, d], '--', alpha=0.5, label=f'True {dim_labels[d]}' if i == 0 else None)
                axes[i].plot(pred_trajectory[:, i, d], label=f'Pred {dim_labels[d]}' if i == 0 else None)
            axes[i].set_title(f'Node {i} | round{round_id}')
            axes[i].grid(True, alpha=0.3)
        if len(axes) > 0:
            axes[0].legend(fontsize=8)
        plt.tight_layout()
        plt.show()

        pred_metrics = compute_rollout_prediction_metrics(pred_trajectory, true_trajectory)
        cumulative_error_per_dim = pred_metrics['cumulative_error_per_dim']
        avg_cumulative_error = pred_metrics['avg_cumulative_error']

        plt.figure(figsize=(8, 5))
        for d in range(Dimension):
            plt.plot(cumulative_error_per_dim[:, d], label=f'{dim_labels[d]} Cum. MAE')
        plt.plot(avg_cumulative_error, 'k--', linewidth=2, label='Avg Cum. MAE')
        plt.xlabel('Time Steps')
        plt.ylabel('Cumulative MAE')
        plt.title(f'Error Accumulation Over Time - round{round_id}')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()

        print('\n' + '=' * 80)
        print(f'round{round_id} 预测误差分析')
        print('=' * 80)
        print(f'测试集 rollout 起点索引          : {pred_start_idx}')
        print(f'闭环 rollout 步数 H             : {pred_metrics["H"]}')
        print(f'节点数 N                         : {pred_metrics["N"]}')
        print(f'状态维度 D                       : {pred_metrics["D"]}')
        print('-' * 80)
        print('一、起点第 1 步 one-step 预测指标（输入真实 X_test[start]，预测下一步）')
        print(f'One-step MAE                     : {_fmt_float(pred_metrics["one_step_mae"])}')
        print(f'One-step MSE                     : {_fmt_float(pred_metrics["one_step_mse"])}')
        print(f'One-step RMSE                    : {_fmt_float(pred_metrics["one_step_rmse"])}')
        print(f'One-step R2                      : {_fmt_float(pred_metrics["one_step_r2"])}')
        for d_idx, label in enumerate(dim_labels):
            print(
                f'  维度 {label} One-step MAE/MSE/RMSE/R2: '
                f'{_fmt_float(pred_metrics["one_step_mae_per_dim"][d_idx])} / '
                f'{_fmt_float(pred_metrics["one_step_mse_per_dim"][d_idx])} / '
                f'{_fmt_float(pred_metrics["one_step_rmse_per_dim"][d_idx])} / '
                f'{_fmt_float(pred_metrics["one_step_r2_per_dim"][d_idx])}'
            )
        print('-' * 80)
        print(f'二、Rollout-{pred_metrics["H"]} 闭环多步预测整体指标')
        print(f'Rollout-{pred_metrics["H"]} MAE                 : {_fmt_float(pred_metrics["rollout_mae"])}')
        print(f'Rollout-{pred_metrics["H"]} MSE                 : {_fmt_float(pred_metrics["rollout_mse"])}')
        print(f'Rollout-{pred_metrics["H"]} RMSE                : {_fmt_float(pred_metrics["rollout_rmse"])}')
        print(f'Rollout-{pred_metrics["H"]} R2                  : {_fmt_float(pred_metrics["rollout_r2"])}')
        print('-' * 80)
        print('指定预测步数的 MAE（MAE@K 为第 K 步；Rollout-K MAE 为前 K 步整体平均）')
        for horizon in [20, 50, 100, 200]:
            if pred_metrics['H'] >= horizon:
                mae_at_horizon = pred_metrics['step_mae'][horizon - 1]
                rollout_horizon_mae = float(np.mean(pred_metrics['step_mae'][:horizon]))
                print(
                    f'MAE@{horizon:<3d} / Rollout-{horizon:<3d} MAE       : '
                    f'{_fmt_float(mae_at_horizon)} / {_fmt_float(rollout_horizon_mae)}'
                )
            else:
                print(
                    f'MAE@{horizon:<3d} / Rollout-{horizon:<3d} MAE       : '
                    f'N/A（当前仅预测 {pred_metrics["H"]} 步）'
                )
        print('-' * 80)
        print(f'ADE, Average Displacement Error : {_fmt_float(pred_metrics["ade"])}')
        print(f'FDE, Final Displacement Error   : {_fmt_float(pred_metrics["fde"])}')
        print(f'Final-step MAE                  : {_fmt_float(pred_metrics["final_step_mae"])}')
        print(f'Final-step MSE                  : {_fmt_float(pred_metrics["final_step_mse"])}')
        print(f'Final-step RMSE                 : {_fmt_float(pred_metrics["final_step_rmse"])}')
        print(f'Final-step R2                   : {_fmt_float(pred_metrics["final_step_r2"])}')
        print(f'Final Avg Cumulative MAE        : {_fmt_float(avg_cumulative_error[-1])}')
        print('-' * 80)
        print('三、按维度统计的 rollout 指标')
        for d_idx, label in enumerate(dim_labels):
            print(
                f'维度 {label} Rollout MAE/MSE/RMSE/R2: '
                f'{_fmt_float(pred_metrics["mae_per_dim"][d_idx])} / '
                f'{_fmt_float(pred_metrics["mse_per_dim"][d_idx])} / '
                f'{_fmt_float(pred_metrics["rmse_per_dim"][d_idx])} / '
                f'{_fmt_float(pred_metrics["r2_per_dim"][d_idx])}'
            )
            print(f'维度 {label} Final Cumulative MAE : {_fmt_float(cumulative_error_per_dim[-1, d_idx])}')
        print('=' * 80 + '\n')

    # -----------------------------
    # Export current round CSV for symbolic regression
    # -----------------------------
    csv_path = None
    if get_csv_regression:
        csv_path = export_symbolic_regression_csv(
            model=model,
            Timeseries=Timeseries,
            adj_matrix=adj_matrix,
            Dimension=Dimension,
            model_name=model_name,
            round_id=round_id,
            csv_dir=csv_dir,
            weighted_graph=weighted_graph,
            sample_size=csv_export_sample_size,
            seed=csv_export_seed
        )

    # -----------------------------
    # Compare arbitrary rounds
    # -----------------------------
    if compare:
        if compare_rounds is None:
            compare_rounds = list(range(0, round_id + 1)) if round_id > 0 else [0]

        X_all = Timeseries[:-1]
        y_all = Timeseries[1:]
        split_idx = int(len(X_all) * (1 - test_size))
        X_test = X_all[split_idx:]
        y_test = y_all[split_idx:]

        pred_start_idx = int(prediction_start_index)
        if pred_start_idx < 0:
            raise ValueError(f"prediction_start_index 必须 >= 0，当前为 {prediction_start_index}")
        if pred_start_idx >= len(X_test):
            raise ValueError(
                f"prediction_start_index={pred_start_idx} 超出测试集范围，测试集长度为 {len(X_test)}"
            )

        requested_steps = int(prediction_steps)
        if requested_steps <= 0:
            raise ValueError(f"prediction_steps 必须为正整数，当前为 {prediction_steps}")
        steps_to_plot = min(requested_steps, len(X_test) - pred_start_idx)
        true_trajectory = y_test[pred_start_idx:pred_start_idx + steps_to_plot]
        dim_labels = get_dimension_labels(Dimension)

        results = {}
        for rid in compare_rounds:
            path = find_existing_model_path(model_name, rid, base_model_dir, enhanced_model_dir)
            if path is None:
                print(f"警告: 找不到 round{rid} 模型，跳过比较。")
                continue

            m = load_model_bundle(path).to(device)
            m.eval()
            current_input = torch.tensor(X_test[pred_start_idx], dtype=torch.float32, device=device)
            pred_trajectory = []

            with torch.no_grad():
                for _ in range(steps_to_plot):
                    output = m(current_input, edge_index, edge_weight=edge_weight) if edge_weight is not None else m(current_input, edge_index)
                    next_pos = torch.cat(output[:Dimension], dim=1)
                    pred_trajectory.append(next_pos.cpu().numpy())
                    current_input = next_pos

            pred_arr = np.array(pred_trajectory)
            pred_metrics = compute_rollout_prediction_metrics(pred_arr, true_trajectory)

            results[f'round{rid}'] = {
                'pred': pred_arr,
                'cum_err': pred_metrics['cumulative_error_per_dim'],
                'avg_cum_err': pred_metrics['avg_cumulative_error'],
                'metrics': pred_metrics,
                'mae': pred_metrics['rollout_mae'],
                'true': true_trajectory
            }

        if len(results) > 0:
            plt.figure(figsize=(14, 6))
            node_idx = 0

            plt.subplot(1, 2, 1)
            if Dimension == 1:
                t_axis = np.arange(steps_to_plot) * delt_t
                plt.plot(t_axis, true_trajectory[:, node_idx, 0], 'k--', alpha=0.4, label='Ground Truth')
                for label, item in results.items():
                    plt.plot(t_axis, item['pred'][:, node_idx, 0], label=label, alpha=0.8)
                plt.ylabel('State Value')
                plt.xlabel('Time')
                plt.title(f'Time Series Comparison (Node {node_idx})')
            else:
                plt.plot(true_trajectory[:, node_idx, 0], true_trajectory[:, node_idx, 1],
                         'k--', alpha=0.4, label='Ground Truth')
                for label, item in results.items():
                    plt.plot(item['pred'][:, node_idx, 0], item['pred'][:, node_idx, 1], label=label, alpha=0.8)
                plt.xlabel(dim_labels[0])
                plt.ylabel(dim_labels[1])
                plt.title(f'Phase Portrait Comparison (Node {node_idx})')

            plt.legend()
            plt.grid(True, alpha=0.3)

            plt.subplot(1, 2, 2)
            for label, item in results.items():
                plt.plot(item['avg_cum_err'], label=f'{label} Avg Cum MAE')
            plt.yscale('log')
            plt.title('Error Accumulation (Log Scale)')
            plt.xlabel('Time Steps')
            plt.ylabel('Average Cumulative MAE')
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.show()

            print('\n' + '=' * 120)
            print(f"Compare Rollout Metrics | start_index={pred_start_idx} | H={steps_to_plot}")
            print(f"{'Metric':<34}" + ''.join([f" | {k:<14}" for k in results.keys()]))
            print('-' * 120)

            def _print_compare_row(metric_name, key):
                print(
                    f"{metric_name:<34}" +
                    ''.join([f" | {_fmt_float(v['metrics'][key]):<14}" for v in results.values()])
                )

            _print_compare_row('One-step MAE', 'one_step_mae')
            _print_compare_row('One-step MSE', 'one_step_mse')
            _print_compare_row('One-step RMSE', 'one_step_rmse')
            _print_compare_row('One-step R2', 'one_step_r2')
            _print_compare_row('Rollout MAE', 'rollout_mae')
            _print_compare_row('Rollout MSE', 'rollout_mse')
            _print_compare_row('Rollout RMSE', 'rollout_rmse')
            _print_compare_row('Rollout R2', 'rollout_r2')
            for horizon in [20, 50, 100, 200]:
                print(
                    f"{f'MAE@{horizon}':<34}" +
                    ''.join([
                        f" | {_fmt_float(v['metrics']['step_mae'][horizon - 1]) if v['metrics']['H'] >= horizon else 'N/A':<14}"
                        for v in results.values()
                    ])
                )
                print(
                    f"{f'Rollout-{horizon} MAE':<34}" +
                    ''.join([
                        f" | {_fmt_float(np.mean(v['metrics']['step_mae'][:horizon])) if v['metrics']['H'] >= horizon else 'N/A':<14}"
                        for v in results.values()
                    ])
                )
            _print_compare_row('Final-step MAE', 'final_step_mae')
            _print_compare_row('Final-step RMSE', 'final_step_rmse')
            _print_compare_row('Final-step R2', 'final_step_r2')
            _print_compare_row('ADE', 'ade')
            _print_compare_row('FDE', 'fde')
            print(
                f"{'Final Avg Cumulative MAE':<34}" +
                ''.join([f" | {_fmt_float(v['avg_cum_err'][-1]):<14}" for v in results.values()])
            )
            print('=' * 120 + '\n')

    return {
        'model': model,
        'model_path': final_model_path,
        'state_dict_path': state_dict_path,
        'csv_path': csv_path,
        'round_id': round_id,
        'strategy': strategy,
    }


# =========================================================
# 7. Convenience wrapper for sequential enhancement rounds
# =========================================================

def run_multiround_training(
    Timeseries,
    adj_matrix,
    Dimension,
    delt_t,
    model_name,
    round_expression_configs,
    common_kwargs=None
):
    """
    连续多轮训练的封装。

    round_expression_configs 示例：
        [
            {'round_id': 0, 'train': True, 'build_sym_deriv_from_expr': False},
            {'round_id': 1, 'continue_from_round': 0,
             'expression_x': '...', 'expression_inter': '...', 'build_sym_deriv_from_expr': True},
            {'round_id': 2, 'continue_from_round': 1,
             'expression_x': '...', 'expression_inter': '...', 'build_sym_deriv_from_expr': True},
        ]

    注意：真正严谨的流程是：每轮增强训练后先导出 CSV，再用 PSRN/PySR/SINDy 得到新表达式，
    然后再手动填写下一轮的 expression_x/y/z/inter。
    """
    if common_kwargs is None:
        common_kwargs = {}

    outputs = []
    for cfg in round_expression_configs:
        cfg = copy.deepcopy(cfg)
        rid = cfg.pop('round_id')
        result = Decouple_universal_model(
            Timeseries=Timeseries,
            adj_matrix=adj_matrix,
            Dimension=Dimension,
            delt_t=delt_t,
            model_name=model_name,
            round_id=rid,
            **common_kwargs,
            **cfg
        )
        outputs.append(result)
    return outputs


# =========================================================
# 8. Example main
# =========================================================

if __name__ == "__main__":
    # 可选：Lorenz_BA / Rossler_BA / Epi_BA / Gene_BA
    # use_case = "Lorenz_BA"
    use_case = "Rossler_BA"
    # use_case = "Gene_BA"
    # use_case = "Epi_BA"
    # use_case = "HindmarshRose_BA"
    # use_case = "VanDerPol_BA"
    # 运行模式：
    #   "round0_train"       -> 初次训练，并导出 round0 CSV
    #   "round1_enhance"     -> 从 round0 继续做第一次增强，并导出 round1 CSV
    #   "round2_enhance"     -> 从 round1 继续做第二次增强，即第三次总训练，并导出 round2 CSV
    # RUN_MODE = "round0_train"
    RUN_MODE = "round1_enhance"

    if use_case == "Lorenz_BA":
        model_name = "Lorenz_BA_unweighted"
        Adj = pd.read_csv('../Topoloogy/ba_adjacency_matrix.csv', header=None).values
        Timeseries = pd.read_csv('../Synthetic_data/lorenz_ba_state.csv').values.reshape(-1, 20, 3)
        Dimension = 3
        delt_t = 0.01
        weighted_graph = False

        expression_x = "-10.0*x + 10.0*y"

        expression_y = "28*x - y - 1.0*x*z"

        expression_z = "x*y - 2.66667*z"

        expression_inter = "0.1000000*x_2"

    elif use_case == "Rossler_BA":
        model_name = "Rossler_BA_unweighted"
        Adj = pd.read_csv('../Topoloogy/ba_adjacency_matrix.csv', header=None).values
        Timeseries = pd.read_csv('../Synthetic_data/rossler_ba_state.csv').values.reshape(-1, 20, 3)
        Dimension = 3
        delt_t = 0.01
        weighted_graph = False
        expression_x = "-0.998666944043*y - 0.997402193745*z"
        expression_y = "0.994197702166*x + 0.348606323186*y"
        expression_z = "0.993412931559*x*z - 5.79539553226*z"
        expression_inter = "-0.0998537422339 * x_1 + 0.0996544598303 * x_2"

    elif use_case == "Epi_BA":
        model_name = "Epi_BA_unweighted"
        Adj = pd.read_csv('../Topoloogy/ba_adjacency_matrix.csv', header=None).values
        Timeseries = pd.read_csv('../Synthetic_data/epi_ba_state.csv').values.reshape(-1, 20, 1)
        Dimension = 1
        delt_t = 0.001
        weighted_graph = False
        # expression_x = "-1.000428 * x"
        # expression_y = None
        # expression_z = None
        # expression_inter = "0.0999 * x_2 - 0.099 * x_2 * x_1"

    elif use_case == "Gene_BA":
        model_name = "Gene_BA_unweighted"
        Adj = pd.read_csv('../Topoloogy/ba_adjacency_matrix.csv', header=None).values
        Timeseries = pd.read_csv('../Synthetic_data/gene_ba_state.csv').values.reshape(-1, 20, 1)
        Dimension = 1
        delt_t = 0.01
        weighted_graph = False
        expression_x = "-1.0 * x"
        expression_y = None
        expression_z = None
        expression_inter = "0.1 * x_2 * x_2 /(1 + x_2 * x_2)"


    elif use_case == "HindmarshRose_BA":
        model_name = "HindmarshRose_BA_unweighted"
        Adj = pd.read_csv(
            "../Topoloogy/ba_adjacency_matrix.csv",
            header=None
        ).values
        Timeseries = pd.read_csv(
            "../Synthetic_data/hindmarsh_rose_ba_state.csv"
        ).values.reshape(-1, Adj.shape[0], 3)

        Dimension = 3
        delt_t = 0.01
        weighted_graph = False

        expression_x = "y - x**3 + 3.0*x**2 - z + 3.25"
        expression_y = "1.0 - 5.0*x**2 - y"
        expression_z = "0.024*x + 0.0384 - 0.006*z"
        expression_inter = "0.1*(x_2 - x_1)"

    elif use_case == "VanDerPol_BA":
        model_name = "VanDerPol_BA_unweighted"
        Adj = pd.read_csv('../Topoloogy/ba_adjacency_matrix.csv', header=None).values
        Timeseries = pd.read_csv('../Synthetic_data/vdp_ba_state.csv').values.reshape(-1, 20, 2)

        Dimension = 2
        delt_t = 0.01
        weighted_graph = False

        expression_x = "y"
        expression_y = "1.0 * (1 - x**2) * y - x"
        expression_z = None
        expression_inter = "0.03 * (x_2 - x_1)"

    else:
        raise ValueError(f"未知 use_case: {use_case}")

    if RUN_MODE == "round0_train":
        loss_config = {
            'state_on': True,
            'true_deriv_on': False,
            'sym_deriv_on': False,
            'state_weight_coef': 1.0,
            'true_deriv_weight_coef': 0.0,
            'sym_deriv_weight_coef': 0.0
        }
        Decouple_universal_model(
            Timeseries=Timeseries,
            adj_matrix=Adj,
            Dimension=Dimension,
            delt_t=delt_t,
            model_name=model_name,
            weighted_graph=weighted_graph,
            normalize_edge_weight=False,
            message_use_full_state=False,
            expression_x=expression_x,
            expression_y=expression_y,
            expression_z=expression_z,
            expression_inter=expression_inter,
            build_sym_deriv_from_expr=False,
            loss_config=loss_config,
            loss_type='smooth_l1',
            smooth_l1_beta=1.0,
            multistep_on=False,
            multistep_weight_coef=0.05,
            rollout_steps=3,
            rollout_decay=0.8,
            trian=0,
            prediction=True,
            prediction_steps=200,
            prediction_start_index=0,
            get_csv_regression=0,
            compare=False,
            round_id=0,
            hidden=128,
            msg_dim=1,
            test_size=0.2,
            csv_export_sample_size=100000,
        )

    elif RUN_MODE == "round1_enhance":
        loss_config = {
            'state_on': True,
            'true_deriv_on': False,
            'sym_deriv_on': True,
            'state_weight_coef': 1.0,
            'true_deriv_weight_coef': 0.0,
            # 会被 SymDerivCoefNet 初始化为 Train OneStep / Train SymDeriv
            'sym_deriv_weight_coef': 1e-8            #lorenz:5e-7
        }
        Decouple_universal_model(
            Timeseries=Timeseries,
            adj_matrix=Adj,
            Dimension=Dimension,
            delt_t=delt_t,
            model_name=model_name,
            weighted_graph=weighted_graph,
            normalize_edge_weight=False,
            message_use_full_state=False,
            expression_x=expression_x,
            expression_y=expression_y,
            expression_z=expression_z,
            expression_inter=expression_inter,
            build_sym_deriv_from_expr=0,
            loss_config=loss_config,
            loss_type='smooth_l1',
            smooth_l1_beta=1.0,
            multistep_on=False,
            multistep_weight_coef=0.03,
            rollout_steps=3,
            rollout_decay=0.8,
            trian=0,
            prediction=True,
            prediction_steps=200,
            prediction_start_index=0,
            get_csv_regression=0,
            compare=True,
            compare_rounds=[0, 1],
            round_id=1,
            continue_from_round=0,
            hidden=128,
            msg_dim=1,
            test_size=0.2,
            csv_export_sample_size=5000,
            monitor_metric='valid_state',
            use_sym_coef_net=0,
        )

    elif RUN_MODE == "round2_enhance":
        # 第三次总训练接口：
        # 1) 先对 round1 CSV 做符号回归；
        # 2) 把新的表达式填到 expression_x/y/z/inter；
        # 3) 设置 round_id=2, continue_from_round=1。
        loss_config = {
            'state_on': True,
            'true_deriv_on': False,
            'sym_deriv_on': True,
            'state_weight_coef': 1.0,
            'true_deriv_weight_coef': 0.0,
            'sym_deriv_weight_coef': 1.0
        }
        Decouple_universal_model(
            Timeseries=Timeseries,
            adj_matrix=Adj,
            Dimension=Dimension,
            delt_t=delt_t,
            model_name=model_name,
            weighted_graph=weighted_graph,
            normalize_edge_weight=False,
            message_use_full_state=False,
            # expression_x=expression_x,
            # expression_y=expression_y,
            # expression_z=expression_z,
            # expression_inter=expression_inter,
            build_sym_deriv_from_expr=True,
            loss_config=loss_config,
            loss_type='smooth_l1',
            smooth_l1_beta=1.0,
            multistep_on=False,
            multistep_weight_coef=0.02,
            rollout_steps=3,
            rollout_decay=0.8,
            trian=True,
            prediction=True,
            prediction_steps=200,
            prediction_start_index=0,
            get_csv_regression=True,
            compare=True,
            compare_rounds=[0, 1, 2],
            round_id=2,
            continue_from_round=1,
            hidden=128,
            msg_dim=1,
            test_size=0.2,
            csv_export_sample_size=5000,
        )

    else:
        raise ValueError(f"未知 RUN_MODE: {RUN_MODE}")
