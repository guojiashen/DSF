#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
独立测试脚本：加载 train_all_edges_multiround.py 保存的 round 模型，
在与原训练脚本完全一致的测试集切分上执行闭环 rollout，并保存：

1. 每个测试起点的 MAE 指标矩阵：
   round_id, round_tag, test_start_index, global_state_index,
   MAE@1, MAE@20, MAE@50, MAE@100, MAE@200

2. 按 round 汇总的 round × horizon 均值矩阵。

3. 每个 round 的均值、标准差、中位数、最小值和最大值。

4. NPZ 原始矩阵，便于后续 NumPy/Matplotlib 处理。

默认配置对应：
    model_name = Lorenz_BA_unweighted
    test_size  = 0.2
    horizons   = 1, 20, 50, 100, 200
    round      = 0

该脚本只加载模型和测试，不会重新训练。

重要：
- 请将本文件与 GNN_models_smoothl1_multiround.py 放在同一个目录，
  或确保该模型文件所在目录已加入 PYTHONPATH。
- 测试集切分严格复现原训练脚本：
      X_all = Timeseries[:-1]
      y_all = Timeseries[1:]
      split_idx = int(len(X_all) * (1 - test_size))
      X_test = X_all[split_idx:]
      y_test = y_all[split_idx:]
- MAE@H 是从真实测试状态开始，自回归闭环预测到第 H 步后的
  所有节点、所有状态维度的平均绝对误差。
"""

import argparse
import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

# 加载 torch.save(model, ...) 完整模型时，必须能够导入这些类。
from GNN_models_smoothl1_multiround import (
    GNN_enhanced_model_Unweighted,
    GNN_enhanced_model_Weighted,
)


DEFAULT_HORIZONS = (1, 20, 50, 100, 200)


def set_random_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def torch_load_compat(path: Path, device: torch.device):
    """兼容新旧 PyTorch 的 torch.load。"""
    try:
        return torch.load(str(path), map_location=device, weights_only=False)
    except TypeError:
        return torch.load(str(path), map_location=device)


def get_round_model_paths(
    model_name: str,
    round_id: int,
    base_model_dir: Path,
    enhanced_model_dir: Path,
) -> Dict[str, List[Path]]:
    """与 train_all_edges_multiround.py 的模型命名保持一致。"""
    round_id = int(round_id)

    if round_id == 0:
        return {
            "full_model": [
                base_model_dir / f"{model_name}_round0_dyn_model.pth",
                base_model_dir / f"{model_name}_dyn_model.pth",
            ],
            "state_dict": [
                base_model_dir / f"{model_name}_round0_model_state_dict.pth",
                base_model_dir / f"{model_name}_model_state_dict.pth",
            ],
        }

    full_candidates = [
        enhanced_model_dir / f"{model_name}_round{round_id}_enhanced_model.pth"
    ]
    state_candidates = [
        enhanced_model_dir
        / f"{model_name}_round{round_id}_enhanced_model_state_dict.pth"
    ]

    # 原训练脚本只为 round1 保存了 legacy 名称。
    if round_id == 1:
        full_candidates.append(
            enhanced_model_dir / f"{model_name}_enhanced_model.pth"
        )
        state_candidates.append(
            enhanced_model_dir / f"{model_name}_enhanced_model_state_dict.pth"
        )

    return {
        "full_model": full_candidates,
        "state_dict": state_candidates,
    }


def parse_model_path_overrides(values: Optional[Sequence[str]]) -> Dict[int, Path]:
    """
    解析：
        --model-path 0=/path/to/round0.pth
        --model-path 1=/path/to/round1.pth
    """
    result: Dict[int, Path] = {}
    if not values:
        return result

    for item in values:
        if "=" not in item:
            raise ValueError(
                f"--model-path 格式错误：{item!r}。"
                "正确格式为 ROUND_ID=/path/model.pth"
            )
        round_text, path_text = item.split("=", 1)
        result[int(round_text.strip())] = Path(path_text.strip()).expanduser()
    return result


def infer_graph_mode_from_name(model_name: str) -> str:
    lower = model_name.lower()
    if "unweighted" in lower:
        return "unweighted"
    if "weighted" in lower:
        return "weighted"
    raise ValueError(
        "无法由 model_name 自动判断图类型。请显式传入 "
        "--graph-mode unweighted 或 --graph-mode weighted。"
    )


def construct_model_for_state_dict(
    state_dict: Dict[str, torch.Tensor],
    dimension: int,
    delt_t: float,
    graph_mode: str,
    hidden: Optional[int],
    message_use_full_state: bool,
    edge_weight_as_feature: bool,
) -> torch.nn.Module:
    """完整模型不存在时，使用 state_dict 重建模型。"""
    if hidden is None:
        key = "msg_fnc.0.weight"
        if key not in state_dict:
            raise KeyError(
                f"无法从 state_dict 推断 hidden：缺少键 {key!r}。"
                "请显式传入 --hidden。"
            )
        hidden = int(state_dict[key].shape[0])

    final_msg_key = "msg_fnc.6.weight"
    if final_msg_key not in state_dict:
        raise KeyError(
            f"无法从 state_dict 推断 msg_dim：缺少键 {final_msg_key!r}。"
        )
    msg_dim = int(state_dict[final_msg_key].shape[0])

    common = dict(
        n_f=dimension,
        msg_dim=msg_dim,
        doublendim=dimension * 2,
        delt_t=delt_t,
        hidden=hidden,
        first_trian=False,
        message_use_full_state=message_use_full_state,
    )

    if graph_mode == "weighted":
        model = GNN_enhanced_model_Weighted(
            **common,
            edge_weight_as_feature=edge_weight_as_feature,
        )
    elif graph_mode == "unweighted":
        model = GNN_enhanced_model_Unweighted(**common)
    else:
        raise ValueError(f"未知 graph_mode: {graph_mode}")

    model.load_state_dict(state_dict, strict=True)
    return model


def load_round_model(
    round_id: int,
    model_name: str,
    base_model_dir: Path,
    enhanced_model_dir: Path,
    model_path_overrides: Dict[int, Path],
    device: torch.device,
    dimension: int,
    delt_t: float,
    graph_mode: str,
    hidden: Optional[int],
    message_use_full_state: bool,
    edge_weight_as_feature: bool,
) -> Tuple[torch.nn.Module, Path, str]:
    """优先加载完整模型；没有完整模型时，回退到 state_dict。"""
    if round_id in model_path_overrides:
        override = model_path_overrides[round_id]
        if not override.exists():
            raise FileNotFoundError(f"指定的 round{round_id} 模型不存在：{override}")

        loaded = torch_load_compat(override, device)
        if isinstance(loaded, torch.nn.Module):
            model = loaded
            loaded_type = "full_model"
        else:
            if isinstance(loaded, dict) and "model_state_dict" in loaded:
                state_dict = loaded["model_state_dict"]
            elif isinstance(loaded, dict):
                state_dict = loaded
            else:
                raise TypeError(
                    f"无法识别模型文件内容：{override}，类型={type(loaded)}"
                )
            model = construct_model_for_state_dict(
                state_dict=state_dict,
                dimension=dimension,
                delt_t=delt_t,
                graph_mode=graph_mode,
                hidden=hidden,
                message_use_full_state=message_use_full_state,
                edge_weight_as_feature=edge_weight_as_feature,
            )
            loaded_type = "state_dict"

        model = model.to(device)
        model.eval()
        return model, override, loaded_type

    candidates = get_round_model_paths(
        model_name=model_name,
        round_id=round_id,
        base_model_dir=base_model_dir,
        enhanced_model_dir=enhanced_model_dir,
    )

    for path in candidates["full_model"]:
        if path.exists():
            loaded = torch_load_compat(path, device)
            if not isinstance(loaded, torch.nn.Module):
                raise TypeError(
                    f"文件存在但不是完整 torch.nn.Module：{path}，"
                    f"实际类型={type(loaded)}"
                )
            model = loaded.to(device)
            model.eval()
            return model, path, "full_model"

    for path in candidates["state_dict"]:
        if path.exists():
            loaded = torch_load_compat(path, device)
            if isinstance(loaded, dict) and "model_state_dict" in loaded:
                state_dict = loaded["model_state_dict"]
            elif isinstance(loaded, dict):
                state_dict = loaded
            else:
                raise TypeError(
                    f"state_dict 文件内容无法识别：{path}，类型={type(loaded)}"
                )

            model = construct_model_for_state_dict(
                state_dict=state_dict,
                dimension=dimension,
                delt_t=delt_t,
                graph_mode=graph_mode,
                hidden=hidden,
                message_use_full_state=message_use_full_state,
                edge_weight_as_feature=edge_weight_as_feature,
            ).to(device)
            model.eval()
            return model, path, "state_dict"

    all_paths = candidates["full_model"] + candidates["state_dict"]
    attempted = "\n".join(f"  - {p}" for p in all_paths)
    raise FileNotFoundError(
        f"找不到 round{round_id} 模型。已检查：\n{attempted}"
    )


def detect_weighted_model(model: torch.nn.Module, configured_mode: str) -> bool:
    if isinstance(model, GNN_enhanced_model_Weighted):
        return True
    if isinstance(model, GNN_enhanced_model_Unweighted):
        return False
    if configured_mode == "weighted":
        return True
    if configured_mode == "unweighted":
        return False
    raise TypeError(f"无法判断加载模型的图类型：{model.__class__.__name__}")


def load_lorenz_data(
    state_file: Path,
    adj_path: Path,
    dimension: int,
) -> Tuple[np.ndarray, np.ndarray]:
    if not state_file.exists():
        raise FileNotFoundError(f"状态文件不存在：{state_file}")
    if not adj_path.exists():
        raise FileNotFoundError(f"邻接矩阵不存在：{adj_path}")

    adjacency = pd.read_csv(adj_path, header=None).values.astype(np.float32)
    if adjacency.ndim != 2 or adjacency.shape[0] != adjacency.shape[1]:
        raise ValueError(f"邻接矩阵必须是方阵，当前形状：{adjacency.shape}")
    if not np.isfinite(adjacency).all():
        raise ValueError("邻接矩阵包含 NaN 或 Inf。")

    num_nodes = int(adjacency.shape[0])
    state_values = pd.read_csv(state_file).values.astype(np.float32)
    expected_columns = num_nodes * dimension

    if state_values.ndim != 2 or state_values.shape[1] != expected_columns:
        raise ValueError(
            f"状态文件形状不匹配：读取到 {state_values.shape}，"
            f"邻接矩阵包含 {num_nodes} 个节点、dimension={dimension}，"
            f"因此应有 {expected_columns} 个状态列。"
        )
    if not np.isfinite(state_values).all():
        raise ValueError("状态文件包含 NaN 或 Inf。")

    timeseries = state_values.reshape(-1, num_nodes, dimension)
    if len(timeseries) < 3:
        raise ValueError("时间序列至少需要 3 个时间状态。")

    return timeseries, adjacency


def build_single_graph(
    adjacency: np.ndarray,
    weighted: bool,
    normalize_edge_weight: bool,
    device: torch.device,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """
    为了与用户已完成训练的 train_all_edges_multiround.py 完全一致，
    保持原脚本的 row -> col edge_index 构造方式。
    """
    A = np.nan_to_num(np.asarray(adjacency), nan=0.0)
    row, col = np.where(np.abs(A) > 0.0)
    if len(row) == 0:
        raise ValueError("邻接矩阵中没有有效边。")

    edge_index = torch.tensor(
        np.vstack([row, col]), dtype=torch.long, device=device
    )

    edge_weight: Optional[torch.Tensor] = None
    if weighted:
        weights = A[row, col].astype(np.float32)
        if normalize_edge_weight:
            max_abs = float(np.max(np.abs(weights))) + 1e-8
            weights = weights / max_abs
        edge_weight = torch.tensor(weights, dtype=torch.float32, device=device)

    return edge_index, edge_weight


def build_batched_graph(
    single_edge_index: torch.Tensor,
    single_edge_weight: Optional[torch.Tensor],
    batch_size: int,
    num_nodes: int,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """将同一张图复制 batch_size 次，构成彼此断开的批量图。"""
    offsets = (
        torch.arange(
            batch_size,
            device=single_edge_index.device,
            dtype=single_edge_index.dtype,
        )
        * int(num_nodes)
    )

    batched_edge_index = single_edge_index.unsqueeze(0).repeat(batch_size, 1, 1)
    batched_edge_index = batched_edge_index + offsets.view(batch_size, 1, 1)
    batched_edge_index = (
        batched_edge_index.permute(1, 0, 2).contiguous().view(2, -1)
    )

    batched_edge_weight: Optional[torch.Tensor] = None
    if single_edge_weight is not None:
        batched_edge_weight = single_edge_weight.repeat(batch_size)

    return batched_edge_index, batched_edge_weight


def one_step_model_predict(
    model: torch.nn.Module,
    x: torch.Tensor,
    edge_index: torch.Tensor,
    edge_weight: Optional[torch.Tensor],
    dimension: int,
) -> torch.Tensor:
    """兼容 multiround 模型和可能的旧模型接口。"""
    if hasattr(model, "one_step_predict"):
        if edge_weight is not None:
            try:
                pred_pos, _ = model.one_step_predict(
                    x, edge_index, edge_weight=edge_weight
                )
            except TypeError:
                pred_pos, _ = model.one_step_predict(x, edge_index)
        else:
            try:
                pred_pos, _ = model.one_step_predict(
                    x, edge_index, edge_weight=None
                )
            except TypeError:
                pred_pos, _ = model.one_step_predict(x, edge_index)
        return pred_pos[:, :dimension]

    if edge_weight is not None:
        try:
            output = model(x, edge_index, edge_weight=edge_weight)
        except TypeError:
            output = model(x, edge_index)
    else:
        output = model(x, edge_index)

    if isinstance(output, (tuple, list)):
        return torch.cat(output[:dimension], dim=1)
    if torch.is_tensor(output):
        if output.ndim != 2 or output.shape[1] < dimension:
            raise ValueError(f"模型输出形状无法解析：{tuple(output.shape)}")
        return output[:, :dimension]
    raise TypeError(f"无法解析模型输出类型：{type(output)}")


def make_start_indices(
    num_test_pairs: int,
    max_horizon: int,
    start_stride: int,
    max_starts: int,
) -> np.ndarray:
    valid_start_count = num_test_pairs - max_horizon + 1
    if valid_start_count <= 0:
        raise ValueError(
            f"测试集只有 {num_test_pairs} 个一步样本，"
            f"不足以执行最大 {max_horizon} 步 rollout。"
        )
    if start_stride <= 0:
        raise ValueError("start_stride 必须为正整数。")

    starts = np.arange(0, valid_start_count, start_stride, dtype=np.int64)

    if max_starts > 0 and len(starts) > max_starts:
        positions = np.linspace(
            0, len(starts) - 1, num=max_starts, dtype=np.int64
        )
        starts = starts[positions]

    return np.unique(starts)


def evaluate_round_mae_matrix(
    model: torch.nn.Module,
    round_id: int,
    X_test: np.ndarray,
    y_test: np.ndarray,
    start_indices: np.ndarray,
    horizons: Sequence[int],
    single_edge_index: torch.Tensor,
    single_edge_weight: Optional[torch.Tensor],
    dimension: int,
    device: torch.device,
    rollout_batch_size: int,
) -> np.ndarray:
    """
    返回 [num_starts, num_horizons] MAE 矩阵。
    每个元素表示对应真实起点闭环 rollout 到指定 horizon 后的 MAE。
    """
    if rollout_batch_size <= 0:
        raise ValueError("rollout_batch_size 必须为正整数。")

    horizons = tuple(sorted(set(int(h) for h in horizons)))
    max_horizon = max(horizons)
    horizon_to_col = {h: i for i, h in enumerate(horizons)}

    num_nodes = X_test.shape[1]
    mae_matrix = np.full(
        (len(start_indices), len(horizons)), np.nan, dtype=np.float64
    )

    model.eval()
    total_batches = (
        len(start_indices) + rollout_batch_size - 1
    ) // rollout_batch_size

    with torch.no_grad():
        for begin in tqdm(
            range(0, len(start_indices), rollout_batch_size),
            total=total_batches,
            desc=f"评估 round{round_id}",
        ):
            end = min(begin + rollout_batch_size, len(start_indices))
            starts = start_indices[begin:end]
            batch_count = len(starts)

            current = torch.tensor(
                X_test[starts], dtype=torch.float32, device=device
            ).reshape(batch_count * num_nodes, dimension)

            batch_edge_index, batch_edge_weight = build_batched_graph(
                single_edge_index=single_edge_index,
                single_edge_weight=single_edge_weight,
                batch_size=batch_count,
                num_nodes=num_nodes,
            )

            for step in range(1, max_horizon + 1):
                current = one_step_model_predict(
                    model=model,
                    x=current,
                    edge_index=batch_edge_index,
                    edge_weight=batch_edge_weight,
                    dimension=dimension,
                )

                if not torch.isfinite(current).all():
                    bad_count = int((~torch.isfinite(current)).sum().item())
                    raise FloatingPointError(
                        f"round{round_id} 在闭环第 {step} 步产生 "
                        f"{bad_count} 个 NaN/Inf。"
                    )

                if step in horizon_to_col:
                    prediction = (
                        current.view(batch_count, num_nodes, dimension)
                        .detach()
                        .cpu()
                        .numpy()
                        .astype(np.float64)
                    )
                    target = y_test[starts + step - 1].astype(np.float64)
                    mae = np.mean(
                        np.abs(prediction - target), axis=(1, 2)
                    )
                    mae_matrix[
                        begin:end, horizon_to_col[step]
                    ] = mae

    if not np.isfinite(mae_matrix).all():
        raise FloatingPointError(
            f"round{round_id} 的 MAE 指标矩阵包含 NaN/Inf。"
        )

    return mae_matrix


def build_per_start_dataframe(
    round_id: int,
    model_path: Path,
    start_indices: np.ndarray,
    split_idx: int,
    horizons: Sequence[int],
    mae_matrix: np.ndarray,
) -> pd.DataFrame:
    data = {
        "round_id": np.full(len(start_indices), round_id, dtype=np.int64),
        "round_tag": np.full(
            len(start_indices), f"round{round_id}", dtype=object
        ),
        "model_path": np.full(
            len(start_indices), str(model_path), dtype=object
        ),
        "test_start_index": start_indices,
        "global_state_index": split_idx + start_indices,
    }

    for col, horizon in enumerate(horizons):
        data[f"MAE@{horizon}"] = mae_matrix[:, col]

    return pd.DataFrame(data)


def build_round_summary(
    round_id: int,
    model_path: Path,
    loaded_type: str,
    horizons: Sequence[int],
    mae_matrix: np.ndarray,
) -> Dict[str, object]:
    row: Dict[str, object] = {
        "round_id": int(round_id),
        "round_tag": f"round{round_id}",
        "model_path": str(model_path),
        "loaded_type": loaded_type,
        "num_test_starts": int(mae_matrix.shape[0]),
    }

    for col, horizon in enumerate(horizons):
        values = mae_matrix[:, col]
        prefix = f"MAE@{horizon}"
        row[f"{prefix}_mean"] = float(np.mean(values))
        row[f"{prefix}_std"] = float(np.std(values, ddof=0))
        row[f"{prefix}_median"] = float(np.median(values))
        row[f"{prefix}_min"] = float(np.min(values))
        row[f"{prefix}_max"] = float(np.max(values))

    return row


def save_json(path: Path, content: Dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(content, file, indent=2, ensure_ascii=False)


def print_round_matrix(df: pd.DataFrame, horizons: Sequence[int]) -> None:
    columns = ["round_tag"] + [f"MAE@{h}" for h in horizons]
    printable = df[columns].copy()
    for col in columns[1:]:
        printable[col] = printable[col].map(lambda value: f"{value:.10f}")

    print("\n" + "=" * 100)
    print("Round × Horizon MAE 均值矩阵")
    print("=" * 100)
    print(printable.to_string(index=False))
    print("=" * 100)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "加载已训练的多轮 GNN 模型，在 Lorenz 测试集上保存 "
            "MAE@1/20/50/100/200 指标矩阵。"
        )
    )

    parser.add_argument(
        "--state-file",
        default="../Synthetic_data/lorenz_ba_state.csv",
        help="Lorenz 状态 CSV。",
    )
    parser.add_argument(
        "--adj-path",
        default="../Topoloogy/ba_adjacency_matrix.csv",
        help="训练时使用的邻接矩阵 CSV。",
    )
    parser.add_argument(
        "--model-name",
        default="Lorenz_BA_unweighted",
        help="训练脚本中的 model_name。",
    )
    parser.add_argument(
        "--rounds",
        type=int,
        nargs="+",
        default=[0],
        help="需要评估的轮次，例如：--rounds 0 1。",
    )
    parser.add_argument(
        "--model-path",
        action="append",
        default=None,
        help=(
            "可选，手动指定某轮模型。格式："
            "--model-path 0=/path/round0.pth，可重复使用。"
        ),
    )
    parser.add_argument(
        "--base-model-dir",
        default="../Model_parameters",
        help="round0 模型目录。",
    )
    parser.add_argument(
        "--enhanced-model-dir",
        default="../Enhanced-Model-parameters",
        help="round1+ 模型目录。",
    )
    parser.add_argument(
        "--output-dir",
        default="../Results/Lorenz_BA_round_test_mae",
        help="测试结果输出目录。",
    )

    parser.add_argument("--dimension", type=int, default=3)
    parser.add_argument("--delt-t", type=float, default=0.01)
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="必须与训练时的 test_size 一致。",
    )
    parser.add_argument(
        "--horizons",
        type=int,
        nargs="+",
        default=list(DEFAULT_HORIZONS),
        help="需要保存的闭环步数，例如 1 20 50 100 200。",
    )
    parser.add_argument(
        "--start-stride",
        type=int,
        default=1,
        help="测试起点间隔；1 表示使用全部有效测试起点。",
    )
    parser.add_argument(
        "--max-starts",
        type=int,
        default=0,
        help="最多评估多少个起点；0 表示不限制。",
    )
    parser.add_argument(
        "--rollout-batch-size",
        type=int,
        default=256,
        help="同时闭环预测的测试起点数量。",
    )

    parser.add_argument(
        "--graph-mode",
        choices=["auto", "unweighted", "weighted"],
        default="auto",
    )
    parser.add_argument("--normalize-edge-weight", action="store_true")

    # 完整模型不存在、只能加载 state_dict 时使用。
    parser.add_argument("--hidden", type=int, default=None)
    parser.add_argument("--message-use-full-state", action="store_true")
    parser.add_argument("--edge-weight-as-feature", action="store_true")

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
    )

    return parser.parse_args()


def resolve_device(mode: str) -> torch.device:
    if mode == "cpu":
        return torch.device("cpu")
    if mode == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("指定了 --device cuda，但当前 CUDA 不可用。")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def main() -> None:
    args = parse_args()
    set_random_seed(args.seed)

    horizons = tuple(sorted(set(int(h) for h in args.horizons)))
    if not horizons or min(horizons) <= 0:
        raise ValueError("--horizons 必须全部为正整数。")

    rounds = tuple(dict.fromkeys(int(r) for r in args.rounds))
    if any(r < 0 for r in rounds):
        raise ValueError("--rounds 不能包含负数。")
    if not (0.0 < args.test_size < 1.0):
        raise ValueError("--test-size 必须位于 (0, 1) 内。")

    device = resolve_device(args.device)
    print(f"使用设备：{device}")

    state_file = Path(args.state_file).expanduser()
    adj_path = Path(args.adj_path).expanduser()
    base_model_dir = Path(args.base_model_dir).expanduser()
    enhanced_model_dir = Path(args.enhanced_model_dir).expanduser()
    output_dir = Path(args.output_dir).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)

    model_path_overrides = parse_model_path_overrides(args.model_path)

    if args.graph_mode == "auto":
        configured_graph_mode = infer_graph_mode_from_name(args.model_name)
    else:
        configured_graph_mode = args.graph_mode

    timeseries, adjacency = load_lorenz_data(
        state_file=state_file,
        adj_path=adj_path,
        dimension=args.dimension,
    )

    # 完全复现原训练脚本的测试集切分。
    X_all = timeseries[:-1]
    y_all = timeseries[1:]
    split_idx = int(len(X_all) * (1.0 - args.test_size))
    X_test = X_all[split_idx:]
    y_test = y_all[split_idx:]

    start_indices = make_start_indices(
        num_test_pairs=len(X_test),
        max_horizon=max(horizons),
        start_stride=args.start_stride,
        max_starts=args.max_starts,
    )

    print("-" * 80)
    print(f"Timeseries shape          : {timeseries.shape}")
    print(f"Adjacency shape           : {adjacency.shape}")
    print(f"Test pair range           : [{split_idx}, {len(X_all) - 1}]")
    print(f"X_test/y_test shape       : {X_test.shape} / {y_test.shape}")
    print(f"有效测试起点数量          : {len(start_indices)}")
    print(f"测试起点 stride           : {args.start_stride}")
    print(f"评估 horizons             : {horizons}")
    print(f"评估 rounds               : {rounds}")
    print("-" * 80)

    all_per_start_frames: List[pd.DataFrame] = []
    summary_rows: List[Dict[str, object]] = []
    round_mean_rows: List[Dict[str, object]] = []

    for round_id in rounds:
        model, model_path, loaded_type = load_round_model(
            round_id=round_id,
            model_name=args.model_name,
            base_model_dir=base_model_dir,
            enhanced_model_dir=enhanced_model_dir,
            model_path_overrides=model_path_overrides,
            device=device,
            dimension=args.dimension,
            delt_t=args.delt_t,
            graph_mode=configured_graph_mode,
            hidden=args.hidden,
            message_use_full_state=args.message_use_full_state,
            edge_weight_as_feature=args.edge_weight_as_feature,
        )

        model_dimension = int(getattr(model, "ndim", args.dimension))
        if model_dimension != args.dimension:
            raise ValueError(
                f"round{round_id} 模型 ndim={model_dimension}，"
                f"但 --dimension={args.dimension}。"
            )

        weighted = detect_weighted_model(
            model=model,
            configured_mode=configured_graph_mode,
        )
        single_edge_index, single_edge_weight = build_single_graph(
            adjacency=adjacency,
            weighted=weighted,
            normalize_edge_weight=args.normalize_edge_weight,
            device=device,
        )

        print(
            f"\n加载 round{round_id}: {model_path}\n"
            f"加载类型: {loaded_type} | "
            f"图类型: {'weighted' if weighted else 'unweighted'}"
        )

        mae_matrix = evaluate_round_mae_matrix(
            model=model,
            round_id=round_id,
            X_test=X_test,
            y_test=y_test,
            start_indices=start_indices,
            horizons=horizons,
            single_edge_index=single_edge_index,
            single_edge_weight=single_edge_weight,
            dimension=args.dimension,
            device=device,
            rollout_batch_size=args.rollout_batch_size,
        )

        per_start_df = build_per_start_dataframe(
            round_id=round_id,
            model_path=model_path,
            start_indices=start_indices,
            split_idx=split_idx,
            horizons=horizons,
            mae_matrix=mae_matrix,
        )
        all_per_start_frames.append(per_start_df)

        per_round_csv = (
            output_dir / f"{args.model_name}_round{round_id}_mae_by_start.csv"
        )
        per_start_df.to_csv(
            per_round_csv, index=False, float_format="%.10f"
        )

        npz_path = (
            output_dir / f"{args.model_name}_round{round_id}_mae_matrix.npz"
        )
        np.savez_compressed(
            npz_path,
            round_id=np.asarray([round_id], dtype=np.int64),
            round_tag=np.asarray([f"round{round_id}"]),
            model_path=np.asarray([str(model_path)]),
            horizons=np.asarray(horizons, dtype=np.int64),
            test_start_indices=start_indices,
            global_state_indices=split_idx + start_indices,
            mae_matrix=mae_matrix,
        )

        summary = build_round_summary(
            round_id=round_id,
            model_path=model_path,
            loaded_type=loaded_type,
            horizons=horizons,
            mae_matrix=mae_matrix,
        )
        summary_rows.append(summary)

        mean_row: Dict[str, object] = {
            "round_id": round_id,
            "round_tag": f"round{round_id}",
        }
        for col, horizon in enumerate(horizons):
            mean_row[f"MAE@{horizon}"] = float(
                np.mean(mae_matrix[:, col])
            )
        round_mean_rows.append(mean_row)

        print(f"已保存：{per_round_csv}")
        print(f"已保存：{npz_path}")

    combined_per_start = pd.concat(
        all_per_start_frames, axis=0, ignore_index=True
    )
    combined_per_start_path = (
        output_dir / f"{args.model_name}_all_rounds_mae_by_start.csv"
    )
    combined_per_start.to_csv(
        combined_per_start_path, index=False, float_format="%.10f"
    )

    summary_df = pd.DataFrame(summary_rows)
    summary_path = (
        output_dir / f"{args.model_name}_all_rounds_mae_summary.csv"
    )
    summary_df.to_csv(summary_path, index=False, float_format="%.10f")

    round_matrix_df = pd.DataFrame(round_mean_rows)
    round_matrix_path = (
        output_dir / f"{args.model_name}_round_horizon_mae_matrix.csv"
    )
    round_matrix_df.to_csv(
        round_matrix_path, index=False, float_format="%.10f"
    )

    metadata = {
        "model_name": args.model_name,
        "rounds": list(rounds),
        "horizons": list(horizons),
        "metric_definition": (
            "For each true test start, autoregressive closed-loop rollout "
            "MAE at exact horizon H, averaged over all nodes and dimensions."
        ),
        "state_file": str(state_file),
        "adjacency_file": str(adj_path),
        "timeseries_shape": list(timeseries.shape),
        "test_size": args.test_size,
        "split_index_in_one_step_pairs": split_idx,
        "test_pair_count": len(X_test),
        "start_stride": args.start_stride,
        "max_starts": args.max_starts,
        "evaluated_start_count": len(start_indices),
        "rollout_batch_size": args.rollout_batch_size,
        "dimension": args.dimension,
        "delt_t": args.delt_t,
        "graph_mode_config": configured_graph_mode,
        "normalize_edge_weight": args.normalize_edge_weight,
        "device": str(device),
        "random_seed": args.seed,
        "output_files": {
            "combined_per_start": str(combined_per_start_path),
            "summary": str(summary_path),
            "round_horizon_matrix": str(round_matrix_path),
        },
    }
    metadata_path = output_dir / f"{args.model_name}_evaluation_config.json"
    save_json(metadata_path, metadata)

    print_round_matrix(round_matrix_df, horizons)

    print("\n结果文件：")
    print(f"  每起点全 round 矩阵 : {combined_per_start_path}")
    print(f"  统计汇总             : {summary_path}")
    print(f"  round × horizon 矩阵 : {round_matrix_path}")
    print(f"  评估配置             : {metadata_path}")


if __name__ == "__main__":
    main()
