"""Export all-time autonomous and interaction samples from trained DSF models.

For each system, this script writes exactly two CSV files:
1. autonomous: one unique row per (time step, node)
2. interaction: one unique row per (time step, directed edge)
导出所有时间步的样本
All train/validation/test states are exported. The split column identifies the
original 70/15/15 block (or the ratios stored in the checkpoint config).
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from GNN_models_smoothl1 import DSFGNN3D


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent


CASES: Dict[str, Dict[str, object]] = {
    "Lorenz_BA": {
        "model_name": "Lorenz_BA_unweighted",
        "state_file": PROJECT_ROOT / "Synthetic_data" / "lorenz_ba_state.csv",
        "delt_t": 0.01,
    },
    "Rossler_BA": {
        "model_name": "Rossler_BA_unweighted",
        "state_file": PROJECT_ROOT / "Synthetic_data" / "rossler_ba_state.csv",
        "delt_t": 0.01,
    },
}


def checkpoint_path(model_name: str, round_id: int, base_dir: Path, enhanced_dir: Path) -> Path:
    if round_id == 0:
        return base_dir / f"{model_name}_round0_model_state_dict.pth"
    return enhanced_dir / f"{model_name}_round{round_id}_enhanced_model_state_dict.pth"


def load_checkpoint_file(path: Path) -> Tuple[dict, dict]:
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        checkpoint = torch.load(path, map_location="cpu")

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
        config = checkpoint.get("config", {}) or {}
    else:
        state_dict = checkpoint
        config = {}
    return state_dict, config


def infer_model(state_dict: dict, default_dt: float) -> Tuple[DSFGNN3D, int, bool, float]:
    msg_weight_key = "msg_fnc.net.0.weight"
    if msg_weight_key not in state_dict:
        raise KeyError(
            f"Cannot infer model architecture because '{msg_weight_key}' is absent from checkpoint"
        )

    first_msg_weight = state_dict[msg_weight_key]
    hidden = int(first_msg_weight.shape[0])
    msg_input_dim = int(first_msg_weight.shape[1])
    if msg_input_dim not in (2, 6):
        raise ValueError(f"Unexpected message input dimension: {msg_input_dim}")
    message_use_full_state = msg_input_dim == 6

    model = DSFGNN3D(
        delt_t=default_dt,
        hidden=hidden,
        message_use_full_state=message_use_full_state,
    )
    model.load_state_dict(state_dict, strict=True)
    model.to(DEVICE).eval()
    return model, hidden, message_use_full_state, default_dt


def load_states(path: Path, num_nodes: int) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(f"State CSV not found: {path}")
    values = pd.read_csv(path).to_numpy(dtype=np.float32)
    expected_columns = num_nodes * 3
    if values.ndim != 2 or values.shape[1] != expected_columns:
        raise ValueError(
            f"Expected state CSV with {expected_columns} columns for {num_nodes} nodes, "
            f"got shape {values.shape}"
        )
    return values.reshape(-1, num_nodes, 3)


def split_labels(indices: np.ndarray, train_end: int, val_end: int) -> np.ndarray:
    return np.where(
        indices < train_end,
        "train",
        np.where(indices < val_end, "validation", "test"),
    )


def unique_directed_edges(adjacency: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    target, source = np.where(np.nan_to_num(adjacency, nan=0.0) != 0)
    pairs = np.column_stack([target, source])
    pairs = pairs[pairs[:, 0] != pairs[:, 1]]
    pairs = np.unique(pairs, axis=0)
    if len(pairs) == 0:
        raise ValueError("Adjacency matrix contains no directed edges")
    return pairs[:, 0].astype(np.int64), pairs[:, 1].astype(np.int64)


def append_csv(frame: pd.DataFrame, path: Path, first_chunk: bool) -> None:
    frame.to_csv(
        path,
        mode="w" if first_chunk else "a",
        header=first_chunk,
        index=False,
        float_format="%.10g",
    )


def export_one_system(
    system: str,
    round_id: int,
    adjacency_path: Path,
    base_model_dir: Path,
    enhanced_model_dir: Path,
    output_dir: Path,
    time_chunk_size: int,
) -> Tuple[Path, Path]:
    case = CASES[system]
    model_name = str(case["model_name"])
    default_dt = float(case["delt_t"])

    adjacency = pd.read_csv(adjacency_path, header=None).to_numpy(dtype=np.float32)
    if adjacency.ndim != 2 or adjacency.shape[0] != adjacency.shape[1]:
        raise ValueError(f"Adjacency matrix must be square, got {adjacency.shape}")
    num_nodes = int(adjacency.shape[0])
    target_nodes, source_nodes = unique_directed_edges(adjacency)
    num_edges = len(target_nodes)

    ckpt_path = checkpoint_path(model_name, round_id, base_model_dir, enhanced_model_dir)
    state_dict, config = load_checkpoint_file(ckpt_path)
    delt_t = float(config.get("delt_t", default_dt))
    model, hidden, full_state, _ = infer_model(state_dict, delt_t)

    states = load_states(Path(case["state_file"]), num_nodes)
    num_steps = len(states)
    train_ratio = float(config.get("train_ratio", 0.70))
    val_ratio = float(config.get("val_ratio", 0.15))
    train_end = int(num_steps * train_ratio)
    val_end = train_end + int(num_steps * val_ratio)

    output_dir.mkdir(parents=True, exist_ok=True)
    autonomous_path = output_dir / (
        f"{model_name}_round{round_id}_autonomous_all_steps_deduplicated.csv"
    )
    interaction_path = output_dir / (
        f"{model_name}_round{round_id}_interaction_all_steps_deduplicated.csv"
    )
    autonomous_path.unlink(missing_ok=True)
    interaction_path.unlink(missing_ok=True)

    print("\n" + "=" * 72)
    print(f"System                 : {system}")
    print(f"Checkpoint             : {ckpt_path}")
    print(f"Device                 : {DEVICE}")
    print(f"Hidden size            : {hidden}")
    print(f"Message full state     : {full_state}")
    print(f"Time steps             : {num_steps}")
    print(f"Nodes                  : {num_nodes}")
    print(f"Unique directed edges  : {num_edges}")
    print(f"Split state counts     : train={train_end}, validation={val_end-train_end}, test={num_steps-val_end}")
    print(f"Expected autonomous rows: {num_steps * num_nodes}")
    print(f"Expected interaction rows: {num_steps * num_edges}")
    print("=" * 72)

    first_chunk = True
    node_ids = np.arange(num_nodes, dtype=np.int64)

    with torch.no_grad():
        for start in tqdm(range(0, num_steps, time_chunk_size), desc=f"Export {system}"):
            end = min(start + time_chunk_size, num_steps)
            chunk_np = states[start:end]
            batch_steps = end - start
            time_indices = np.arange(start, end, dtype=np.int64)
            time_values = time_indices.astype(np.float64) * delt_t
            time_split = split_labels(time_indices, train_end, val_end)

            chunk = torch.from_numpy(chunk_np).to(DEVICE)

            # Autonomous samples: exactly one row per (global time index, node).
            flat_states = chunk.reshape(batch_steps * num_nodes, 3)
            autonomous = torch.cat(
                [function(flat_states) for function in model.node_fncs], dim=1
            ).cpu().numpy()
            flat_states_np = chunk_np.reshape(batch_steps * num_nodes, 3)

            auto_frame = pd.DataFrame({
                "round_id": round_id,
                "split": np.repeat(time_split, num_nodes),
                "time_index_global": np.repeat(time_indices, num_nodes),
                "time_value": np.repeat(time_values, num_nodes),
                "node_id": np.tile(node_ids, batch_steps),
                "x": flat_states_np[:, 0],
                "y": flat_states_np[:, 1],
                "z": flat_states_np[:, 2],
                "autonomous_x": autonomous[:, 0],
                "autonomous_y": autonomous[:, 1],
                "autonomous_z": autonomous[:, 2],
            })
            append_csv(auto_frame, autonomous_path, first_chunk)

            # Interaction samples: exactly one row per (global time index, directed edge).
            node_i = chunk[:, target_nodes, :]
            node_j = chunk[:, source_nodes, :]
            if model.message_use_full_state:
                message_input = torch.cat([node_i, node_j], dim=2)
            else:
                message_input = torch.stack([node_i[:, :, 0], node_j[:, :, 0]], dim=2)
            interaction = model.msg_fnc(
                message_input.reshape(batch_steps * num_edges, -1)
            ).reshape(batch_steps, num_edges).cpu().numpy()

            node_i_np = chunk_np[:, target_nodes, :].reshape(batch_steps * num_edges, 3)
            node_j_np = chunk_np[:, source_nodes, :].reshape(batch_steps * num_edges, 3)
            interaction_frame = pd.DataFrame({
                "round_id": round_id,
                "split": np.repeat(time_split, num_edges),
                "time_index_global": np.repeat(time_indices, num_edges),
                "time_value": np.repeat(time_values, num_edges),
                "target_node_id": np.tile(target_nodes, batch_steps),
                "source_node_id": np.tile(source_nodes, batch_steps),
                "x_i": node_i_np[:, 0],
                "y_i": node_i_np[:, 1],
                "z_i": node_i_np[:, 2],
                "x_j": node_j_np[:, 0],
                "y_j": node_j_np[:, 1],
                "z_j": node_j_np[:, 2],
                "g_raw": interaction.reshape(-1),
            })
            append_csv(interaction_frame, interaction_path, first_chunk)
            first_chunk = False

    print(f"Autonomous CSV : {autonomous_path}")
    print(f"Interaction CSV: {interaction_path}")
    return autonomous_path, interaction_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export all train/validation/test DSF autonomous and interaction outputs"
    )
    parser.add_argument(
        "--system",
        choices=["all", "lorenz", "rossler"],
        default="all",
    )
    parser.add_argument("--round-id", type=int, default=0)
    parser.add_argument(
        "--adjacency",
        type=Path,
        default=PROJECT_ROOT / "Topoloogy" / "ba_adjacency_matrix.csv",
    )
    parser.add_argument(
        "--base-model-dir",
        type=Path,
        default=PROJECT_ROOT / "Model_parameters",
    )
    parser.add_argument(
        "--enhanced-model-dir",
        type=Path,
        default=PROJECT_ROOT / "Enhanced-Model-parameters",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "csv-for-expression" / "all_steps",
    )
    parser.add_argument(
        "--time-chunk-size",
        type=int,
        default=256,
        help="Number of time steps processed per GPU/CPU chunk",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.round_id < 0:
        raise ValueError("round-id must be non-negative")
    if args.time_chunk_size <= 0:
        raise ValueError("time-chunk-size must be positive")

    systems = {
        "all": ["Lorenz_BA", "Rossler_BA"],
        "lorenz": ["Lorenz_BA"],
        "rossler": ["Rossler_BA"],
    }[args.system]

    for system in systems:
        export_one_system(
            system=system,
            round_id=args.round_id,
            adjacency_path=args.adjacency,
            base_model_dir=args.base_model_dir,
            enhanced_model_dir=args.enhanced_model_dir,
            output_dir=args.output_dir,
            time_chunk_size=args.time_chunk_size,
        )


if __name__ == "__main__":
    main()
