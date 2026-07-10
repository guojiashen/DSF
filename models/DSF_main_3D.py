"""Minimal 3-D DSF training with validation selection and TensorBoard.

Round 0: state loss only.
Round 1+: state loss + symbolic derivative loss.
Only training states are exported for symbolic regression.
"""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm
from torch_geometric.data import Data

try:
    from torch_geometric.loader import DataLoader
except ImportError:
    from torch_geometric.data import DataLoader

try:
    from torch.utils.tensorboard import SummaryWriter
except ImportError:
    SummaryWriter = None

from GNN_models_smoothl1 import DSFGNN3D

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")


class NullWriter:
    def __getattr__(self, _):
        return lambda *args, **kwargs: None


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def dump_json(path, content):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        json.dump(content, file, indent=2, ensure_ascii=False)


def make_edge_index(adjacency):
    """A[i,j] means j -> i, hence source=column and target=row."""
    target, source = np.where(np.nan_to_num(np.asarray(adjacency), nan=0.0) != 0)
    if len(source) == 0:
        raise ValueError("Adjacency matrix contains no edges")
    return torch.tensor(np.vstack([source, target]), dtype=torch.long)


def split_states(states, train_ratio=0.70, val_ratio=0.15):
    states = np.asarray(states, dtype=np.float32)
    if states.ndim != 3 or states.shape[2] != 3:
        raise ValueError(f"Only [T,N,3] is supported, got {states.shape}")
    if train_ratio <= 0 or val_ratio <= 0 or train_ratio + val_ratio >= 1:
        raise ValueError("Invalid train/validation ratios")
    train_end = int(len(states) * train_ratio)
    val_end = train_end + int(len(states) * val_ratio)
    blocks = states[:train_end], states[train_end:val_end], states[val_end:]
    if min(map(len, blocks)) < 2:
        raise ValueError("Every split must contain at least two states")
    return blocks


def safe_eval(expression, variables):
    functions = {
        "np": np, "sin": np.sin, "cos": np.cos, "tan": np.tan,
        "exp": np.exp, "log": np.log, "sqrt": np.sqrt, "abs": np.abs,
        "tanh": np.tanh, "minimum": np.minimum, "maximum": np.maximum,
        "pi": np.pi, "e": np.e,
    }
    functions.update(variables)
    return eval(expression, {"__builtins__": {}}, functions)


def build_symbolic_derivative(train_states, adjacency, expressions):
    missing = [key for key in ("x", "y", "z", "inter") if not expressions.get(key)]
    if missing:
        raise ValueError(f"Missing expressions: {missing}")

    states = np.asarray(train_states, dtype=np.float32)
    x, y, z = states[..., 0], states[..., 1], states[..., 2]
    result = np.zeros_like(states)
    result[..., 0] = safe_eval(expressions["x"], {"x": x, "y": y, "z": z})
    result[..., 1] = safe_eval(expressions["y"], {"x": x, "y": y, "z": z})
    result[..., 2] = safe_eval(expressions["z"], {"x": x, "y": y, "z": z})

    target, source = np.where(np.asarray(adjacency) != 0)
    node_i, node_j = states[:, target], states[:, source]
    interaction = np.asarray(safe_eval(expressions["inter"], {
        "x_1": node_i[..., 0], "x_2": node_j[..., 0],
        "y_1": node_i[..., 1], "y_2": node_j[..., 1],
        "z_1": node_i[..., 2], "z_2": node_j[..., 2],
    }), dtype=np.float32)
    if interaction.ndim == 0:
        interaction = np.full((len(states), len(target)), interaction, dtype=np.float32)
    elif interaction.ndim == 1:
        interaction = np.broadcast_to(interaction, (len(states), len(target))).copy()
    for edge_id, node_id in enumerate(target):
        result[:, node_id, 0] += interaction[:, edge_id]
    return result


def make_dataset(states, edge_index, symbolic_derivative=None):
    dataset = []
    for t in range(len(states) - 1):
        graph = Data(
            x=torch.tensor(states[t], dtype=torch.float32),
            y=torch.tensor(states[t + 1], dtype=torch.float32),
            edge_index=edge_index,
        )
        if symbolic_derivative is not None:
            graph.sym_deriv = torch.tensor(symbolic_derivative[t], dtype=torch.float32)
        dataset.append(graph)
    return dataset


def checkpoint_paths(model_name, round_id, base_dir, enhanced_dir):
    folder = Path(base_dir if round_id == 0 else enhanced_dir)
    stem = f"{model_name}_round0" if round_id == 0 else f"{model_name}_round{round_id}_enhanced"
    folder.mkdir(parents=True, exist_ok=True)
    return folder / f"{stem}_model_state_dict.pth", folder / f"{stem}_config.json"


def save_checkpoint(model, path, config):
    torch.save({"model_state_dict": model.state_dict(), "config": config}, path)


def load_checkpoint(model, path):
    checkpoint = torch.load(path, map_location=DEVICE)
    model.load_state_dict(checkpoint.get("model_state_dict", checkpoint))


def validation_loss(model, loader, loss_type, beta):
    model.eval()
    total, count = 0.0, 0
    with torch.no_grad():
        for graph in loader:
            graph = graph.to(DEVICE)
            _, state_loss, _ = model.loss(graph, 0.0, loss_type, beta)
            graphs = int(graph.num_graphs)
            total += state_loss.item() * graphs
            count += graphs
    return total / max(count, 1)


def log_setup(writer, model, config, edge_index, splits):
    environment = {
        "device": str(DEVICE), "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(), "cuda": torch.version.cuda,
    }
    writer.add_text("Run/config", f"```json\n{json.dumps(config, indent=2, ensure_ascii=False)}\n```", 0)
    writer.add_text("Run/environment", f"```json\n{json.dumps(environment, indent=2)}\n```", 0)
    writer.add_scalar("Model/parameters", model.parameter_count(), 0)
    for name, block in zip(("train", "validation", "test"), splits):
        writer.add_scalar(f"Data/{name}_states", len(block), 0)
    writer.add_scalar("Data/nodes", splits[0].shape[1], 0)
    writer.add_scalar("Data/directed_edges", edge_index.shape[1], 0)
    try:
        sample = torch.tensor(splits[0][0], dtype=torch.float32, device=DEVICE)
        writer.add_graph(model, (sample, edge_index.to(DEVICE)))
    except Exception as error:
        writer.add_text("Run/model_graph", f"Graph export skipped: `{error}`", 0)


def train_model(model, train_loader, val_loader, checkpoint_path, config, options, writer, history_path):
    optimizer = torch.optim.Adam(
        model.parameters(), lr=options["lr"], weight_decay=options["weight_decay"]
    )
    scheduler = ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5,
        patience=options["scheduler_patience"], min_lr=1e-10,
    )
    best_val, best_epoch, stale = float("inf"), 0, 0
    history = []

    for epoch in range(1, options["epochs"] + 1):
        model.train()
        sums = np.zeros(3, dtype=np.float64)
        graph_count = batch_count = 0
        grad_sum = 0.0
        effective_weight = options["symbolic_weight"]
        if effective_weight > 0 and options["warmup_epochs"] > 0:
            effective_weight *= min(1.0, epoch / options["warmup_epochs"])

        for graph in tqdm(train_loader, desc=f"Epoch {epoch}/{options['epochs']}", leave=False):
            graph = graph.to(DEVICE)
            optimizer.zero_grad(set_to_none=True)
            losses = model.loss(graph, effective_weight, options["loss_type"], options["beta"])
            if not torch.isfinite(losses[0]):
                raise FloatingPointError("Non-finite loss")
            losses[0].backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), options["grad_clip"])
            optimizer.step()

            graphs = int(graph.num_graphs)
            sums += np.array([loss.item() for loss in losses]) * graphs
            graph_count += graphs
            batch_count += 1
            grad_sum += float(grad_norm)

        train_total, train_state, train_symbolic = sums / max(graph_count, 1)
        val_state = validation_loss(model, val_loader, options["loss_type"], options["beta"])
        scheduler.step(val_state)
        lr = optimizer.param_groups[0]["lr"]
        grad_norm = grad_sum / max(batch_count, 1)

        improved = val_state < best_val - options["min_delta"]
        if improved:
            best_val, best_epoch, stale = val_state, epoch, 0
            save_checkpoint(model, checkpoint_path, config)
        else:
            stale += 1

        row = {
            "epoch": epoch, "train_total": train_total, "train_state": train_state,
            "train_symbolic": train_symbolic, "validation_state": val_state,
            "best_validation_state": best_val, "effective_symbolic_weight": effective_weight,
            "learning_rate": lr, "gradient_norm": grad_norm, "stale_epochs": stale,
        }
        history.append(row)
        for tag, value in {
            "Loss/train_total": train_total, "Loss/train_state": train_state,
            "Loss/train_symbolic": train_symbolic, "Loss/validation_state": val_state,
            "Validation/best_state": best_val, "Optimization/learning_rate": lr,
            "Optimization/gradient_norm": grad_norm,
            "Symbolic/effective_weight": effective_weight,
            "EarlyStopping/stale_epochs": stale,
        }.items():
            writer.add_scalar(tag, value, epoch)

        interval = options["histogram_interval"]
        if interval > 0 and (epoch == 1 or epoch % interval == 0):
            for name, parameter in model.named_parameters():
                writer.add_histogram(f"Parameters/{name}", parameter.detach().cpu(), epoch)
                if parameter.grad is not None:
                    writer.add_histogram(f"Gradients/{name}", parameter.grad.detach().cpu(), epoch)
        writer.flush()

        if epoch == 1 or epoch % 10 == 0 or improved:
            print(
                f"Epoch {epoch:4d} | state={train_state:.6e} sym={train_symbolic:.6e} "
                f"val={val_state:.6e} lr={lr:.3e} stale={stale} best={best_val:.6e}@{best_epoch}"
            )
        patience = options["early_stopping_patience"]
        if patience is not None and stale >= patience:
            print(f"Early stopping at epoch {epoch}; best epoch = {best_epoch}")
            writer.add_text("EarlyStopping/result", f"Stopped at {epoch}; best epoch {best_epoch}.", epoch)
            break

    pd.DataFrame(history).to_csv(history_path, index=False)
    load_checkpoint(model, checkpoint_path)
    return best_epoch, best_val


def evaluate_rollout(model, test_states, edge_index, output_dir, writer, best_epoch, rollout_steps):
    model.eval()
    edge_index = edge_index.to(DEVICE)
    with torch.no_grad():
        one_step = []
        for t in range(len(test_states) - 1):
            prediction, _ = model.one_step_predict(
                torch.tensor(test_states[t], dtype=torch.float32, device=DEVICE), edge_index
            )
            one_step.append(prediction.cpu().numpy())

        horizon = min(rollout_steps, len(test_states) - 1)
        current = torch.tensor(test_states[0], dtype=torch.float32, device=DEVICE)
        rollout = []
        for _ in range(horizon):
            current, _ = model.one_step_predict(current, edge_index)
            rollout.append(current.cpu().numpy())

    one_step, rollout = np.asarray(one_step), np.asarray(rollout)
    one_step_target, rollout_target = test_states[1:], test_states[1:horizon + 1]
    error = np.abs(rollout - rollout_target)
    step_mae = error.mean(axis=(1, 2))
    dimension_mae = error.mean(axis=1)
    distance = np.linalg.norm(rollout - rollout_target, axis=2)
    metrics = {
        "one_step_mae": float(np.abs(one_step - one_step_target).mean()),
        "one_step_mse": float(((one_step - one_step_target) ** 2).mean()),
        "rollout_steps": horizon, "mae_at_h": float(step_mae[-1]),
        "cumulative_mae": float(step_mae.sum()), "ade": float(distance.mean()),
        "fde": float(distance[-1].mean()),
    }

    output_dir = Path(output_dir)
    dump_json(output_dir / "prediction_metrics.json", metrics)
    np.savez(output_dir / "rollout_predictions.npz", prediction=rollout,
             target=rollout_target, step_mae=step_mae, dimension_mae=dimension_mae)
    for key, value in metrics.items():
        if key != "rollout_steps":
            writer.add_scalar(f"Test/{key}", value, best_epoch)
    for step in range(horizon):
        writer.add_scalar("Rollout/MAE_all_dimensions", step_mae[step], step + 1)
        writer.add_scalars("Rollout/MAE_by_dimension", {
            "x": dimension_mae[step, 0], "y": dimension_mae[step, 1],
            "z": dimension_mae[step, 2],
        }, step + 1)
    writer.add_histogram("Test/rollout_absolute_error", error.reshape(-1), best_epoch)
    writer.add_text("Test/metrics", f"```json\n{json.dumps(metrics, indent=2)}\n```", best_epoch)
    print("\nTest metrics")
    for key, value in metrics.items():
        print(f"  {key}: {value}")
    return metrics


def export_symbolic_csv(model, train_states, adjacency, model_name, round_id, csv_dir, sample_size, seed):
    """Export neural outputs from training states only."""
    model.eval()
    target, source = np.where(np.asarray(adjacency) != 0)
    rng = np.random.default_rng(seed)
    indices = np.sort(rng.choice(len(train_states), min(sample_size, len(train_states)), replace=False))
    rows = []
    with torch.no_grad():
        for t in tqdm(indices, desc=f"Export round {round_id} training samples"):
            state = torch.tensor(train_states[t], dtype=torch.float32, device=DEVICE)
            autonomous = torch.cat([fn(state) for fn in model.node_fncs], dim=1)
            node_i, node_j = state[target], state[source]
            message_input = torch.cat([node_i, node_j], dim=1) if model.message_use_full_state \
                else torch.stack([node_i[:, 0], node_j[:, 0]], dim=1)
            interaction = model.msg_fnc(message_input).squeeze(1)
            for edge_id, (i, j) in enumerate(zip(target, source)):
                rows.append({
                    "round_id": round_id, "time_index_train": int(t),
                    "node1_id": int(i), "node2_id": int(j),
                    "node1_x": float(state[i, 0]), "node1_y": float(state[i, 1]),
                    "node1_z": float(state[i, 2]), "node2_x": float(state[j, 0]),
                    "node2_y": float(state[j, 1]), "node2_z": float(state[j, 2]),
                    "autonomous_x": float(autonomous[i, 0]),
                    "autonomous_y": float(autonomous[i, 1]),
                    "autonomous_z": float(autonomous[i, 2]),
                    "g_raw": float(interaction[edge_id]), "interaction": float(interaction[edge_id]),
                })
    path = Path(csv_dir) / f"{model_name}_round{round_id}_for_symbolic_regression.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).drop_duplicates().to_csv(path, index=False)
    print(f"Symbolic regression CSV: {path}")
    return str(path)


def run_experiment(case, args):
    set_seed(args.seed)
    round_id = {"round0_train": 0, "round1_enhance": 1,
                "round2_enhance": 2, "evaluate": 0}[args.mode]
    epochs = args.epochs or (1500 if round_id == 0 else 5000)
    learning_rate = args.learning_rate or (5e-4 if round_id == 0 else 2e-5)
    edge_index = make_edge_index(case["adjacency"])
    splits = split_states(case["timeseries"], args.train_ratio, args.val_ratio)
    train_states, val_states, test_states = splits

    symbolic_weight, symbolic_derivative = 0.0, None
    if round_id > 0:
        symbolic_weight = args.symbolic_weight
        symbolic_derivative = build_symbolic_derivative(
            train_states, case["adjacency"], case["expressions"]
        )
    train_set = make_dataset(train_states, edge_index, symbolic_derivative)
    val_set = make_dataset(val_states, edge_index)
    test_set = make_dataset(test_states, edge_index)
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False)

    model = DSFGNN3D(case["delt_t"], args.hidden, args.message_use_full_state).to(DEVICE)
    if round_id > 0:
        previous, _ = checkpoint_paths(case["model_name"], round_id - 1,
                                       args.base_model_dir, args.enhanced_model_dir)
        if not previous.exists():
            raise FileNotFoundError(f"Previous-round checkpoint not found: {previous}")
        load_checkpoint(model, previous)
        print(f"Loaded round {round_id - 1}: {previous}")

    checkpoint, config_path = checkpoint_paths(case["model_name"], round_id,
                                                args.base_model_dir, args.enhanced_model_dir)
    run_dir = Path(args.result_dir) / f"{case['model_name']}_round{round_id}_seed{args.seed}"
    tensorboard_dir = run_dir / "tensorboard"
    config = {
        "model_name": case["model_name"], "round_id": round_id, "dimension": 3,
        "unweighted_graph": True, "delt_t": case["delt_t"],
        "train_ratio": args.train_ratio, "val_ratio": args.val_ratio,
        "test_ratio": 1 - args.train_ratio - args.val_ratio,
        "train_states": len(train_states), "validation_states": len(val_states),
        "test_states": len(test_states), "parameters": model.parameter_count(),
        "epochs": epochs, "batch_size": args.batch_size, "learning_rate": learning_rate,
        "optimizer": "Adam", "weight_decay": args.weight_decay,
        "scheduler": {"name": "ReduceLROnPlateau", "factor": 0.5,
                      "patience": args.scheduler_patience, "min_lr": 1e-10},
        "loss_type": args.loss_type, "smooth_l1_beta": args.beta,
        "symbolic_weight": symbolic_weight,
        "symbolic_warmup_epochs": args.warmup_epochs if round_id > 0 else 0,
        "validation_metric": "one_step_state_loss",
        "early_stopping_patience": args.patience if args.patience > 0 else None,
        "min_delta": args.min_delta, "seed": args.seed,
        "expressions": case["expressions"] if round_id > 0 else None,
        "tensorboard_dir": str(tensorboard_dir),
    }
    dump_json(config_path, config)
    dump_json(run_dir / "config.json", config)
    dump_json(run_dir / "dataset_split.json", {
        "train_state_range": [0, len(train_states) - 1],
        "validation_state_range": [len(train_states), len(train_states) + len(val_states) - 1],
        "test_state_range": [len(train_states) + len(val_states), len(case["timeseries"]) - 1],
    })

    if args.disable_tensorboard:
        writer = NullWriter()
    else:
        if SummaryWriter is None:
            raise ImportError("TensorBoard is not installed. Run: pip install tensorboard")
        writer = SummaryWriter(str(tensorboard_dir))
    log_setup(writer, model, config, edge_index, splits)

    try:
        best_epoch, best_val = 0, float("nan")
        if args.mode != "evaluate":
            options = {
                "epochs": epochs, "lr": learning_rate, "weight_decay": args.weight_decay,
                "symbolic_weight": symbolic_weight, "warmup_epochs": args.warmup_epochs,
                "loss_type": args.loss_type, "beta": args.beta, "grad_clip": args.grad_clip,
                "scheduler_patience": args.scheduler_patience,
                "early_stopping_patience": args.patience if args.patience > 0 else None,
                "min_delta": args.min_delta, "histogram_interval": args.histogram_interval,
            }
            best_epoch, best_val = train_model(
                model, train_loader, val_loader, checkpoint, config, options,
                writer, run_dir / "train_history.csv"
            )
            print(f"Best validation state loss: {best_val:.6e} at epoch {best_epoch}")
        else:
            if not checkpoint.exists():
                raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
            load_checkpoint(model, checkpoint)

        test_state_loss = validation_loss(model, test_loader, args.loss_type, args.beta)
        writer.add_scalar("Test/state_loss", test_state_loss, best_epoch)
        metrics = evaluate_rollout(
            model, test_states, edge_index, run_dir, writer, best_epoch, args.rollout_steps
        )
        metrics["test_state_loss"] = test_state_loss
        dump_json(run_dir / "prediction_metrics.json", metrics)

        csv_path = None
        if args.mode != "evaluate":
            csv_path = export_symbolic_csv(
                model, train_states, case["adjacency"], case["model_name"], round_id,
                args.csv_dir, args.csv_sample_size, args.seed
            )
        writer.add_text("Run/final_summary",
                        f"Best epoch: **{best_epoch}**  \nBest validation: **{best_val:.8e}**  \n"
                        f"Test state loss: **{test_state_loss:.8e}**", best_epoch)
        writer.flush()
    finally:
        writer.close()

    print(f"Checkpoint: {checkpoint}")
    print(f"Results: {run_dir}")
    print(f"TensorBoard: {tensorboard_dir}")
    return {"checkpoint": str(checkpoint), "results": str(run_dir),
            "tensorboard": str(tensorboard_dir), "csv": csv_path, "metrics": metrics}


def load_case(name):
    adjacency = pd.read_csv("../Topoloogy/ba_adjacency_matrix.csv", header=None).values
    cases = {
        "Lorenz_BA": {
            "model_name": "Lorenz_BA_unweighted", "delt_t": 0.01,
            "state_file": "../Synthetic_data/lorenz_ba_state.csv",
            "expressions": {
                "x": "-10.11372051*x + 9.973268229*y",
                "y": "30.32933413*x - 2.163602014*y - 1.043722161*x*z",
                "z": "0.9982764869*x*y - 2.70537439*z",
                "inter": "0.1009191942*x_2",
            },
        },
        "Rossler_BA": {
            "model_name": "Rossler_BA_unweighted", "delt_t": 0.01,
            "state_file": "../Synthetic_data/rossler_ba_state.csv",
            "expressions": {
                "x": "-y-z", "y": "x+0.35*y", "z": "x*z-5.7*z+0.2",
                "inter": "-0.1*x_1+0.1*x_2",
            },
        },
    }
    case = cases[name]
    case["adjacency"] = adjacency
    case["timeseries"] = pd.read_csv(case["state_file"]).values.reshape(-1, 20, 3)
    return case


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--use-case", choices=["Lorenz_BA", "Rossler_BA"], default="Lorenz_BA")
    parser.add_argument("--mode", choices=["round0_train", "round1_enhance",
                                           "round2_enhance", "evaluate"], default="round0_train")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--weight-decay", type=float, default=1e-8)
    parser.add_argument("--loss-type", choices=["smooth_l1", "mse", "l1"], default="smooth_l1")
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--symbolic-weight", type=float, default=1.0)
    parser.add_argument("--warmup-epochs", type=int, default=200)
    parser.add_argument("--scheduler-patience", type=int, default=30)
    parser.add_argument("--patience", type=int, default=100)
    parser.add_argument("--min-delta", type=float, default=0.0)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--rollout-steps", type=int, default=100)
    parser.add_argument("--csv-sample-size", type=int, default=5000)
    parser.add_argument("--histogram-interval", type=int, default=100)
    parser.add_argument("--message-use-full-state", action="store_true")
    parser.add_argument("--disable-tensorboard", action="store_true")
    parser.add_argument("--base-model-dir", default="../Model_parameters")
    parser.add_argument("--enhanced-model-dir", default="../Enhanced-Model-parameters")
    parser.add_argument("--result-dir", default="../Results")
    parser.add_argument("--csv-dir", default="../csv-for-expression")
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    run_experiment(load_case(arguments.use_case), arguments)
