# -*- coding: utf-8 -*-
r"""
sindy_round_csv_10runs_four_dynamics.py

用途
----
对 train_all_edges_multiround.py 导出的单个符号回归 CSV 执行 SINDy-STLSQ 回归。

支持四种动力学：
    Lorenz_BA
    Rossler_BA
    Epi_BA
    Gene_BA

默认输入文件命名：
    <csv_dir>/<Case>_<graph_type>_round<round_id>_for_symbolic_regression.csv

例如：
    ../csv-for-expression/Lorenz_BA_unweighted_round0_for_symbolic_regression.csv

核心流程
--------
1. 对原始 CSV 做整行精确去重，并保存 *_deduplicated.csv。
2. 针对每个回归任务再次按“输入列 + 目标列”去重：
       autonomous_x/y/z:
           [node1_x, node1_y, node1_z] -> autonomous_x/y/z
       interaction:
           [node1_x, node2_x] -> g_raw
   任务级去重可以消除同一 node1 自治输出因多条边而产生的重复。
3. 将每个任务的去重数据随机打乱后划分为 10 个互不重叠的采样子集。
4. 每个子集独立执行一次 SINDy-STLSQ，总计回归 10 次。
5. 四种动力学使用不同的候选库、threshold 网格和 alpha 网格。
6. 每次回归保存在独立 run_01 ... run_10 文件夹。
7. 汇总 10 次结果，输出结构出现频率和共识表达式 JSON。

说明
----
- 这是标准的 SINDy Sequential Thresholded Least Squares（STLSQ）实现。
- 不依赖 pysindy；依赖 numpy、pandas。
- threshold 在归一化候选库空间中执行，最终系数会还原到原始变量尺度。
- 候选 threshold/alpha 使用采样内训练集拟合、验证集选择；
  最优超参数再在该次完整采样数据上重新拟合，得到最终表达式。
- 默认 interaction 只使用 x_1、x_2，因为当前 GNN 默认
  message_use_full_state=False。可用 --interaction_full_state 开启完整状态输入。

安装依赖
--------
    pip install numpy pandas

当前 Lorenz round0 运行示例
--------------------------
    cd E:\DSF\models

    C:\Users\26552\AppData\Local\Programs\Python\Python312\python.exe ^
      .\sindy_round_csv_10runs_four_dynamics.py ^
      --use_case Lorenz_BA ^
      --csv_dir E:\DSF\csv-for-expression ^
      --round_id 0 ^
      --graph_type unweighted ^
      --n_runs 10 ^
      --sample_size 30000

 C:\Users\26552\AppData\Local\Programs\Python\Python312\python.exe ^
      .\sindy_round_csv_10runs_four_dynamics.py ^
      --use_case Rossler_BA ^
      --csv_dir E:\DSF\csv-for-expression ^
      --round_id 0 ^
      --graph_type unweighted ^
      --n_runs 10 ^
      --sample_size 30000



一次运行四种动力学
------------------
    C:\Users\26552\AppData\Local\Programs\Python\Python312\python.exe ^
      .\sindy_round_csv_10runs_four_dynamics.py ^
      --use_case all ^
      --csv_dir E:\DSF\csv-for-expression ^
      --round_id 0 ^
      --graph_type unweighted ^
      --n_runs 10 ^
      --sample_size 30000

显式指定单个 CSV
----------------
    python sindy_round_csv_10runs_four_dynamics.py ^
      --use_case Lorenz_BA ^
      --input_csv E:\DSF\csv-for-expression\Lorenz_BA_unweighted_round0_for_symbolic_regression.csv
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import traceback
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


# =============================================================================
# 1. Case-specific configuration
# =============================================================================

SUPPORTED_CASES = ("Lorenz_BA", "Rossler_BA", "Epi_BA", "Gene_BA")
DIM_LABELS = ("x", "y", "z")


@dataclass(frozen=True)
class CaseConfig:
    dimension: int
    thresholds: Tuple[float, ...]
    alphas: Tuple[float, ...]
    validation_tolerance_ratio: float
    max_preferred_terms: int
    library_description: str


# threshold 与 alpha 明确按动力学分别设置，不共享同一组参数。
CASE_CONFIGS: Dict[str, CaseConfig] = {
    "Lorenz_BA": CaseConfig(
        dimension=3,
        thresholds=(1e-4, 3e-4, 1e-3, 3e-3, 1e-2),
        alphas=(1e-10, 1e-8, 1e-6),
        validation_tolerance_ratio=0.03,
        max_preferred_terms=6,
        library_description=(
            "Lorenz-specific quadratic autonomous library and "
            "linear/difference interaction library"
        ),
    ),
    "Rossler_BA": CaseConfig(
        dimension=3,
        thresholds=(1e-5, 3e-5, 1e-4, 3e-4, 1e-3),
        alphas=(1e-12, 1e-10, 1e-8, 1e-6),
        validation_tolerance_ratio=0.03,
        max_preferred_terms=6,
        library_description=(
            "Rossler-specific linear+xz autonomous library and "
            "linear/difference interaction library"
        ),
    ),
    "Epi_BA": CaseConfig(
        dimension=1,
        thresholds=(1e-4, 3e-4, 1e-3, 3e-3, 1e-2),
        alphas=(1e-8, 1e-6, 1e-4, 1e-3),
        validation_tolerance_ratio=0.05,
        max_preferred_terms=4,
        library_description=(
            "Epidemic/SIS autonomous polynomial library and "
            "(1-x_1)*x_2 infection interaction library"
        ),
    ),
    "Gene_BA": CaseConfig(
        dimension=1,
        thresholds=(1e-5, 1e-4, 5e-4, 1e-3, 5e-3),
        alphas=(1e-6, 1e-4, 1e-3, 1e-2),
        validation_tolerance_ratio=0.05,
        max_preferred_terms=5,
        library_description=(
            "Gene regulatory library with Hill/saturation terms "
            "x_2**2/(1+x_2**2)"
        ),
    ),
}


@dataclass
class RunConfig:
    use_case: str
    csv_dir: str
    input_csv: Optional[str]
    output_root: str
    round_id: int
    graph_type: str
    n_runs: int
    sample_size: Optional[int]
    validation_ratio: float
    random_seed: int
    chunksize: int
    max_iter: int
    interaction_full_state: bool
    overwrite_deduplicated: bool
    save_task_deduplicated_csv: bool


@dataclass(frozen=True)
class TaskSpec:
    task_name: str
    kind: str
    output_key: str
    input_columns: Tuple[str, ...]
    variable_names: Tuple[str, ...]
    target_column: str


# =============================================================================
# 2. Generic utilities
# =============================================================================

def ensure_dir(path: Path | str) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_json(obj: Any, path: Path | str) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return [json_safe(v) for v in value.tolist()]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        value = float(value)
        return value if math.isfinite(value) else None
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    return value


def metric_mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.float64).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    return float(np.mean((y_true - y_pred) ** 2))


def metric_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(metric_mse(y_true, y_pred)))


def metric_mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.float64).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    return float(np.mean(np.abs(y_true - y_pred)))


def metric_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.float64).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    if ss_tot <= 1e-30:
        return float("nan")
    return float(1.0 - ss_res / ss_tot)


def evaluate_metrics(y_true: np.ndarray, y_pred: np.ndarray, prefix: str) -> Dict[str, float]:
    return {
        f"{prefix}_mse": metric_mse(y_true, y_pred),
        f"{prefix}_rmse": metric_rmse(y_true, y_pred),
        f"{prefix}_mae": metric_mae(y_true, y_pred),
        f"{prefix}_r2": metric_r2(y_true, y_pred),
    }


def clean_numeric_dataframe(df: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(
            f"CSV 缺少列 {missing}。当前列为：{list(df.columns)}"
        )

    out = df.loc[:, list(columns)].copy()
    for col in columns:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    out = out.replace([np.inf, -np.inf], np.nan).dropna()
    out = out.drop_duplicates(subset=list(columns), keep="first")
    out = out.reset_index(drop=True)

    if out.empty:
        raise ValueError(f"列 {list(columns)} 清洗并去重后没有有效数据。")
    return out


def canonical_term_signature(coef: np.ndarray, term_names: Sequence[str], tol: float = 1e-12) -> str:
    active = [
        term
        for c, term in zip(np.asarray(coef).reshape(-1), term_names)
        if abs(float(c)) > tol
    ]
    return " + ".join(active) if active else "0"


def coef_to_expression(
    coef: np.ndarray,
    term_names: Sequence[str],
    digits: int = 12,
    tol: float = 1e-12,
) -> str:
    pieces: List[str] = []
    for value, term in zip(np.asarray(coef).reshape(-1), term_names):
        value = float(value)
        if abs(value) <= tol:
            continue

        magnitude = abs(value)
        coef_text = f"{magnitude:.{digits}g}"

        if term == "1":
            body = coef_text
        else:
            body = f"({coef_text})*({term})"

        if not pieces:
            pieces.append(body if value >= 0 else f"-{body}")
        else:
            pieces.append(f" + {body}" if value >= 0 else f" - {body}")

    return "".join(pieces) if pieces else "0"


def select_cases(use_case: str) -> List[str]:
    if use_case.lower() == "all":
        return list(SUPPORTED_CASES)
    if use_case not in SUPPORTED_CASES:
        raise ValueError(f"未知 use_case={use_case!r}。可选：{SUPPORTED_CASES} 或 all")
    return [use_case]


# =============================================================================
# 3. Source CSV discovery and deduplication
# =============================================================================

def resolve_input_csv(
    case_name: str,
    csv_dir: Path,
    round_id: int,
    graph_type: str,
    explicit_input_csv: Optional[str],
    number_of_cases: int,
) -> Path:
    if explicit_input_csv:
        if number_of_cases != 1:
            raise ValueError("--input_csv 只能在 --use_case 指定单个动力学时使用。")
        path = Path(explicit_input_csv).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(f"找不到显式输入 CSV：{path}")
        return path

    exact = csv_dir / (
        f"{case_name}_{graph_type}_round{round_id}_for_symbolic_regression.csv"
    )
    if exact.exists():
        return exact.resolve()

    fallback_exact = csv_dir / (
        f"{case_name}_round{round_id}_for_symbolic_regression.csv"
    )
    if fallback_exact.exists():
        return fallback_exact.resolve()

    patterns = [
        f"{case_name}*{graph_type}*round{round_id}*for_symbolic_regression.csv",
        f"{case_name}*round{round_id}*for_symbolic_regression.csv",
    ]
    matches: List[Path] = []
    for pattern in patterns:
        matches.extend(sorted(csv_dir.glob(pattern)))
        if matches:
            break

    unique_matches = []
    seen = set()
    for p in matches:
        rp = str(p.resolve())
        if rp not in seen and "_deduplicated" not in p.stem:
            unique_matches.append(p.resolve())
            seen.add(rp)

    if len(unique_matches) == 1:
        return unique_matches[0]
    if len(unique_matches) > 1:
        raise RuntimeError(
            "找到多个候选 CSV，请使用 --input_csv 明确指定：\n  "
            + "\n  ".join(str(p) for p in unique_matches)
        )

    raise FileNotFoundError(
        f"在 {csv_dir.resolve()} 中找不到 {case_name} round{round_id} 的符号回归 CSV。\n"
        f"优先查找文件：{exact.name}"
    )


def deduplicate_source_csv(
    source_csv: Path,
    case_root: Path,
    chunksize: int,
    overwrite: bool,
) -> Tuple[pd.DataFrame, Path, Dict[str, int]]:
    """
    对原 CSV 做整行精确去重。

    为降低一次性读取压力，先按 chunk 内去重，再合并做全局去重。
    最终 DataFrame 仍需驻留内存，用于后续多个任务，避免重复读取大型 CSV。
    """
    dedup_dir = ensure_dir(case_root / "00_source_deduplicated")
    dedup_path = dedup_dir / f"{source_csv.stem}_deduplicated.csv"
    stats_path = dedup_dir / "deduplication_stats.json"

    if dedup_path.exists() and not overwrite:
        print(f"[Dedup] 复用已有去重 CSV：{dedup_path}")
        dedup_df = pd.read_csv(dedup_path, low_memory=False)
        stats = {
            "raw_rows": -1,
            "chunk_deduplicated_rows": -1,
            "final_deduplicated_rows": int(len(dedup_df)),
            "exact_duplicates_removed": -1,
            "reused_existing_file": 1,
        }
        return dedup_df, dedup_path, stats

    print(f"[Dedup] 开始读取并整行去重：{source_csv}")
    chunk_frames: List[pd.DataFrame] = []
    raw_rows = 0
    chunk_rows = 0

    reader = pd.read_csv(
        source_csv,
        chunksize=max(1, int(chunksize)),
        low_memory=False,
    )
    for chunk_id, chunk in enumerate(reader, start=1):
        raw_rows += len(chunk)
        chunk = chunk.drop_duplicates(keep="first")
        chunk_rows += len(chunk)
        chunk_frames.append(chunk)
        print(
            f"  chunk {chunk_id:03d}: raw cumulative={raw_rows:,}, "
            f"chunk-dedup cumulative={chunk_rows:,}"
        )

    if not chunk_frames:
        raise ValueError(f"输入 CSV 为空：{source_csv}")

    merged = pd.concat(chunk_frames, ignore_index=True)
    del chunk_frames

    dedup_df = merged.drop_duplicates(keep="first").reset_index(drop=True)
    del merged

    dedup_df.to_csv(dedup_path, index=False)

    stats = {
        "raw_rows": int(raw_rows),
        "chunk_deduplicated_rows": int(chunk_rows),
        "final_deduplicated_rows": int(len(dedup_df)),
        "exact_duplicates_removed": int(raw_rows - len(dedup_df)),
        "reused_existing_file": 0,
    }
    save_json(stats, stats_path)

    print(
        f"[Dedup] 完成：原始 {raw_rows:,} 行 -> 精确去重后 {len(dedup_df):,} 行，"
        f"删除 {raw_rows - len(dedup_df):,} 行。"
    )
    print(f"[Dedup] 保存到：{dedup_path}")
    return dedup_df, dedup_path, stats


# =============================================================================
# 4. Regression task construction
# =============================================================================

def infer_interaction_target(columns: Sequence[str]) -> str:
    # g_raw 是 GNN 消息网络的原始交互输出，最适合作为 expression_inter 的目标。
    for candidate in ("g_raw", "interaction", "interaction_x", "inter_x"):
        if candidate in columns:
            return candidate
    raise ValueError(
        "找不到交互目标列。需要以下任一列："
        "g_raw / interaction / interaction_x / inter_x"
    )


def build_task_specs(
    case_name: str,
    source_columns: Sequence[str],
    interaction_full_state: bool,
) -> List[TaskSpec]:
    case_cfg = CASE_CONFIGS[case_name]
    dim = case_cfg.dimension

    state_columns = tuple(f"node1_{d}" for d in DIM_LABELS[:dim])
    state_variables = tuple(DIM_LABELS[:dim])

    missing_state = [c for c in state_columns if c not in source_columns]
    if missing_state:
        raise ValueError(
            f"{case_name} 缺少自治项输入列 {missing_state}。当前列：{list(source_columns)}"
        )

    tasks: List[TaskSpec] = []
    for d in DIM_LABELS[:dim]:
        target = f"autonomous_{d}"
        if target not in source_columns:
            raise ValueError(
                f"{case_name} 缺少自治项目标列 {target!r}。当前列：{list(source_columns)}"
            )
        tasks.append(
            TaskSpec(
                task_name=f"autonomous_{d}",
                kind="autonomous",
                output_key=f"expression_{d}",
                input_columns=state_columns,
                variable_names=state_variables,
                target_column=target,
            )
        )

    interaction_target = infer_interaction_target(source_columns)

    if interaction_full_state and dim > 1:
        inter_inputs = (
            tuple(f"node1_{d}" for d in DIM_LABELS[:dim])
            + tuple(f"node2_{d}" for d in DIM_LABELS[:dim])
        )
        inter_vars = (
            tuple(f"{d}_1" for d in DIM_LABELS[:dim])
            + tuple(f"{d}_2" for d in DIM_LABELS[:dim])
        )
    else:
        inter_inputs = ("node1_x", "node2_x")
        inter_vars = ("x_1", "x_2")

    missing_inter = [c for c in inter_inputs if c not in source_columns]
    if missing_inter:
        raise ValueError(
            f"{case_name} 缺少交互项输入列 {missing_inter}。当前列：{list(source_columns)}"
        )

    tasks.append(
        TaskSpec(
            task_name="interaction",
            kind="interaction",
            output_key="expression_inter",
            input_columns=inter_inputs,
            variable_names=inter_vars,
            target_column=interaction_target,
        )
    )
    return tasks


def materialize_task_dataframe(
    source_df: pd.DataFrame,
    task: TaskSpec,
    task_dedup_dir: Path,
    save_csv: bool,
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    selected_columns = list(task.input_columns) + [task.target_column]
    before = len(source_df)
    task_df = clean_numeric_dataframe(source_df, selected_columns)
    after = len(task_df)

    rename_map = {
        source_name: variable_name
        for source_name, variable_name in zip(task.input_columns, task.variable_names)
    }
    rename_map[task.target_column] = "target"
    task_df = task_df.rename(columns=rename_map)
    task_df = task_df.loc[:, list(task.variable_names) + ["target"]]

    stats = {
        "source_exact_deduplicated_rows": int(before),
        "task_deduplicated_rows": int(after),
        "task_duplicates_or_invalid_removed": int(before - after),
    }

    ensure_dir(task_dedup_dir)
    if save_csv:
        task_df.to_csv(
            task_dedup_dir / f"{task.task_name}_task_deduplicated.csv",
            index=False,
        )
    save_json(
        {
            "task": asdict(task),
            "stats": stats,
        },
        task_dedup_dir / f"{task.task_name}_task_deduplication_info.json",
    )
    return task_df, stats


def make_disjoint_sample_indices(
    n_rows: int,
    n_runs: int,
    sample_size: Optional[int],
    seed: int,
) -> List[np.ndarray]:
    if n_rows < n_runs:
        raise ValueError(
            f"任务有效样本数 {n_rows} 小于 n_runs={n_runs}，无法分成互不重叠的采样。"
        )

    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(n_rows)
    partitions = np.array_split(shuffled, n_runs)

    result: List[np.ndarray] = []
    for part in partitions:
        if sample_size is not None and sample_size > 0 and len(part) > sample_size:
            part = part[: int(sample_size)]
        if len(part) < 10:
            raise ValueError(
                f"某个采样子集只有 {len(part)} 行，无法稳定回归。"
            )
        result.append(np.asarray(part, dtype=np.int64))
    return result


# =============================================================================
# 5. Case-specific SINDy libraries
# =============================================================================

def _variable_map(X: np.ndarray, names: Sequence[str]) -> Dict[str, np.ndarray]:
    return {name: X[:, i] for i, name in enumerate(names)}


def _append_term(
    columns: List[np.ndarray],
    names: List[str],
    term_name: str,
    values: np.ndarray,
    n_rows: int,
) -> None:
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    if len(values) != n_rows:
        raise ValueError(f"候选项 {term_name} 长度错误：{len(values)} != {n_rows}")
    if not np.all(np.isfinite(values)):
        return
    columns.append(values)
    names.append(term_name)


def build_lorenz_library(
    X: np.ndarray,
    variable_names: Sequence[str],
    kind: str,
) -> Tuple[np.ndarray, List[str]]:
    n = len(X)
    v = _variable_map(X, variable_names)
    cols: List[np.ndarray] = []
    names: List[str] = []

    _append_term(cols, names, "1", np.ones(n), n)

    if kind == "autonomous":
        for name in ("x", "y", "z"):
            if name in v:
                _append_term(cols, names, name, v[name], n)
        for name in ("x", "y", "z"):
            if name in v:
                _append_term(cols, names, f"{name}**2", v[name] ** 2, n)
        for a, b in (("x", "y"), ("x", "z"), ("y", "z")):
            if a in v and b in v:
                _append_term(cols, names, f"{a}*{b}", v[a] * v[b], n)
    else:
        # 避免同时加入 x_1、x_2、x_2-x_1 造成精确共线。
        # x_2 与 x_2-x_1 已能同时表达 source-only 和 diffusive coupling。
        if "x_1" in v and "x_2" in v:
            _append_term(cols, names, "x_2", v["x_2"], n)
            _append_term(cols, names, "x_2-x_1", v["x_2"] - v["x_1"], n)
            _append_term(cols, names, "x_1*x_2", v["x_1"] * v["x_2"], n)
            _append_term(cols, names, "x_1**2", v["x_1"] ** 2, n)
            _append_term(cols, names, "x_2**2", v["x_2"] ** 2, n)

        # interaction_full_state=True 时补充其他维度的 source 项与差分。
        for d in ("y", "z"):
            a, b = f"{d}_1", f"{d}_2"
            if a in v and b in v:
                _append_term(cols, names, b, v[b], n)
                _append_term(cols, names, f"{b}-{a}", v[b] - v[a], n)
                _append_term(cols, names, f"{a}*{b}", v[a] * v[b], n)

    return np.column_stack(cols), names


def build_rossler_library(
    X: np.ndarray,
    variable_names: Sequence[str],
    kind: str,
) -> Tuple[np.ndarray, List[str]]:
    n = len(X)
    v = _variable_map(X, variable_names)
    cols: List[np.ndarray] = []
    names: List[str] = []

    _append_term(cols, names, "1", np.ones(n), n)

    if kind == "autonomous":
        for name in ("x", "y", "z"):
            if name in v:
                _append_term(cols, names, name, v[name], n)

        # Rossler 的关键非线性项为 x*z。
        if "x" in v and "z" in v:
            _append_term(cols, names, "x*z", v["x"] * v["z"], n)

        # 少量二阶备选项用于吸收神经模块拟合偏差。
        for term, a, b in (
            ("x*y", "x", "y"),
            ("y*z", "y", "z"),
        ):
            if a in v and b in v:
                _append_term(cols, names, term, v[a] * v[b], n)
        for name in ("x", "y", "z"):
            if name in v:
                _append_term(cols, names, f"{name}**2", v[name] ** 2, n)
    else:
        # 避免 x_1、x_2、x_2-x_1 三者同时出现造成精确共线。
        if "x_1" in v and "x_2" in v:
            _append_term(cols, names, "x_2", v["x_2"], n)
            _append_term(cols, names, "x_2-x_1", v["x_2"] - v["x_1"], n)
            _append_term(cols, names, "x_1*x_2", v["x_1"] * v["x_2"], n)
            _append_term(cols, names, "x_1**2", v["x_1"] ** 2, n)
            _append_term(cols, names, "x_2**2", v["x_2"] ** 2, n)

        for d in ("y", "z"):
            a, b = f"{d}_1", f"{d}_2"
            if a in v and b in v:
                _append_term(cols, names, b, v[b], n)
                _append_term(cols, names, f"{b}-{a}", v[b] - v[a], n)
                _append_term(cols, names, f"{a}*{b}", v[a] * v[b], n)

    return np.column_stack(cols), names


def build_epi_library(
    X: np.ndarray,
    variable_names: Sequence[str],
    kind: str,
) -> Tuple[np.ndarray, List[str]]:
    n = len(X)
    v = _variable_map(X, variable_names)
    cols: List[np.ndarray] = []
    names: List[str] = []

    _append_term(cols, names, "1", np.ones(n), n)

    if kind == "autonomous":
        x = v["x"]
        _append_term(cols, names, "x", x, n)
        _append_term(cols, names, "x**2", x ** 2, n)
        _append_term(cols, names, "x**3", x ** 3, n)
    else:
        x1 = v["x_1"]
        x2 = v["x_2"]
        _append_term(cols, names, "x_1", x1, n)
        _append_term(cols, names, "x_2", x2, n)
        _append_term(cols, names, "(1-x_1)*x_2", (1.0 - x1) * x2, n)
        _append_term(cols, names, "x_1**2", x1 ** 2, n)
        _append_term(cols, names, "x_2**2", x2 ** 2, n)

    return np.column_stack(cols), names


def build_gene_library(
    X: np.ndarray,
    variable_names: Sequence[str],
    kind: str,
) -> Tuple[np.ndarray, List[str]]:
    n = len(X)
    v = _variable_map(X, variable_names)
    cols: List[np.ndarray] = []
    names: List[str] = []

    _append_term(cols, names, "1", np.ones(n), n)

    if kind == "autonomous":
        x = v["x"]
        denom = 1.0 + x ** 2
        _append_term(cols, names, "x", x, n)
        _append_term(cols, names, "x**2", x ** 2, n)
        _append_term(cols, names, "x**3", x ** 3, n)
        _append_term(cols, names, "x/(1+x**2)", x / denom, n)
        _append_term(cols, names, "x**2/(1+x**2)", x ** 2 / denom, n)
    else:
        x1 = v["x_1"]
        x2 = v["x_2"]
        denom2 = 1.0 + x2 ** 2

        _append_term(cols, names, "x_1", x1, n)
        _append_term(cols, names, "x_2", x2, n)
        _append_term(
            cols,
            names,
            "x_2**2/(1+x_2**2)",
            x2 ** 2 / denom2,
            n,
        )
        _append_term(
            cols,
            names,
            "x_2/(1+x_2**2)",
            x2 / denom2,
            n,
        )
        _append_term(
            cols,
            names,
            "x_1*x_2**2/(1+x_2**2)",
            x1 * (x2 ** 2) / denom2,
            n,
        )

    return np.column_stack(cols), names


def build_case_library(
    case_name: str,
    X: np.ndarray,
    variable_names: Sequence[str],
    kind: str,
) -> Tuple[np.ndarray, List[str]]:
    if case_name == "Lorenz_BA":
        return build_lorenz_library(X, variable_names, kind)
    if case_name == "Rossler_BA":
        return build_rossler_library(X, variable_names, kind)
    if case_name == "Epi_BA":
        return build_epi_library(X, variable_names, kind)
    if case_name == "Gene_BA":
        return build_gene_library(X, variable_names, kind)
    raise ValueError(f"不支持的动力学：{case_name}")


# =============================================================================
# 6. SINDy-STLSQ fitting
# =============================================================================

def ridge_solve(A: np.ndarray, y: np.ndarray, alpha: float) -> np.ndarray:
    A = np.asarray(A, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64).reshape(-1, 1)

    if A.shape[1] == 0:
        return np.zeros(0, dtype=np.float64)

    if alpha > 0:
        lhs = A.T @ A + float(alpha) * np.eye(A.shape[1], dtype=np.float64)
        rhs = A.T @ y
        try:
            return np.linalg.solve(lhs, rhs).reshape(-1)
        except np.linalg.LinAlgError:
            return np.linalg.lstsq(lhs, rhs, rcond=None)[0].reshape(-1)

    return np.linalg.lstsq(A, y, rcond=None)[0].reshape(-1)


def stlsq_fit(
    Theta: np.ndarray,
    y: np.ndarray,
    threshold: float,
    alpha: float,
    max_iter: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    threshold 在归一化库列对应的系数上执行。

    返回：
        raw_coef: 还原到原始候选项尺度的系数
        scaled_coef: 归一化库空间系数
    """
    Theta = np.asarray(Theta, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64).reshape(-1)

    if Theta.ndim != 2:
        raise ValueError(f"Theta 必须为二维矩阵，当前形状：{Theta.shape}")
    if len(Theta) != len(y):
        raise ValueError(f"Theta 与 y 行数不一致：{len(Theta)} != {len(y)}")

    scale = np.linalg.norm(Theta, axis=0) / np.sqrt(max(1, len(Theta)))
    scale[~np.isfinite(scale)] = 1.0
    scale[scale <= 1e-12] = 1.0

    A = Theta / scale.reshape(1, -1)
    coef = ridge_solve(A, y, alpha)
    active = np.ones(A.shape[1], dtype=bool)

    for _ in range(max(1, int(max_iter))):
        new_active = np.abs(coef) >= float(threshold)

        if not np.any(new_active):
            new_active[np.argmax(np.abs(coef))] = True

        if np.array_equal(new_active, active):
            break

        active = new_active
        next_coef = np.zeros_like(coef)
        next_coef[active] = ridge_solve(A[:, active], y, alpha)
        coef = next_coef

    raw_coef = coef / scale
    raw_coef[np.abs(raw_coef) <= 1e-12] = 0.0
    coef[np.abs(coef) <= 1e-12] = 0.0
    return raw_coef, coef


def train_validation_indices(
    n_rows: int,
    validation_ratio: float,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    if not (0.0 < validation_ratio < 1.0):
        raise ValueError(
            f"validation_ratio 必须在 (0,1) 内，当前为 {validation_ratio}"
        )
    if n_rows < 20:
        raise ValueError(f"样本数 {n_rows} 太少，无法稳定划分训练/验证集。")

    rng = np.random.default_rng(seed)
    indices = rng.permutation(n_rows)
    n_val = max(1, int(round(n_rows * validation_ratio)))
    n_val = min(n_rows - 1, n_val)

    val_idx = indices[:n_val]
    train_idx = indices[n_val:]
    return train_idx, val_idx


def select_best_candidate(
    candidates: pd.DataFrame,
    tolerance_ratio: float,
    max_preferred_terms: int,
) -> pd.Series:
    valid = candidates.copy()
    valid = valid.replace([np.inf, -np.inf], np.nan)
    valid = valid.dropna(subset=["val_mse", "val_mae", "n_terms"])

    if valid.empty:
        raise RuntimeError("所有 threshold/alpha 候选均回归失败。")

    best_val_mse = float(valid["val_mse"].min())
    tolerance = best_val_mse * (1.0 + float(tolerance_ratio)) + 1e-30
    near = valid[valid["val_mse"] <= tolerance].copy()

    preferred = near[near["n_terms"] <= int(max_preferred_terms)].copy()
    pool = preferred if not preferred.empty else near

    return pool.sort_values(
        ["n_terms", "val_mse", "val_mae", "alpha", "threshold"],
        ascending=[True, True, True, True, False],
    ).iloc[0]


def run_one_task_one_sample(
    case_name: str,
    task: TaskSpec,
    sample_df: pd.DataFrame,
    run_id: int,
    run_task_dir: Path,
    case_cfg: CaseConfig,
    validation_ratio: float,
    seed: int,
    max_iter: int,
) -> Dict[str, Any]:
    ensure_dir(run_task_dir)
    sample_path = run_task_dir / "sampled_regression_data.csv"
    sample_df.to_csv(sample_path, index=False)

    X = sample_df.loc[:, list(task.variable_names)].to_numpy(dtype=np.float64)
    y = sample_df["target"].to_numpy(dtype=np.float64).reshape(-1)

    train_idx, val_idx = train_validation_indices(
        n_rows=len(sample_df),
        validation_ratio=validation_ratio,
        seed=seed,
    )

    X_train = X[train_idx]
    y_train = y[train_idx]
    X_val = X[val_idx]
    y_val = y[val_idx]

    Theta_train, term_names = build_case_library(
        case_name=case_name,
        X=X_train,
        variable_names=task.variable_names,
        kind=task.kind,
    )
    Theta_val, term_names_val = build_case_library(
        case_name=case_name,
        X=X_val,
        variable_names=task.variable_names,
        kind=task.kind,
    )
    if term_names != term_names_val:
        raise RuntimeError("训练集和验证集候选库项不一致。")

    pd.DataFrame({"term": term_names}).to_csv(
        run_task_dir / "sindy_library_terms.csv",
        index=False,
    )

    candidate_rows: List[Dict[str, Any]] = []
    candidate_coefs: Dict[Tuple[float, float], np.ndarray] = {}

    for alpha in case_cfg.alphas:
        for threshold in case_cfg.thresholds:
            try:
                raw_coef, scaled_coef = stlsq_fit(
                    Theta=Theta_train,
                    y=y_train,
                    threshold=float(threshold),
                    alpha=float(alpha),
                    max_iter=max_iter,
                )
                train_pred = Theta_train @ raw_coef
                val_pred = Theta_val @ raw_coef

                n_terms = int(np.count_nonzero(np.abs(raw_coef) > 1e-12))
                expression = coef_to_expression(raw_coef, term_names)
                signature = canonical_term_signature(raw_coef, term_names)

                row: Dict[str, Any] = {
                    "case_name": case_name,
                    "run_id": int(run_id),
                    "task_name": task.task_name,
                    "kind": task.kind,
                    "threshold": float(threshold),
                    "alpha": float(alpha),
                    "max_iter": int(max_iter),
                    "n_terms": n_terms,
                    "expression": expression,
                    "structure_signature": signature,
                    "n_sample": int(len(sample_df)),
                    "n_train": int(len(train_idx)),
                    "n_validation": int(len(val_idx)),
                }
                row.update(evaluate_metrics(y_train, train_pred, "train"))
                row.update(evaluate_metrics(y_val, val_pred, "val"))
                candidate_rows.append(row)
                candidate_coefs[(float(threshold), float(alpha))] = raw_coef
            except Exception as exc:
                candidate_rows.append(
                    {
                        "case_name": case_name,
                        "run_id": int(run_id),
                        "task_name": task.task_name,
                        "kind": task.kind,
                        "threshold": float(threshold),
                        "alpha": float(alpha),
                        "max_iter": int(max_iter),
                        "n_terms": np.nan,
                        "expression": "",
                        "structure_signature": "",
                        "n_sample": int(len(sample_df)),
                        "n_train": int(len(train_idx)),
                        "n_validation": int(len(val_idx)),
                        "error": repr(exc),
                        "traceback": traceback.format_exc(),
                    }
                )

    candidates = pd.DataFrame(candidate_rows)
    candidates.to_csv(run_task_dir / "all_threshold_alpha_candidates.csv", index=False)

    best = select_best_candidate(
        candidates=candidates,
        tolerance_ratio=case_cfg.validation_tolerance_ratio,
        max_preferred_terms=case_cfg.max_preferred_terms,
    )

    best_threshold = float(best["threshold"])
    best_alpha = float(best["alpha"])
    best_train_coef = candidate_coefs[(best_threshold, best_alpha)]

    train_coef_df = pd.DataFrame(
        {
            "term": term_names,
            "coefficient": best_train_coef,
            "active": np.abs(best_train_coef) > 1e-12,
        }
    )
    train_coef_df.to_csv(
        run_task_dir / "selected_train_validation_coefficients.csv",
        index=False,
    )

    # 使用验证集选择出的 threshold/alpha，在本次完整采样上重新拟合。
    Theta_full, full_term_names = build_case_library(
        case_name=case_name,
        X=X,
        variable_names=task.variable_names,
        kind=task.kind,
    )
    full_coef, _ = stlsq_fit(
        Theta=Theta_full,
        y=y,
        threshold=best_threshold,
        alpha=best_alpha,
        max_iter=max_iter,
    )
    full_pred = Theta_full @ full_coef

    refit_expression = coef_to_expression(full_coef, full_term_names)
    refit_signature = canonical_term_signature(full_coef, full_term_names)
    refit_n_terms = int(np.count_nonzero(np.abs(full_coef) > 1e-12))

    full_coef_df = pd.DataFrame(
        {
            "term": full_term_names,
            "coefficient": full_coef,
            "active": np.abs(full_coef) > 1e-12,
        }
    )
    full_coef_df.to_csv(
        run_task_dir / "full_sample_refit_coefficients.csv",
        index=False,
    )

    result: Dict[str, Any] = {
        "case_name": case_name,
        "run_id": int(run_id),
        "task_name": task.task_name,
        "kind": task.kind,
        "output_key": task.output_key,
        "input_columns": list(task.input_columns),
        "variable_names": list(task.variable_names),
        "target_column": task.target_column,
        "n_sample": int(len(sample_df)),
        "n_train": int(len(train_idx)),
        "n_validation": int(len(val_idx)),
        "threshold": best_threshold,
        "alpha": best_alpha,
        "max_iter": int(max_iter),
        "selected_expression": str(best["expression"]),
        "selected_structure_signature": str(best["structure_signature"]),
        "selected_n_terms": int(best["n_terms"]),
        "train_mse": float(best["train_mse"]),
        "train_rmse": float(best["train_rmse"]),
        "train_mae": float(best["train_mae"]),
        "train_r2": float(best["train_r2"]),
        "val_mse": float(best["val_mse"]),
        "val_rmse": float(best["val_rmse"]),
        "val_mae": float(best["val_mae"]),
        "val_r2": float(best["val_r2"]),
        "refit_expression": refit_expression,
        "refit_structure_signature": refit_signature,
        "refit_n_terms": refit_n_terms,
        **evaluate_metrics(y, full_pred, "refit_full_sample"),
        "sample_file": str(sample_path),
        "task_output_dir": str(run_task_dir),
    }

    pd.DataFrame([result]).to_csv(
        run_task_dir / "best_result_summary.csv",
        index=False,
    )
    save_json(json_safe(result), run_task_dir / "best_result_summary.json")

    print(
        f"    [{task.task_name}] threshold={best_threshold:g}, alpha={best_alpha:g}, "
        f"val_mse={result['val_mse']:.6e}, terms={refit_n_terms}"
    )
    print(f"      expression: {refit_expression}")
    return result


# =============================================================================
# 7. Ten-run aggregation
# =============================================================================

def aggregate_task_results(
    case_name: str,
    task_name: str,
    task_results: pd.DataFrame,
    aggregate_dir: Path,
) -> Dict[str, Any]:
    ensure_dir(aggregate_dir)

    task_results = task_results.copy()
    task_results.to_csv(
        aggregate_dir / f"{task_name}_all_runs.csv",
        index=False,
    )

    grouped = (
        task_results.groupby("refit_structure_signature", dropna=False)
        .agg(
            frequency=("run_id", "count"),
            runs=("run_id", lambda s: ",".join(str(int(v)) for v in sorted(s))),
            median_val_mse=("val_mse", "median"),
            mean_val_mse=("val_mse", "mean"),
            std_val_mse=("val_mse", "std"),
            median_val_mae=("val_mae", "median"),
            mean_refit_terms=("refit_n_terms", "mean"),
        )
        .reset_index()
    )
    grouped["frequency_ratio"] = grouped["frequency"] / max(1, len(task_results))
    grouped = grouped.sort_values(
        ["frequency", "median_val_mse", "mean_refit_terms"],
        ascending=[False, True, True],
    ).reset_index(drop=True)
    grouped.to_csv(
        aggregate_dir / f"{task_name}_structure_frequency.csv",
        index=False,
    )

    if grouped.empty:
        raise RuntimeError(f"{case_name}/{task_name} 没有可汇总结果。")

    winning_signature = str(grouped.iloc[0]["refit_structure_signature"])
    representatives = task_results[
        task_results["refit_structure_signature"].astype(str) == winning_signature
    ].copy()
    representative = representatives.sort_values(
        ["val_mse", "refit_n_terms", "run_id"],
        ascending=[True, True, True],
    ).iloc[0]

    consensus = {
        "case_name": case_name,
        "task_name": task_name,
        "output_key": representative["output_key"],
        "winning_structure_signature": winning_signature,
        "structure_frequency": int(grouped.iloc[0]["frequency"]),
        "structure_frequency_ratio": float(grouped.iloc[0]["frequency_ratio"]),
        "representative_run_id": int(representative["run_id"]),
        "consensus_expression": str(representative["refit_expression"]),
        "threshold": float(representative["threshold"]),
        "alpha": float(representative["alpha"]),
        "val_mse": float(representative["val_mse"]),
        "val_mae": float(representative["val_mae"]),
        "val_r2": float(representative["val_r2"]),
        "refit_n_terms": int(representative["refit_n_terms"]),
    }

    pd.DataFrame([consensus]).to_csv(
        aggregate_dir / f"{task_name}_consensus.csv",
        index=False,
    )
    save_json(
        json_safe(consensus),
        aggregate_dir / f"{task_name}_consensus.json",
    )
    return consensus


def write_run_expression_json(
    case_name: str,
    round_id: int,
    run_id: int,
    task_results: Sequence[Dict[str, Any]],
    run_dir: Path,
) -> Path:
    payload: Dict[str, Any] = {
        "model_name": case_name,
        "round_id": int(round_id),
        "sindy_run_id": int(run_id),
        "method": "SINDy-STLSQ",
    }
    for result in task_results:
        payload[result["output_key"]] = result["refit_expression"]

    path = run_dir / f"{case_name}_round{round_id}_run{run_id:02d}_expressions.json"
    save_json(json_safe(payload), path)
    return path


def write_consensus_expression_json(
    case_name: str,
    round_id: int,
    consensus_rows: Sequence[Dict[str, Any]],
    aggregate_dir: Path,
) -> Path:
    payload: Dict[str, Any] = {
        "model_name": case_name,
        "round_id": int(round_id),
        "method": "SINDy-STLSQ-10run-consensus",
        "note": (
            "For each task, the most frequent active-term structure across runs is selected. "
            "The representative expression is the lowest-validation-MSE run within that structure."
        ),
    }
    for row in consensus_rows:
        payload[row["output_key"]] = row["consensus_expression"]

    path = aggregate_dir / (
        f"{case_name}_round{round_id}_consensus_expressions_for_next_round.json"
    )
    save_json(json_safe(payload), path)
    return path


# =============================================================================
# 8. Per-case execution
# =============================================================================

def run_case(
    case_name: str,
    source_csv: Path,
    cfg: RunConfig,
) -> Dict[str, Any]:
    case_cfg = CASE_CONFIGS[case_name]

    case_root = ensure_dir(
        Path(cfg.output_root)
        / f"{case_name}_{cfg.graph_type}_round{cfg.round_id}_sindy_{cfg.n_runs}runs"
    )
    print("\n" + "=" * 100)
    print(f"Case          : {case_name}")
    print(f"Source CSV    : {source_csv}")
    print(f"Output root   : {case_root}")
    print(f"Dimension     : {case_cfg.dimension}")
    print(f"Thresholds    : {case_cfg.thresholds}")
    print(f"Alphas        : {case_cfg.alphas}")
    print(f"Library       : {case_cfg.library_description}")
    print("=" * 100)

    source_df, dedup_path, source_dedup_stats = deduplicate_source_csv(
        source_csv=source_csv,
        case_root=case_root,
        chunksize=cfg.chunksize,
        overwrite=cfg.overwrite_deduplicated,
    )

    task_specs = build_task_specs(
        case_name=case_name,
        source_columns=source_df.columns,
        interaction_full_state=cfg.interaction_full_state,
    )

    task_dedup_dir = ensure_dir(case_root / "01_task_deduplicated")
    task_data: Dict[str, pd.DataFrame] = {}
    task_stats: Dict[str, Dict[str, int]] = {}
    task_partitions: Dict[str, List[np.ndarray]] = {}

    for task_index, task in enumerate(task_specs):
        print(f"[Task dedup] {task.task_name}")
        df, stats = materialize_task_dataframe(
            source_df=source_df,
            task=task,
            task_dedup_dir=task_dedup_dir,
            save_csv=cfg.save_task_deduplicated_csv,
        )
        task_data[task.task_name] = df
        task_stats[task.task_name] = stats
        task_partitions[task.task_name] = make_disjoint_sample_indices(
            n_rows=len(df),
            n_runs=cfg.n_runs,
            sample_size=cfg.sample_size,
            seed=cfg.random_seed + task_index * 100_003,
        )
        print(
            f"  source rows={stats['source_exact_deduplicated_rows']:,}, "
            f"task unique rows={stats['task_deduplicated_rows']:,}"
        )

    # 完成 task dataframe 后可释放整张大表。
    del source_df

    all_results: List[Dict[str, Any]] = []
    run_expression_files: List[str] = []

    for run_zero_idx in range(cfg.n_runs):
        run_id = run_zero_idx + 1
        run_dir = ensure_dir(case_root / f"run_{run_id:02d}")
        print("\n" + "-" * 100)
        print(f"{case_name} | SINDy run {run_id:02d}/{cfg.n_runs:02d}")
        print("-" * 100)

        this_run_results: List[Dict[str, Any]] = []
        for task_index, task in enumerate(task_specs):
            base_df = task_data[task.task_name]
            indices = task_partitions[task.task_name][run_zero_idx]
            sample_df = base_df.iloc[indices].reset_index(drop=True)

            task_dir = ensure_dir(run_dir / task.task_name)
            result = run_one_task_one_sample(
                case_name=case_name,
                task=task,
                sample_df=sample_df,
                run_id=run_id,
                run_task_dir=task_dir,
                case_cfg=case_cfg,
                validation_ratio=cfg.validation_ratio,
                seed=cfg.random_seed + run_id * 10_007 + task_index * 101,
                max_iter=cfg.max_iter,
            )
            this_run_results.append(result)
            all_results.append(result)

        run_summary = pd.DataFrame(this_run_results)
        run_summary.to_csv(run_dir / "run_best_results.csv", index=False)
        expression_file = write_run_expression_json(
            case_name=case_name,
            round_id=cfg.round_id,
            run_id=run_id,
            task_results=this_run_results,
            run_dir=run_dir,
        )
        run_expression_files.append(str(expression_file))

    all_results_df = pd.DataFrame(all_results)
    aggregate_dir = ensure_dir(case_root / f"aggregate_{cfg.n_runs}runs")
    all_results_df.to_csv(
        aggregate_dir / "all_runs_all_tasks_best_results.csv",
        index=False,
    )

    consensus_rows: List[Dict[str, Any]] = []
    for task in task_specs:
        task_rows = all_results_df[
            all_results_df["task_name"] == task.task_name
        ].copy()
        consensus_rows.append(
            aggregate_task_results(
                case_name=case_name,
                task_name=task.task_name,
                task_results=task_rows,
                aggregate_dir=aggregate_dir,
            )
        )

    consensus_df = pd.DataFrame(consensus_rows)
    consensus_df.to_csv(
        aggregate_dir / "consensus_summary_all_tasks.csv",
        index=False,
    )
    consensus_json = write_consensus_expression_json(
        case_name=case_name,
        round_id=cfg.round_id,
        consensus_rows=consensus_rows,
        aggregate_dir=aggregate_dir,
    )

    case_run_info = {
        "case_name": case_name,
        "source_csv": str(source_csv),
        "source_deduplicated_csv": str(dedup_path),
        "source_deduplication_stats": source_dedup_stats,
        "task_deduplication_stats": task_stats,
        "case_config": asdict(case_cfg),
        "run_config": asdict(cfg),
        "run_expression_files": run_expression_files,
        "consensus_expression_file": str(consensus_json),
    }
    save_json(json_safe(case_run_info), case_root / "run_configuration_and_paths.json")

    print("\n" + "=" * 100)
    print(f"{case_name} 的 {cfg.n_runs} 次 SINDy 回归完成。")
    print(f"{cfg.n_runs} 次汇总：{aggregate_dir / 'all_runs_all_tasks_best_results.csv'}")
    print(f"共识表达式：{consensus_json}")
    print("=" * 100)

    return {
        "case_name": case_name,
        "source_csv": str(source_csv),
        "output_root": str(case_root),
        "consensus_expression_file": str(consensus_json),
    }


# =============================================================================
# 9. CLI
# =============================================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "SINDy-STLSQ for train_all_edges_multiround symbolic-regression CSVs: "
            "four case-specific libraries, source/task deduplication, and 10 disjoint runs."
        )
    )
    parser.add_argument(
        "--use_case",
        type=str,
        default="all",
        choices=[*SUPPORTED_CASES, "all"],
    )
    parser.add_argument(
        "--csv_dir",
        type=str,
        default="../csv-for-expression",
        help="train_all_edges_multiround.py 导出 CSV 的目录。",
    )
    parser.add_argument(
        "--input_csv",
        type=str,
        default=None,
        help="显式指定单个输入 CSV；仅在 use_case 不是 all 时可用。",
    )
    parser.add_argument(
        "--output_root",
        type=str,
        default="../symbolic-regression-sindy-10runs",
    )
    parser.add_argument("--round_id", type=int, default=0)
    parser.add_argument(
        "--graph_type",
        type=str,
        default="unweighted",
        choices=["unweighted", "weighted"],
    )
    parser.add_argument("--n_runs", type=int, default=10)
    parser.add_argument(
        "--sample_size",
        type=int,
        default=30000,
        help=(
            "每个任务、每次回归最多使用的样本数。"
            "数据先随机划分成 n_runs 个互不重叠分区，再对每个分区截取该数量。"
            "-1 表示使用每个完整分区。"
        ),
    )
    parser.add_argument("--validation_ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--chunksize", type=int, default=250000)
    parser.add_argument("--max_iter", type=int, default=50)
    parser.add_argument(
        "--interaction_full_state",
        action="store_true",
        help=(
            "交互项使用 node1/node2 的完整状态。默认只使用 node1_x,node2_x，"
            "与 message_use_full_state=False 一致。"
        ),
    )
    parser.add_argument(
        "--overwrite_deduplicated",
        action="store_true",
        help="即使已有 *_deduplicated.csv，也重新从原 CSV 去重。",
    )
    parser.add_argument(
        "--no_save_task_deduplicated_csv",
        action="store_true",
        help="不保存任务级去重后的完整 CSV，只保存统计和每次采样数据。",
    )
    return parser.parse_args()


def build_run_config(args: argparse.Namespace) -> RunConfig:
    if args.n_runs <= 0:
        raise ValueError("n_runs 必须为正整数。")
    if args.round_id < 0:
        raise ValueError("round_id 必须 >= 0。")
    if args.sample_size == 0 or args.sample_size < -1:
        raise ValueError("sample_size 必须为正整数或 -1。")
    if args.chunksize <= 0:
        raise ValueError("chunksize 必须为正整数。")
    if args.max_iter <= 0:
        raise ValueError("max_iter 必须为正整数。")
    if not (0.0 < args.validation_ratio < 1.0):
        raise ValueError("validation_ratio 必须位于 (0,1)。")

    return RunConfig(
        use_case=args.use_case,
        csv_dir=str(Path(args.csv_dir).expanduser()),
        input_csv=args.input_csv,
        output_root=str(Path(args.output_root).expanduser()),
        round_id=int(args.round_id),
        graph_type=args.graph_type,
        n_runs=int(args.n_runs),
        sample_size=None if int(args.sample_size) < 0 else int(args.sample_size),
        validation_ratio=float(args.validation_ratio),
        random_seed=int(args.seed),
        chunksize=int(args.chunksize),
        max_iter=int(args.max_iter),
        interaction_full_state=bool(args.interaction_full_state),
        overwrite_deduplicated=bool(args.overwrite_deduplicated),
        save_task_deduplicated_csv=not bool(args.no_save_task_deduplicated_csv),
    )


def main() -> None:
    args = parse_args()
    cfg = build_run_config(args)

    csv_dir = Path(cfg.csv_dir).expanduser().resolve()
    output_root = ensure_dir(Path(cfg.output_root).expanduser().resolve())
    cases = select_cases(cfg.use_case)

    print("=" * 100)
    print("SINDy-STLSQ symbolic regression for multi-round GNN outputs")
    print("Cases        :", cases)
    print("CSV dir      :", csv_dir)
    print("Output root  :", output_root)
    print("Round ID     :", cfg.round_id)
    print("Graph type   :", cfg.graph_type)
    print("Runs         :", cfg.n_runs)
    print("Sample size  :", cfg.sample_size if cfg.sample_size is not None else "full partition")
    print("Sampling     : disjoint random partitions")
    print("=" * 100)

    global_rows: List[Dict[str, Any]] = []
    for case_name in cases:
        source_csv = resolve_input_csv(
            case_name=case_name,
            csv_dir=csv_dir,
            round_id=cfg.round_id,
            graph_type=cfg.graph_type,
            explicit_input_csv=cfg.input_csv,
            number_of_cases=len(cases),
        )
        global_rows.append(run_case(case_name, source_csv, cfg))

    global_summary_dir = ensure_dir(
        output_root / f"global_summary_round{cfg.round_id}"
    )
    pd.DataFrame(global_rows).to_csv(
        global_summary_dir / "all_cases_summary.csv",
        index=False,
    )
    save_json(
        json_safe(
            {
                "run_config": asdict(cfg),
                "case_results": global_rows,
            }
        ),
        global_summary_dir / "all_cases_run_info.json",
    )

    print("\n" + "=" * 100)
    print("全部 SINDy 回归任务完成。")
    print(f"全局汇总目录：{global_summary_dir}")
    print("=" * 100)


if __name__ == "__main__":
    main()
