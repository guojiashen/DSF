# -*- coding: utf-8 -*-
"""
Hindmarsh–Rose 神经元网络数据生成器（BA 网络 + 显式欧拉法）

输出：
    ../Synthetic_data/hindmarsh_rose_ba_state.csv
    ../Synthetic_data/hindmarsh_rose_ba_deriv.csv
    ../Synthetic_data/hindmarsh_rose_ba_config.json

状态维度：
    每个节点 [x, y, z]
    x: 膜电位变量
    y: 快恢复变量
    z: 慢适应变量

网络动力学：
    dx_i/dt = y_i - a*x_i^3 + b*x_i^2 - z_i + I
              + epsilon * sum_j A_ij * (x_j - x_i)
    dy_i/dt = c - d*x_i^2 - y_i
    dz_i/dt = r * (s*(x_i - x_R) - z_i)

显式欧拉更新：
    X_{t+1} = X_t + dt * f(X_t)
"""

import json
import os

import numpy as np
import pandas as pd


# =========================================================
# 1. 加载 BA 网络邻接矩阵
# =========================================================

adj_path = "../Topoloogy/ba_adjacency_matrix.csv"
A = pd.read_csv(adj_path, header=None).values.astype(np.float64)

if A.ndim != 2 or A.shape[0] != A.shape[1]:
    raise ValueError(f"邻接矩阵必须是方阵，当前形状为 {A.shape}")

if not np.all(np.isfinite(A)):
    raise ValueError("邻接矩阵中存在 NaN 或 Inf")

N = A.shape[0]
degree = np.sum(A, axis=1)


# =========================================================
# 2. Hindmarsh–Rose 系统参数
# =========================================================

# 经典 Hindmarsh–Rose 参数
a = 1.0
b = 3.0
c = 1.0
d = 5.0
r = 0.006
s = 4.0
x_R = -1.6
I_ext = 3.25

# BA 网络扩散耦合强度
epsilon = 0.1

# 与现有 Lorenz/Rössler 数据保持相同离散步长
dt = 0.01

# 先舍弃初始瞬态，再保存 20000 步
burn_in_steps = 5000
save_steps = 20000
total_steps = burn_in_steps + save_steps

random_seed = 42


# =========================================================
# 3. 定义 Hindmarsh–Rose 网络动力学 RHS
# =========================================================

def hindmarsh_rose_rhs(
    X,
    A,
    degree,
    a=1.0,
    b=3.0,
    c=1.0,
    d=5.0,
    r=0.006,
    s=4.0,
    x_R=-1.6,
    I_ext=3.25,
    epsilon=0.1,
):
    """
    Parameters
    ----------
    X : ndarray, shape [N, 3]
        每个节点的 [x, y, z] 状态。
    A : ndarray, shape [N, N]
        邻接矩阵。
    degree : ndarray, shape [N]
        每个节点的度。
    Returns
    -------
    dXdt : ndarray, shape [N, 3]
        当前时刻的状态导数。
    """
    X = np.asarray(X, dtype=np.float64)

    if X.shape != (A.shape[0], 3):
        raise ValueError(
            f"X 应为 [N, 3]，期望 {(A.shape[0], 3)}，实际为 {X.shape}"
        )

    x = X[:, 0]
    y = X[:, 1]
    z = X[:, 2]

    # epsilon * sum_j A_ij * (x_j - x_i)
    coupling = epsilon * (A @ x - degree * x)

    dx = y - a * x**3 + b * x**2 - z + I_ext + coupling
    dy = c - d * x**2 - y
    dz = r * (s * (x - x_R) - z)

    return np.stack([dx, dy, dz], axis=1)


# =========================================================
# 4. 显式欧拉法单步更新
# =========================================================

def euler_step(X, dt, rhs_func, **rhs_kwargs):
    """
    显式欧拉法：
        X_{t+1} = X_t + dt * f(X_t)
    """
    dXdt = rhs_func(X, **rhs_kwargs)
    return X + dt * dXdt


# =========================================================
# 5. 初始化节点状态
# =========================================================

rng = np.random.default_rng(random_seed)

# 给不同节点设置略有差异的初值，避免所有节点完全同步起步。
# 这些范围位于 Hindmarsh–Rose 常见吸引域内。
X = np.column_stack(
    [
        rng.uniform(-2.0, -1.0, size=N),   # x
        rng.uniform(-12.0, -8.0, size=N),  # y
        rng.uniform(0.0, 2.0, size=N),     # z
    ]
).astype(np.float64)

state_data = np.zeros((save_steps, N * 3), dtype=np.float64)
deriv_data = np.zeros((save_steps, N * 3), dtype=np.float64)


# =========================================================
# 6. 时间推进
# =========================================================

print("=" * 80)
print("开始生成 Hindmarsh–Rose BA 神经元网络数据")
print(f"节点数             : {N}")
print(f"每节点状态维度     : 3")
print(f"dt                 : {dt}")
print(f"burn-in 步数       : {burn_in_steps}")
print(f"保存步数           : {save_steps}")
print(f"耦合强度 epsilon   : {epsilon}")
print(f"外部电流 I_ext     : {I_ext}")
print(f"积分方法           : Explicit Euler")
print("=" * 80)

save_index = 0

for t in range(total_steps):
    dXdt = hindmarsh_rose_rhs(
        X,
        A=A,
        degree=degree,
        a=a,
        b=b,
        c=c,
        d=d,
        r=r,
        s=s,
        x_R=x_R,
        I_ext=I_ext,
        epsilon=epsilon,
    )

    if not np.all(np.isfinite(dXdt)):
        raise FloatingPointError(f"第 {t} 步导数出现 NaN 或 Inf")

    # burn-in 之后才保存状态和对应的瞬时真值导数
    if t >= burn_in_steps:
        state_data[save_index] = X.reshape(-1)
        deriv_data[save_index] = dXdt.reshape(-1)
        save_index += 1

    # 显式欧拉更新
    X = X + dt * dXdt

    if not np.all(np.isfinite(X)):
        raise FloatingPointError(f"第 {t} 步状态出现 NaN 或 Inf")

    if t % 5000 == 0 or t == total_steps - 1:
        phase = "burn-in" if t < burn_in_steps else "saving"
        print(
            f"已完成 {t + 1:>6d}/{total_steps} 步 "
            f"| 阶段: {phase:<7s} "
            f"| x范围 [{X[:, 0].min():.4f}, {X[:, 0].max():.4f}] "
            f"| y范围 [{X[:, 1].min():.4f}, {X[:, 1].max():.4f}] "
            f"| z范围 [{X[:, 2].min():.4f}, {X[:, 2].max():.4f}]"
        )

if save_index != save_steps:
    raise RuntimeError(
        f"保存步数错误：期望 {save_steps}，实际 {save_index}"
    )


# =========================================================
# 7. 构造列名
# =========================================================

state_columns = []
deriv_columns = []

for i in range(N):
    state_columns.extend(
        [f"node{i}_x", f"node{i}_y", f"node{i}_z"]
    )
    deriv_columns.extend(
        [f"node{i}_dx", f"node{i}_dy", f"node{i}_dz"]
    )

df_state = pd.DataFrame(state_data, columns=state_columns)
df_deriv = pd.DataFrame(deriv_data, columns=deriv_columns)


# =========================================================
# 8. 保存结果
# =========================================================

output_dir = "../Synthetic_data"
os.makedirs(output_dir, exist_ok=True)

state_file = os.path.join(
    output_dir,
    "hindmarsh_rose_ba_state.csv",
)
deriv_file = os.path.join(
    output_dir,
    "hindmarsh_rose_ba_deriv.csv",
)
config_file = os.path.join(
    output_dir,
    "hindmarsh_rose_ba_config.json",
)

# 保留足够小数位，避免重新读入后破坏欧拉更新关系。
df_state.to_csv(state_file, index=False, float_format="%.10f")
df_deriv.to_csv(deriv_file, index=False, float_format="%.10f")

config = {
    "system": "Hindmarsh-Rose BA neuronal network",
    "integration_method": "Explicit Euler",
    "adjacency_path": adj_path,
    "num_nodes": int(N),
    "dimension_per_node": 3,
    "dt": dt,
    "burn_in_steps": burn_in_steps,
    "saved_steps": save_steps,
    "random_seed": random_seed,
    "parameters": {
        "a": a,
        "b": b,
        "c": c,
        "d": d,
        "r": r,
        "s": s,
        "x_R": x_R,
        "I_ext": I_ext,
        "epsilon": epsilon,
    },
    "equations": {
        "dx": "y - x**3 + 3*x**2 - z + 3.25 + 0.1*sum_j A_ij*(x_j-x_i)",
        "dy": "1 - 5*x**2 - y",
        "dz": "0.006*(4*(x+1.6)-z)",
    },
    "output_files": {
        "state": state_file,
        "derivative": deriv_file,
    },
}

with open(config_file, "w", encoding="utf-8") as f:
    json.dump(config, f, ensure_ascii=False, indent=2)

print("\n" + "=" * 80)
print("数据生成成功")
print(f"状态数据形状       : {df_state.shape}")
print(f"导数数据形状       : {df_deriv.shape}")
print(f"状态数据保存至     : {state_file}")
print(f"导数数据保存至     : {deriv_file}")
print(f"配置文件保存至     : {config_file}")
print("=" * 80)
