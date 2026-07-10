# -*- coding: utf-8 -*-
"""
Epi_generate.py

作用：
    生成 BA 网络上的 EPI 传播动力学数据。

动力学形式：
    dx_i/dt = -x_i + epsilon * (sum_j A_ij * x_j) * (1 - x_i)

欧拉法时间对齐方式：
    对每一个时间步 t，先由当前状态 X_t 计算导数 dXdt_t = f(X_t)，
    再保存 state_data[t] = X_t、deriv_data[t] = dXdt_t，
    最后用显式欧拉法更新：
        X_{t+1} = X_t + dt * dXdt_t

输出：
    ../Synthetic_data/epi_ba_state.csv
    ../Synthetic_data/epi_ba_deriv.csv
"""

import numpy as np
import pandas as pd
import os
import matplotlib.pyplot as plt


# ==========================================
# 1. 加载 BA 网络邻接矩阵
# ==========================================
adj_path = '../Topoloogy/ba_adjacency_matrix.csv'

if os.path.exists(adj_path):
    A = pd.read_csv(adj_path, header=None).values.astype(float)
else:
    print(f"未找到 {adj_path}，生成随机对称矩阵作为演示...")
    A = np.random.randint(0, 2, (20, 20))
    np.fill_diagonal(A, 0)
    A = (A + A.T > 0).astype(float)

N = A.shape[0]


# ==========================================
# 2. 系统参数配置 EPI
# ==========================================
epsilon = 0.1
dt = 0.001
timesteps = 2000


# ==========================================
# 3. 定义 EPI 网络动力学 RHS
# ==========================================
def epi_rhs(X, A, epsilon=0.1):
    """
    EPI network dynamics.

    X: [N]
        每个节点的感染水平。

    return:
        dXdt: [N]

    方程：
        dx_i/dt = -x_i + epsilon * (sum_j A_ij * x_j) * (1 - x_i)
    """
    X = np.asarray(X, dtype=float)

    interaction_sum = A @ X
    dXdt = -X + epsilon * interaction_sum * (1.0 - X)

    return dXdt


# ==========================================
# 4. Euler 单步积分
# ==========================================
def euler_step_1d(X, dXdt, dt):
    """
    显式欧拉法单步更新。

    与 Lorenz_generate.py 和 Gene_generate.py 的生成方式保持一致：
        先在当前状态 X_t 上计算 dXdt = f(X_t)，
        再用 X_{t+1} = X_t + dt * dXdt 更新状态。
    """
    if dt <= 0:
        raise ValueError(f"dt must be positive, got {dt}")

    X_next = X + dt * dXdt

    return X_next


# ==========================================
# 5. 初始化模拟
# ==========================================
np.random.seed(42)
X = np.random.rand(N)

state_data = np.zeros((timesteps, N), dtype=np.float64)
deriv_data = np.zeros((timesteps, N), dtype=np.float64)

print(f"开始生成 EPI Euler 动力学数据 (节点数: {N}, 步数: {timesteps})...")
print(f"epsilon = {epsilon}")
print(f"dt = {dt}")


# ==========================================
# 6. 时间推进
# ==========================================
for t in range(timesteps):
    # IMPORTANT:
    # 先基于当前状态 X_t 计算导数 dXdt=f(X_t)，
    # 再保存 X_t 和 dXdt，最后进行 Euler 更新。
    dXdt = epi_rhs(X, A=A, epsilon=epsilon)

    state_data[t] = X.copy()
    deriv_data[t] = dXdt.copy()

    X = euler_step_1d(X, dXdt, dt)

    if t % 500 == 0:
        print(f"已完成 {t}/{timesteps} 步...")


# ==========================================
# 7. Euler 对齐检查
# ==========================================
if timesteps >= 2:
    reconstructed_next = state_data[:-1] + dt * deriv_data[:-1]
    if not np.allclose(state_data[1:], reconstructed_next, rtol=1e-11, atol=1e-11):
        max_error = np.max(np.abs(state_data[1:] - reconstructed_next))
        raise RuntimeError(
            "Euler alignment check failed: "
            f"max |X_(t+1) - (X_t + dt*dXdt_t)| = {max_error:.6e}"
        )


# ==========================================
# 8. 保存结果
# ==========================================
state_columns = [f'node{i}' for i in range(N)]
deriv_columns = [f'node{i}_dx' for i in range(N)]

df_state = pd.DataFrame(state_data, columns=state_columns)
df_deriv = pd.DataFrame(deriv_data, columns=deriv_columns)

output_dir = '../Synthetic_data'
os.makedirs(output_dir, exist_ok=True)

state_file = os.path.join(output_dir, 'epi_ba_state.csv')
deriv_file = os.path.join(output_dir, 'epi_ba_deriv.csv')

df_state.to_csv(state_file, index=False, float_format='%.6f')
df_deriv.to_csv(deriv_file, index=False, float_format='%.6f')

print(f"状态数据已保存至: {state_file}")
print(f"导数数据已保存至: {deriv_file}")
print("Euler 对齐检查通过：每一行导数均由同一行状态 X_t 计算。")


# ==========================================
# 9. 绘图
# ==========================================
print("正在生成 EPI 动力学趋势图...")
plt.figure(figsize=(12, 6))
time_axis = np.arange(timesteps) * dt

for i in range(N):
    plt.plot(
        time_axis,
        state_data[:, i],
        lw=1.5,
        alpha=0.7,
        label=f'Node {i}' if N <= 10 else None
    )

plt.title(f'EPI Dynamics on BA Network (Euler, epsilon={epsilon})', fontsize=14)
plt.xlabel('Time', fontsize=12)
plt.ylabel('Infection Level (X)', fontsize=12)
plt.grid(True, linestyle='--', alpha=0.6)

if N <= 10:
    plt.legend(loc='upper right', fontsize='small')
else:
    avg_infection = np.mean(state_data, axis=1)
    plt.plot(
        time_axis,
        avg_infection,
        color='black',
        lw=3,
        linestyle='--',
        label='Average'
    )
    plt.legend()

plt.tight_layout()
plt.show()


# ==========================================
# 10. 打印真实符号形式
# ==========================================
print("\n真实动力学形式:")
print("dx_i/dt = -x_i + epsilon * (sum_j A_ij * x_j) * (1 - x_i)")
print(f"epsilon = {epsilon}")

print("\n用于后续符号回归时，推荐结构:")
print("self_x:")
print("    -x")

print("interaction_g:")
print("    epsilon * x2 * (1 - x1)")
print("聚合形式:")
print("    -x_i + epsilon * (sum_j A_ij * x_j) * (1 - x_i)")
