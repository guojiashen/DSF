# -*- coding: utf-8 -*-
"""
Gene_generate.py

作用：
    生成 BA 网络上的基因调控动力学数据。

动力学形式：
    dx_i/dt = -x_i + epsilon * sum_j A_ij * x_j^h / (1 + x_j^h)

其中：
    f(x_i) = -x_i
    g(x_i, x_j) = epsilon * x_j^h / (1 + x_j^h)

默认 h = 2，因此：
    dx_i/dt = -x_i + epsilon * sum_j A_ij * x_j^2 / (1 + x_j^2)

输出：
    ../Synthetic_data/gene_ba_state.csv
    ../Synthetic_data/gene_ba_deriv.csv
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

# 去掉自环
np.fill_diagonal(A, 0.0)

N = A.shape[0]


# ==========================================
# 2. 系统参数配置 Gene
# ==========================================
epsilon = 0.1       # 耦合强度
hill_coef = 2.0     # Hill 系数 h
dt = 0.01
timesteps = 200

# 为了避免数值过大，可以限制状态范围
clip_min = 0.0
clip_max = 10.0


# ==========================================
# 3. 定义 Gene 网络动力学 RHS
# ==========================================
def gene_rhs(X, A, epsilon=0.1, hill_coef=2.0):
    """
    Gene regulatory network dynamics.

    X: [N]
        每个节点的基因表达水平。

    return:
        dXdt: [N]

    方程：
        dx_i/dt = -x_i + epsilon * sum_j A_ij * x_j^h / (1 + x_j^h)
    """

    X = np.asarray(X, dtype=float)

    # 保证表达量非负，避免分数幂异常
    X_safe = np.maximum(X, 0.0)

    hill_term = (X_safe ** hill_coef) / (1.0 + X_safe ** hill_coef)

    interaction_sum = A @ hill_term

    dXdt = -X_safe + epsilon * interaction_sum

    return dXdt


# ==========================================
# 4. Euler 单步积分
# ==========================================
def euler_step_1d(X, dXdt, dt):
    """
    显式欧拉法单步更新。

    与 Lorenz_generate.py 的生成方式保持一致：
        先在当前状态 X_t 上计算 dXdt = f(X_t)，
        再用 X_{t+1} = X_t + dt * dXdt 更新状态。
    """
    X_next = X + dt * dXdt

    return X_next


# ==========================================
# 5. 初始化模拟
# ==========================================
np.random.seed(42)

# 基因表达量通常取非负值
X = np.random.rand(N) * 2.0

state_data = np.zeros((timesteps, N), dtype=np.float64)
deriv_data = np.zeros((timesteps, N), dtype=np.float64)

print(f"开始生成 Gene Euler 动力学数据 (节点数: {N}, 步数: {timesteps})...")
print(f"epsilon = {epsilon}")
print(f"hill_coef = {hill_coef}")
print(f"dt = {dt}")


# ==========================================
# 6. 时间推进
# ==========================================
for t in range(timesteps):
    dXdt = gene_rhs(
        X,
        A=A,
        epsilon=epsilon,
        hill_coef=hill_coef
    )

    state_data[t] = X.copy()
    deriv_data[t] = dXdt.copy()

    # 与 Lorenz_generate.py 保持一致：
    # 先保存 X_t 和 dXdt=f(X_t)，再执行显式欧拉更新。
    X = euler_step_1d(X, dXdt, dt)

    # 防止数值越界
    X = np.clip(X, clip_min, clip_max)

    if t % 500 == 0:
        print(f"已完成 {t}/{timesteps} 步...")


# ==========================================
# 7. 保存结果
# ==========================================
state_columns = [f'node{i}' for i in range(N)]
deriv_columns = [f'node{i}_dx' for i in range(N)]

df_state = pd.DataFrame(state_data, columns=state_columns)
df_deriv = pd.DataFrame(deriv_data, columns=deriv_columns)

output_dir = '../Synthetic_data'
os.makedirs(output_dir, exist_ok=True)

state_file = os.path.join(output_dir, 'gene_ba_state.csv')
deriv_file = os.path.join(output_dir, 'gene_ba_deriv.csv')

df_state.to_csv(state_file, index=False, float_format='%.6f')
df_deriv.to_csv(deriv_file, index=False, float_format='%.6f')

print(f"状态数据已保存至: {state_file}")
print(f"导数数据已保存至: {deriv_file}")


# ==========================================
# 8. 绘图
# ==========================================
print("正在生成 Gene 动力学趋势图...")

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

plt.title(
    f'Gene Regulatory Dynamics on BA Network '
    f'(Euler, epsilon={epsilon}, h={hill_coef})',
    fontsize=14
)
plt.xlabel('Time', fontsize=12)
plt.ylabel('Gene Expression Level X', fontsize=12)
plt.grid(True, linestyle='--', alpha=0.6)

if N <= 10:
    plt.legend(loc='upper right', fontsize='small')
else:
    avg_expression = np.mean(state_data, axis=1)
    plt.plot(
        time_axis,
        avg_expression,
        color='black',
        lw=3,
        linestyle='--',
        label='Average'
    )
    plt.legend()

plt.tight_layout()
plt.show()


# ==========================================
# 9. 打印真实符号形式
# ==========================================
print("\n真实动力学形式:")
print("dx_i/dt = -x_i + epsilon * sum_j A_ij * x_j^h / (1 + x_j^h)")
print(f"epsilon = {epsilon}")
print(f"h = {hill_coef}")

print("\n用于后续符号回归时，推荐结构:")
print("self_x:")
print("    -x")

print("interaction_g:")
print("    epsilon * x2^h / (1 + x2^h)")
print("当 h=2, epsilon=0.1 时:")
print("    0.1 * x2^2 / (1 + x2^2)")