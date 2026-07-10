# -*- coding: utf-8 -*-
"""
VanDerPol_generate.py

作用：
    生成 BA 网络上的二维 Van der Pol 振子动力学数据。

为什么选这个方程：
    1. 二维系统，不和 EPI/Gene/Lorenz 重复；
    2. 公式不复杂，适合后续符号回归；
    3. 轨迹是周期振荡/极限环，不会收敛到静态稳态；
    4. 网络交互项是简单扩散耦合 epsilon * (x_j - x_i)，容易回归出来。

动力学形式：
    dx_i/dt = y_i + epsilon * sum_j A_ij * (x_j - x_i)
    dy_i/dt = mu * (1 - x_i^2) * y_i - x_i

其中：
    self_x = y
    self_y = mu * (1 - x^2) * y - x
    interaction_g = epsilon * (x_2 - x_1)

默认参数：
    mu = 1.0
    epsilon = 0.03
    dt = 0.01
    timesteps = 2000

输出：
    ../Synthetic_data/vdp_ba_state.csv
    ../Synthetic_data/vdp_ba_deriv.csv
"""

import os
import numpy as np
import pandas as pd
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

# 去掉自环，避免节点自己影响自己
np.fill_diagonal(A, 0.0)

N = A.shape[0]


# ==========================================
# 2. 系统参数配置 Van der Pol
# ==========================================
mu = 1.0           # 非线性阻尼强度；mu=1 比较温和，适合符号回归
epsilon = 0.03     # 网络耦合强度；不要太大，避免节点过快同步
dt = 0.01
timesteps = 2000   # 按你的要求，生成 2000 步

# 防止数值异常，Van der Pol 正常情况下不会超过这个范围
clip_min = -8.0
clip_max = 8.0


# ==========================================
# 3. 定义 Van der Pol 网络动力学 RHS
# ==========================================
def vdp_rhs(X, A, mu=1.0, epsilon=0.03):
    """
    Van der Pol oscillator on network.

    X: [N, 2]
        X[:, 0] = x
        X[:, 1] = y

    return:
        dXdt: [N, 2]

    方程：
        dx_i/dt = y_i + epsilon * sum_j A_ij * (x_j - x_i)
        dy_i/dt = mu * (1 - x_i^2) * y_i - x_i

    注意：
        交互项只加在 dx 维度上，和当前符号回归/增强训练代码的
        expression_inter 默认加到 x 维的逻辑一致。
    """
    X = np.asarray(X, dtype=np.float64)

    x = X[:, 0]
    y = X[:, 1]

    # 扩散耦合：sum_j A_ij * (x_j - x_i)
    # 等价于 A @ x - degree_i * x_i
    degree = np.sum(A, axis=1)
    diffusion = A @ x - degree * x

    dxdt = y + epsilon * diffusion
    dydt = mu * (1.0 - x ** 2) * y - x

    dXdt = np.stack([dxdt, dydt], axis=1)

    return dXdt


# ==========================================
# 4. Euler 单步积分
# ==========================================
def euler_step_2d(X, dXdt, dt):
    """
    显式欧拉法单步更新：
        X_{t+1} = X_t + dt * f(X_t)

    先保存当前 X_t 和 dXdt=f(X_t)，再执行更新。
    """
    return X + dt * dXdt


# ==========================================
# 5. 初始化模拟
# ==========================================
np.random.seed(42)

# 为了避免所有节点太快同步，给每个节点不同初值
# 初始值不要全靠近 0，否则一开始振幅太小
X = np.zeros((N, 2), dtype=np.float64)
X[:, 0] = np.random.uniform(-2.0, 2.0, size=N)
X[:, 1] = np.random.uniform(-1.0, 1.0, size=N)

state_data = np.zeros((timesteps, N, 2), dtype=np.float64)
deriv_data = np.zeros((timesteps, N, 2), dtype=np.float64)

print(f"开始生成 Van der Pol Euler 动力学数据 (节点数: {N}, 步数: {timesteps})...")
print(f"mu = {mu}")
print(f"epsilon = {epsilon}")
print(f"dt = {dt}")
print("动力学不会收敛到静态稳态，正常情况下会形成持续振荡/极限环。")


# ==========================================
# 6. 时间推进
# ==========================================
for t in range(timesteps):
    dXdt = vdp_rhs(
        X,
        A=A,
        mu=mu,
        epsilon=epsilon
    )

    # 先保存当前状态 X_t 和当前导数 f(X_t)
    state_data[t] = X.copy()
    deriv_data[t] = dXdt.copy()

    # 再进行 Euler 更新
    X = euler_step_2d(X, dXdt, dt)

    # 防止极少数参数/邻接矩阵下数值爆炸
    X = np.clip(X, clip_min, clip_max)

    if t % 500 == 0:
        print(f"已完成 {t}/{timesteps} 步...")


# ==========================================
# 7. Euler 对齐检查
# ==========================================
# 注意：如果触发 clip，最后对齐可能会被 clip 破坏。
# 在当前推荐参数下通常不会触发 clip。
reconstructed_next = state_data[:-1] + dt * deriv_data[:-1]
max_align_error = np.max(np.abs(state_data[1:] - reconstructed_next))
print(f"Euler 对齐检查 max |X_(t+1) - (X_t + dt*dX_t)| = {max_align_error:.6e}")


# ==========================================
# 8. 保存结果
# ==========================================
state_columns = []
deriv_columns = []

for i in range(N):
    state_columns.extend([f'node{i}_x', f'node{i}_y'])
    deriv_columns.extend([f'node{i}_dx', f'node{i}_dy'])

df_state = pd.DataFrame(
    state_data.reshape(timesteps, N * 2),
    columns=state_columns
)
df_deriv = pd.DataFrame(
    deriv_data.reshape(timesteps, N * 2),
    columns=deriv_columns
)

output_dir = '../Synthetic_data'
os.makedirs(output_dir, exist_ok=True)

state_file = os.path.join(output_dir, 'vdp_ba_state.csv')
deriv_file = os.path.join(output_dir, 'vdp_ba_deriv.csv')

df_state.to_csv(state_file, index=False, float_format='%.6f')
df_deriv.to_csv(deriv_file, index=False, float_format='%.6f')

print(f"状态数据已保存至: {state_file}")
print(f"导数数据已保存至: {deriv_file}")


# ==========================================
# 9. 简单检查是否进入静态稳态
# ==========================================
# 如果最后 200 步的平均导数绝对值很小，可能说明接近静态稳态。
# 对 Van der Pol 来说，这个值一般不会接近 0。
tail_mean_abs_deriv = np.mean(np.abs(deriv_data[-200:]))
tail_state_std = np.mean(np.std(state_data[-200:], axis=0))

print("\n非稳态检查:")
print(f"最后 200 步平均 |dX/dt| = {tail_mean_abs_deriv:.6f}")
print(f"最后 200 步状态标准差均值 = {tail_state_std:.6f}")
if tail_mean_abs_deriv < 1e-3 and tail_state_std < 1e-3:
    print("警告：数据可能接近静态稳态，建议增大 mu、调整初值或减小耦合 epsilon。")
else:
    print("检查通过：最后阶段仍有明显动态变化，不是静态稳态。")


# ==========================================
# 10. 绘图
# ==========================================
print("正在生成 Van der Pol 动力学趋势图...")

time_axis = np.arange(timesteps) * dt

plt.figure(figsize=(12, 6))
for i in range(N):
    plt.plot(
        time_axis,
        state_data[:, i, 0],
        lw=1.0,
        alpha=0.6,
        label=f'Node {i} x' if N <= 8 else None
    )

plt.title(f'Van der Pol Network Dynamics - x(t) (Euler, mu={mu}, epsilon={epsilon})', fontsize=14)
plt.xlabel('Time', fontsize=12)
plt.ylabel('x', fontsize=12)
plt.grid(True, linestyle='--', alpha=0.6)

if N <= 8:
    plt.legend(loc='upper right', fontsize='small')

plt.tight_layout()
plt.show()


plt.figure(figsize=(7, 6))
for i in range(min(N, 8)):
    plt.plot(
        state_data[:, i, 0],
        state_data[:, i, 1],
        lw=1.2,
        alpha=0.75,
        label=f'Node {i}'
    )

plt.title('Van der Pol Phase Portrait: y vs x', fontsize=14)
plt.xlabel('x', fontsize=12)
plt.ylabel('y', fontsize=12)
plt.grid(True, linestyle='--', alpha=0.6)
plt.legend(fontsize='small')
plt.tight_layout()
plt.show()


# ==========================================
# 11. 打印真实符号形式
# ==========================================
print("\n真实动力学形式:")
print("dx_i/dt = y_i + epsilon * sum_j A_ij * (x_j - x_i)")
print("dy_i/dt = mu * (1 - x_i^2) * y_i - x_i")
print(f"mu = {mu}")
print(f"epsilon = {epsilon}")

print("\n用于后续符号回归时，推荐结构:")
print("self_x:")
print("    y")

print("self_y:")
print("    mu * (1 - x^2) * y - x")

print("interaction_g:")
print("    epsilon * (x2 - x1)")

print("\n如果写入 expression_*，可用:")
print('expression_x = "y"')
print('expression_y = "1.0 * (1 - x**2) * y - x"')
print('expression_inter = "0.03 * (x_2 - x_1)"')
