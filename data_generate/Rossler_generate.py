import numpy as np
import pandas as pd
import os

# ==========================================
# 1. 加载 BA 网络邻接矩阵
# ==========================================
adj_path = '../Topoloogy/ba_adjacency_matrix.csv'
A = pd.read_csv(adj_path, header=None).values.astype(float)
N = A.shape[0]
degree = np.sum(A, axis=1)

# ==========================================
# 2. 系统参数配置 (Rössler)
# ==========================================
a = 0.35
b = 0.2
c = -5.7
epsilon = 0.1

dt = 0.01
T = 200
steps = int(T / dt)

# ==========================================
# 3. 定义 Rössler 网络动力学 RHS
# ==========================================
def rossler_rhs(X, A, degree, a=0.35, b=0.2, c=-5.7, epsilon=0.1):
    """
    X: [N, 3]
    return: dXdt [N, 3]
    """
    x = X[:, 0]
    y = X[:, 1]
    z = X[:, 2]

    coupling = epsilon * (A @ x - degree * x)

    dx = -y - z + coupling
    dy = x + a * y
    dz = b + z * (x + c)

    return np.stack([dx, dy, dz], axis=1)

# ==========================================
# 4. 显式欧拉法单步积分
# ==========================================
def euler_step(X, dt, rhs_func, **rhs_kwargs):
    """
    显式欧拉更新：
        X_{t+1} = X_t + dt * f(X_t)

    X: [N, 3]
    return: X_next [N, 3]
    """
    dXdt = rhs_func(X, **rhs_kwargs)
    X_next = X + dt * dXdt
    return X_next

# ==========================================
# 5. 初始化模拟
# ==========================================
np.random.seed(42)
X = np.random.normal(0, 1, (N, 3))

state_data = np.zeros((steps, N * 3))
deriv_data = np.zeros((steps, N * 3))

print(f"开始生成 Rossler Euler 动力学数据 (节点数: {N}, 步数: {steps})...")

# ==========================================
# 6. 时间推进
# ==========================================
for t in range(steps):
    dXdt = rossler_rhs(X, A=A, degree=degree, a=a, b=b, c=c, epsilon=epsilon)

    state_data[t] = X.flatten()
    deriv_data[t] = dXdt.flatten()

    X = euler_step(X, dt, rossler_rhs, A=A, degree=degree, a=a, b=b, c=c, epsilon=epsilon)

    if t % 5000 == 0:
        print(f"已完成 {t}/{steps} 步...")

# ==========================================
# 7. 保存结果
# ==========================================
state_columns = []
deriv_columns = []
for i in range(N):
    state_columns.extend([f'node{i}_x', f'node{i}_y', f'node{i}_z'])
    deriv_columns.extend([f'node{i}_dx', f'node{i}_dy', f'node{i}_dz'])

df_state = pd.DataFrame(state_data, columns=state_columns)
df_deriv = pd.DataFrame(deriv_data, columns=deriv_columns)

output_dir = '../Synthetic_data'
os.makedirs(output_dir, exist_ok=True)

state_file = os.path.join(output_dir, 'rossler_ba_state.csv')
deriv_file = os.path.join(output_dir, 'rossler_ba_deriv.csv')

df_state.to_csv(state_file, index=False, float_format='%.6f')
df_deriv.to_csv(deriv_file, index=False, float_format='%.6f')

print('--- 任务成功 ---')
print(f'状态数据已保存至: {state_file}')
print(f'导数数据已保存至: {deriv_file}')