import networkx as nx
import pandas as pd
import numpy as np

# 1. 设置参数
n = 20  # 节点总数
m = 2   # 每个新节点加入时连接的已有节点数 (m < n)

# 2. 生成 BA 无标度网络
# seed=42 保证结果可复现
G = nx.barabasi_albert_graph(n, m, seed=42)

# 3. 转换为邻接矩阵 (无权、无自环)
# nodelist 确保顺序是 0, 1, 2...19
adj_matrix = nx.to_numpy_array(G, nodelist=range(n), dtype=int)

# 验证：确保没有自环 (对角线为0)
np.fill_diagonal(adj_matrix, 0)

# 4. 保存为 CSV
# 不保存行索引和列名，方便你之前的代码直接读取
df = pd.DataFrame(adj_matrix)
df.to_csv('ba_adjacency_matrix.csv', index=False, header=False)

print("BA网络邻接矩阵已生成！")
print(f"边总数: {G.number_of_edges()}")
print(f"矩阵形状: {adj_matrix.shape}")