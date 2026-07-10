"""3-D unweighted decoupled GNN used by DSF_main_3D.py."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing


class MLP(nn.Module):
    def __init__(self, in_dim, out_dim=1, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, out_dim),
        )
        for layer in self.net:
            if isinstance(layer, nn.Linear):
                nn.init.normal_(layer.weight, std=0.1)
                nn.init.zeros_(layer.bias)

    def forward(self, x):
        return self.net(x)


class DSFGNN3D(MessagePassing):
    """dx includes summed edge messages; dy and dz are autonomous."""

    def __init__(self, delt_t, hidden=128, message_use_full_state=False):
        super().__init__(aggr="add", flow="source_to_target")
        self.delt_t = float(delt_t)
        self.message_use_full_state = bool(message_use_full_state)
        self.msg_fnc = MLP(6 if self.message_use_full_state else 2, hidden=hidden)
        self.node_fncs = nn.ModuleList([MLP(3, hidden=hidden) for _ in range(3)])

    def message(self, x_i, x_j):
        inputs = torch.cat([x_i, x_j], dim=1) if self.message_use_full_state \
            else torch.stack([x_i[:, 0], x_j[:, 0]], dim=1)
        return self.msg_fnc(inputs)

    def forward(self, x, edge_index):
        if x.ndim != 2 or x.size(1) != 3:
            raise ValueError(f"Expected [num_nodes, 3], got {tuple(x.shape)}")
        autonomous = torch.cat([fn(x) for fn in self.node_fncs], dim=1)
        derivative = autonomous.clone()
        derivative[:, :1] += self.propagate(edge_index, x=x)
        return x + self.delt_t * derivative, derivative

    def one_step_predict(self, x, edge_index):
        return self(x, edge_index)

    @staticmethod
    def regression_loss(prediction, target, loss_type="smooth_l1", beta=1.0):
        name = loss_type.lower()
        if name in {"smooth_l1", "smoothl1", "huber"}:
            return F.smooth_l1_loss(prediction, target, beta=float(beta))
        if name == "mse":
            return F.mse_loss(prediction, target)
        if name in {"l1", "mae"}:
            return F.l1_loss(prediction, target)
        raise ValueError("loss_type must be smooth_l1, mse, or l1")

    def loss(self, graph, symbolic_weight=0.0, loss_type="smooth_l1", beta=1.0):
        predicted_state, predicted_derivative = self(graph.x, graph.edge_index)
        state_loss = self.regression_loss(predicted_state, graph.y, loss_type, beta)
        symbolic_loss = torch.zeros((), device=graph.x.device)
        if symbolic_weight > 0:
            if not hasattr(graph, "sym_deriv"):
                raise ValueError("graph.sym_deriv is required when symbolic_weight > 0")
            symbolic_loss = self.regression_loss(
                predicted_derivative, graph.sym_deriv, loss_type, beta
            )
        return state_loss + symbolic_weight * symbolic_loss, state_loss, symbolic_loss

    def parameter_count(self):
        return sum(parameter.numel() for parameter in self.parameters())
