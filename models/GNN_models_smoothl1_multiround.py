import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Sequential as Seq, Linear as Lin, ReLU
from torch_geometric.nn import MessagePassing


# =========================================================
# Weighted regression losses
# =========================================================

def weighted_regression_loss(
    pred,
    target,
    weight=None,
    loss_type='smooth_l1',
    smooth_l1_beta=1.0,
    eps=1e-12
):
    """
    通用加权回归损失。

    pred, target: [N, D]
    weight:
        None                  -> 普通损失
        [N] or [N, 1]         -> 节点级权重
        [N, D]                -> 元素级权重

    loss_type:
        'smooth_l1'           -> torch SmoothL1 / Huber-like loss
        'mse'                 -> MSE loss
        'l1'                  -> MAE loss
    """
    loss_type = str(loss_type).lower()

    if loss_type in ['smooth_l1', 'smoothl1', 'huber']:
        elem_loss = F.smooth_l1_loss(
            pred,
            target,
            reduction='none',
            beta=float(smooth_l1_beta)
        )
    elif loss_type == 'mse':
        elem_loss = (pred - target) ** 2
    elif loss_type in ['l1', 'mae']:
        elem_loss = torch.abs(pred - target)
    else:
        raise ValueError(f"未知 loss_type: {loss_type}. 可选: smooth_l1, mse, l1")

    if weight is None:
        return elem_loss.mean()

    if weight.dim() == 1:
        weight = weight.view(-1, 1)

    weighted = elem_loss * weight
    denom = weight.sum() * pred.size(1) if weight.size(1) == 1 else weight.sum()
    denom = denom.clamp_min(eps)
    return weighted.sum() / denom


def weighted_mse_loss(pred, target, weight=None, eps=1e-12):
    """保留旧接口，避免旧训练脚本调用时报错。"""
    return weighted_regression_loss(
        pred=pred,
        target=target,
        weight=weight,
        loss_type='mse',
        smooth_l1_beta=1.0,
        eps=eps
    )


class GNNEnhancedBase(MessagePassing):
    """
    通用复杂网络动力学 GNN 基类：
    - 显式分离节点自治动力学项 node_fnc_x/y/z 与边交互项 msg_fnc；
    - 支持无权图 / 加权图；
    - 支持单步状态损失、多步 rollout 状态损失、真值导数损失、符号导数损失；
    - 默认损失切换为 SmoothL1，更适合含噪声和局部异常点的动力学训练。
    """

    def __init__(
        self,
        n_f,
        msg_dim,
        doublendim,
        delt_t,
        hidden=128,
        aggr='add',
        flow='source_to_target',
        first_trian=True,
        message_use_full_state=False,
        edge_weight_as_feature=False
    ):
        super(GNNEnhancedBase, self).__init__(aggr=aggr, flow=flow)

        self.ndim = int(doublendim / 2)
        self.delt_t = delt_t
        self.first_trian = first_trian
        self.message_use_full_state = message_use_full_state
        self.edge_weight_as_feature = edge_weight_as_feature

        if self.message_use_full_state:
            msg_in_dim = self.ndim * 2
        else:
            msg_in_dim = 2

        if self.edge_weight_as_feature:
            msg_in_dim += 1

        self.msg_fnc = Seq(
            Lin(msg_in_dim, hidden), ReLU(),
            Lin(hidden, hidden), ReLU(),
            Lin(hidden, hidden), ReLU(),
            Lin(hidden, msg_dim)
        )

        self.node_fnc_x = self._make_node_fnc(n_f, hidden)
        self.node_fnc_y = self._make_node_fnc(n_f, hidden)
        self.node_fnc_z = self._make_node_fnc(n_f, hidden)
        self.node_fncs = [self.node_fnc_x, self.node_fnc_y, self.node_fnc_z]

    def _make_node_fnc(self, n_f, hidden):
        layer = Seq(
            Lin(n_f, hidden), ReLU(),
            Lin(hidden, hidden), ReLU(),
            Lin(hidden, hidden), ReLU(),
            Lin(hidden, 1)
        )
        for m in layer:
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=1e-1)
        return layer

    def build_message_input(self, x_i, x_j, edge_weight=None):
        if self.message_use_full_state:
            msg_input = torch.cat([x_i[:, :self.ndim], x_j[:, :self.ndim]], dim=1)
        else:
            msg_input = torch.stack([x_i[:, 0], x_j[:, 0]], dim=1)

        if self.edge_weight_as_feature and edge_weight is not None:
            if edge_weight.dim() == 2 and edge_weight.size(1) == 1:
                ew = edge_weight
            else:
                ew = edge_weight.view(-1, 1)
            msg_input = torch.cat([msg_input, ew], dim=1)

        return msg_input

    def forward(self, x, edge_index, edge_weight=None):
        position_features = x[:, :self.ndim]
        return self.propagate(edge_index, x=position_features, edge_weight=edge_weight)

    def message(self, x_i, x_j, edge_weight):
        msg_input = self.build_message_input(x_i, x_j, edge_weight=edge_weight)
        msg = self.msg_fnc(msg_input)
        return self.apply_edge_weight(msg, edge_weight)

    def apply_edge_weight(self, msg, edge_weight):
        raise NotImplementedError

    def update(self, aggr_out, x=None):
        res_dxdt = []
        res_pos = []

        fx = self.node_fnc_x(x)
        dxdt = fx + aggr_out
        res_dxdt.append(dxdt)
        res_pos.append(x[:, 0:1] + dxdt * self.delt_t)

        if self.ndim >= 2:
            dydt = self.node_fnc_y(x)
            res_dxdt.append(dydt)
            res_pos.append(x[:, 1:2] + dydt * self.delt_t)

        if self.ndim == 3:
            dzdt = self.node_fnc_z(x)
            res_dxdt.append(dzdt)
            res_pos.append(x[:, 2:3] + dzdt * self.delt_t)

        return tuple(res_pos) + tuple(res_dxdt)

    def one_step_predict(self, x, edge_index, edge_weight=None):
        output = self(x, edge_index, edge_weight=edge_weight)
        pred_pos = torch.cat(output[:self.ndim], dim=1)
        pred_deriv = torch.cat(output[self.ndim:], dim=1)
        return pred_pos, pred_deriv

    def compute_multistep_state_loss(
        self,
        g,
        rollout_steps=1,
        rollout_decay=1.0,
        loss_type='smooth_l1',
        smooth_l1_beta=1.0
    ):
        """
        多步状态损失。PyG DataLoader 后 future_y 通常为 [B*K, N, D]，
        这里重排为 [B, K, N, D] 后进行自回归 rollout。
        """
        edge_weight = getattr(g, 'edge_attr', None)

        if not hasattr(g, 'future_y'):
            raise ValueError("启用多步损失时，图数据中必须包含 g.future_y")

        future_y = g.future_y
        current_x = g.x
        batch_size = g.num_graphs
        total_nodes = current_x.size(0)

        if total_nodes % batch_size != 0:
            raise ValueError(
                f"当前 batch 的节点总数 {total_nodes} 不能被 batch_size {batch_size} 整除"
            )

        num_nodes = total_nodes // batch_size

        if future_y.dim() != 3:
            raise ValueError(f"future_y 期望是 3 维张量，实际得到 shape={future_y.shape}")

        BK, N_from_future, D_from_future = future_y.shape

        if N_from_future != num_nodes:
            raise ValueError(
                f"future_y 中节点数 {N_from_future} 与当前 batch 推断节点数 {num_nodes} 不一致"
            )

        if BK % batch_size != 0:
            raise ValueError(f"future_y 第一维 {BK} 不能被 batch_size {batch_size} 整除")

        max_available_steps = BK // batch_size
        K = min(rollout_steps, max_available_steps)
        future_y = future_y.view(batch_size, max_available_steps, num_nodes, D_from_future)

        total_multistep_loss = torch.tensor(0.0, device=current_x.device)
        node_weight = getattr(g, 'state_loss_weight', None)

        for k in range(K):
            pred_pos, _ = self.one_step_predict(current_x, g.edge_index, edge_weight=edge_weight)
            target_pos = future_y[:, k, :, :self.ndim].reshape(batch_size * num_nodes, self.ndim)
            step_loss = weighted_regression_loss(
                pred=pred_pos,
                target=target_pos,
                weight=node_weight,
                loss_type=loss_type,
                smooth_l1_beta=smooth_l1_beta
            )
            total_multistep_loss = total_multistep_loss + (rollout_decay ** k) * step_loss
            current_x = pred_pos

        return total_multistep_loss

    def compute_losses(
        self,
        g,
        state_on=True,
        true_deriv_on=False,
        sym_deriv_on=False,
        state_weight_coef=1.0,
        true_deriv_weight_coef=1.0,
        sym_deriv_weight_coef=1.0,
        multistep_on=False,
        multistep_weight_coef=1.0,
        rollout_steps=1,
        rollout_decay=1.0,
        loss_type='smooth_l1',
        smooth_l1_beta=1.0
    ):
        edge_weight = getattr(g, 'edge_attr', None)
        output = self(g.x, g.edge_index, edge_weight=edge_weight)

        pred_pos = torch.cat(output[:self.ndim], dim=1)
        pred_deriv = torch.cat(output[self.ndim:], dim=1)

        losses = {}
        total_loss = torch.tensor(0.0, device=pred_pos.device)

        if state_on:
            target_pos = g.y[:, :self.ndim]
            node_weight = getattr(g, 'state_loss_weight', None)
            state_loss = weighted_regression_loss(
                pred=pred_pos,
                target=target_pos,
                weight=node_weight,
                loss_type=loss_type,
                smooth_l1_beta=smooth_l1_beta
            )
            total_loss = total_loss + state_weight_coef * state_loss
            losses['state_loss'] = state_loss
        else:
            losses['state_loss'] = torch.tensor(0.0, device=pred_pos.device)

        if multistep_on:
            multistep_loss = self.compute_multistep_state_loss(
                g=g,
                rollout_steps=rollout_steps,
                rollout_decay=rollout_decay,
                loss_type=loss_type,
                smooth_l1_beta=smooth_l1_beta
            )
            total_loss = total_loss + multistep_weight_coef * multistep_loss
            losses['multistep_loss'] = multistep_loss
        else:
            losses['multistep_loss'] = torch.tensor(0.0, device=pred_pos.device)

        if true_deriv_on:
            target_true_deriv = getattr(g, 'true_deriv', None)
            if target_true_deriv is None:
                raise ValueError("true_deriv_on=True, 但图数据中没有 g.true_deriv")
            deriv_weight = getattr(g, 'true_deriv_loss_weight', None)
            true_deriv_loss = weighted_regression_loss(
                pred=pred_deriv,
                target=target_true_deriv[:, :self.ndim],
                weight=deriv_weight,
                loss_type=loss_type,
                smooth_l1_beta=smooth_l1_beta
            )
            total_loss = total_loss + true_deriv_weight_coef * true_deriv_loss
            losses['true_deriv_loss'] = true_deriv_loss
        else:
            losses['true_deriv_loss'] = torch.tensor(0.0, device=pred_pos.device)

        if sym_deriv_on:
            target_sym_deriv = getattr(g, 'sym_deriv', None)
            if target_sym_deriv is None:
                raise ValueError("sym_deriv_on=True, 但图数据中没有 g.sym_deriv")
            deriv_weight = getattr(g, 'sym_deriv_loss_weight', None)
            sym_deriv_loss = weighted_regression_loss(
                pred=pred_deriv,
                target=target_sym_deriv[:, :self.ndim],
                weight=deriv_weight,
                loss_type=loss_type,
                smooth_l1_beta=smooth_l1_beta
            )
            total_loss = total_loss + sym_deriv_weight_coef * sym_deriv_loss
            losses['sym_deriv_loss'] = sym_deriv_loss
        else:
            losses['sym_deriv_loss'] = torch.tensor(0.0, device=pred_pos.device)

        losses['total_loss'] = total_loss
        losses['pred_pos'] = pred_pos
        losses['pred_deriv'] = pred_deriv
        return losses

    def loss(
        self,
        g,
        state_on=True,
        true_deriv_on=False,
        sym_deriv_on=False,
        state_weight_coef=1.0,
        true_deriv_weight_coef=1.0,
        sym_deriv_weight_coef=1.0,
        multistep_on=False,
        multistep_weight_coef=1.0,
        rollout_steps=1,
        rollout_decay=1.0,
        loss_type='smooth_l1',
        smooth_l1_beta=1.0
    ):
        losses = self.compute_losses(
            g=g,
            state_on=state_on,
            true_deriv_on=true_deriv_on,
            sym_deriv_on=sym_deriv_on,
            state_weight_coef=state_weight_coef,
            true_deriv_weight_coef=true_deriv_weight_coef,
            sym_deriv_weight_coef=sym_deriv_weight_coef,
            multistep_on=multistep_on,
            multistep_weight_coef=multistep_weight_coef,
            rollout_steps=rollout_steps,
            rollout_decay=rollout_decay,
            loss_type=loss_type,
            smooth_l1_beta=smooth_l1_beta
        )
        return (
            losses['total_loss'],
            losses['state_loss'],
            losses['multistep_loss'],
            losses['true_deriv_loss'],
            losses['sym_deriv_loss']
        )


class GNN_enhanced_model_Unweighted(GNNEnhancedBase):
    """无权版本：message = phi(x_i, x_j)。"""

    def __init__(
        self,
        n_f,
        msg_dim,
        doublendim,
        delt_t,
        hidden=128,
        aggr='add',
        flow='source_to_target',
        first_trian=True,
        message_use_full_state=False
    ):
        super(GNN_enhanced_model_Unweighted, self).__init__(
            n_f=n_f,
            msg_dim=msg_dim,
            doublendim=doublendim,
            delt_t=delt_t,
            hidden=hidden,
            aggr=aggr,
            flow=flow,
            first_trian=first_trian,
            message_use_full_state=message_use_full_state,
            edge_weight_as_feature=False
        )

    def apply_edge_weight(self, msg, edge_weight):
        return msg


class GNN_enhanced_model_Weighted(GNNEnhancedBase):
    """
    加权版本：
    默认 message = w_ij * phi(x_i, x_j)
    可选 edge_weight_as_feature=True：message = w_ij * phi(x_i, x_j, w_ij)
    """

    def __init__(
        self,
        n_f,
        msg_dim,
        doublendim,
        delt_t,
        hidden=128,
        aggr='add',
        flow='source_to_target',
        first_trian=True,
        message_use_full_state=False,
        edge_weight_as_feature=False
    ):
        super(GNN_enhanced_model_Weighted, self).__init__(
            n_f=n_f,
            msg_dim=msg_dim,
            doublendim=doublendim,
            delt_t=delt_t,
            hidden=hidden,
            aggr=aggr,
            flow=flow,
            first_trian=first_trian,
            message_use_full_state=message_use_full_state,
            edge_weight_as_feature=edge_weight_as_feature
        )

    def apply_edge_weight(self, msg, edge_weight):
        if edge_weight is None:
            return msg
        if edge_weight.dim() == 2 and edge_weight.size(1) == 1:
            return msg * edge_weight
        return msg * edge_weight.view(-1, 1)
