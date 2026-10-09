"""HBCL causal learning, differentiable hierarchy and RHIP reconstruction."""

import torch
from torch import nn
from module import (
    CausalEnhancedCR,
    GraphTemporalUnit,
    HierarchyCausalHead,
    HierarchyTemporalEncoder,
    LearnableAssignment,
    Local_nodes_mlp,
    ProjectedLowRankResidual,
    combine_inverse_graphs,
)
from utils import normalize_projection_mode, scheduled_adj_sigmoid_tau
from src.outputs import HBCLOutput, InverseOutput, DifferentiableResult

CausalOutput = HBCLOutput


def build_adj(S_m, F_t, *, remove_self_loop=False, sigmoid_tau=1.0):
    if S_m.ndim != 2:
        raise ValueError("S_m must have shape [node, region]")
    if F_t.ndim != 3 or F_t.size(-1) != F_t.size(-2):
        raise ValueError("F_t must have shape [batch, region, region]")
    if S_m.size(1) != F_t.size(-1):
        raise ValueError("assignment and hierarchy region dimensions must agree")
    if float(sigmoid_tau) <= 0:
        raise ValueError("sigmoid_tau must be positive")
    # S:[N,K], F_t:[B,K,K] -> 节点因果图 [B,N,N]
    assignment = S_m.to(device=F_t.device, dtype=F_t.dtype)
    logits = torch.matmul(assignment.unsqueeze(0), F_t)
    logits = torch.matmul(logits, assignment.t().unsqueeze(0))
    raw_graph = torch.sigmoid(logits / float(sigmoid_tau))
    if remove_self_loop:
        eye = torch.eye(raw_graph.size(-1), device=raw_graph.device, dtype=raw_graph.dtype)
        raw_graph = raw_graph * (1.0 - eye)
    degree = raw_graph.sum(dim=-1, keepdim=True).clamp_min(1e-06)
    message_graph = raw_graph / degree
    return raw_graph, message_graph


class HBCL(nn.Module):
    def __init__(self, in_dim, hid_dim, num_nodes, num_regions, do_prob=0.0,
                 concat_h=False, node_share=False, adj_message_mode="row_norm",
                 adj_loss_mode="raw", adj_sigmoid_tau=1.0):
        super().__init__()
        if adj_message_mode not in {"row_norm", "raw"}:
            raise ValueError("adj_message_mode must be 'row_norm' or 'raw'")
        if adj_loss_mode not in {"raw", "message"}:
            raise ValueError("adj_loss_mode must be 'raw' or 'message'")
        if float(adj_sigmoid_tau) <= 0:
            raise ValueError("adj_sigmoid_tau must be positive")
        self.in_dim = int(in_dim)
        self.hid_dim = int(hid_dim)
        self.num_nodes = int(num_nodes)
        self.num_regions = int(num_regions)
        self.adj_message_mode = adj_message_mode
        self.adj_loss_mode = adj_loss_mode
        self.adj_sigmoid_tau = float(adj_sigmoid_tau)
        self.NR = GraphTemporalUnit(in_dim, hid_dim, num_nodes, num_regions, concat_h)
        self.CR = CausalEnhancedCR(hid_dim, num_regions, do_prob)
        if node_share:
            self.fc_out = nn.Sequential(nn.Linear(2 * hid_dim, in_dim))
        else:
            self.fc_out = nn.Sequential(Local_nodes_mlp(2 * hid_dim, in_dim, num_nodes))
        self.act = nn.LeakyReLU()
        self.f1 = nn.Linear(hid_dim, hid_dim)
        self.f2 = nn.Linear(2 * hid_dim, hid_dim)
        # 保留原始参数及初始化顺序。
        self.get_adj = nn.Linear(hid_dim, hid_dim)
        self.H0 = nn.Parameter(torch.randn(num_nodes, hid_dim) * 0.01)
        self.F0 = nn.Parameter(torch.randn(num_regions, num_regions) * 0.01)

    def predict_from_H(self, H_t):
        x_1 = self.act(self.f1(H_t))
        x_1 = self.act(self.f2(torch.cat([x_1, H_t], dim=-1)))
        return self.fc_out(torch.cat([x_1, H_t], dim=-1))

    def set_adj_sigmoid_tau(self, tau):
        if float(tau) <= 0:
            raise ValueError("tau must be positive")
        self.adj_sigmoid_tau = float(tau)
        return self.adj_sigmoid_tau

    def forward(self, inputs, S_m, *, structured=False, return_node_h=False):
        if inputs.ndim != 4:
            raise ValueError("inputs must have shape [batch,node,time,feature]")
        batch, nodes, steps, features = inputs.shape
        if nodes != self.num_nodes or features != self.in_dim:
            raise ValueError(f"expected [batch,{self.num_nodes},time,{self.in_dim}], received {tuple(inputs.shape)}")
        if steps < 1:
            raise ValueError("inputs must contain at least one time step")
        if S_m.shape != (self.num_nodes, self.num_regions):
            raise ValueError(f"S_m must have shape [{self.num_nodes},{self.num_regions}]")
        assignment = S_m.to(device=inputs.device, dtype=inputs.dtype)
        H_t = self.H0.to(dtype=inputs.dtype).expand(batch, -1, -1)
        F_t = self.F0.to(dtype=inputs.dtype).expand(batch, -1, -1)
        predictions = []
        raw_graphs = []
        message_graphs = []
        hierarchy_states = []
        node_states = []
        # 用当前因果图更新节点状态，再更新层级因果流。
        for time_index in range(steps):
            raw_graph, normalized_graph = build_adj(
                assignment, F_t, remove_self_loop=False, sigmoid_tau=self.adj_sigmoid_tau
            )
            message_graph = normalized_graph if self.adj_message_mode == "row_norm" else raw_graph
            H_t = self.NR(inputs[:, :, time_index, :], H_t, message_graph)
            F_t = self.CR(H_t, assignment, F_t)
            predictions.append(self.predict_from_H(H_t))
            raw_graphs.append(raw_graph)
            message_graphs.append(message_graph)
            hierarchy_states.append(F_t)
            node_states.append(H_t)
        output = HBCLOutput(
            predictions=torch.stack(predictions, dim=2),
            raw_graph=torch.stack(raw_graphs, dim=1),
            message_graph=torch.stack(message_graphs, dim=1),
            hierarchy_states=torch.stack(hierarchy_states, dim=1),
            node_states=torch.stack(node_states, dim=1),
            aux={"final_node_state": H_t},
        )
        if structured:
            return output
        loss_graph = output.raw_graph if self.adj_loss_mode == "raw" else output.message_graph
        graph = loss_graph.movedim(1, -1)
        hierarchy = output.hierarchy_states.permute(0, 2, 1, 3).reshape(batch, self.num_regions, -1)
        result = (output.predictions, graph, hierarchy)
        if return_node_h:
            result = (*result, H_t)
        return result


class DifferentiableHierarchy(nn.Module):
    # 可微分配矩阵 S；将输出直接传入 HBCL。
    def __init__(self, num_nodes, num_clusters, initial_logits):
        super().__init__()
        self.assignment = LearnableAssignment(num_nodes, num_clusters, initial_logits=initial_logits)

    def forward(self, temperature=1.0):
        return self.assignment(temperature=temperature)


class ResidualHierarchyModel(nn.Module):
    def __init__(self, *, assignment, input_dim, node_hidden_dim,
                 hierarchy_hidden_dim, residual_rank, projection_mode="strict",
                 residual_gate_init=0.1, residual_gate_max=2.0,
                 feedback_gate_init=0.1, feedback_gate_max=1.0,
                 probability_eps=1e-4, projection_eps=1e-5):
        super().__init__()
        value = torch.as_tensor(assignment, dtype=torch.float32).detach().clone()
        if value.ndim != 2 or value.shape[0] < value.shape[1]:
            raise ValueError("assignment must have shape [N,K] with N >= K")
        if not torch.isfinite(value).all() or torch.any(value < 0.0) or torch.any(value.sum(1) <= 0):
            raise ValueError("assignment must contain finite nonnegative row mass")
        value = value / value.sum(dim=1, keepdim=True)
        self.register_buffer("assignment", value)
        self.num_nodes, self.num_regions = map(int, value.shape)
        self.input_dim = int(input_dim)
        self.node_hidden_dim = int(node_hidden_dim)
        self.hierarchy_hidden_dim = int(hierarchy_hidden_dim)
        self.projection_mode = normalize_projection_mode(projection_mode)[0]
        self.probability_eps = float(probability_eps)
        self.projection_eps = float(projection_eps)
        if not 0.0 < self.probability_eps < 0.5:
            raise ValueError("probability_eps must be between 0 and 0.5")
        if self.projection_eps < 0.0:
            raise ValueError("projection_eps must be nonnegative")
        self.node_recurrent = GraphTemporalUnit(
            self.input_dim, self.node_hidden_dim, self.num_nodes, self.num_regions, concat_h=False
        )
        self.node_predictor = nn.Linear(self.node_hidden_dim, 1)
        self.hierarchy_predictor = nn.Linear(self.hierarchy_hidden_dim, 1)
        self.hierarchy_encoder = HierarchyTemporalEncoder(self.node_hidden_dim, self.hierarchy_hidden_dim)
        self.hierarchy_head = HierarchyCausalHead(self.hierarchy_hidden_dim)
        self.initial_node_hidden = nn.Parameter(torch.zeros(self.num_nodes, self.node_hidden_dim))
        self.initial_hierarchy_hidden = nn.Parameter(torch.zeros(self.num_regions, self.hierarchy_hidden_dim))
        self.initial_flow_logits = nn.Parameter(torch.zeros(self.num_regions, self.num_regions))
        self.residual = ProjectedLowRankResidual(
            self.node_hidden_dim,
            int(residual_rank),
            self.num_nodes,
            self.projection_mode,
            gate_init=float(residual_gate_init),
            gate_max=float(residual_gate_max),
            eps=self.projection_eps,
        )
        if float(feedback_gate_max) <= 0.0:
            raise ValueError("feedback_gate_max must be positive")
        feedback_ratio = min(max(float(feedback_gate_init) / float(feedback_gate_max), 1e-05), 1.0 - 1e-05)
        self.feedback_gate_raw = nn.Parameter(torch.logit(torch.tensor(feedback_ratio)))
        self.feedback_gate_max = float(feedback_gate_max)

    def feedback_gate(self):
        return self.feedback_gate_max * torch.sigmoid(self.feedback_gate_raw)

    def _pool_nodes(self, states):
        occupancy = self.assignment.sum(dim=0).clamp_min(1e-08)
        return torch.einsum("nk,bnd->bkd", self.assignment, states) / occupancy[None, :, None]

    def _hierarchy_step(self, node_states, hidden, flow_logits):
        pooled = self._pool_nodes(node_states)
        hidden = self.hierarchy_encoder(pooled, hidden, torch.sigmoid(flow_logits))
        flow_logits = self.hierarchy_head(hidden, flow_logits)
        return hidden, flow_logits, torch.sigmoid(flow_logits)

    def _block_graph(self, flow_probability):
        return torch.einsum("nk,bkl,ml->bnm", self.assignment, flow_probability, self.assignment)

    def _roll(self, node_sequence, *, cached, feedback):
        # cached: 固定节点特征做反演；否则从原始序列联合训练。
        if cached:
            batch, length, nodes, hidden_dim = node_sequence.shape
            if nodes != self.num_nodes or hidden_dim != self.node_hidden_dim:
                raise ValueError("node_states must have shape [batch,time,num_nodes,node_hidden_dim]")
            node_hidden = None
        else:
            batch, nodes, length, input_dim = node_sequence.shape
            if nodes != self.num_nodes or input_dim != self.input_dim:
                raise ValueError("node_inputs must have shape [batch,num_nodes,time,input_dim]")
            node_hidden = self.initial_node_hidden.unsqueeze(0).expand(batch, -1, -1)
        hierarchy_hidden = self.initial_hierarchy_hidden.unsqueeze(0).expand(batch, -1, -1)
        flow_logits = self.initial_flow_logits.unsqueeze(0).expand(batch, -1, -1)
        initial_flow = torch.sigmoid(flow_logits)
        previous_block = self._block_graph(initial_flow)
        previous_message = previous_block / previous_block.sum(dim=-1, keepdim=True).clamp_min(self.probability_eps)
        hierarchy_predictions = []
        node_predictions = []
        flows = []
        blocks = []
        residuals = []
        residual_effects = []
        raws = []
        analysis_messages = []
        recurrence_messages = []
        node_states = []
        leak_values = {"macro_leak": [], "left_leak": [], "right_leak": []}
        for index in range(length):
            if cached:
                current = node_sequence[:, index]
            else:
                current = self.node_recurrent(node_sequence[:, :, index], node_hidden, previous_message)
                node_hidden = current
            hierarchy_hidden, flow_logits, flow_probability = self._hierarchy_step(
                current, hierarchy_hidden, flow_logits
            )
            # 层级块结构 + 投影后的异质节点残差。
            residual, stats = self.residual(current, self.assignment)
            residual_effect = self.residual.gate() * residual
            block = self._block_graph(flow_probability)
            raw, analysis_raw_norm = combine_inverse_graphs(block, residual_effect, eps=self.probability_eps)
            # 重构图反馈到下一步节点状态更新。
            if feedback:
                gate = self.feedback_gate()
                recurrence_graph = (1.0 - gate) * block + gate * raw
            else:
                recurrence_graph = block
            previous_message = recurrence_graph / recurrence_graph.sum(dim=-1, keepdim=True).clamp_min(
                self.probability_eps
            )
            region_prediction = self.hierarchy_predictor(hierarchy_hidden).squeeze(-1)
            hierarchy_prediction = torch.einsum("nk,bk->bn", self.assignment, region_prediction)
            hierarchy_predictions.append(hierarchy_prediction)
            if not cached:
                node_predictions.append(self.node_predictor(current).squeeze(-1))
            flows.append(flow_probability)
            blocks.append(block)
            residuals.append(residual)
            residual_effects.append(residual_effect)
            raws.append(raw)
            analysis_messages.append(analysis_raw_norm)
            recurrence_messages.append(previous_message)
            node_states.append(current)
            for name in leak_values:
                leak_values[name].append(stats[name])
        aux = {
            "assignment": self.assignment,
            "node_states": torch.stack(node_states, dim=1),
            "residual_gate": self.residual.gate(),
            "feedback_gate": self.feedback_gate() if feedback else self.feedback_gate_raw.new_zeros(()),
            "feedback_enabled": bool(feedback),
            "projection_mode": self.projection_mode,
            "hierarchy_prediction": torch.stack(hierarchy_predictions, dim=1),
            "f_probability": torch.stack(flows, dim=1),
            "residual_effect": torch.stack(residual_effects, dim=1),
            "analysis_raw_norm": torch.stack(analysis_messages, dim=1),
            "recurrence_message": torch.stack(recurrence_messages, dim=1),
        }
        if node_predictions:
            aux["node_prediction"] = torch.stack(node_predictions, dim=1)
        for name, values in leak_values.items():
            aux[name] = torch.stack(values).mean()
        return InverseOutput(
            predictions=aux["hierarchy_prediction"],
            hierarchy_flow=aux["f_probability"],
            block_graph=torch.stack(blocks, dim=1),
            residual_graph=torch.stack(residuals, dim=1),
            inverse_graph_raw=torch.stack(raws, dim=1),
            inverse_graph_message=aux["analysis_raw_norm"],
            aux=aux,
        )

    def forward(self, batch, *, feedback=True):
        has_cached = "node_states" in batch
        has_inputs = "node_inputs" in batch
        if has_cached == has_inputs:
            raise ValueError("batch must contain exactly one of node_states or node_inputs")
        sequence = batch["node_states"] if has_cached else batch["node_inputs"]
        return self._roll(sequence, cached=has_cached, feedback=bool(feedback))


RHIP = ResidualHierarchyModel
