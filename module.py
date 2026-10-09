"""HBCL modules: H [B,N,H], F [B,K,K], S [N,K], graphs [B,source,target]."""

import math
import torch
from torch import nn
from torch.nn import functional as F
from utils import normalize_projection_mode
from src.hierarchy.initialization import formal_spectral_discrete_logits, release_variant_spectral_logits


class Local_nodes_mlp(nn.Module):
    def __init__(self, hid_dim, out_dim, num_nodes):
        super().__init__()
        self.out_dim = out_dim
        self.fc_list = nn.ModuleList([nn.Linear(hid_dim, out_dim) for _ in range(num_nodes)])

    def forward(self, x):
        if x.ndim != 3:
            raise ValueError("x must have shape [batch, node, feature]")
        if x.size(1) != len(self.fc_list):
            raise ValueError(f"expected {len(self.fc_list)} nodes, received {x.size(1)}")
        # 各节点独立解码：[B,N,H] -> [B,N,F]
        weight = torch.stack([layer.weight for layer in self.fc_list])
        bias = torch.stack([layer.bias for layer in self.fc_list])
        return torch.einsum("bnf,nof->bno", x, weight) + bias


class nn_GCN(nn.Module):
    def __init__(self, n_in, n_out, concat_h=True):
        super().__init__()
        self.concat_h = concat_h
        self.mlp = nn.Linear(n_in, n_out)

    @staticmethod
    def graph_conv(inputs, graph):
        if inputs.ndim != 3 or graph.ndim != 3:
            raise ValueError("inputs and graph must be [batch,node,feature] and [batch,source,target]")
        if inputs.shape[:2] != graph.shape[:2] or graph.size(1) != graph.size(2):
            raise ValueError("node dimensions of inputs and graph must agree")
        # 每个目标节点按 (feature, source) 顺序聚合。
        messages = inputs.permute(0, 2, 1).unsqueeze(-1) * graph.unsqueeze(1)
        messages = messages.permute(0, 3, 1, 2)
        return messages.reshape(inputs.size(0), inputs.size(1), -1)

    def forward(self, x, h, adj):
        messages = self.graph_conv(x, adj)
        if self.concat_h:
            messages = torch.cat([messages, h], dim=-1)
        return self.mlp(messages)


class GraphTemporalUnit(nn.Module):
    def __init__(self, in_dim, hid_dim, num_nodes, num_regions, concat_h=False):
        super().__init__()
        n_in = in_dim * num_nodes + hid_dim if concat_h else in_dim * num_nodes
        self.gcn_r = nn_GCN(n_in=n_in, n_out=hid_dim, concat_h=concat_h)
        self.gcn_z = nn_GCN(n_in=n_in, n_out=hid_dim, concat_h=concat_h)
        self.gcn_h = nn_GCN(n_in=n_in, n_out=hid_dim, concat_h=concat_h)
        # 保留原始参数及初始化顺序，便于复验已有权重。
        self.U_r = nn.Linear(num_regions, hid_dim)
        self.U_z = nn.Linear(num_regions, hid_dim)
        self.U_h = nn.Linear(num_regions, hid_dim)

    def forward(self, inputs, H_t, adj):
        r_t = torch.sigmoid(self.gcn_r(inputs, H_t, adj))
        z_t = torch.sigmoid(self.gcn_z(inputs, H_t, adj))
        h_tilde = torch.tanh(self.gcn_h(inputs, r_t * H_t, adj))
        return (1.0 - z_t) * H_t + z_t * h_tilde


class CausalEnhancedCR(nn.Module):
    def __init__(self, in_dim, num_regions, do_prob=0.0):
        super().__init__()
        self.do_prob = float(do_prob)
        self.gate = nn.Sequential(nn.Linear(2 * num_regions, num_regions), nn.Sigmoid())
        self.att = T_Attention(in_dim)

    def forward(self, H_t, S_m, F_t):
        if S_m.ndim != 2:
            raise ValueError("S_m must have shape [node, region]")
        # 节点状态汇聚到层级：[B,N,H] x [N,K] -> [B,K,H]
        region_features = torch.einsum("bnf,nk->bkf", H_t, S_m)
        attention = self.att(region_features)
        proposal = torch.matmul(attention, F_t)
        gate = self.gate(torch.cat([proposal, F_t], dim=-1))
        return gate * F_t + (1.0 - gate) * proposal


class T_Attention(nn.Module):
    def __init__(self, hid_dim):
        super().__init__()
        self.W_s = nn.Parameter(torch.randn(hid_dim, hid_dim))
        self.V_s = nn.Parameter(torch.randn(hid_dim, hid_dim))

    def forward(self, h_t):
        left = torch.tanh(torch.matmul(h_t, self.W_s))
        right = torch.tanh(torch.matmul(h_t, self.V_s).transpose(1, 2))
        return F.softmax(torch.matmul(left, right), dim=-1)


class LearnableAssignment(nn.Module):
    def __init__(self, num_nodes, num_clusters, initial_logits=None):
        super().__init__()
        if num_nodes < 1 or not 1 <= num_clusters <= num_nodes:
            raise ValueError("num_nodes must be positive and clusters must be in [1, N]")
        if initial_logits is None:
            value = torch.zeros(num_nodes, num_clusters, dtype=torch.float32)
        else:
            value = torch.as_tensor(initial_logits, dtype=torch.float32).detach().clone()
            if value.shape != (num_nodes, num_clusters):
                raise ValueError(f"initial_logits must have shape {(num_nodes, num_clusters)}")
            if not torch.isfinite(value).all():
                raise ValueError("initial_logits must be finite")
        self.logits = nn.Parameter(value)

    def forward(self, temperature=1.0):
        temperature_value = float(temperature)
        if not temperature_value > 0.0:
            raise ValueError("temperature must be positive")
        return F.softmax(self.logits / temperature_value, dim=1)


def _validated_assignment(assignment):
    value = torch.as_tensor(assignment)
    if value.ndim != 2:
        raise ValueError("assignment must have shape [N,K]")
    nodes, clusters = value.shape
    if nodes < clusters:
        raise ValueError("assignment requires N >= K")
    if not torch.is_floating_point(value):
        value = value.to(torch.float32)
    if not torch.isfinite(value).all():
        raise ValueError("assignment must be finite")
    if torch.any(value < 0.0) or torch.any(value.sum(dim=1) <= 0.0):
        raise ValueError("assignment rows must have positive nonnegative mass")
    value = value / value.sum(dim=1, keepdim=True).clamp_min(1e-12)
    if int(torch.linalg.matrix_rank(value.float())) != clusters:
        raise ValueError("assignment must have full column rank")
    return value


def hierarchy_projection(assignment, eps=1e-6):
    # Q = S (S^T S + eps I)^+ S^T
    if not float(eps) >= 0.0:
        raise ValueError("eps must be nonnegative")
    source = _validated_assignment(assignment)
    compute_dtype = torch.float64 if source.dtype == torch.float64 else torch.float32
    value = source.to(dtype=compute_dtype)
    gram = value.T @ value
    if float(eps) > 0.0:
        gram = gram + float(eps) * torch.eye(gram.shape[0], device=gram.device, dtype=gram.dtype)
    inverse = torch.linalg.pinv(gram, hermitian=True)
    return (value @ inverse @ value.T).to(dtype=source.dtype)


def project_residual(residual, assignment, mode, eps=1e-06, *, return_stats=False):
    canonical, migrated = normalize_projection_mode(mode)
    value = torch.as_tensor(residual)
    if value.ndim < 2 or value.shape[-1] != value.shape[-2]:
        raise ValueError("residual must have shape [...,N,N]")
    if not torch.is_floating_point(value):
        value = value.to(torch.float32)
    if not torch.isfinite(value).all():
        raise ValueError("residual must be finite")
    q = hierarchy_projection(assignment, eps=eps).to(device=value.device, dtype=value.dtype)
    if q.shape != value.shape[-2:]:
        raise ValueError("assignment and residual node dimensions disagree")
    qr = torch.matmul(q, value)
    rq = torch.matmul(value, q)
    qrq = torch.matmul(qr, q)
    # RHIP: (I-Q) R (I-Q)；BTR: R-Q R Q。
    if canonical == "strict":
        projected = value - qr - rq + qrq
    else:
        projected = value - qrq
    stats = {
        "projection_mode": canonical,
        "legacy_mode_migrated": migrated,
        "macro_leak": qrq.new_tensor(0.0),
        "left_leak": torch.matmul(q, projected).square().mean(),
        "right_leak": torch.matmul(projected, q).square().mean(),
    }
    assignment_value = _validated_assignment(assignment).to(device=value.device, dtype=value.dtype)
    occupancy = assignment_value.sum(dim=0).clamp_min(1e-8)
    macro = torch.einsum("nk,...nm,ml->...kl", assignment_value, projected, assignment_value)
    macro = macro / (occupancy[:, None] * occupancy[None, :])
    stats["macro_leak"] = macro.square().mean()
    return (projected, stats) if return_stats else projected


def combine_inverse_graphs(block_probability, residual_effect, *, theta_node=None, eps=0.0001):
    block = torch.as_tensor(block_probability)
    residual = torch.as_tensor(residual_effect, device=block.device, dtype=block.dtype)
    if block.shape != residual.shape or block.ndim < 2 or block.shape[-1] != block.shape[-2]:
        raise ValueError("block_probability and residual_effect must share [...,N,N]")
    if not torch.is_floating_point(block):
        block = block.to(torch.float32)
        residual = residual.to(torch.float32)
    if not torch.isfinite(block).all() or not torch.isfinite(residual).all():
        raise ValueError("graph inputs must be finite")
    if torch.any(block < 0.0) or torch.any(block > 1.0):
        raise ValueError("block_probability must lie in [0,1]")
    theta = (
        torch.zeros_like(block)
        if theta_node is None
        else torch.as_tensor(theta_node, device=block.device, dtype=block.dtype)
    )
    # 在 logit 空间叠加节点残差，行归一化仅用于消息传递。
    try:
        logits = torch.logit(block.clamp(float(eps), 1.0 - float(eps))) + residual - theta
    except RuntimeError as exc:
        raise ValueError("theta_node must broadcast to graph shape") from exc
    raw = torch.sigmoid(logits)
    message = raw / raw.sum(dim=-1, keepdim=True).clamp_min(float(eps))
    return raw, message


class HierarchyTemporalEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.input_projection = nn.Linear(input_dim, hidden_dim)
        self.message_projection = nn.Linear(hidden_dim, hidden_dim)
        self.update = nn.GRUCell(2 * hidden_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, pooled, previous, graph):
        encoded = torch.tanh(self.input_projection(pooled))
        message_graph = graph.transpose(1, 2)
        message_graph = message_graph / message_graph.sum(dim=-1, keepdim=True).clamp_min(1e-06)
        message = torch.tanh(self.message_projection(torch.bmm(message_graph, previous)))
        updated = self.update(
            torch.cat([encoded, message], dim=-1).reshape(-1, 2 * previous.shape[-1]),
            previous.reshape(-1, previous.shape[-1]),
        ).reshape_as(previous)
        return self.norm(updated)


class HierarchyCausalHead(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.query = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.key = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.edge_bias = nn.Sequential(nn.Linear(2 * hidden_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, 1))
        self.persistence = nn.Parameter(torch.tensor(0.0))

    def forward(self, hidden, previous_logits):
        query = self.query(hidden)
        key = self.key(hidden)
        bilinear = torch.bmm(query, key.transpose(1, 2)) / math.sqrt(query.shape[-1])
        regions = hidden.shape[1]
        source = hidden.unsqueeze(2).expand(-1, -1, regions, -1)
        target = hidden.unsqueeze(1).expand(-1, regions, -1, -1)
        local = self.edge_bias(torch.cat([source, target], dim=-1)).squeeze(-1)
        persistence = torch.sigmoid(self.persistence)
        return (1.0 - persistence) * (bilinear + local) + persistence * previous_logits


class ProjectedLowRankResidual(nn.Module):
    def __init__(self, hidden_dim, rank, num_nodes, projection_mode, *, gate_init=0.1, gate_max=2.0, eps=1e-06):
        super().__init__()
        if rank < 1 or num_nodes < 1 or gate_max <= 0.0:
            raise ValueError("rank, num_nodes, and gate_max must be positive")
        self.query = nn.Linear(hidden_dim, rank, bias=False)
        self.key = nn.Linear(hidden_dim, rank, bias=False)
        self.source_embedding = nn.Parameter(torch.zeros(num_nodes, rank))
        self.target_embedding = nn.Parameter(torch.zeros(num_nodes, rank))
        nn.init.normal_(self.source_embedding, std=0.02)
        nn.init.normal_(self.target_embedding, std=0.02)
        ratio = min(max(float(gate_init) / float(gate_max), 1e-05), 1.0 - 1e-05)
        self.gate_raw = nn.Parameter(torch.logit(torch.tensor(ratio)))
        self.rank = int(rank)
        self.gate_max = float(gate_max)
        self.projection_mode = normalize_projection_mode(projection_mode)[0]
        self.eps = float(eps)

    def gate(self):
        return self.gate_max * torch.sigmoid(self.gate_raw)

    def forward(self, node_states, assignment):
        if node_states.ndim != 3 or node_states.shape[1] != self.source_embedding.shape[0]:
            raise ValueError("node_states must have shape [batch,node,hidden]")
        query = F.normalize(self.query(node_states) + self.source_embedding.unsqueeze(0), dim=-1, eps=1e-06)
        key = F.normalize(self.key(node_states) + self.target_embedding.unsqueeze(0), dim=-1, eps=1e-06)
        raw = torch.bmm(query, key.transpose(1, 2)) * math.sqrt(self.rank)
        projected, stats = project_residual(raw, assignment, self.projection_mode, eps=self.eps, return_stats=True)
        stats["residual_gate"] = self.gate()
        stats["residual_raw_l2"] = raw.square().mean()
        return projected, stats
