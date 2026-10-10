"""Small CPU forward/backward checks: python -m examples.self_check."""

import torch
from torch.nn import functional as F

from model import HBCL, DifferentiableHierarchy, RHIP
from utils import make_contiguous_assignment


def check_gradients(model, names):
    parameters = dict(model.named_parameters())
    for name, parameter in parameters.items():
        if parameter.grad is not None:
            assert torch.isfinite(parameter.grad).all(), f"Nonfinite gradient: {name}"
    for name in names:
        gradient = parameters[name].grad
        assert gradient is not None and gradient.abs().sum() > 0, f"Missing gradient: {name}"


def main():
    torch.manual_seed(15)
    torch.set_num_threads(1)
    batch, nodes, steps, hidden, regions = 2, 8, 4, 6, 2
    inputs = torch.randn(batch, nodes, steps, 1)
    target = torch.randn_like(inputs)
    assignment = make_contiguous_assignment(nodes, regions)

    causal = HBCL(1, hidden, nodes, regions)
    output = causal(inputs, assignment, structured=True)
    assert output.predictions.shape == inputs.shape
    assert output.raw_graph.shape == (batch, steps, nodes, nodes)
    assert torch.isfinite(output.predictions).all()
    assert ((output.raw_graph >= 0) & (output.raw_graph <= 1)).all()
    torch.testing.assert_close(output.message_graph.sum(-1), torch.ones(batch, steps, nodes))
    loss = F.mse_loss(output.predictions, target) + 0.01 * output.raw_graph.square().mean()
    loss.backward()
    check_gradients(causal, ["NR.gcn_h.mlp.weight", "CR.gate.0.weight", "F0"])
    print("PASS HBCL: graph, prediction and backward")

    causal.zero_grad(set_to_none=True)
    hierarchy = DifferentiableHierarchy(nodes, regions, 2 * assignment + 0.01 * torch.randn_like(assignment))
    soft_assignment = hierarchy(temperature=0.8)
    assert soft_assignment.shape == (nodes, regions)
    torch.testing.assert_close(soft_assignment.sum(-1), torch.ones(nodes))
    output = causal(inputs, soft_assignment, structured=True)
    loss = F.mse_loss(output.predictions, target) + 0.01 * output.raw_graph.square().mean()
    loss.backward()
    check_gradients(hierarchy, ["assignment.logits"])
    check_gradients(causal, ["NR.gcn_h.mlp.weight", "CR.gate.0.weight"])
    print("PASS differentiable hierarchy: HBCL loss reaches assignment logits")

    for cached in (True, False):
        inverse = RHIP(assignment=assignment, input_dim=1, node_hidden_dim=hidden,
                       hierarchy_hidden_dim=4, residual_rank=3, projection_mode="strict")
        sequence = torch.randn(batch, steps, nodes, hidden) if cached else inputs.clone()
        sequence.requires_grad_()
        output = inverse({"node_states" if cached else "node_inputs": sequence}, feedback=True)
        assert output.predictions.shape == (batch, steps, nodes)
        assert output.inverse_graph_raw.shape == (batch, steps, nodes, nodes)
        for value in (output.predictions, output.hierarchy_flow, output.residual_graph, output.inverse_graph_raw):
            assert torch.isfinite(value).all()
        assert ((output.inverse_graph_raw >= 0) & (output.inverse_graph_raw <= 1)).all()
        torch.testing.assert_close(output.inverse_graph_message.sum(-1), torch.ones(batch, steps, nodes))
        loss = F.mse_loss(output.predictions, target[..., 0].transpose(1, 2))
        loss = loss + F.mse_loss(output.inverse_graph_raw, torch.rand_like(output.inverse_graph_raw))
        loss.backward()
        names = ["hierarchy_encoder.input_projection.weight", "hierarchy_head.query.weight", "residual.query.weight"]
        if not cached:
            names += ["node_recurrent.gcn_h.mlp.weight", "feedback_gate_raw"]
        check_gradients(inverse, names)
        assert sequence.grad is not None and torch.isfinite(sequence.grad).all()
        assert sequence.grad.abs().sum() > 0
        print(f"PASS RHIP {'cached' if cached else 'joint feedback'}: forward and backward")

    print("All core checks passed (CPU; no data files or training outputs required).")


if __name__ == "__main__":
    main()
