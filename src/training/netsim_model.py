"""NetSim model and bounded-residual ablation."""

import math
import torch
from model import HBCL


class NetSimHBCL(HBCL):

    def __init__(self, k, residual=False, rank=8, scale=0.2, hidden=16, residual_cap=None):
        super().__init__(1, hidden, 50, k, 0.2, True, False)
        self.residual = residual
        self.residual_cap = residual_cap
        if residual:
            self.rq = torch.nn.Linear(hidden, rank, bias=False)
            self.rk = torch.nn.Linear(hidden, rank, bias=False)
            self.rgate = torch.nn.Parameter(torch.tensor(math.log(scale / (2 - scale))))
            self.rank = rank

    def forward(self, x, S):
        B, N, T, _ = x.shape
        H = self.H0.expand(B, -1, -1)
        F = self.F0.expand(B, -1, -1)
        Q = S @ torch.linalg.pinv(S)
        preds = []
        raws = []
        msgs = []
        rs = []
        bases = []
        for t in range(T):
            base = S @ F @ S.T
            if self.residual:
                r = self.rq(H) @ self.rk(H).transpose(-1, -2) / math.sqrt(self.rank)
                r = r - Q @ r @ Q
                r = 2 * torch.sigmoid(self.rgate) * r
                if self.residual_cap is not None:
                    ceiling = float(self.residual_cap) * base.detach().norm(dim=(-2, -1), keepdim=True).clamp_min(
                        1e-06
                    )
                    r = r * (ceiling / r.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-12)).clamp_max(1.0)
            else:
                r = torch.zeros_like(base)
            prob = torch.sigmoid(base + r)
            msg = prob / (prob.sum(-1, keepdim=True) + 1e-06)
            H = self.NR(x[:, :, t, :], H, msg)
            preds.append(self.predict_from_H(H))
            if t < T - 1:
                F = self.CR(H, S, F)
            raws.append(prob)
            msgs.append(msg)
            rs.append(r)
            bases.append(base)
        return (
            torch.stack(preds, 2),
            torch.stack(raws, -1),
            torch.stack(msgs, -1),
            torch.stack(rs, -1),
            torch.stack(bases, -1),
        )
