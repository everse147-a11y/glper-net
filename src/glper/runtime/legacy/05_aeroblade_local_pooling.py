"""Initialization used by the archived head constructor."""
import copy
import torch
from torch import nn


class PatchModel(nn.Module):
    def __init__(self, method):
        super().__init__()
        self.method = method
        self.encoder = nn.Sequential(nn.Conv2d(1, 8, 3, stride=2, padding=1), nn.ReLU(),
                                     nn.Conv2d(8, 16, 3, stride=2, padding=1), nn.ReLU(),
                                     nn.AdaptiveAvgPool2d((2, 2)), nn.Flatten())
        self.classifier = nn.Linear(65, 1)
        if method != "MAP_MEAN":
            self.v = nn.Linear(66, 32)
            self.u = nn.Linear(66, 32)
            self.w = nn.Linear(32, 1, bias=False)

    def forward(self, patches, q):
        batch, blocks = patches.shape[:2]
        local = patches.reshape(batch * blocks, 1, 32, 32)
        h = self.encoder(local).reshape(batch, blocks, 64)
        # 保留每块绝对误差水平；仅采用训练区统一标准化。
        h = torch.cat((h, patches.mean(dim=(2, 3, 4)).unsqueeze(-1)), dim=-1)
        if self.method == "MAP_MEAN":
            pooled = h.mean(dim=1)
        else:
            if self.method == "MAP_ATTENTION":
                q = torch.zeros_like(q)
            key = torch.cat((h, q.unsqueeze(-1)), dim=-1)
            weights = self.w(torch.tanh(self.v(key)) * torch.sigmoid(self.u(key))).softmax(dim=1)
            pooled = (weights * h).sum(dim=1)
        return self.classifier(pooled).squeeze(-1)


class ScalarModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(1, 16), nn.ReLU(), nn.Linear(16, 16), nn.ReLU(), nn.Linear(16, 1))

    def forward(self, scalar):
        return self.net(scalar).squeeze(-1)


def initial_states(seed):
    torch.manual_seed(seed)
    scalar = ScalarModel()
    shared = PatchModel("COMPLEXITY_ATTENTION")
    return copy.deepcopy(scalar.state_dict()), copy.deepcopy(shared.state_dict())
