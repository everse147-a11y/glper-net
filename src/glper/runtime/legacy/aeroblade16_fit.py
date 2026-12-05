"""Global statistics readout."""
from torch import nn


class ErrorStatsMLP(nn.Module):
    def __init__(self, features=9):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(features, 64), nn.ReLU(),
                                 nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)
