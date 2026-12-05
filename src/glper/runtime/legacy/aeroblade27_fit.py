"""Global and local head architectures."""
import importlib
import torch
from torch import nn
from aeroblade16_fit import ErrorStatsMLP

CORE = importlib.import_module('05_aeroblade_local_pooling')
METHODS = ('SYNC_SINGLE', 'DOUBLE_LOCAL')
DOUBLE_LOCAL_METHODS = ('DOUBLE_LOCAL',)


class LocalReadout(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.encoder = nn.Sequential(nn.Conv2d(channels, 8, 3, stride=2, padding=1), nn.ReLU(),
                                     nn.Conv2d(8, 16, 3, stride=2, padding=1), nn.ReLU(),
                                     nn.AdaptiveAvgPool2d((2, 2)), nn.Flatten())
        self.classifier = nn.Linear(64 + channels, 1)

    def forward(self, patches):
        batch, blocks, channels = patches.shape[:3]
        encoded = self.encoder(patches.reshape(batch * blocks, channels, 32, 32))
        encoded = encoded.reshape(batch, blocks, 64)
        means = patches.mean(dim=(-2, -1))
        local = torch.cat((encoded, means), dim=-1).mean(dim=1)
        return self.classifier(local).squeeze(-1)


class StatsCorrection(nn.Module):
    def __init__(self, features):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(features, 29), nn.ReLU(),
                                 nn.Linear(29, 33), nn.ReLU(), nn.Linear(33, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, value):
        return self.net(value).squeeze(-1)


class Readout(nn.Module):
    def __init__(self, method, global_head, correction):
        super().__init__()
        self.method = method
        self.global_head = global_head
        self.correction = correction

    def forward(self, s1, p1=None, s2=None, p2=None):
        value = self.global_head(s1)
        if self.method == 'SYNC_STATS_ONLY':
            return value + self.correction(s1)
        if self.method == 'DOUBLE_GLOBAL':
            return value + self.correction(torch.cat((s1, s2), dim=1))
        patches = torch.cat((p1, p2), dim=2) if self.method in DOUBLE_LOCAL_METHODS else p1
        return value + self.correction(patches)


def make_model(method, seed):
    if method not in METHODS:
        raise ValueError('Unknown round27 readout: ' + method)
    torch.manual_seed(seed)
    global_head = ErrorStatsMLP(9)
    if method in ('SYNC_STATS_ONLY', 'DOUBLE_GLOBAL'):
        torch.manual_seed(seed)
        correction = StatsCorrection(9 if method == 'SYNC_STATS_ONLY' else 18)
    else:
        _, shared = CORE.initial_states(seed)
        channels = 2 if method in DOUBLE_LOCAL_METHODS else 1
        correction = LocalReadout(channels)
        state = correction.state_dict()
        for key in state:
            if key.startswith('encoder.'):
                value = shared[key]
                if key == 'encoder.0.weight' and channels == 2:
                    value = value.repeat(1, 2, 1, 1) / 2
                state[key] = value.clone()
        correction.load_state_dict(state)
        nn.init.zeros_(correction.classifier.weight)
        nn.init.zeros_(correction.classifier.bias)
    return Readout(method, global_head, correction)
