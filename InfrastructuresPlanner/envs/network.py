"""Policy networks for the pre-trained InfraPlanner agents (requires PyTorch)."""
import torch
import torch.nn as nn


class _BasePolicyNet(nn.Module):
    def __init__(self, action_size, input_size=6):
        super().__init__()
        self.action_size = action_size
        self.input_size = input_size
        self.fc1 = nn.Linear(self.input_size, 64)
        self.relu = nn.ReLU()
        self.fc_value = nn.Linear(64, 128)
        self.fc_adv = nn.Linear(64, 128)
        self.value = nn.Linear(128, 1)
        self.adv = nn.Linear(128, self.action_size)

    def _prepare(self, x):
        device = next(self.parameters()).device
        # copy so the caller's tensor/array is never modified in place
        x = torch.as_tensor(x, dtype=torch.float32, device=device).clone()
        if x.dim() == 1:
            x = x.unsqueeze(0)
        x[:, 0] = x[:, 0] / 100
        return x


class policy_net(_BasePolicyNet):
    def forward(self, x):
        y = self.relu(self.fc1(self._prepare(x)))
        return self.adv(self.relu(self.fc_adv(y)))


class dueling_policy_net(_BasePolicyNet):
    def forward(self, x):
        y = self.relu(self.fc1(self._prepare(x)))
        value = self.value(self.relu(self.fc_value(y)))
        adv = self.adv(self.relu(self.fc_adv(y)))
        return adv + value - torch.mean(adv, dim=1, keepdim=True)
