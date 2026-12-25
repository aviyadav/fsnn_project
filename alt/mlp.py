import torch
import torch.nn as nn


class CompactMLP(nn.Module):

    def __init__(
        self,
        in_dim: int = 784,
        hidden_dim: int = 32,
        out_dim: int = 10,
        num_hidden_layers: int = 2,
        dropout: float = 0.0,
    ):
        super().__init__()
        layers = []
        curr_dim = in_dim

        for _ in range(num_hidden_layers):
            lin = nn.Linear(curr_dim, hidden_dim)
            nn.init.xavier_uniform_(lin.weight)
            nn.init.zeros_(lin.bias)
            layers.append(lin)
            layers.append(nn.LayerNorm(hidden_dim))
            layers.append(nn.Tanh())
            if dropout > 0.0:
                layers.append(nn.Dropout(dropout))
            curr_dim = hidden_dim

        head = nn.Linear(curr_dim, out_dim)
        nn.init.xavier_uniform_(head.weight)
        nn.init.zeros_(head.bias)
        layers.append(head)

        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
