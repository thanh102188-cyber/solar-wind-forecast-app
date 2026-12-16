"""PI-BHTF model architecture reproduced from the training notebook."""

from collections.abc import Mapping, Sequence

import torch
from torch import nn


class PIBHTFNet(nn.Module):
    """Physics-informed branch and temporal fusion network.

    This implementation intentionally mirrors the training notebook, including
    layer names, dimensions, activations, dropout, and forward computation.
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        branches: Mapping[str, Sequence[int]],
        hidden: int = 96,
        dropout: float = 0.10,
    ) -> None:
        super().__init__()
        self.branches = {
            key: torch.tensor(value, dtype=torch.long)
            for key, value in branches.items()
        }

        def branch(size: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Linear(max(size, 1), hidden),
                nn.LayerNorm(hidden),
                nn.SiLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden, hidden),
                nn.SiLU(),
            )

        self.solar = branch(len(branches["solar"]))
        self.wind = branch(len(branches["wind"]))
        self.time = branch(len(branches["time"]))
        self.cross = branch(len(branches["cross"]))
        self.gate = nn.Sequential(
            nn.Linear(hidden * 4, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden * 2),
            nn.Sigmoid(),
        )
        self.fusion = nn.Sequential(
            nn.Linear(hidden * 6, hidden * 3),
            nn.LayerNorm(hidden * 3),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden * 3, hidden * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.mean_head = nn.Linear(hidden * 2, output_dim)
        self.logvar_head = nn.Linear(hidden * 2, output_dim)

    def select(self, x: torch.Tensor, name: str) -> torch.Tensor:
        """Select a branch's feature columns on the input tensor's device."""

        indices = self.branches[name].to(x.device)
        if len(indices):
            return x.index_select(1, indices)
        return torch.zeros((x.shape[0], 1), device=x.device)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        solar = self.solar(self.select(x, "solar"))
        wind = self.wind(self.select(x, "wind"))
        temporal = self.time(self.select(x, "time"))
        cross = self.cross(self.select(x, "cross"))
        base = torch.cat([solar, wind, temporal, cross], 1)
        gate = self.gate(base)
        solar_wind = torch.cat([solar, wind], 1) * gate
        fused = self.fusion(torch.cat([base, solar_wind], 1))
        mean = 1.5 * torch.sigmoid(self.mean_head(fused))
        logvar = torch.clamp(self.logvar_head(fused), -7, 2.5)
        return mean, logvar
