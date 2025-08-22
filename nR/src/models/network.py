from torch import nn
import torch

class MLP(nn.Module):
    """Shared network used both as Q-network (DQN) and policy scorer (GA).
    - Input dimension depends on n_links and flags (include_lengths, include_dxdy)
    - Output dimension = |action_codebook| (discrete action indices)
    """
    def __init__(self, in_dim: int, out_dim: int, hidden=(256,256)):
        super().__init__()
        layers = []
        last = in_dim
        for h in hidden:
            layers += [nn.Linear(last, h), nn.ReLU()]
            last = h
        layers += [nn.Linear(last, out_dim)]
        self.net = nn.Sequential(*layers)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

# GA helpers to pack/unpack parameters
@torch.no_grad()
def parameters_to_vector(model: nn.Module) -> torch.Tensor:
    return torch.cat([p.view(-1) for p in model.parameters()])

@torch.no_grad()
def vector_to_parameters(vec: torch.Tensor, model: nn.Module):
    offset = 0
    for p in model.parameters():
        numel = p.numel()
        p.copy_(vec[offset:offset+numel].view_as(p))
        offset += numel