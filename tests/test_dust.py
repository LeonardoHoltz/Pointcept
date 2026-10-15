"""DUST self-check: forward-only estimates agree with autograd, and a short run lowers the loss."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from pointcept.utils.dust import DUST


class Toy(nn.Module):
    """Full-res Linear, a 4x-downsampled Linear, LayerNorm (ES path), dropout, head."""

    def __init__(self):
        super().__init__()
        self.a, self.b, self.head = nn.Linear(6, 32), nn.Linear(32, 32), nn.Linear(64, 5)
        self.ln, self.drop = nn.LayerNorm(64), nn.Dropout(0.2)
        self.criteria = lambda p, t: F.cross_entropy(p, t, ignore_index=-1)

    def forward(self, d):
        x = torch.relu(self.drop(self.a(d["feat"])))
        y = torch.relu(self.b(x.view(-1, 4, 32).mean(1))).repeat_interleave(4, 0)
        return dict(loss=self.criteria(self.head(self.ln(torch.cat([x, y], 1))), d["segment"]))


def setup():
    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    segment = torch.randint(0, 5, (512,), device=device)
    segment[:20] = -1
    return Toy().to(device).train(), dict(feat=torch.randn(512, 6, device=device), segment=segment)


def test_matches_autograd():
    model, d = setup()
    opt = DUST(model.parameters(), model, lr=0.1, draws=512, sigma=0.05, es_draws=256, es_scale=1.0)
    opt.zero_grad()
    clean = opt.estimate(d)
    estimate = {n: p.grad.clone() for n, p in model.named_parameters()}
    torch.manual_seed(opt.forward_seed)  # replay DUST's dropout mask
    opt.zero_grad()
    loss = model(dict(d))["loss"]
    loss.backward()
    assert abs(loss.item() - clean.item()) < 1e-4
    for n, p in model.named_parameters():
        cos = F.cosine_similarity(estimate[n].flatten(), p.grad.flatten(), 0).item()
        assert cos > (0.5 if n.startswith(("a.", "head.")) else 0.1), (n, cos)


def test_training_lowers_loss():
    model, d = setup()
    opt = DUST(model.parameters(), model, lr=0.1, momentum=0.9, draws=16, sigma=0.1, es_draws=2)
    losses = []
    for _ in range(60):
        opt.zero_grad()
        losses.append(opt.estimate(d).item())
        opt.step()
    assert losses[-1] < 0.95 * losses[0], (losses[0], losses[-1])


if __name__ == "__main__":
    test_matches_autograd()
    test_training_lowers_loss()
    print("OK")
