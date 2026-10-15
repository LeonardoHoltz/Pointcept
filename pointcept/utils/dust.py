"""
DUST: forward-only training with SGD (https://github.com/qlabs-eng/dust)

Port of DUST's direct-draw estimator to Pointcept segmentors. No backward pass is used:
  1. A clean forward caches the input of every trainable nn.Linear and the per-point losses.
  2. Each draw jitters every Linear output, y +/- sigma * a with a ~ N(0, I), and credits each point's
     jitter with the loss change at that point. The reward-weighted noise, averaged over draws, is the
     estimated error (dL/dy) at the layer's output.
  3. The outer product of that error with the cached input is the weight gradient, as in backprop.
  4. Every other trainable parameter (sparse convs, norms, scalars) uses two-sided weight-space ES,
     as DUST does for its residual scalars.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist


class DUST(torch.optim.SGD):
    """SGD whose gradients come from `estimate(input_dict)` instead of `loss.backward()`."""

    def __init__(
        self,
        params,
        model,
        lr=0.2,
        momentum=0.95,
        weight_decay=0.0,
        nesterov=False,
        draws=16,
        sigma=0.2,
        es_draws=4,
        es_sigma=1e-3,
        es_scale=1e-3,
        ignore_index=-1,
        seed=42,
    ):
        super().__init__(
            params, lr=lr, momentum=momentum, weight_decay=weight_decay, nesterov=nesterov
        )
        self.model = model.module if hasattr(model, "module") else model  # unwrap DDP
        self.draws, self.sigma = draws, sigma
        self.es_draws, self.es_sigma, self.es_scale = es_draws, es_sigma, es_scale
        self.ignore_index = ignore_index
        self.device = next(self.model.parameters()).device
        rank = dist.get_rank() if dist.is_initialized() else 0
        self.generator = torch.Generator(self.device).manual_seed(seed + 7777 * rank)
        self.sites = {
            n: m
            for n, m in self.model.named_modules()
            if isinstance(m, nn.Linear) and m.weight.requires_grad
        }
        site_params = {id(p) for m in self.sites.values() for p in m.parameters()}
        self.es_params = [
            p
            for p in self.model.parameters()
            if p.requires_grad and id(p) not in site_params
        ]
        self.inputs, self.widths, self.jitter = {}, {}, {}
        self.capturing = False

    def noise(self, *shape):
        return torch.randn(*shape, device=self.device, generator=self.generator)

    def output_hook(self, name):
        def hook(module, args, output):
            if self.capturing:
                self.inputs[name] = args[0].reshape(-1, args[0].shape[-1]).float()
                self.widths[name] = output.shape[-1]
            if name in self.jitter:
                return output + self.jitter[name].view_as(output).to(output.dtype)

        return hook

    def losses(self, input_dict):
        """Per-point CE of one forward; every forward replays the same dropout / drop-path masks."""
        criteria = self.model.criteria
        self.model.criteria = lambda pred, target: F.cross_entropy(
            pred.float(), target, ignore_index=self.ignore_index, reduction="none"
        )
        try:
            with torch.random.fork_rng(devices=[self.device]):
                torch.manual_seed(self.forward_seed)
                # shallow copy: some segmentors write into input_dict (e.g. PPT "condition")
                return self.model(dict(input_dict))["loss"]
        finally:
            self.model.criteria = criteria

    def site_errors(self, input_dict, clean_loss):
        """Two-sided direct draws on every Linear output at once.

        Sites whose rows line up with the loss points (full-resolution layers) get per-point credit, as
        DUST's per-token credit. shortcut: downsampled sites can't be mapped back to points generically,
        so they are credited with the batch's summed loss change (unbiased but noisier); upgrade by
        mapping rows through the model's pooling indices if those layers train too slowly.
        """
        points = clean_loss.shape[0]
        errors = {
            s: torch.zeros(x.shape[0], self.widths[s], device=self.device)
            for s, x in self.inputs.items()
        }
        for _ in range(self.draws):
            noise = {s: self.noise(*e.shape) for s, e in errors.items()}
            delta = []
            for sign in (1, -1):
                self.jitter = {s: sign * self.sigma * a for s, a in noise.items()}
                try:
                    delta.append(self.losses(input_dict))
                finally:
                    self.jitter = {}
            reward = (delta[0] - delta[1]) / (2 * self.sigma)
            total = reward.sum()
            for s, a in noise.items():
                credit = reward[:, None] if a.shape[0] == points else total
                errors[s] += credit * a
        return {s: e / self.draws for s, e in errors.items()}

    def es_gradients(self, input_dict):
        """Two-sided weight-space ES (SPSA) on the summed loss for parameters without a Linear site."""
        grads = [torch.zeros_like(p, dtype=torch.float32) for p in self.es_params]
        if not self.es_params or self.es_draws == 0:
            return grads
        clean = [p.detach().clone() for p in self.es_params]
        try:
            for _ in range(self.es_draws):
                directions = [self.noise(*p.shape) for p in self.es_params]
                losses = []
                for sign in (1, -1):
                    for p, c, z in zip(self.es_params, clean, directions):
                        p.copy_(c + sign * self.es_sigma * z.to(p.dtype))
                    losses.append(self.losses(input_dict).sum())
                difference = (losses[0] - losses[1]) / (2 * self.es_sigma)
                for g, z in zip(grads, directions):
                    g += difference * z / self.es_draws
        finally:
            for p, c in zip(self.es_params, clean):
                p.copy_(c)
        # SPSA estimates have norm ~sqrt(dim / draws) times the true gradient; shrink them toward the site lr.
        return [g * self.es_scale for g in grads]

    @torch.no_grad()
    def estimate(self, input_dict, scale=1.0):
        """Accumulate the estimated gradient of the mean loss (times `scale`) into .grad; return the clean loss."""
        self.forward_seed = int(torch.randint(2**31 - 1, (1,)))
        hooks = [m.register_forward_hook(self.output_hook(n)) for n, m in self.sites.items()]
        try:
            self.capturing = True
            try:
                clean_loss = self.losses(input_dict)
            finally:
                self.capturing = False
            # the clean pass already updated the BatchNorm running stats once; draws must not
            buffers = [b.clone() for b in self.model.buffers()]
            errors = self.site_errors(input_dict, clean_loss)
            gradients = {}
            for s, error in errors.items():
                module = self.sites[s]
                gradients[module.weight] = error.T @ self.inputs[s]
                if module.bias is not None and module.bias.requires_grad:
                    gradients[module.bias] = error.sum(0)
            gradients.update(zip(self.es_params, self.es_gradients(input_dict)))
            for b, saved in zip(self.model.buffers(), buffers):
                b.copy_(saved)
        finally:
            for h in hooks:
                h.remove()
            self.inputs, self.widths = {}, {}

        valid = (input_dict["segment"] != self.ignore_index).sum().clamp(min=1)
        for p, g in gradients.items():
            g = g.view_as(p) * (scale / valid)
            if dist.is_initialized():
                dist.all_reduce(g)
                g /= dist.get_world_size()
            if not torch.isfinite(g).all():
                raise FloatingPointError("Non-finite DUST gradient estimate")
            p.grad = g.to(p.dtype) if p.grad is None else p.grad + g.to(p.dtype)
        return clean_loss.sum() / valid
