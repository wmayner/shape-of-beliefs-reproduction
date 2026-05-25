# Verbatim copy of the kernel-interp logic from their figure_linear_field_probe.ipynb
from pathlib import Path
import re
import torch
import torch.nn.functional as F

def parse_mean(name):
    for pat in (r'mu[_=]?(\d+)', r'm(\d+)'):
        m = re.search(pat, name)
        if m: return float(m.group(1))
    return float(re.findall(r'\d+', name)[0])

@torch.no_grad()
def normalize_rows(W, eps=1e-12):
    return W / W.norm(dim=1, keepdim=True).clamp_min(eps)

@torch.no_grad()
def interpolate_kernel_gram(W, mu_vals, mu_star, lam=1e-3, eps=1e-12):
    Wn = normalize_rows(W, eps=eps)
    j = int(torch.searchsorted(mu_vals, torch.tensor(mu_star, device=mu_vals.device)).item())
    if j <= 0 or j >= mu_vals.numel():
        raise ValueError('not bracketed')
    i = j - 1
    mu_i, mu_j = float(mu_vals[i].item()), float(mu_vals[j].item())
    t = 0.0 if mu_j == mu_i else float((mu_star - mu_i) / (mu_j - mu_i))
    t = max(0.0, min(1.0, t))
    G = Wn @ Wn.T
    k_star = (1.0 - t) * G[i, :] + t * G[j, :]
    A = G + lam * torch.eye(G.size(0), device=G.device, dtype=G.dtype)
    alpha = torch.linalg.solve(A, k_star.to(dtype=A.dtype))
    w_hat = alpha @ Wn
    return w_hat / w_hat.norm().clamp_min(eps)

_HERE = Path(__file__).resolve().parent
probe = torch.load(_HERE / 'linear_probe_layer15.pt', map_location='cpu', weights_only=False)
w = probe['probe_state_dict']['weight'].to(torch.float32)
labels = probe['train_datasets']

mu_vals_full = torch.tensor([parse_mean(name) for name in labels], dtype=w.dtype)
mu_vals_full, sort_idx = torch.sort(mu_vals_full)
W_full = w[sort_idx]
Wn_full = normalize_rows(W_full)

mu_targets = [350.0, 450.0, 550.0, 650.0]
cos_sims = []
for mu_star in mu_targets:
    idx_true = (mu_vals_full == mu_star).nonzero(as_tuple=True)[0]
    w_true = Wn_full[idx_true[0]]
    mask = mu_vals_full != mu_star
    mu_interp = mu_vals_full[mask]
    W_interp = W_full[mask]
    w_hat = interpolate_kernel_gram(W_interp, mu_interp, mu_star, lam=1e-3, eps=1e-12)
    cos = F.cosine_similarity(w_true, w_hat, dim=0).item()
    cos_sims.append(cos)

print('=== Fig 3C kernel-interp cos (using their pipeline, their probe) ===')
print(f"{'μ_t':<6}{'cos':<10}{'paper':<10}")
paper = [0.78, 0.55, 0.62, 0.85]
for m, c, p in zip(mu_targets, cos_sims, paper):
    print(f'{int(m):<6}{c:<10.3f}{p:<10.2f}')
