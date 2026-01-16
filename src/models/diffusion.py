import torch
import torch.nn as nn
import torch.nn.functional as F

class TimeEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        # map a scalar time (0..1) -> embedding dim
        self.lin = nn.Linear(1, dim)

    def forward(self, t):
        # t: (batch,) float in [0,1] or (batch,1)
        if t.dim() == 1:
            t = t.unsqueeze(1)
        return F.relu(self.lin(t))

class DenoiserMLP(nn.Module):
    def __init__(self, emb_dim):
        super().__init__()
        # input will be concat of noisy_emb (d) and t_emb (d) => 2*d
        self.net = nn.Sequential(
            nn.Linear(emb_dim * 2, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, emb_dim)
        )

    def forward(self, noisy_emb, t_emb):
        # noisy_emb: (B, d), t_emb: (B, d)
        x = torch.cat([noisy_emb, t_emb], dim=1)
        return self.net(x)  # predict noise

class HiddenSpaceDiffusion:
    def __init__(self, emb_dim, T=20, beta_start=1e-4, beta_end=0.02, device='cpu'):
        self.emb_dim = emb_dim
        self.T = int(T)
        self.device = device
        betas = torch.linspace(beta_start, beta_end, self.T, device=device)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        self.betas = betas
        self.alphas = alphas
        self.alphas_cumprod = alphas_cumprod
        # model + time embed (these are nn.Modules, keep them on device)
        self.model = DenoiserMLP(emb_dim).to(device)
        self.t_embed = TimeEmbedding(emb_dim).to(device)

    def q_sample(self, x0, t, noise=None):
        """
        x0: (B,d)
        t: int tensor (B,) in [0,T-1]
        noise: optional (B,d)
        return x_t, noise_used
        """
        if noise is None:
            noise = torch.randn_like(x0, device=self.device)
        a_cum = self.alphas_cumprod[t].unsqueeze(1)  # (B,1)
        x_t = torch.sqrt(a_cum) * x0 + torch.sqrt(1.0 - a_cum) * noise
        return x_t, noise

    def p_losses(self, x0, t):
        """
        standard DDPM noise prediction loss: predict noise eps
        x0: (B,d) on same device as self
        t: (B,) long
        """
        device = self.device
        x0 = x0.to(device)
        t = t.to(device)
        noise = torch.randn_like(x0, device=device)
        x_t, noise = self.q_sample(x0, t, noise)
        t_norm = t.float() / float(self.T)
        t_emb = self.t_embed(t_norm)
        pred_noise = self.model(x_t, t_emb)
        return torch.nn.functional.mse_loss(pred_noise, noise)

    @torch.no_grad()
    def denoise(self, x_T):
        """
        reverse sampling from noise-like x_T to x_0 estimate (deterministic-ish)
        x_T: (N,d) tensor on device
        returns x_0 estimate
        """
        x = x_T.to(self.device)
        for time in reversed(range(self.T)):
            t_tensor = torch.full((x.size(0),), time, device=self.device, dtype=torch.long)
            t_norm = t_tensor.float() / float(self.T)
            t_emb = self.t_embed(t_norm)
            pred_noise = self.model(x, t_emb)
            beta_t = self.betas[time]
            alpha_t = self.alphas[time]
            alpha_cum = self.alphas_cumprod[time]

            # reverse step (DDPM-style)
            coef1 = 1.0 / torch.sqrt(alpha_t)
            coef2 = (beta_t / torch.sqrt(1.0 - alpha_cum))
            x = coef1 * (x - coef2 * pred_noise)

            if time > 0:
                # add small noise for stochasticity (can be turned off if desired)
                z = torch.randn_like(x, device=self.device)
                sigma = torch.sqrt(beta_t)
                x = x + sigma * z
        return x
