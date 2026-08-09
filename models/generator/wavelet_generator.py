"""
小波域条件生成器 (论文 7, 公式 44, 45, 47, 48, 49, 50, 51)
=========================================================

数学修复 v2 (经用户审查, 2026-07-22)
-----------------------------------

[VAE 修复]
  - 移除 decoder 中重复的 noise 输入
        decoder_in = [z, id_emb, rx_emb]            (无显式 noise)
  - 显式分离 recon_loss 和 KL_loss (标准 ELBO)
        L_vae = L_recon + beta_kl * L_KL
        L_recon = F.smooth_l1_loss(recon, real_variant)
        L_KL    = -0.5 * mean(1 + logvar - mu^2 - exp(logvar))
  - 训练 / 推理潜变量定义统一
        训练:  z = mu + sigma * eps,   eps ~ N(0,I)
        推理:  z ~ N(0, I)             (前向时直接 sample)
  - 推理分支不再误用训练时的 encoder 输出; sample() 单独实现

[DDPM 修复 (Ho et al. 2020 完整数学)]
  - 正确分离单步 α_t = 1-β_t 与累计 ᾱ_t = Π_{s≤t} α_s
        self.betas                       (T,)
        self.alphas                      (T,)
        self.alphas_cumprod              (T,)
        self.alphas_cumprod_prev         (T,)  shifted: [1, ᾱ_0, ᾱ_1, ..., ᾱ_{T-2}]
  - 前向加噪 (公式 47 输入)
        c_t = sqrt(ᾱ_t) * c_0 + sqrt(1 - ᾱ_t) * eps        q_sample()
  - 训练损失 (公式 48)
        L_diff = || eps - eps_eta(c_t, t, id, rx) ||²        p_loss()
  - 反向采样使用 posterior variance (不是 sqrt(beta))
        β̃_t = β_t * (1 - ᾱ_{t-1}) / (1 - ᾱ_t)               posterior_variance
  - 反向均值用 (x_0 预测 + x_t 预测) 形式 (标准 DDPM)
        μ̃_t = coef1 * x_0_pred + coef2 * x_t
        coef1 = sqrt(ᾱ_{t-1}) * β_t / (1 - ᾱ_t)
        coef2 = sqrt(α_t)  * (1 - ᾱ_{t-1}) / (1 - ᾱ_t)

[Composer 修复 (公式 45)]
  - nn.Module 化, register_buffer 保存 mask 与索引
  - 加入形状 / 索引合法性断言
  - 向量化 (无 python 循环)
  - 严格保留 stable 子带 (M_s ⊙ c_real), 替换 variant 子带 (M_v ⊙ ĉ_gen)
"""
from __future__ import annotations
from typing import Tuple, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# ==============================================================
#  论文 7.1 身份 / 接收机 嵌入
# ==============================================================
class IdEmbedding(nn.Module):
    """设备身份嵌入 z_id:  (B,)  →  (B, id_dim)"""

    def __init__(self, num_classes: int, id_dim: int):
        super().__init__()
        self.emb = nn.Embedding(num_classes, id_dim)

    def forward(self, y: torch.Tensor) -> torch.Tensor:
        return self.emb(y)


class RxEmbedding(nn.Module):
    """接收机条件 e_rx:  (B,)  →  (B, rx_dim)"""

    def __init__(self, num_receivers: int, rx_dim: int):
        super().__init__()
        self.emb = nn.Embedding(num_receivers, rx_dim)

    def forward(self, rx: torch.Tensor) -> torch.Tensor:
        return self.emb(rx)


# ==============================================================
#  修复版: ConditionalWaveletVAE
#  标准 ELBO 训练 + 推理用 z ~ N(0,I)
# ==============================================================
class ConditionalWaveletVAE(nn.Module):
    """G_η^vae:  公式 44 的 VAE 实现.

    数学
    ----
        p(z)            = N(0, I)
        q(z | c, y, r)  = N(mu(c, y, r),  diag(sigma²))
        p(c | z, y, r)  = decoder(z, y, r)

        decoder_in     = [z, id_emb, rx_emb]    (无 noise)
        decoder_out    = (B, |Bv|, subband_dim)  (variant 子带)

    训练损失 (ELBO)
        L_vae   = L_recon + beta_kl * L_KL
        L_recon = smooth_l1_loss(recon, real_variant)
        L_KL    = -0.5 * mean(1 + logvar - mu² - exp(logvar))

    推理
        z ~ N(0, I)
        recon = decoder(z, id_emb, rx_emb)
    """

    def __init__(self, id_dim: int = 64, rx_dim: int = 16,
                 noise_dim: int = 64, hidden_dim: int = 512,
                 n_variant: int = 6, subband_dim: int = 32):
        super().__init__()
        self.noise_dim = noise_dim
        self.n_variant = n_variant
        self.subband_dim = subband_dim
        self.id_dim = id_dim
        self.rx_dim = rx_dim
        flat_dim = n_variant * subband_dim
        cond_dim = id_dim + rx_dim
        # Encoder:  (真实 variant 子带 + 条件) -> 潜码 (z 维度 = noise_dim)
        self.encoder = nn.Sequential(
            nn.Linear(flat_dim + cond_dim, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU(),
        )
        self.fc_mu = nn.Linear(hidden_dim, noise_dim)
        self.fc_logvar = nn.Linear(hidden_dim, noise_dim)
        # Decoder:  z + 条件 -> variant 子带    (无显式 noise)
        self.decoder = nn.Sequential(
            nn.Linear(noise_dim + cond_dim, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, flat_dim),
        )

    def encode(self, real_variant: torch.Tensor,
               id_emb: torch.Tensor, rx_emb: torch.Tensor
               ) -> Tuple[torch.Tensor, torch.Tensor]:
        h = torch.cat([real_variant.flatten(1), id_emb, rx_emb], dim=-1)
        h = self.encoder(h)
        return self.fc_mu(h), self.fc_logvar(h)

    @staticmethod
    def reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + std * eps

    def decode(self, z: torch.Tensor,
               id_emb: torch.Tensor, rx_emb: torch.Tensor) -> torch.Tensor:
        h = torch.cat([z, id_emb, rx_emb], dim=-1)
        out = self.decoder(h)
        return out.view(-1, self.n_variant, self.subband_dim)

    def forward(self,
                id_emb: torch.Tensor, rx_emb: torch.Tensor,
                real_variant: Optional[torch.Tensor] = None,
                ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """前向.

        训练模式 (real_variant != None):
            返回 (recon, mu, logvar)
        推理模式 (real_variant == None):
            返回 (sample, None, None),  sample = decoder(z, ...),  z ~ N(0,I)

        行为由"是否提供 real_variant"决定, 不依赖 self.training,
        避免误传 None 时静默执行生成 (与 model.train()/eval() 解耦).
        """
        # 训练:  q(z | c, y, r) = N(mu, sigma),  z = mu + sigma * eps
        if real_variant is not None:
            mu, logvar = self.encode(real_variant, id_emb, rx_emb)
            z = self.reparameterize(mu, logvar)
            recon = self.decode(z, id_emb, rx_emb)
            return recon, mu, logvar
        # 推理:  z ~ N(0, I),  decode 出 variant 子带
        z = torch.randn(id_emb.size(0), self.noise_dim,
                        device=id_emb.device, dtype=id_emb.dtype)
        sample = self.decode(z, id_emb, rx_emb)
        return sample, None, None

    @torch.no_grad()
    def sample(self, id_emb: torch.Tensor,
               rx_emb: torch.Tensor) -> torch.Tensor:
        """显式独立推理方法,  严格对应论文 7.1 推理定义:  z ~ N(0, I).

        优点 (相对 forward(real_variant=None)):
          - @torch.no_grad() 装饰,  不构建计算图,  节省显存
          - 显式语义,  防止误传 None 静默进入生成分支
          - 接口对调用者更友好 (不返回 mu/logvar)
        """
        B = id_emb.size(0)
        assert B > 0, '生成 batch 的样本数不能为 0'
        z = torch.randn(B, self.noise_dim,
                        device=id_emb.device, dtype=id_emb.dtype)
        return self.decode(z, id_emb, rx_emb)

    # --------- 标准 ELBO 损失 (公式 44 训练目标) ---------
    @staticmethod
    def vae_loss(recon: torch.Tensor,
                 real_variant: torch.Tensor,
                 mu: torch.Tensor,
                 logvar: torch.Tensor,
                 beta_kl: float = 1.0,
                 ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """L_vae = L_recon + beta_kl * L_KL.

        Returns
        -------
        total, recon_loss, kl_loss
        """
        recon_loss = F.smooth_l1_loss(recon, real_variant)
        # 公式: -0.5 * sum(1 + logvar - mu^2 - exp(logvar))
        kl_loss = -0.5 * torch.mean(
            1.0 + logvar - mu.pow(2) - logvar.exp())
        total = recon_loss + beta_kl * kl_loss
        return total, recon_loss, kl_loss

    # --------- 论文 7.2 / 7.3 / 8.2 快捷损失接口 ---------
    @staticmethod
    def id_preserve_loss(gen_feat: torch.Tensor,
                          global_prototypes: torch.Tensor,
                          y: torch.Tensor) -> torch.Tensor:
        """L_id-gen = ||E_θ(ĉ_{i,t}) - p_i||²  (公式 49)

        Parameters
        ----------
        gen_feat          : (B, D)  生成样本的 identity embedding
        global_prototypes : (M, D)  全局设备原型 p_i
        y                 : (B,)    每条样本所属设备 id (用于索引 p_i)
        """
        target_p = global_prototypes[y]            # (B, D)
        # 假设两者已 L2-normalized, ||a-b||² 即 2-2cos 等价
        return torch.sum((gen_feat - target_p) ** 2, dim=1).mean()

    @staticmethod
    def gaussian_mmd_loss(x: torch.Tensor, y: torch.Tensor,
                          sigma_list: list = None,
                          ) -> torch.Tensor:
        """L_style 多尺度 RBF-MMD (公式 50)

        默认 sigma_list = [1, 5, 10] (对应 1/5/10 像素尺度)
        """
        if sigma_list is None:
            sigma_list = [1.0, 5.0, 10.0]
        # 防退化:  单样本 MMD 无定义,  返回 0
        if x.size(0) < 2 or y.size(0) < 2:
            return x.new_zeros(())
        Bx, By = x.size(0), y.size(0)
        x_flat = x.flatten(1)
        y_flat = y.flatten(1)
        xx = x_flat @ x_flat.T                    # (Bx, Bx)
        yy = y_flat @ y_flat.T                    # (By, By)
        xy = x_flat @ y_flat.T                    # (Bx, By)
        rx = xx.diag().unsqueeze(0).expand_as(xx) # (Bx, Bx)
        ry = yy.diag().unsqueeze(0).expand_as(yy)
        total = x.new_zeros(())
        for s in sigma_list:
            k_xx = torch.exp(-(rx.T + rx - 2 * xx) / (2 * s ** 2))
            k_yy = torch.exp(-(ry.T + ry - 2 * yy) / (2 * s ** 2))
            k_xy = torch.exp(-(rx.T + ry - 2 * xy) / (2 * s ** 2))
            total = total + (k_xx.sum() / (Bx * Bx)
                             + k_yy.sum() / (By * By)
                             - 2 * k_xy.sum() / (Bx * By))
        return total

    @staticmethod
    def ta_gen_loss(gen_feat: torch.Tensor,
                     dev: int,
                     mu_rx_dict: dict,
                     edges: dict,
                     receivers: list,
                     graph) -> torch.Tensor:
        """L_TA-gen (公式 51)  复用 TransitiveAuthGraph 的传递置信度.

        Parameters
        ----------
        gen_feat   : (D,)  单条生成样本的 identity embedding
        dev        : int   该样本所属设备
        mu_rx_dict : {(d, r): tensor}  (设备, 接收机) -> prototype
        edges      : {(d, s, t): tensor}  传递认证图的边权
        receivers  : [r1, r2, ...]  所有接收机列表
        graph      : TransitiveAuthGraph 实例
        """
        loss = gen_feat.new_zeros(())
        n_terms = 0
        for s in receivers:
            mu_s = mu_rx_dict.get((dev, s))
            if mu_s is None:
                continue
            for t in receivers:
                if t == s:
                    continue
                mu_t = mu_rx_dict.get((dev, t))
                if mu_t is None:
                    continue
                conf = graph.transitive_confidence(
                    edges, dev, s, t, receivers)
                if conf.item() == 0:
                    continue
                conf = conf.detach()                # 防止生成器降 conf
                dist_sq = torch.sum((gen_feat - mu_t) ** 2)
                loss = loss + conf * dist_sq
                n_terms += 1
        if n_terms == 0:
            return loss
        return loss / n_terms


# ==============================================================
#  修复版: ConditionalDiffusion (完整 DDPM, Ho et al. 2020)
# ==============================================================
def _extract(arr: torch.Tensor, t: torch.Tensor, shape) -> torch.Tensor:
    """arr: (T,)  t: (B,)  ->  (B, 1, 1, ...) broadcast 到 shape."""
    out = arr.to(device=t.device).gather(0, t)
    while out.dim() < len(shape):
        out = out.unsqueeze(-1)
    return out.expand(shape)


class ConditionalDiffusion(nn.Module):
    """G_η^dpm:  公式 47, 48 完整 DDPM 实现.

    训练 (公式 48):
        c_t   = sqrt(ᾱ_t) * c_0 + sqrt(1-ᾱ_t) * eps
        L     = || eps - eps_eta(c_t, t, id, rx) ||²

    推理:
        c_T ~ N(0,I)
        for t = T-1, ..., 0:
            μ̃_t, β̃_t = posterior(c_t, t, eps_eta)
            c_{t-1}  = μ̃_t + sqrt(β̃_t) * z,  z ~ N(0,I)
    """

    def __init__(self, id_dim: int = 64, rx_dim: int = 16,
                 n_variant: int = 6, subband_dim: int = 32,
                 hidden_dim: int = 512, n_timesteps: int = 200,
                 beta_start: float = 1e-4, beta_end: float = 2e-2):
        super().__init__()
        self.n_variant = n_variant
        self.subband_dim = subband_dim
        self.n_timesteps = n_timesteps
        flat_dim = n_variant * subband_dim

        # ----- DDPM 全部 buffer (Ho et al. 2020 公式) -----
        betas = torch.linspace(beta_start, beta_end, n_timesteps,
                                dtype=torch.float32)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        # alphas_cumprod_prev[t] = alphas_cumprod[t-1],  alphas_cumprod_prev[0] = 1
        alphas_cumprod_prev = torch.cat(
            [torch.ones(1, dtype=torch.float32), alphas_cumprod[:-1]], dim=0)
        # 后验方差 β̃_t = β_t * (1 - ᾱ_{t-1}) / (1 - ᾱ_t)
        # 标准 DDPM (Ho et al. 2020): t=0 时无 ᾱ_{t-1},  posterior_variance[0] = 0
        # 理由:  t=0 已是最终步,  不再需要继续采样 c_{-1},  方差为 0 即可.
        # 配套 sample() 中 if t > 0 才加噪声,  避免在 t=0 仍带 σ>0 的噪声.
        posterior_variance = betas * (1.0 - alphas_cumprod_prev) / (
            1.0 - alphas_cumprod)
        posterior_variance[0] = 0.0

        self.register_buffer('betas', betas)
        self.register_buffer('alphas', alphas)
        self.register_buffer('alphas_cumprod', alphas_cumprod)
        self.register_buffer('alphas_cumprod_prev', alphas_cumprod_prev)
        self.register_buffer('sqrt_alphas_cumprod',
                             torch.sqrt(alphas_cumprod))
        self.register_buffer('sqrt_one_minus_alphas_cumprod',
                             torch.sqrt(1.0 - alphas_cumprod))
        self.register_buffer('posterior_variance', posterior_variance)
        self.register_buffer('sqrt_posterior_variance',
                             torch.sqrt(posterior_variance))
        # 后验均值系数:  μ̃_t = coef1 * x_0 + coef2 * x_t
        # coef1 = sqrt(ᾱ_{t-1}) * β_t / (1 - ᾱ_t)
        # coef2 = sqrt(α_t)  * (1 - ᾱ_{t-1}) / (1 - ᾱ_t)
        post_mean_coef1 = (
            torch.sqrt(alphas_cumprod_prev) * betas / (1.0 - alphas_cumprod))
        post_mean_coef2 = (
            torch.sqrt(alphas) * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod))
        self.register_buffer('post_mean_coef1', post_mean_coef1)
        self.register_buffer('post_mean_coef2', post_mean_coef2)

        # ----- 噪声预测网络 ε_η(c_t, t, id, rx) -----
        # 时间步嵌入
        self.time_emb = nn.Sequential(
            nn.Embedding(n_timesteps, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        # 条件投影 (id + rx)
        self.cond_proj = nn.Sequential(
            nn.Linear(id_dim + rx_dim, hidden_dim), nn.SiLU(),
        )
        # 主体 MLP
        self.eps_net = nn.Sequential(
            nn.Linear(flat_dim + hidden_dim + hidden_dim, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, flat_dim),
        )

    # ----- 公式 47 输入 (前向加噪) -----
    def q_sample(self, c_0: torch.Tensor, t: torch.Tensor,
                 noise: Optional[torch.Tensor] = None) -> torch.Tensor:
        """c_t = sqrt(ᾱ_t) c_0 + sqrt(1 - ᾱ_t) eps,   eps ~ N(0,I)."""
        if noise is None:
            noise = torch.randn_like(c_0)
        sa = _extract(self.sqrt_alphas_cumprod, t, c_0.shape)
        sb = _extract(self.sqrt_one_minus_alphas_cumprod, t, c_0.shape)
        return sa * c_0 + sb * noise

    def predict_noise(self, c_t: torch.Tensor, t: torch.Tensor,
                      id_emb: torch.Tensor, rx_emb: torch.Tensor) -> torch.Tensor:
        """ε_η(c_t, t, id, rx)."""
        h_t = self.time_emb(t)
        h_c = self.cond_proj(torch.cat([id_emb, rx_emb], dim=-1))
        h = torch.cat([c_t.flatten(1), h_t, h_c], dim=-1)
        eps = self.eps_net(h).view(-1, self.n_variant, self.subband_dim)
        return eps

    # ----- 公式 48 训练损失 -----
    def p_loss(self, c_0: torch.Tensor,
               id_emb: torch.Tensor, rx_emb: torch.Tensor) -> torch.Tensor:
        """L_diff = || eps - eps_eta(c_t, t, id, rx) ||²."""
        B = c_0.size(0)
        device = c_0.device
        # 数值稳定:  c_0 裁剪到 [-1, 1] 与反向采样 x_0_pred.clamp 完全对齐
        # 防止原生小波特征值域 >1 时反推 x_0 出现梯度爆炸 / NaN
        c_0 = c_0.clamp(-1.0, 1.0)
        t = torch.randint(0, self.n_timesteps, (B,),
                           device=device, dtype=torch.long)
        noise = torch.randn_like(c_0)
        c_t = self.q_sample(c_0, t, noise)
        eps_pred = self.predict_noise(c_t, t, id_emb, rx_emb)
        return F.mse_loss(eps_pred, noise)

    # ----- 反向过程: 后验均值 & 方差 -----
    def p_mean_variance(self, c_t: torch.Tensor, t: torch.Tensor,
                        id_emb: torch.Tensor, rx_emb: torch.Tensor
                        ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """μ̃_t (c_t, t, id, rx),  β̃_t,  x_0_pred."""
        eps = self.predict_noise(c_t, t, id_emb, rx_emb)
        # x_0 预测 (公式: x_0 = (c_t - sqrt(1-ᾱ_t) * eps) / sqrt(ᾱ_t))
        sa = _extract(self.sqrt_alphas_cumprod, t, c_t.shape)
        sb = _extract(self.sqrt_one_minus_alphas_cumprod, t, c_t.shape)
        x_0_pred = (c_t - sb * eps) / sa.clamp(min=1e-8)
        # x_0 数值裁剪到 [-1, 1] (DDPM 论文标准做法, 稳定反向过程)
        x_0_pred = x_0_pred.clamp(-1.0, 1.0)
        # 后验均值
        c1 = _extract(self.post_mean_coef1, t, c_t.shape)
        c2 = _extract(self.post_mean_coef2, t, c_t.shape)
        post_mean = c1 * x_0_pred + c2 * c_t
        # 后验方差
        post_var = _extract(self.posterior_variance, t, c_t.shape)
        return post_mean, post_var, x_0_pred

    @torch.no_grad()
    def sample(self, id_emb: torch.Tensor, rx_emb: torch.Tensor,
               shape: Optional[Tuple[int, int, int]] = None) -> torch.Tensor:
        """完整 DDPM 反向采样 c_0."""
        device = id_emb.device
        B = id_emb.size(0)
        # 条件维度必须一致 (id/rx 配套)
        assert id_emb.size(0) == rx_emb.size(0), \
            f'id_emb B={id_emb.size(0)} 与 rx_emb B={rx_emb.size(0)} 不一致'
        # shape 校验: 不一致会触发 p_mean_variance() 内部 broadcast 错误
        if shape is None:
            shape = (B, self.n_variant, self.subband_dim)
        else:
            assert len(shape) == 3, f'shape 必须是 3 维, got {shape}'
            assert shape[0] == B, f'shape[0]={shape[0]} != B={B}'
            assert shape[1] == self.n_variant, \
                f'shape[1]={shape[1]} != n_variant={self.n_variant}'
            assert shape[2] == self.subband_dim, \
                f'shape[2]={shape[2]} != subband_dim={self.subband_dim}'
        c = torch.randn(shape, device=device, dtype=id_emb.dtype)
        for t in reversed(range(self.n_timesteps)):
            t_batch = torch.full((B,), t, device=device, dtype=torch.long)
            mean, var, _ = self.p_mean_variance(c, t_batch, id_emb, rx_emb)
            if t > 0:
                noise = torch.randn_like(c)
                c = mean + torch.sqrt(var) * noise
            else:
                c = mean
        return c


# ==============================================================
#  修复版: WaveletFeatureComposer (公式 45, 向量化 + 断言)
# ==============================================================
class WaveletFeatureComposer(nn.Module):
    """公式 45:

        ĉ_{i,t}  =  M_s ⊙ c_{i,s}  +  M_v ⊙ ĉ_{i,t, Bv}

    行为:
        - 输入 c_source:    (B, 16, subband_dim)  源接收机 16 子带完整特征
        - 输入 c_gen_variant: (B, |Bv|, subband_dim)  生成的目标接收机 variant 子带
        - 输出: (B, 16, subband_dim)  stable 子带保留, variant 子带被替换
    """

    def __init__(self, n_subbands: int = 16,
                 variant_indices=None,
                 subband_dim: int = 32):
        super().__init__()
        # 处理 variant_indices 输入
        if variant_indices is None:
            variant_indices = list(range(6))
        if isinstance(variant_indices, torch.Tensor):
            variant_indices = variant_indices.tolist()
        variant_indices = [int(i) for i in variant_indices]
        # ---- 断言: 索引合法性 ----
        assert len(variant_indices) > 0, 'variant_indices 不能为空'
        assert len(set(variant_indices)) == len(variant_indices), \
            f'variant_indices 有重复: {variant_indices}'
        assert all(0 <= i < n_subbands for i in variant_indices), \
            f'variant_indices 超出 [0,{n_subbands}): {variant_indices}'
        # 构造 mask 并注册为 buffer (可跟 .to(device) 一起移动)
        mask_v = torch.zeros(n_subbands, dtype=torch.float32)
        for i in variant_indices:
            mask_v[i] = 1.0
        self.register_buffer('variant_mask',  mask_v.view(1, n_subbands, 1))
        self.register_buffer('stable_mask',   (1 - mask_v).view(1, n_subbands, 1))
        self.register_buffer('variant_indices',
                             torch.tensor(variant_indices, dtype=torch.long))
        self.n_subbands = n_subbands
        self.subband_dim = subband_dim
        self.n_variant = len(variant_indices)

    def compose(self,
                c_source: torch.Tensor,
                c_gen_variant: torch.Tensor) -> torch.Tensor:
        """
        c_source      : (B, n_subbands, subband_dim)  源接收机 16 子带完整特征
        c_gen_variant : (B, n_variant,  subband_dim)  生成的目标 variant 子带

        返回 (B, n_subbands, subband_dim) = M_s * c_source + M_v * c_gen_full
        其中 c_gen_full 是把生成 variant 散开到 16 个子带位置得到的张量.
        """
        # ---- 断言 ----
        assert c_source.ndim == 3, f'c_source 必须 3 维, got {c_source.shape}'
        B, S, D = c_source.shape
        assert S == self.n_subbands, \
            f'c_source 子带数 {S} != n_subbands {self.n_subbands}'
        assert D == self.subband_dim, \
            f'c_source subband_dim {D} != {self.subband_dim}'
        assert c_gen_variant.ndim == 3, \
            f'c_gen_variant 必须 3 维, got {c_gen_variant.shape}'
        assert c_gen_variant.size(0) == B, \
            f'batch 不一致: c_source B={B}, c_gen_variant B={c_gen_variant.size(0)}'
        assert c_gen_variant.size(1) == self.n_variant, \
            f'c_gen_variant 子带数 {c_gen_variant.size(1)} != n_variant {self.n_variant}'
        assert c_gen_variant.size(2) == self.subband_dim, \
            f'c_gen_variant subband_dim {c_gen_variant.size(2)} != {self.subband_dim}'

        # 1) 把生成的 |Bv| 个 variant 子带散落到 16 个子带的对应位置
        # 用 scatter 替代 in-place 高级索引,  避免 autograd 扩展风险
        idx = self.variant_indices.to(c_gen_variant.device)         # (n_variant,)
        idx_b = idx.view(1, -1, 1).expand(B, -1, D)                 # (B, n_variant, D)
        # 边界保护:  variant_indices 最大值必须 < c_source 第一维 (子带数)
        # 极端 IQ 样本长度变化导致 subband_dim 动态时,  防止 broadcast 索引越界
        assert idx_b.max() < c_source.size(1), (
            f'variant_indices 最大值 {idx_b.max().item()} 超出 '
            f'c_source 第一维 {c_source.size(1)},  请检查 n_subbands 配置')
        gen_full = torch.zeros_like(c_source)                        # (B, S, D)
        gen_full = gen_full.scatter(1, idx_b, c_gen_variant)
        # 2) 公式 45:  M_s ⊙ c_source + M_v ⊙ gen_full
        return self.stable_mask * c_source + self.variant_mask * gen_full


# ==============================================================
#  单元测试
# ==============================================================
if __name__ == '__main__':
    torch.manual_seed(42)
    B, id_dim, rx_dim, noise_dim, n_v, sub_dim = 4, 64, 16, 64, 6, 32

    id_e = IdEmbedding(num_classes=50, id_dim=id_dim)
    rx_e = RxEmbedding(num_receivers=18, rx_dim=rx_dim)
    y = torch.tensor([0, 1, 2, 3])
    rx = torch.tensor([0, 6, 12, 17])
    z_id = id_e(y); e_rx = rx_e(rx)

    # =========================================================
    # 1) VAE 训练 / 推理 / 损失
    # =========================================================
    print('--- VAE ---')
    vae = ConditionalWaveletVAE(id_dim, rx_dim, noise_dim,
                                  n_variant=n_v, subband_dim=sub_dim)
    real_v = torch.randn(B, n_v, sub_dim)

    # 训练模式
    vae.train()
    recon, mu, logvar = vae(z_id, e_rx, real_variant=real_v)
    print(f'  训练: recon={tuple(recon.shape)} mu={tuple(mu.shape)}')
    total, recon_l, kl_l = ConditionalWaveletVAE.vae_loss(
        recon, real_v, mu, logvar, beta_kl=1.0)
    print(f'  L_vae={total.item():.4f}  L_recon={recon_l.item():.4f}  '
          f'L_KL={kl_l.item():.4f}')
    # KL 应该 ~0 (因为后验几乎等于先验仅当网络未训练)
    assert recon_l.item() > 0
    assert kl_l.item() >= 0

    # 推理模式 (real_variant=None, z~N(0,I))
    vae.eval()
    with torch.no_grad():
        sample, _, _ = vae(z_id, e_rx, real_variant=None)
    print(f'  推理 sample: {tuple(sample.shape)}')

    # 验证 decoder 没用显式 noise (检查 decoder 第一个 Linear 的 in_features)
    in_feat = vae.decoder[0].in_features
    assert in_feat == noise_dim + id_dim + rx_dim, \
        f'decoder_in 必须是 z+id+rx={noise_dim+id_dim+rx_dim}, got {in_feat}'
    print(f'  decoder_in_features = {in_feat}  '
          f'(无显式 noise, 正确)')

    # 验证推理时 z 是真随机 (eval 两次应不同)
    with torch.no_grad():
        s1, _, _ = vae(z_id, e_rx)
        s2, _, _ = vae(z_id, e_rx)
    diff = (s1 - s2).abs().mean().item()
    print(f'  两次推理差: {diff:.4f} (>0 表示 z 真随机)')
    assert diff > 1e-3, '推理 z 不是随机的'

    # =========================================================
    # 2) DDPM 训练 / 采样 / 形状
    # =========================================================
    print('--- DDPM ---')
    diff = ConditionalDiffusion(id_dim, rx_dim, n_variant=n_v,
                                  subband_dim=sub_dim, n_timesteps=50)
    B_t = 4
    c0 = torch.randn(B_t, n_v, sub_dim)
    # 训练损失
    loss = diff.p_loss(c0, z_id, e_rx)
    print(f'  L_diff = {loss.item():.4f}')
    assert loss.item() > 0

    # 验证: 采样 50 步后输出形状正确
    with torch.no_grad():
        c_sample = diff.sample(z_id, e_rx)
    print(f'  sample: {tuple(c_sample.shape)}')

    # 验证 buffer 完整
    for name in ['betas', 'alphas', 'alphas_cumprod',
                 'alphas_cumprod_prev', 'posterior_variance',
                 'post_mean_coef1', 'post_mean_coef2',
                 'sqrt_alphas_cumprod', 'sqrt_one_minus_alphas_cumprod']:
        buf = getattr(diff, name)
        assert buf.shape == (50,), f'{name} 形状错误 {buf.shape}'
    print('  所有 buffer 形状正确')

    # 验证 posterior_variance[0] 数值 (标准 DDPM: t=0 应为 0)
    pv0 = diff.posterior_variance[0].item()
    pv1 = diff.posterior_variance[1].item()
    print(f'  posterior_variance[0]={pv0:.6e}  [1]={pv1:.6e}')
    assert pv0 == 0.0, f't=0 时 posterior_variance 必须为 0, got {pv0}'
    assert pv1 > 0.0, f't>=1 时 posterior_variance 必须 >0, got {pv1}'

    # 验证 q_sample 边界:  t=0 应基本是 c_0
    t0 = torch.zeros(B_t, dtype=torch.long)
    t_last = torch.full((B_t,), 49, dtype=torch.long)
    eps = torch.randn_like(c0)
    c_t0 = diff.q_sample(c0, t0, noise=eps)
    c_tT = diff.q_sample(c0, t_last, noise=eps)
    err_t0 = (c_t0 - c0).abs().mean().item()
    err_tT = (c_tT - c0).abs().mean().item()
    # 打印 alpha_bar_last 看 T-1 时 c_t 跟纯噪声的距离
    alpha_bar_last = diff.alphas_cumprod[-1].item()
    sqrt_1m_a = (1.0 - alpha_bar_last) ** 0.5
    print(f'  alpha_bar_last={alpha_bar_last:.6f}  '
          f'sqrt(1-alpha_bar_last)={sqrt_1m_a:.4f}  '
          f'(越大越接近纯噪声)')
    print(f'  q_sample t=0: ||c_t - c_0|| = {err_t0:.4f}  (应很小)')
    print(f'  q_sample t=T-1: ||c_t - c_0|| = {err_tT:.4f}  '
          f'(50 步 + beta_end=0.02 → 仍含部分 c_0 成分,  '
          f'想看 "基本等于 noise" 需 n_timesteps>=1000)')
    assert err_t0 < 0.01, 't=0 时 c_t 应近似 c_0'

    # =========================================================
    # 3) Composer
    # =========================================================
    print('--- Composer ---')
    Bv = [4, 5, 8, 12, 13, 15]
    comp = WaveletFeatureComposer(n_subbands=16, variant_indices=Bv,
                                    subband_dim=sub_dim)
    c_full = torch.randn(B, 16, sub_dim)
    gen_v = torch.randn(B, 6, sub_dim)
    out = comp.compose(c_full, gen_v)
    # 验证 stable 子带未变
    stable_idx = [i for i in range(16) if i not in Bv]
    err_stable = (out[:, stable_idx, :] - c_full[:, stable_idx, :]).abs().max()
    print(f'  stable 子带保留误差: {err_stable.item():.2e}')
    assert err_stable < 1e-6
    # 验证 variant 子带被 gen_v 替换
    err_var = (out[:, Bv, :] - gen_v).abs().max()
    print(f'  variant 子带替换误差: {err_var.item():.2e}')
    assert err_var < 1e-6

    # 断言: 重复索引应报错
    try:
        WaveletFeatureComposer(n_subbands=16, variant_indices=[0, 1, 0])
        raise AssertionError('应该报错')
    except AssertionError as e:
        if '重复' in str(e):
            print('  重复索引断言: 通过')
        else:
            raise

    # 断言: 越界索引应报错
    try:
        WaveletFeatureComposer(n_subbands=16, variant_indices=[0, 16])
        raise AssertionError('应该报错')
    except AssertionError as e:
        if '超出' in str(e):
            print('  越界索引断言: 通过')
        else:
            raise

    print('[OK] 生成器 + composer 单元测试通过')
