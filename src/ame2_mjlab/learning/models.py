# AME-2 teacher adaptation; source attribution and full RSL-RL BSD license: NOTICE / LICENSES.
from __future__ import annotations

import warnings
import copy

import torch
import torch.nn as nn
import torch.nn.functional as F
from tensordict import TensorDict
from torch.distributions import Normal

from .modules import MLP_512, MLP_GlobalPool, mha_math
from rsl_rl.modules import HiddenState
from rsl_rl.utils import unpad_trajectories


class AME2Model(nn.Module):
    """AME2 attention-based model.

    Uses CNN+FC map encoding, a max-pooled global context and dense MHA over all map cells.
    Expects dictionary observations with "teacher_prop" and "teacher_mapping".
    """

    is_recurrent: bool = False

    def __init__(
        self,
        obs: TensorDict,
        obs_groups: dict[str, list[str]],
        obs_set: str,
        output_dim: int,
        num_heads: int = 32,
        stochastic: bool = False,
        init_noise_std: float = 1.0,
        noise_std_type: str = "scalar",
        **kwargs,
    ):
        super().__init__()
        self.obs_groups = obs_groups[obs_set]

        # Infer dimensions from observation TensorDict
        # Teacher Mapping: (B, L, W, dmap) or (B, L*W, dmap)
        self.dmap = obs["teacher_mapping"].shape[-1]
        # Teacher Prop: (B, prop_dim)
        teacher_prop = obs.get("teacher_prop", obs.get("prop_cmd"))
        self.prop_dim = teacher_prop.shape[-1]

        # -----------------------------------------------------------------
        # 1. Map Encoding (CNN + FC -> 96d Local Features)
        # -----------------------------------------------------------------
        # FC processes all channels (including explicit x and y coordinates)
        self.fc_part = nn.Sequential(
            nn.Linear(self.dmap, 16),
            nn.ELU(),
        )

        self.cnn_part = nn.Sequential(
            nn.Conv2d(self.dmap - 2, 8, kernel_size=5, padding=2, padding_mode="zeros"),
            nn.ELU(),
            nn.Conv2d(8, 48, kernel_size=5, padding=2, padding_mode="zeros"),
            nn.ELU(),
        )

        # Projection of concatenated FC(16) + CNN(48) to exact 96d d_model
        self.local_proj = nn.Sequential(
            nn.Linear(16 + 48, 96),
            nn.ELU(),
        )

        # -----------------------------------------------------------------
        # 2. Proprioceptive Encoding
        # -----------------------------------------------------------------
        self.prop_encoder = MLP_512(self.prop_dim, 128)

        # -----------------------------------------------------------------
        # 3. Terrain encoder: max-pooled global context + dense MHA
        # -----------------------------------------------------------------
        self.global_pool_mlp = MLP_GlobalPool(96, 64, 64)
        self.query_mlp = MLP_512(128 + 64, 96)
        self.mha = nn.MultiheadAttention(embed_dim=96, num_heads=num_heads, batch_first=True)

        # -----------------------------------------------------------------
        # 4. Final Output MLP (attn + prop + global -> output)
        # -----------------------------------------------------------------
        self.output_mlp = MLP_512(96 + 128 + 64, output_dim)

        # Stochasticity
        self.stochastic = stochastic
        self.noise_std_type = noise_std_type
        if stochastic:
            if self.noise_std_type == "scalar":
                self.std = nn.Parameter(init_noise_std * torch.ones(output_dim))
            elif self.noise_std_type == "log":
                self.log_std = nn.Parameter(torch.log(init_noise_std * torch.ones(output_dim)))
            else:
                raise ValueError(f"Unknown standard deviation type: {self.noise_std_type}. Should be 'scalar' or 'log'")
        # Note: Populated in _update_distribution
        self.distribution = None
        # Disable args validation for speedup
        Normal.set_default_validate_args(False)

    def forward(
        self,
        obs: TensorDict,
        masks: torch.Tensor | None = None,
        hidden_state: HiddenState = None,
        stochastic_output: bool = False,
        return_attention: bool = False,
        return_latent: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # If observations are padded for recurrent training but the model is non-recurrent, unpad
        obs = unpad_trajectories(obs, masks) if masks is not None and not self.is_recurrent else obs

        # Get latent representations
        res = self.get_latent(obs, masks, hidden_state, return_attention=return_attention)
        if return_attention:
            prop, attn_out, global_feat, weights = res
        else:
            prop, attn_out, global_feat = res

        # Final output: concat attn + prop + global -> MLP
        final_input = torch.cat([attn_out, prop, global_feat], dim=-1)
        output = self.output_mlp(final_input)

        if self.stochastic and stochastic_output:
            self._update_distribution(output)
            output = self.distribution.sample()

        if return_latent:
            return output, attn_out, global_feat

        if return_attention:
            return output, weights

        return output

    def get_latent(
        self,
        obs: TensorDict,
        masks: torch.Tensor | None = None,
        hidden_state: HiddenState = None,
        return_attention: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (prop, attn_out, global_feat) latent vectors."""
        prop = obs["teacher_prop"].detach()
        teacher_mapping = obs["teacher_mapping"].detach()
        
        B = prop.shape[0]
        L, W = teacher_mapping.shape[1:3]

        # --- A. Map Encoding ---
        map_4d = teacher_mapping.view(B, L, W, self.dmap)

        # 1. FC: (B, L, W, 16)
        fc_out = self.fc_part(map_4d)

        # 2. CNN over the non-coordinate channels: (B, C, L, W)
        cnn_in = map_4d[..., 2:].permute(0, 3, 1, 2)
        cnn_out = self.cnn_part(cnn_in)  # (B, 48, L, W)
        cnn_out = cnn_out.permute(0, 2, 3, 1) # back to NHWC for concat

        # 3. Fuse & Project -> (B, L*W, 96)
        fused_map = torch.cat([fc_out, cnn_out], dim=-1)
        local_feat = self.local_proj(fused_map).view(B, L * W, 96)

        # --- B. Terrain encoding ---
        prop_embedded = self.prop_encoder(prop)
        global_pre_pool = self.global_pool_mlp(local_feat)  # (B, L*W, 64)
        global_feat, global_indices = torch.max(global_pre_pool, dim=1)  # (B, 64), (B, 64)
        prop_global = torch.cat([prop_embedded, global_feat], dim=-1)
        query = self.query_mlp(prop_global).unsqueeze(1)  # (B, 1, 96)
        attn_out, weights = mha_math(self.mha, query, local_feat, local_feat, need_weights=return_attention)
        attn_out = attn_out.squeeze(1)  # (B, 96)
        weights_mixed = None
        if return_attention:  # local (MHA) + global one-hot of max-indices across features
            weights_global = F.one_hot(global_indices, num_classes=L * W).float().mean(dim=1)  # (B, L*W)
            weights_mixed = weights.squeeze(1) + weights_global

        if return_attention:
            return prop_embedded, attn_out, global_feat, weights_mixed

        return prop_embedded, attn_out, global_feat

    def get_hidden_state(self) -> HiddenState:
        return None

    def reset(self, dones: torch.Tensor | None = None, hidden_state: HiddenState = None) -> None:
        pass

    def detach_hidden_state(self, dones: torch.Tensor | None = None) -> None:
        pass

    @property
    def output_mean(self) -> torch.Tensor:
        return self.distribution.mean

    @property
    def output_std(self) -> torch.Tensor:
        return self.distribution.stddev

    @property
    def output_entropy(self) -> torch.Tensor:
        return self.distribution.entropy().sum(dim=-1)

    @property
    def output_distribution_params(self) -> tuple[torch.Tensor, ...]:
        return (self.output_mean, self.output_std)

    def get_output_log_prob(self, outputs: torch.Tensor) -> torch.Tensor:
        return self.distribution.log_prob(outputs).sum(dim=-1)

    def get_kl_divergence(
        self, old_params: tuple[torch.Tensor, ...], new_params: tuple[torch.Tensor, ...]
    ) -> torch.Tensor:
        old_mean, old_std = old_params
        new_mean, new_std = new_params
        old_dist = Normal(old_mean, old_std)
        new_dist = Normal(new_mean, new_std)
        return torch.distributions.kl_divergence(old_dist, new_dist).sum(dim=-1)

    def as_jit(self) -> nn.Module:
        """Return a version of the model compatible with Torch JIT export."""
        return _TorchAME2Model(self)

    def as_onnx(self, verbose: bool) -> nn.Module:
        """Return a version of the model compatible with ONNX export."""
        raise NotImplementedError("AME2Model does not support ONNX export yet.")

    def update_normalization(self, obs: TensorDict) -> None:
        pass

    def _update_distribution(self, mean: torch.Tensor) -> None:
        if self.noise_std_type == "scalar":
            std = self.std.expand_as(mean)
        elif self.noise_std_type == "log":
            std = torch.exp(self.log_std).expand_as(mean)
        else:
            raise ValueError(f"Unknown standard deviation type: {self.noise_std_type}")
        self.distribution = Normal(mean, std)

class MoEModel(nn.Module):
    """Soft mixture-of-experts MLP over the concatenated observation groups.

    Can be used as either actor (stochastic=True) or critic (stochastic=False, output_dim=1).
    """

    is_recurrent: bool = False

    def __init__(
        self,
        obs: TensorDict,
        obs_groups: dict[str, list[str]],
        obs_set: str,
        output_dim: int,
        num_experts: int = 16,
        stochastic: bool = False,
        init_noise_std: float = 1.0,
        noise_std_type: str = "scalar",
        **kwargs,
    ):
        super().__init__()
        self.obs_groups, self.obs_dim = self._get_obs_dim(obs, obs_groups, obs_set)

        # Experts: Each is a 512-unit MLP
        self.experts = nn.ModuleList([
            MLP_512(self.obs_dim, output_dim) for _ in range(num_experts)
        ])

        # Router: 512-unit MLP outputting num_experts logits
        self.router = MLP_512(self.obs_dim, num_experts)

        self.output_dim = output_dim

        # Stochasticity
        self.stochastic = stochastic
        self.noise_std_type = noise_std_type
        if stochastic:
            if self.noise_std_type == "scalar":
                self.std = nn.Parameter(init_noise_std * torch.ones(output_dim))
            elif self.noise_std_type == "log":
                self.log_std = nn.Parameter(torch.log(init_noise_std * torch.ones(output_dim)))
            else:
                raise ValueError(f"Unknown standard deviation type: {self.noise_std_type}. Should be 'scalar' or 'log'")
        # Note: Populated in _update_distribution
        self.distribution = None
        # Disable args validation for speedup
        Normal.set_default_validate_args(False)

    def forward(
        self,
        obs: TensorDict,
        masks: torch.Tensor | None = None,
        hidden_state: HiddenState = None,
        stochastic_output: bool = False,
    ) -> torch.Tensor:
        # If observations are padded for recurrent training but the model is non-recurrent, unpad
        obs = unpad_trajectories(obs, masks) if masks is not None and not self.is_recurrent else obs

        # Get latent
        x = self.get_latent(obs, masks, hidden_state)

        # 1. Gate Weights via Softmax -> (B, num_experts)
        gate_weights = F.softmax(self.router(x), dim=-1)

        # 2. Evaluate all experts -> (B, num_experts, output_dim)
        expert_outs = torch.stack([expert(x) for expert in self.experts], dim=1)

        # 3. Soft Mixture -> (B, output_dim)
        output = torch.sum(gate_weights.unsqueeze(-1) * expert_outs, dim=1)

        if self.stochastic and stochastic_output:
            self._update_distribution(output)
            return self.distribution.sample()

        return output

    def get_latent(
        self,
        obs: TensorDict,
        masks: torch.Tensor | None = None,
        hidden_state: HiddenState = None,
    ) -> torch.Tensor:
        """Concatenate observation groups into a flat latent vector."""
        obs_list = [obs[g].detach() for g in self.obs_groups]
        return torch.cat(obs_list, dim=-1)

    def get_hidden_state(self) -> HiddenState:
        return None

    def reset(self, dones: torch.Tensor | None = None, hidden_state: HiddenState = None) -> None:
        pass

    def detach_hidden_state(self, dones: torch.Tensor | None = None) -> None:
        pass

    @property
    def output_mean(self) -> torch.Tensor:
        return self.distribution.mean

    @property
    def output_std(self) -> torch.Tensor:
        return self.distribution.stddev

    @property
    def output_entropy(self) -> torch.Tensor:
        return self.distribution.entropy().sum(dim=-1)

    @property
    def output_distribution_params(self) -> tuple[torch.Tensor, ...]:
        return (self.output_mean, self.output_std)

    def get_output_log_prob(self, outputs: torch.Tensor) -> torch.Tensor:
        return self.distribution.log_prob(outputs).sum(dim=-1)

    def get_kl_divergence(
        self, old_params: tuple[torch.Tensor, ...], new_params: tuple[torch.Tensor, ...]
    ) -> torch.Tensor:
        old_mean, old_std = old_params
        new_mean, new_std = new_params
        old_dist = Normal(old_mean, old_std)
        new_dist = Normal(new_mean, new_std)
        return torch.distributions.kl_divergence(old_dist, new_dist).sum(dim=-1)

    def as_jit(self) -> nn.Module:
        """Return a version of the model compatible with Torch JIT export."""
        raise NotImplementedError("MoEModel does not support JIT export yet.")

    def as_onnx(self, verbose: bool) -> nn.Module:
        """Return a version of the model compatible with ONNX export."""
        raise NotImplementedError("MoEModel does not support ONNX export yet.")

    def update_normalization(self, obs: TensorDict) -> None:
        pass

    def _update_distribution(self, mean: torch.Tensor) -> None:
        if self.noise_std_type == "scalar":
            std = self.std.expand_as(mean)
        elif self.noise_std_type == "log":
            std = torch.exp(self.log_std).expand_as(mean)
        else:
            raise ValueError(f"Unknown standard deviation type: {self.noise_std_type}")
        self.distribution = Normal(mean, std)

    def _get_obs_dim(self, obs: TensorDict, obs_groups: dict[str, list[str]], obs_set: str) -> tuple[list[str], int]:
        """Select active observation groups and compute observation dimension."""
        active_obs_groups = obs_groups[obs_set]
        obs_dim = 0
        for obs_group in active_obs_groups:
            obs_dim += obs[obs_group].shape[-1]
        return active_obs_groups, obs_dim

class _TorchAME2Model(nn.Module):
    """JIT twin for the AME2 encoder."""

    def __init__(self, model: AME2Model) -> None:
        super().__init__()
        self.dmap = model.dmap
        self.prop_dim = model.prop_dim

        self.fc_part = copy.deepcopy(model.fc_part)
        self.cnn_part = copy.deepcopy(model.cnn_part)
        self.local_proj = copy.deepcopy(model.local_proj)
        self.global_pool_mlp = copy.deepcopy(model.global_pool_mlp)
        self.prop_encoder = copy.deepcopy(model.prop_encoder)
        self.query_mlp = copy.deepcopy(model.query_mlp)
        self.mha = copy.deepcopy(model.mha)
        self.output_mlp = copy.deepcopy(model.output_mlp)

        # Unsquashed Gaussian deterministic action is the network mean.
        self.deterministic_output = nn.Identity()

    def forward(self, prop: torch.Tensor, teacher_mapping: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B = prop.shape[0]
        L = teacher_mapping.shape[1]
        W = teacher_mapping.shape[2]

        map_4d = teacher_mapping.view(B, L, W, self.dmap)

        fc_out = self.fc_part(map_4d)

        cnn_in = map_4d[..., 2:].permute(0, 3, 1, 2)
        cnn_out = self.cnn_part(cnn_in)
        cnn_out = cnn_out.permute(0, 2, 3, 1)

        fused_map = torch.cat([fc_out, cnn_out], dim=-1)
        local_feat = self.local_proj(fused_map).view(B, L * W, 96)

        global_pre_pool = self.global_pool_mlp(local_feat)
        global_feat, _ = torch.max(global_pre_pool, dim=1)

        prop_embedded = self.prop_encoder(prop)
        prop_global = torch.cat([prop_embedded, global_feat], dim=-1)
        query = self.query_mlp(prop_global).unsqueeze(1)

        if torch.jit.is_scripting():
            attn_out, _ = self.mha(query, local_feat, local_feat, need_weights=False)
        else:
            attn_out, _ = mha_math(self.mha, query, local_feat, local_feat, need_weights=False)
        attn_out = attn_out.squeeze(1)

        final_input = torch.cat([attn_out, prop_embedded, global_feat], dim=-1)
        output = self.output_mlp(final_input)
        actions = self.deterministic_output(output)

        return actions, attn_out, global_feat


def build_models(critic_dim, device="cpu", extra_value_heads=0):
    obs = TensorDict({"teacher_prop": torch.zeros(1, 100),
                      "teacher_mapping": torch.zeros(1, 26, 15, 3),
                      "critic": torch.zeros(1, critic_dim)}, batch_size=[1])
    groups = {"actor": ["teacher_prop", "teacher_mapping"], "critic": ["critic"]}
    actor = AME2Model(obs, groups, "actor", 29, stochastic=True, noise_std_type="log", init_noise_std=1.)
    critic = MoEModel(obs, groups, "critic", 23, num_experts=16)
    if extra_value_heads:
        critic = widen_critic(critic, obs, groups, 23+extra_value_heads)
    return actor.to(device=device, dtype=torch.float32), critic.to(device=device, dtype=torch.float32)


def widen_critic(critic, obs, groups, output_dim):
    """A critic with more value heads (AMP style head): every parameter of the 23-head critic is copied
    and only the new output rows are freshly initialised, under a forked RNG, so the global RNG stream
    and the 23 AME-2 heads are exactly the baseline's."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        wide = MoEModel(obs, groups, "critic", output_dim, num_experts=16)
    old = critic.state_dict()
    new = wide.state_dict()
    with torch.no_grad():
        for k, v in new.items():
            o = old[k]
            if o.shape == v.shape:
                v.copy_(o)
            elif o.shape[1:] == v.shape[1:] and o.shape[0] < v.shape[0]:
                v[:o.shape[0]].copy_(o)
            else:
                raise ValueError(f'cannot widen critic parameter {k}: {tuple(o.shape)} -> {tuple(v.shape)}')
    wide.load_state_dict(new)
    return wide
