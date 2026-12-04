"""TABX uses the original MAICC projections, GPT-2 blocks and prediction heads."""

from contextlib import nullcontext
from types import SimpleNamespace

import torch as th
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from src.modules.agents.transformer_agent import LOG_VAR_MAX, LOG_VAR_MIN, TransformerAgent
from .data import trajectory_features


EM_TERMS = ("CEM_action_loss", "CEM_reward_loss", "CEM_obs_loss", "DEM_action_loss",
            "DEM_obs_loss", "DEM_distill_obs_loss", "DEM_distill_action_loss",
            "DEM_distill_post_loss")


class TABXAgent(TransformerAgent):
    def __init__(self, config, schema):
        n_agents, obs_dim, n_actions = schema
        args = SimpleNamespace(**config, env="tabx", n_agents=n_agents, n_actions=n_actions,
                               env_args={"time_limit": 1}, use_rtg=False, train_CEM=True)
        super().__init__(obs_dim, args, {})
        self.traj_len = config["episode_limit"]
        self.profile = None
        for model, positions in (
            (self.CEM, (2 * n_agents + 1) * self.traj_len),
            (self.DEM, 3 * self.traj_len),
            (self.DT, 4 * self.traj_len * (self.k + 1)),
        ):
            # Our attention uses indexed masks. A quadratic bias buffer per block
            # would otherwise be allocated merely to set the position table size.
            model.wpe = nn.Embedding(positions, self.n_embd)
            model._init_weights(model.wpe)
            del model.wte

    def forward(self, stage, *args):
        if stage == "em":
            return self.embedding_losses(*args)
        return self.decision_logits(*args)

    def transformer(self, model, tokens, valid, positions=None, joint_agents=0):
        length = tokens.shape[1]
        ids = th.arange(length, device=tokens.device)
        hidden = model.drop(tokens + model.wpe(ids if positions is None else positions))
        full_causal = not joint_agents and valid is None
        for block in model.h:
            def layer(x, block=block):
                residual = x
                attn = block.attn
                heads = self.n_head
                q, k, v = [
                    part.unflatten(-1, (heads, -1)).transpose(1, 2)
                    for part in attn.c_attn(block.ln_1(x)).split(self.n_embd, dim=-1)
                ]
                dropout = self.dropout if model.training else 0.0
                if full_causal:
                    y = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=dropout)
                else:
                    chunks = []
                    # Bound memory even when the backend cannot fuse a custom mask.
                    for start in range(0, length, 256):
                        stop = min(start + 256, length)
                        span = min(length, ((stop - 1) // (2 * joint_agents + 1) + 1)
                                   * (2 * joint_agents + 1)) if joint_agents else stop

                        def attend(q_part, k_part, v_part, start=start, stop=stop, span=span):
                            row, col = ids[start:stop, None], ids[None, :span]
                            allowed = col <= row
                            if joint_agents:
                                stride = 2 * joint_agents + 1
                                row_slot, col_slot = row % stride, col % stride
                                peers = (row // stride == col // stride) & (row_slot < stride - 1)
                                same_step = (col_slot < stride - 1) & ((row_slot % 2 == 1) | (col_slot % 2 == 0))
                                allowed = th.where(peers, same_step, allowed)
                            mask = allowed & valid[:, None, :span]
                            return F.scaled_dot_product_attention(q_part, k_part, v_part,
                                                                  attn_mask=mask[:, None], dropout_p=dropout)

                        args = (q[:, :, start:stop], k[:, :, :span], v[:, :, :span])
                        chunk = checkpoint(attend, *args, use_reentrant=False) if th.is_grad_enabled() else attend(*args)
                        chunks.append(chunk)
                    y = th.cat(chunks, dim=2)
                y = attn.resid_dropout(attn.c_proj(y.transpose(1, 2).reshape_as(x)))
                x = residual + y
                return x + block.mlp(block.ln_2(x))

            hidden = checkpoint(layer, hidden, use_reentrant=False) if th.is_grad_enabled() else layer(hidden)
        return model.ln_f(hidden)

    def dem_hidden(self, obs, actions, post, alive):
        tokens = th.stack((self.EM_obs_embd(obs), self.EM_action_embd(actions),
                           self.EM_post_embd(post)), dim=-2).flatten(1, 2)
        mask = None if alive is None else alive.repeat_interleave(3, dim=1)
        return self.transformer(self.DEM, tokens, mask).unflatten(1, (-1, 3))

    def encode(self, obs, actions, post, alive=None):
        """All causal prefix keys in one pass. Key t excludes action and post t."""
        hidden = self.dem_hidden(obs, actions, post, alive)
        obs_key = hidden[:, :, 0]
        previous = hidden[:, :-1, 1] + hidden[:, :-1, 2]
        keys = th.cat((obs_key[:, :1], obs_key[:, 1:] + previous), dim=1)
        reward = self.EM_pred_reward(hidden[:, :, 1]).squeeze(-1)
        return keys, reward

    def embedding_losses(self, obs, actions, rewards, terminated, transitions, alive, validate=False):
        bsz, length, n_agents, _ = obs.shape
        _, post = trajectory_features(rewards, terminated, self.args.max_return)
        pairs = th.stack((self.EM_obs_embd(obs), self.EM_action_embd(actions)), dim=-2)
        cem_tokens = th.cat((pairs.flatten(2, 3), self.EM_post_embd(post).unsqueeze(2)), dim=2)
        cem_valid = th.cat((alive.repeat_interleave(2, dim=2), transitions.unsqueeze(2)), dim=2)
        with self.profile.measure("cem") if self.profile else nullcontext():
            cem = self.transformer(self.CEM, cem_tokens.flatten(1, 2), cem_valid.flatten(1, 2),
                                   joint_agents=n_agents).unflatten(1, (length, 2 * n_agents + 1))
        cem_obs, cem_actions, cem_post = cem[:, :, :-1:2], cem[:, :, 1:-1:2], cem[:, :, -1]
        with self.profile.measure("dem") if self.profile else nullcontext():
            dem = self.dem_hidden(obs.transpose(1, 2).flatten(0, 1), actions.transpose(1, 2).flatten(0, 1),
                                  post[:, None].expand(-1, n_agents, -1, -1).flatten(0, 1),
                                  alive.transpose(1, 2).flatten(0, 1))
        dem_obs, dem_actions, dem_post = dem.unflatten(0, (bsz, n_agents)).transpose(1, 2).unbind(3)

        def action_loss(logits):
            return F.cross_entropy(logits.flatten(0, 2), actions.flatten(), reduction="none").view_as(alive)

        cem_logits, dem_logits = self.EM_pred_actions(cem_obs).float(), self.EM_pred_actions(dem_obs).float()
        if validate:
            return th.stack([value.masked_fill(~alive, 0).sum(dim=(0, 2)) for value in (
                action_loss(cem_logits), (cem_logits.argmax(-1) == actions),
                action_loss(dem_logits), (dem_logits.argmax(-1) == actions),
            )])

        def obs_loss(hidden):
            mean, logvar = self.EM_pred_obs(hidden[:, :-1]).float().chunk(2, dim=-1)
            variance = (self.log_var_multiplier() * logvar + self.log_var_offset()).clamp(
                LOG_VAR_MIN, LOG_VAR_MAX).exp()
            loss = self.gauss_nll_loss(mean, obs[:, 1:], variance).mean(-1)
            return F.pad(loss, (0, 0, 1, 0))

        joint_post = cem_post.unsqueeze(2).expand(-1, -1, n_agents, -1)
        pre_obs = F.pad(obs[:, :-1], (0, 0, 0, 0, 0, 1))
        cem_next = self.CEM_pred_obs(th.cat((joint_post, pre_obs), dim=-1))
        reward_pred = self.EM_pred_reward(cem_actions).squeeze(-1).masked_fill(~alive, 0).float()
        next_alive = F.pad(alive[:, 1:] & alive[:, :-1], (0, 0, 1, 0))
        per_item = (action_loss(cem_logits), (reward_pred.sum(-1) - rewards).square(),
                    obs_loss(cem_next), action_loss(dem_logits), obs_loss(dem_post),
                    (dem_obs.float() - cem_obs.detach().float()).square().mean(-1),
                    (dem_actions.float() - cem_actions.detach().float()).square().mean(-1),
                    (dem_post.float() - cem_next.detach().float()).square().mean(-1))
        masks = (alive, transitions, next_alive, alive, next_alive, alive, alive, alive)
        numerators = th.stack([
            loss.masked_fill(~mask, 0).reshape(bsz, length, -1).sum(dim=(0, 2))
            for loss, mask in zip(per_item, masks)
        ])
        return numerators

    def decision_logits(self, obs, actions, post, valid, positions, target, rtg):
        tokens = th.stack((self.DT_pre_embd(rtg), self.DT_obs_embd(obs),
                           self.DT_action_embd(actions), self.DT_post_embd(post)), dim=2).flatten(1, 2)
        offsets = th.arange(4, device=obs.device)
        token_positions = (4 * positions.unsqueeze(-1) + offsets).flatten(-2)
        with self.profile.measure("dt") if self.profile else nullcontext():
            out = self.transformer(self.DT, tokens, valid.repeat_interleave(4, dim=1), token_positions)
        return self.DT_pred_actions(out[th.arange(len(obs), device=obs.device), target * 4 + 1]).float()
