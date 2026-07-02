#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PPO Agent for Binary Code Perturbation

"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
from torch.distributions import Categorical
import json
import os
from collections import deque
from loguru import logger

class StructuredJointNetwork(nn.Module):
    def __init__(self, state_dim, n_actions, n_locs, hidden_dim=512):
        super(StructuredJointNetwork, self).__init__()
        
        # Part 1 (16): History
        # Part 2 (40): Topology
        # Part 3 (128): Critical Semantics (Top-3 * 32 + Context)
        # Part 4 (72): Global Semantics
        
        self.block_feat_start = 56
        self.block_feat_end = 152
        self.block_dim = 32
        self.num_blocks = 3

        self.block_encoder = nn.Sequential(
            nn.Linear(self.block_dim, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, 64),
            nn.ReLU()
        )
        
        self.global_input_dim = state_dim - (self.block_dim * self.num_blocks)
        self.global_encoder = nn.Sequential(
            nn.Linear(self.global_input_dim, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 256),
            nn.ReLU()
        )
        
        self.fusion_dim = 256 + (64 * self.num_blocks)

        self.actor_head = nn.Sequential(
            nn.Linear(self.fusion_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim // 2, n_locs * n_actions)
        )
        
        self.critic = nn.Sequential(
            nn.Linear(self.fusion_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1)
        )

    def forward(self, state, sampled_loc_idx=None):
        """
        
        
        """
        batch_size = state.size(0)

        blocks_raw = state[:, self.block_feat_start:self.block_feat_end]
        blocks_view = blocks_raw.view(batch_size, self.num_blocks, self.block_dim)

        global_raw = torch.cat([
            state[:, :self.block_feat_start], 
            state[:, self.block_feat_end:]
        ], dim=1)
        
        global_emb = self.global_encoder(global_raw)
        
        block_embs = []
        for i in range(self.num_blocks):
            b_emb = self.block_encoder(blocks_view[:, i, :])
            block_embs.append(b_emb)
        
        blocks_concat = torch.cat(block_embs, dim=1)
        
        fusion = torch.cat([global_emb, blocks_concat], dim=1)
        action_logits = self.actor_head(fusion)  # ✅ logits
        state_value = self.critic(fusion)
        
        return action_logits, state_value


class PPOAgent:
    """PPO Agent"""
    
    def __init__(self, state_dim=256, n_actions=None, n_locs=3, lr=1e-4, gamma=0.99, 
                 epsilon=0.2, epochs=10, device='cpu', action_map=None, action_prior=None):
        """
        """
        self.device = torch.device(device)
        self.gamma = gamma
        self.epsilon = epsilon
        self.epochs = epochs
        
        default_action_map = [1, 2, 4, 7, 8, 9, 11, 13, 14, 15, 16]
        if action_map is None:
            action_map = list(default_action_map)

        if n_actions is not None:
            if n_actions <= 0:
                raise ValueError("n_actions must be positive")
            if n_actions > len(action_map):
                logger.warning(
                    f"[ppo_agent.py:init]: n_actions ({n_actions}) > action_map size "
                    f"({len(action_map)}), clamping to {len(action_map)}"
                )
                n_actions = len(action_map)
            action_map = action_map[:n_actions]

        self.action_map = action_map
        self.n_actions = len(self.action_map) 
        self.n_locs = n_locs
        self._action_log_prior = None

        self.policy = StructuredJointNetwork(state_dim, self.n_actions, self.n_locs).to(self.device)
        self.optimizer = optim.Adam(self.policy.parameters(), lr=lr)
        if action_prior:
            self.set_action_prior(action_prior)

        self.action_stats = np.zeros((self.n_locs, self.n_actions))
        
        self.memory = {
            'states': [],
            'joint_actions': [],
            'rewards': [],
            'values': [],
            'log_probs': [],
            'dones': [],
            'loc_masks': []
        }
    
    def select_action(self, state, explore=True, loc_mask=None):
        """
       
        """
        state = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            action_logits, state_value = self.policy(state)
        action_logits = self._apply_loc_mask(action_logits, loc_mask)
        action_logits = self._apply_action_prior(action_logits)
        
        dist = Categorical(logits=action_logits)
        
        if explore:
            joint_action = dist.sample()
        else:
            joint_action = torch.argmax(action_logits, dim=-1)
        
        log_prob = dist.log_prob(joint_action)
        joint_idx = joint_action.item()
        
        loc_idx = joint_idx // self.n_actions
        act_idx = joint_idx % self.n_actions
        actual_action = self.action_map[act_idx]
        
        if explore:
            self.action_stats[loc_idx, act_idx] += 1
        
        return joint_idx, loc_idx, act_idx, actual_action, log_prob.item(), state_value.item()

    def estimate_value(self, state):
        """
        
        
        """
        state = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            _, state_value = self.policy(state)
        return state_value.item()
    
    def store_transition(self, state, joint_action, reward, log_prob, value, done, loc_mask=None):
        self.memory['states'].append(state)
        self.memory['joint_actions'].append(joint_action)
        self.memory['rewards'].append(reward)
        self.memory['log_probs'].append(log_prob)
        self.memory['values'].append(value)
        self.memory['dones'].append(1.0 if done else 0.0)
        if loc_mask is None:
            loc_mask = [1] * self.n_locs
        self.memory['loc_masks'].append(loc_mask)
    
    def compute_returns(self, next_value=0):
        """Compute returns using GAE (Generalized Advantage Estimation)"""
        returns = []
        advantages = []
        gae = 0
        
        rewards = self.memory['rewards']
        values = self.memory['values'] + [next_value]
        dones = self.memory['dones']

        for i in reversed(range(len(rewards))):
            mask = 1.0 - float(dones[i])
            delta = rewards[i] + self.gamma * mask * values[i + 1] - values[i]
            gae = delta + self.gamma * 0.95 * mask * gae  # lambda=0.95
            
            if np.isnan(gae) or np.isinf(gae):
                logger.error(f"[ppo_agent.py:compute_returns]: NaN/Inf in gae at step {i}")
                logger.error(f"  delta={delta}, gae={gae}, rewards[{i}]={rewards[i]}, values[{i}]={values[i]}, values[{i+1}]={values[i+1]}")
                gae = 0.0
            
            returns.insert(0, gae + values[i])
            advantages.insert(0, gae)
        
        raw_adv = np.array(advantages, dtype=np.float32) if advantages else np.zeros(1, dtype=np.float32)
        adv_stats = {
            'adv_mean_raw': float(raw_adv.mean()),
            'adv_std_raw': float(raw_adv.std()),
            'adv_abs_mean_raw': float(np.abs(raw_adv).mean()),
            'adv_max_abs_raw': float(np.abs(raw_adv).max())
        }

        advantages = torch.FloatTensor(advantages).to(self.device)
        if len(advantages) > 1:
            adv_std = advantages.std()
            if adv_std > 1e-8:
                advantages = (advantages - advantages.mean()) / (adv_std + 1e-8)
            else:
                logger.warning("Advantages variance is 0, skipping normalization")
        return returns, advantages, adv_stats
    
    def update(self, next_value=0.0):
        """PPO policy update"""
        if len(self.memory['states']) == 0:
            return {
                'loss': 0.0,
                'adv_mean_raw': 0.0,
                'adv_std_raw': 0.0,
                'adv_abs_mean_raw': 0.0,
                'adv_max_abs_raw': 0.0
            }
        
        returns, advantages, adv_stats = self.compute_returns(next_value=next_value)
        
        states = torch.FloatTensor(np.array(self.memory['states'])).to(self.device)
        joint_actions = torch.LongTensor(self.memory['joint_actions']).to(self.device)
        old_log_probs = torch.FloatTensor(self.memory['log_probs']).to(self.device)
        returns = torch.FloatTensor(returns).to(self.device)
        
        total_loss_val = 0
        
        for epoch in range(self.epochs):
            action_logits, state_values = self.policy(states)
            
            action_logits = torch.clamp(action_logits, -20, 20)
            if self.memory.get('loc_masks'):
                loc_masks = self.memory['loc_masks']
                loc_masks = torch.FloatTensor(np.array(loc_masks)).to(self.device)
                action_logits = self._apply_loc_mask(action_logits, loc_masks)
            action_logits = self._apply_action_prior(action_logits)
            
            if torch.isnan(action_logits).any():
                logger.error(f"Epoch {epoch}: NaN in logits!")
                self.clear_memory()
                return {
                    'loss': 0.0,
                    **adv_stats
                }
            
            dist = Categorical(logits=action_logits)
            new_log_probs = dist.log_prob(joint_actions)
            entropy = dist.entropy().mean()

           # Actor Loss (PPO Clip)
            ratio = torch.exp(new_log_probs - old_log_probs)
            surr1 = ratio * advantages
            surr2 = torch.clamp(ratio, 1 - self.epsilon, 1 + self.epsilon) * advantages
            
            # Stronger entropy bonus helps prevent early collapse to one action.
            actor_loss = -torch.min(surr1, surr2).mean() - 0.05 * entropy
            
            # Critic Loss
            state_values_sq = state_values.squeeze()
            if state_values_sq.dim() == 0:
                state_values_sq = state_values_sq.unsqueeze(0)

            min_len = min(state_values_sq.shape[0], returns.shape[0])
            critic_loss = nn.functional.smooth_l1_loss(
                state_values_sq[:min_len], 
                returns[:min_len]
            )

            loss = actor_loss + 0.5 * critic_loss
            
            if torch.isnan(loss):
                logger.error(f"Epoch {epoch}: NaN in loss!")
                self.clear_memory()
                return {
                    'loss': 0.0,
                    **adv_stats
                }
            

            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 0.5)
            self.optimizer.step()
            
            total_loss_val += loss.item()

        self.clear_memory()
        return {
            'loss': total_loss_val / self.epochs,
            **adv_stats
        }

    def log_action_distribution(self, episode):
        """
        """
        if episode % 50 != 0 or episode == 0:
            return
        
        total = self.action_stats.sum()
        if total < 10:
            return
        
        log_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'log')
        os.makedirs(log_dir, exist_ok=True)
        log_file = os.path.join(log_dir, 'action_distribution.log')
        
        with open(log_file, 'a', encoding='utf-8') as f:
            f.write("=" * 60 + "\n")
            f.write(f"📊 Action Distribution Analysis (Episode {episode})\n")
            f.write("=" * 60 + "\n")
            
            probs = self.action_stats.flatten() / total
            probs = probs[probs > 0]
            entropy = -np.sum(probs * np.log(probs))
            max_entropy = np.log(self.n_locs * self.n_actions)
            
            f.write(f"Policy Entropy: {entropy:.3f} / {max_entropy:.3f} ({entropy/max_entropy:.1%})\n")

            flat_indices = np.argsort(self.action_stats.flatten())[::-1][:5]
            f.write("\n🏆 Top-5 Most Used Combinations:\n")
            for rank, flat_idx in enumerate(flat_indices, 1):
                loc_idx = flat_idx // self.n_actions
                act_idx = flat_idx % self.n_actions
                count = self.action_stats.flatten()[flat_idx]
                ratio = count / total
                f.write(
                    f"  #{rank}: loc{loc_idx} x act{act_idx} "
                    f"(actual_action={self.action_map[act_idx]}) | {ratio:.2%}\n"
                )

            loc_dist = self.action_stats.sum(axis=1) / total
            f.write(f"\n📍 Location Selection Distribution: {loc_dist}\n")

            act_dist = self.action_stats.sum(axis=0) / total
            f.write(f"⚡ Action Selection Distribution: {act_dist}\n")

            if entropy > max_entropy * 0.95:
                f.write("⚠️ High entropy! Policy near random selection (may not have converged)\n")
            elif entropy < max_entropy * 0.2:
                f.write("⚠️ Low entropy! Policy may have converged prematurely to suboptimal solution\n")
            else:
                f.write("✅ Policy entropy normal, good balance between exploration and exploitation\n")
            
            f.write("=" * 60 + "\n\n")
        
        self.action_stats.fill(0)

    def clear_memory(self):
        """Clear experience buffer"""
        self.memory = {
            'states': [],
            'joint_actions': [],
            'rewards': [],
            'values': [],
            'log_probs': [],
            'dones': [],
            'loc_masks': []
        }

    def _apply_loc_mask(self, action_logits, loc_mask):
        """
        """
        if loc_mask is None:
            return action_logits

        if not torch.is_tensor(loc_mask):
            loc_mask = torch.tensor(loc_mask, dtype=action_logits.dtype, device=action_logits.device)
        if loc_mask.dim() == 1:
            loc_mask = loc_mask.unsqueeze(0)
        if loc_mask.size(-1) != self.n_locs:
            logger.warning(
                f"[ppo_agent.py:_apply_loc_mask] loc_mask size {loc_mask.size(-1)} "
                f"!= n_locs {self.n_locs}, skip mask"
            )
            return action_logits

        mask_sum = loc_mask.sum(dim=1, keepdim=True)
        loc_mask = torch.where(mask_sum > 0, loc_mask, torch.ones_like(loc_mask))
        joint_mask = loc_mask.repeat_interleave(self.n_actions, dim=1)
        return action_logits.masked_fill(joint_mask <= 0, -1e9)

    def set_action_prior(self, weights_by_action):
        """
        """
        if not weights_by_action:
            self._action_log_prior = None
            return

        prior = np.ones(self.n_actions, dtype=np.float32)
        for idx, aid in enumerate(self.action_map):
            raw = weights_by_action.get(aid, weights_by_action.get(str(aid), 1.0))
            try:
                w = float(raw)
            except Exception:
                w = 1.0
            if w <= 0:
                w = 1.0
            prior[idx] = w

        mean_w = float(np.mean(prior)) if len(prior) > 0 else 1.0
        if mean_w <= 0:
            mean_w = 1.0
        prior = prior / mean_w
        if np.allclose(prior, np.ones_like(prior), atol=1e-6):
            self._action_log_prior = None
            logger.info("Action prior disabled (all weights equal to 1)")
            return
        self._action_log_prior = torch.tensor(
            np.log(np.clip(prior, 1e-8, None)),
            dtype=torch.float32,
            device=self.device,
        )
        logger.info(f"Action prior enabled: {weights_by_action}")

    def _apply_action_prior(self, action_logits):
        if self._action_log_prior is None:
            return action_logits
        if action_logits.dim() != 2:
            return action_logits
        joint_dim = action_logits.size(1)
        if joint_dim != self.n_locs * self.n_actions:
            return action_logits
        prior = self._action_log_prior.to(action_logits.device)
        joint_prior = prior.repeat(self.n_locs).unsqueeze(0)
        return action_logits + joint_prior
    
    def save(self, path, extra_state=None):
        """Save model (full version)"""
        payload = {
            'policy_state_dict': self.policy.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'action_stats': self.action_stats,
            'hyperparams': {
                'gamma': self.gamma,
                'epsilon': self.epsilon,
                'epochs': self.epochs
            }
        }
        if extra_state:
            payload['trainer_state'] = extra_state
        torch.save(payload, path)
        logger.info(f"✅ Model saved: {path}")
    
    def load(self, path):
        """Load model (compatible with older versions)"""
        if not os.path.exists(path):
            logger.warning(f"❌ Model file not found: {path}")
            return
        
        checkpoint = torch.load(path, map_location=self.device)

        ckpt_state = checkpoint.get('policy_state_dict', {})
        model_state = self.policy.state_dict()
        compatible = {}
        skipped = []
        for k, v in ckpt_state.items():
            if k in model_state and model_state[k].shape == v.shape:
                compatible[k] = v
            else:
                skipped.append(k)

        model_state.update(compatible)
        self.policy.load_state_dict(model_state, strict=False)
        if skipped:
            logger.warning(
                f"⚠️ Incompatible parameters detected, skipped loading {len(skipped)} items (common when action count changes)"
            )
        
        if 'optimizer_state_dict' in checkpoint:
            try:
                self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            except Exception as e:
                logger.warning(f"⚠️ Optimizer state incompatible, skipping: {e}")
        
        if 'action_stats' in checkpoint:
            try:
                stats = checkpoint['action_stats']
                if isinstance(stats, np.ndarray) and stats.shape == self.action_stats.shape:
                    self.action_stats = stats
            except Exception:
                pass
        

if __name__ == "__main__":
    log_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'log')
    print(log_dir)
