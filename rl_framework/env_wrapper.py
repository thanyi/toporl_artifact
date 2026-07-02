#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Environment Wrapper for Binary Code Perturbation

"""

import sys
import os
import json
import time
import subprocess
import numpy as np
import pickle
import hashlib
from loguru import logger
import random

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from run_utils import run_one
import run_objdump
from rl_framework.utils.acfg.r2_acfg_features import RadareACFGExtractor

class BinaryPerturbationEnv:
    """
    
    """
    
    def __init__(
        self,
        save_path,
        dataset_path,
        sample_hold_interval=3,
        max_steps=30,
        output_dir=None,
        detection_method="asm2vec",
        safe_checkpoint_dir=None,
        safe_i2v_dir=None,
        safe_use_gpu=False,
        safe_cache_enabled=False,
        safe_cache=None,
        jtrans_model_dir=None,
        jtrans_tokenizer_dir=None,
        jtrans_use_gpu=False,
        uniasm_root_dir=None,
        uniasm_model_path=None,
        uniasm_vocab_path=None,
        uniasm_use_gpu=False,
        feature_mode="full",
        seed=None,
        adaptive_hold=True,
        hold_min=None,
        hold_max=None,
        stall_limit=6,
        progress_eps=1e-4,
        progress_reward_eps=1e-3,
        include_schedule_feature=False,
        strict_invalid_loc=True,
        include_action12=True,
    ):
        """
        """
        self.save_path = os.path.abspath(save_path)
        self.project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.current_critical_blocks = []
        self.current_all_blocks = []
        if not os.path.exists(dataset_path):
            raise FileNotFoundError(f"Dataset not found: {dataset_path}")
            
        with open(dataset_path, 'r') as f:
            self.dataset = json.load(f)
        
        logger.info(f"Dataset loaded: {len(self.dataset)} samples")
        
        self.sample_hold_interval = sample_hold_interval
        self.adaptive_hold = adaptive_hold
        self.hold_max = int(hold_max) if hold_max is not None else int(sample_hold_interval)
        if hold_min is None:
            self.hold_min = max(1, int(round(self.hold_max * 0.4)))
        else:
            self.hold_min = int(hold_min)
        self.hold_min = max(1, min(self.hold_min, self.hold_max))
        self.stall_limit = int(stall_limit)
        self.progress_eps = float(progress_eps)
        self.progress_reward_eps = float(progress_reward_eps)
        self.include_schedule_feature = bool(include_schedule_feature)
        self.strict_invalid_loc = bool(strict_invalid_loc)
        self.include_action12 = True
        self.current_hold_limit = self.hold_max
        self.episodes_on_current = 0
        self.current_sample_data = None
        
        self.original_binary = None
        self.function_name = None
        self.current_binary = None
        self.original_func_addr = None
        
        self.model_original = None
        self.detection_method = detection_method
        
        self.safe_checkpoint_dir = safe_checkpoint_dir
        self.safe_i2v_dir = safe_i2v_dir
        self.safe_use_gpu = safe_use_gpu
        if safe_cache is not None:
            self.safe_cache_enabled = True
            self.safe_cache = safe_cache
        else:
            self.safe_cache_enabled = bool(safe_cache_enabled)
            self.safe_cache = {} if self.safe_cache_enabled else None

        self.jtrans_model_dir = jtrans_model_dir
        self.jtrans_tokenizer_dir = jtrans_tokenizer_dir
        self.jtrans_use_gpu = jtrans_use_gpu
        self._jtrans_cache = {}
        self.uniasm_root_dir = uniasm_root_dir
        self.uniasm_model_path = uniasm_model_path
        self.uniasm_vocab_path = uniasm_vocab_path
        self.uniasm_use_gpu = uniasm_use_gpu
        if self.detection_method == "uniasm":
            default_root = os.path.join(self.project_root, "detection_model", "UniASM")
            if self.uniasm_root_dir is None:
                self.uniasm_root_dir = default_root
            if self.uniasm_model_path is None:
                self.uniasm_model_path = os.path.join(self.uniasm_root_dir, "data", "uniasm_base.h5")
            if self.uniasm_vocab_path is None:
                self.uniasm_vocab_path = os.path.join(self.uniasm_root_dir, "data", "vocab_base.txt")
        self._uniasm_cache = {}
        self.feature_mode = feature_mode
        self.seed = seed
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
        logger.info(f"Using {self.detection_method} detection method")
        
        self.mutation_history = []
        self.step_count = 0
        self.max_steps = max_steps
        self.target_score = 0.40
        self.state_dim = 256
        self.all_action_ids = [1, 2, 4, 7, 8, 9, 11, 12, 13, 14, 15, 16]
        self.action_ids = list(self.all_action_ids)
        self.action_id_to_index = {aid: idx for idx, aid in enumerate(self.action_ids)}
        self.hist_action_ids = [1, 2, 4, 7, 8, 9, 11]
        self.hist_action_id_to_index = {aid: idx for idx, aid in enumerate(self.hist_action_ids)}
        self.hist_action_dim = len(self.hist_action_ids)
        self.n_actions = len(self.action_ids)
        self.no_change_eps = 1e-4
        self.no_change_penalty = 0.1
        self.invalid_loc_penalty = 0.5
        self.no_change_penalty_factors = (0.6, 1.0, 1.6, 2.2)   # 1, 2~3, 4~6, >=7
        self.invalid_loc_penalty_factors = (1.0, 1.5, 2.2)      # 1, 2~3, >=4
        self.time_penalty_schedule = (0.02, 0.05, 0.08)         # early, mid, late
        self.penalty_cap = 2.5
        self.no_change_streak = 0
        self.invalid_loc_streak = 0
        self.drop_bonus_scale = 3.0
        self.drop_bonus_cap = 2.0
        self.effective_mutation_bonus = 0.2
        self.incremental_scale = 24.0
        self.ultimate_base_reward = 20.0
        self.ultimate_quality_scale = 30.0
        self.ultimate_efficiency_scale = 0.3
        
        self._original_asm_cache = {}
        
        self._asm_work_dir = os.path.join(self.save_path, '_asm_work')
        os.makedirs(self._asm_work_dir, exist_ok=True)
        self.output_dir = os.path.abspath(output_dir) if output_dir else os.path.join(self.save_path, 'rl_output')
        os.makedirs(self.output_dir, exist_ok=True)

        self.reward_weights = {
            'incremental': 1.0,
            'ultimate': 1.0,
            'penalty': 1.0
        }
        self._reward_clip_total = 0
        self._reward_clip_hi = 0
        self._reward_clip_lo = 0
        self.reward_clip_log_interval = 200

        from collections import deque
        self.sample_history = {}

        self.sample_weights = np.ones(len(self.dataset))

        self.idx_to_id = {}
        for idx, item in enumerate(self.dataset):
            s_id = f"{item['binary_name']}::{item['func_name']}::{item['version']}"
            self.idx_to_id[idx] = s_id
            self.sample_history[s_id] = deque(maxlen=10)
        self.sample_best_score = {s_id: None for s_id in self.idx_to_id.values()}
        self.sample_no_progress = {s_id: 0 for s_id in self.idx_to_id.values()}

        self.current_sample_idx = 0
        self.current_difficulty = 0.5

        logger.info(
            f"Environment initialized (Hold Strategy: adaptive={self.adaptive_hold}, "
            f"hold_min={self.hold_min}, hold_max={self.hold_max}, stall_limit={self.stall_limit})"
        )

    def _find_sym_to_addr(self, binary_path):
        base_dir = os.path.dirname(os.path.abspath(binary_path))
        candidates = [
            os.path.join(base_dir, "sym_to_addr.pickle"),
            os.path.join(os.path.dirname(base_dir), "sym_to_addr.pickle"),
        ]
        for path in candidates:
            if os.path.exists(path):
                return path
        return None

    def _load_sym_to_addr(self, path):
        if not path or not os.path.exists(path):
            return {}
        try:
            with open(path, "rb") as f:
                return pickle.load(f)
        except Exception:
            return {}

    def _resolve_original_addr(self):
        if self.current_sample_data and "func_addr" in self.current_sample_data:
            return self.current_sample_data.get("func_addr")
        return None
    
    def set_state_dim(self, state_dim):
        """
        
        """
        self.state_dim = state_dim
        logger.info(f"State dimension set to: {state_dim}")


    def _resolve_mutated_address(self, binary_path):
        """
        """
        # print(f"[_resolve_mutated_address]:Resolving address for binary: {binary_path}")
        if binary_path == self.original_binary:
            return None, self.function_name

        mutated_dir = os.path.dirname(binary_path)
        pickle_path = os.path.join(mutated_dir, "sym_to_addr.pickle")
        
        if not os.path.exists(pickle_path):
            pickle_path = os.path.join(os.path.dirname(mutated_dir), "sym_to_addr.pickle")

        if not os.path.exists(pickle_path):
            # logger.warning(f"Map file missing for {binary_path}")
            return None, None

        try:
            with open(pickle_path, 'rb') as f:
                addr_map = pickle.load(f)

            if self.function_name in addr_map:
                addr_str = addr_map[self.function_name]
                if isinstance(addr_str, str):
                    return int(addr_str, 16), None
                return int(addr_str), None
            
            return None, None
            
        except Exception as e:
            logger.error(f"Error resolving address: {e}")
            return None, None


    def extract_features_from_function(self, binary_path, function_name=None):
        """
        """
        features = []
        # ==========================================
        # ==========================================
        # 1. Score History (5 dims)
        if self.mutation_history:
            scores = [m.get('score', 1.0) for m in self.mutation_history[-5:]]
            features.extend(scores)
            features.extend([1.0] * (5 - len(scores)))
        else:
            features.extend([1.0] * 5)
            
        # 2. Action Histogram (7 dims, action_id -> action_index)
        features.extend(self._action_histogram_features())
        
        # 3. Progress (2 dims)
        step_ratio = self.step_count / max(float(self.max_steps), 1.0)
        features.append(step_ratio)
        features.append(1.0 if step_ratio > 0.5 else 0.0)
        
        # 4. Global State (2 dims)
        features.append(1.0 if len(self.mutation_history) > 0 else 0.0) # Is Modified
        if self.include_schedule_feature:
            features.append(self.episodes_on_current / max(float(self.current_hold_limit), 1.0))
        else:
            features.append(0.0)

        # ==========================================
        # ==========================================
        
        acfg_vec = [0.0] * (self.state_dim - len(features))
        
        try:
            if function_name is None:
                raise Exception("function_name is None, please specify function_name")
            target_name = function_name
            target_addr = None
            # print(f"binary_path: {binary_path}")
            # print(f"[env_wrapper.py:extract_features_from_function] target_name: {target_name}, target_addr: {target_addr}")
            r2_ext = RadareACFGExtractor(binary_path)
            acfg_data = r2_ext.get_acfg_features(function_name=target_name, function_addr=target_addr)
            r2_ext.close()
            
            if acfg_data:
                # logger.debug(f"acfg_data: {acfg_data}")
                self.current_critical_blocks = self._select_top_blocks(acfg_data, k=3)
                self.current_all_blocks = list(acfg_data.get('basic_blocks', {}).keys())
                acfg_vec = self._vectorize_acfg(acfg_data)
            else:
                self.current_critical_blocks = []
                self.current_all_blocks = []
                
        except (FileNotFoundError, KeyError, ValueError, AttributeError) as e:
            logger.warning(f"Feature extraction failed for {binary_path}: {e}")
            self.current_critical_blocks = []
            self.current_all_blocks = []
        
        features.extend(acfg_vec)
        
        if len(features) > self.state_dim:
            features = features[:self.state_dim]
        elif len(features) < self.state_dim:
            features.extend([0.0] * (self.state_dim - len(features)))

        features = np.array(features, dtype=np.float32)
        
        features = np.nan_to_num(features, nan=0.0, posinf=100.0, neginf=-100.0)

        features = self._apply_feature_mode(features)
        
        features = np.clip(features, -10.0, 100.0)
            
        return features

    def _action_histogram_features(self):
        """
        """
        counts = np.zeros(self.hist_action_dim, dtype=np.float32)
        total = max(len(self.mutation_history), 1)

        for m in self.mutation_history:
            action_id = m.get('action')
            action_idx = self.hist_action_id_to_index.get(action_id)

            if action_idx is None and isinstance(action_id, int) and 0 <= action_id < self.hist_action_dim:
                action_idx = action_id

            if action_idx is not None:
                counts[action_idx] += 1.0

        return (counts / total).tolist()

    def _select_top_blocks(self, acfg_data, k=3):
        """
        """
        try:
            k = max(1, int(k))
        except Exception:
            k = 3

        if not acfg_data:
            return []

        top_blocks = list(acfg_data.get('top_critical_blocks', []) or [])
        bbs = acfg_data.get('basic_blocks', {}) or {}

        ordered = []
        seen = set()
        for addr in top_blocks:
            if addr in seen:
                continue
            ordered.append(addr)
            seen.add(addr)
            if len(ordered) >= k:
                return ordered

        if isinstance(bbs, dict) and bbs:
            ranked = sorted(
                bbs.items(),
                key=lambda kv: (
                    -float(kv[1].get('critical_score', 0.0)),
                    -float(kv[1].get('dominator_score', 0.0)),
                    -float(kv[1].get('postdominator_score', 0.0)),
                    -float(kv[1].get('control_dependence_score', 0.0)),
                    -float(kv[1].get('loop_score', 0.0)),
                    -float(kv[1].get('centrality_degree', 0.0)),
                    kv[0],
                )
            )
            for addr, _ in ranked:
                if addr in seen:
                    continue
                ordered.append(addr)
                seen.add(addr)
                if len(ordered) >= k:
                    break

        return ordered[:k]

    def _apply_feature_mode(self, features):
        if self.feature_mode == "full":
            return features
        feats = features.copy()
        if self.state_dim < 256 or len(feats) < 16:
            return feats
        if self.feature_mode == "no_history":
            feats[0:16] = 0.0
        if self.feature_mode == "no_section_a":
            a_start = 16
            a_end = a_start + 40
            if a_end <= len(feats):
                feats[a_start:a_end] = 0.0
        if self.feature_mode == "no_section_b":
            b_start = 16 + 40
            b_end = b_start + 160
            if b_end <= len(feats):
                feats[b_start:b_end] = 0.0
        if self.feature_mode in ("no_progress", "no_progress_api"):
            feats[12:16] = 0.0
        if self.feature_mode in ("no_api", "no_progress_api"):
            c_start = 16 + 40 + 160
            api_start = c_start + 8
            api_end = c_start + 30
            if api_end <= len(feats):
                feats[api_start:api_end] = 0.0
        if self.feature_mode == "no_section_c":
            c_start = 16 + 40 + 160
            if c_start < len(feats):
                feats[c_start:] = 0.0
        return feats

    def extract_features(self, binary_path):
        """
        """
        features = []
        
        # ==========================================
        # ==========================================
        # 1. Score History (5 dims)
        if self.mutation_history:
            scores = [m.get('score', 1.0) for m in self.mutation_history[-5:]]
            features.extend(scores)
            features.extend([1.0] * (5 - len(scores)))
        else:
            features.extend([1.0] * 5)
            
        # 2. Action Histogram (7 dims, action_id -> action_index)
        features.extend(self._action_histogram_features())
        
        # 3. Progress (2 dims)
        step_ratio = self.step_count / max(float(self.max_steps), 1.0)
        features.append(step_ratio)
        features.append(1.0 if step_ratio > 0.5 else 0.0)
        
        # 4. Global State (2 dims)
        features.append(1.0 if len(self.mutation_history) > 0 else 0.0) # Is Modified
        if self.include_schedule_feature:
            features.append(self.episodes_on_current / max(float(self.current_hold_limit), 1.0))
        else:
            features.append(0.0)

        # ==========================================
        # ==========================================
        
        acfg_vec = [0.0] * (self.state_dim - len(features))
        
        try:
            # print("[extract_features]:binary_path:", binary_path)
            target_addr, target_name = self._resolve_mutated_address(binary_path)
            # print(f"target_addr: {target_addr}, target_name: {target_name}")
            r2_ext = RadareACFGExtractor(binary_path)
            acfg_data = r2_ext.get_acfg_features(function_name=target_name, function_addr=target_addr)
            r2_ext.close()
            
            if acfg_data:
                self.current_critical_blocks = self._select_top_blocks(acfg_data, k=3)
                self.current_all_blocks = list(acfg_data.get('basic_blocks', {}).keys())
                acfg_vec = self._vectorize_acfg(acfg_data)
            else:
                self.current_critical_blocks = []
                self.current_all_blocks = []
                
                
        except (FileNotFoundError, KeyError, ValueError, AttributeError) as e:
            logger.warning(f"Feature extraction failed for {binary_path}: {e}")
            self.current_critical_blocks = []
            self.current_all_blocks = []
        
        features.extend(acfg_vec)
        
        if len(features) > self.state_dim:
            features = features[:self.state_dim]
        elif len(features) < self.state_dim:
            features.extend([0.0] * (self.state_dim - len(features)))

        features = np.array(features, dtype=np.float32)
        
        features = np.nan_to_num(features, nan=0.0, posinf=100.0, neginf=-100.0)

        features = self._apply_feature_mode(features)
        
        features = np.clip(features, -10.0, 100.0)
            
        return features
    

    def _vectorize_acfg(self, data, state_dim=256):
        """
        """
        vec = []
        
        n_nodes = max(data.get('num_nodes', 0), 1.0)
        n_edges = data.get('num_edges', 0)
        complexity = data.get('cyclomatic_complexity', 0)
        bbs = list(data.get('basic_blocks', {}).values())
        stable_top_addrs = self._select_top_blocks(data, k=3)
        fingerprints = data.get('fingerprints', {})
        
        effective_keys = ['n_arith', 'n_logic', 'n_branch', 'n_cmp', 'n_xor', 'n_shift', 'n_consts', 'n_call']
        
        total_effective_instr = 0
        for b in bbs:
            for k in effective_keys:
                total_effective_instr += b.get(k, 0)
        total_effective_instr += fingerprints.get('n_calls', 0)
        
        safe_eff_total = max(total_effective_instr, 1.0)
        
        def safe_div_eff(a): return a / safe_eff_total

        # ==========================================
        # Section A: Macro Topology (40 dims)
        # ==========================================
        # 1. Scale (8 dims)
        vec.append(np.log1p(n_nodes))
        vec.append(np.log1p(n_edges))
        vec.append(n_edges / n_nodes if n_nodes > 0 else 0) 
        vec.append(np.log1p(max(complexity, 0.0)))
        vec.append(complexity / n_nodes if n_nodes > 0 else 0)
        
        # Leaf / Branch nodes ratio
        leaf_cnt = sum(1 for b in bbs if b.get('n_branch', 0) == 0)
        branch_cnt = sum(1 for b in bbs if b.get('n_branch', 0) > 1)
        vec.append(leaf_cnt / n_nodes)
        vec.append(branch_cnt / n_nodes)

        vec.append(np.log1p(total_effective_instr))

        # 2. Distributions (32 dims)
        def get_moments_log(values):
            if not values: return [0.0]*4
            arr = np.array(values)
            log_arr = np.log1p(np.maximum(arr, 0.0))
            return [np.mean(log_arr), np.max(log_arr), np.std(log_arr), np.median(log_arr)]

        dist_bet = [b.get('centrality_betweenness', 0) for b in bbs]
        dist_deg = [b.get('centrality_degree', 0) for b in bbs]
        dist_dom = [b.get('dominator_score', 0) for b in bbs]
        dist_eff_size = []

        for b in bbs:
            eff = sum(b.get(k, 0) for k in effective_keys)
            dist_eff_size.append(eff)

        for dist in [dist_bet, dist_deg, dist_dom, dist_eff_size]:
            vec.extend(get_moments_log(dist)) # 4 dims
            s_dist = sorted(dist, reverse=True)
            # Top-4 values
            top4 = s_dist[:4] + [0.0]*(4-len(s_dist))
            if dist is dist_dom or dist is dist_eff_size:
                vec.extend([np.log1p(x) for x in top4])
            else:
                vec.extend(top4)
        
        # Section A Total: 8 + 4*8 = 40. Correct.

        # ==========================================
        # Section B: Critical Semantics (160 dims)
        # ==========================================
        crit_vectors = []
        # print(f"top_critical_addrs: {top_critical_addrs}")
        def safe_div(a, b):
            """
            """
            return a / b if abs(b) > 1e-9 else 0.0
        effective_keys = ['n_arith', 'n_logic', 'n_branch', 'n_cmp', 'n_xor', 'n_shift', 'n_consts']
        
        for addr in stable_top_addrs:
            if addr not in data.get('basic_blocks', {}): continue
            bb = data['basic_blocks'][addr]
            
            bb_eff = sum(bb.get(k, 0) for k in effective_keys)
            safe_bb_eff = max(bb_eff, 1.0)
            n_inst = max(bb.get('n_instructions', 0), 1.0)
            
            v = []
            
            v.append(np.log1p(bb_eff))                         # 0. Effective Size (Log)
            v.append(bb.get('n_arith', 0) / safe_bb_eff)       # 1. Arith Ratio
            v.append(bb.get('n_logic', 0) / safe_bb_eff)       # 2. Logic Ratio
            v.append(bb.get('n_branch', 0) / safe_bb_eff)      # 3. Branch Ratio
            v.append(bb.get('n_cmp', 0) / safe_bb_eff)         # 4. Cmp Ratio
            v.append(bb.get('n_xor', 0) / safe_bb_eff)         # 5. Xor Ratio (Crypto feature)
            v.append(bb.get('n_shift', 0) / safe_bb_eff)       # 6. Shift Ratio (Crypto feature)
            v.append(bb.get('n_consts', 0) / safe_bb_eff)      # 7. Constant Ratio
            v.append(bb.get('n_transfer', 0) / n_inst)

            v.append(safe_div(bb.get('n_regs_gp', 0), 16.0))   # 9. GP Reg Pressure
            v.append(safe_div(bb.get('n_regs_vec', 0), 16.0))  # 10. Vector Reg Pressure (SIMD)
            v.append(safe_div(bb.get('n_mem_write', 0), n_inst)) # 11. Mem Write Intensity
            v.append(safe_div(bb.get('n_mem_read', 0), n_inst))  # 12. Mem Read Intensity
            compute_ops = bb.get('n_arith', 0) + bb.get('n_logic', 0)
            mem_ops = bb.get('n_mem_write', 0) + bb.get('n_mem_read', 0)
            v.append(safe_div(compute_ops, mem_ops + 1.0))
            
            v.append(bb.get('centrality_betweenness', 0))         # 14. Betweenness
            v.append(bb.get('centrality_degree', 0))              # 15. Degree
            v.append(np.log1p(bb.get('dominator_score', 0)))      # 16. Dom Score
            v.append(np.log1p(bb.get('postdominator_score', 0)))  # 17. Post-Dom Score
            v.append(np.log1p(bb.get('control_dependence_score', 0)))  # 18. CDG Score
            v.append(bb.get('critical_score', 0))                 # 19. Aggregated Score
            
            v.append(1.0 if bb.get('n_consts', 0) > 0 else 0.0)      # 20. Has Constant?
            v.append(1.0 if bb.get('n_branch', 0) > 1 else 0.0)      # 21. Is Multi-Branch?
            v.append(1.0 if compute_ops > mem_ops else 0.0)          # 22. Is Compute Heavy?
            
            uniq_types = sum(1 for k in effective_keys if bb.get(k, 0) > 0)
            v.append(uniq_types / 7.0)
            
            v.append(1.0 if bb.get('n_transfer', 0) > n_inst * 0.5 else 0.0)
            
            is_loop = 1.0 if (
                bb.get('n_branch', 0) > 0 and (
                    bb.get('is_in_loop', 0.0) > 0.5 or bb.get('loop_score', 0) > 1
                )
            ) else 0.0
            v.append(is_loop)
            
            v.append(safe_div(bb.get('n_logic', 0) + bb.get('n_xor', 0), safe_bb_eff))
            
            v.append(safe_div(bb.get('n_mem_write', 0), bb.get('n_mem_read', 0) + 1.0))
            
            # 28. Arith/Logic Ratio
            v.append(safe_div(bb.get('n_arith', 0), bb.get('n_logic', 0) + 1.0))
            
            v.append(safe_div(bb.get('n_branch', 0), compute_ops + 1.0))
            
            v.append(safe_div(bb.get('n_regs_gp', 0) + bb.get('n_regs_vec', 0), 16.0))
            
            v.append(1.0 if n_inst < 5 else 0.0)

            v = v[:32] 
            crit_vectors.append(v)

        for i in range(3):
            if i < len(crit_vectors):
                vec.extend(crit_vectors[i])
            else:
                vec.extend([0.0] * 32)
        
        if crit_vectors:
            mat = np.array(crit_vectors)
            vec.extend(np.mean(mat, axis=0)) # Global Mean of Critical Areas
            vec.extend(np.max(mat, axis=0))  # Global Max of Critical Areas
        else:
            vec.extend([0.0] * 64)

        # ==========================================
        # === Section C: Global Semantics (40 dims) ===
        # ==========================================
        
        # 1. Global Logic Ratios (8 dims)
        global_sums = {k: sum(b.get(k, 0) for b in bbs) for k in effective_keys}
        for k in effective_keys:
            vec.append(global_sums[k] / safe_eff_total)
        loop_block_ratio = (
            sum(1 for b in bbs if float(b.get('is_in_loop', 0.0)) > 0.5) / n_nodes
            if bbs else 0.0
        )
        vec.append(loop_block_ratio)
            
        # 2. API & Strings (22 dims)
        vec.append(np.log1p(fingerprints.get('n_calls', 0)))
        vec.append(np.log1p(fingerprints.get('n_strings', 0)))
        vec.append(fingerprints.get('n_calls', 0) / safe_eff_total)
        vec.append(fingerprints.get('n_strings', 0) / safe_eff_total)
        
        api_cats = ['io', 'mem', 'str', 'sys', 'net', 'crypto', 'error', 'other', 'internal']
        apis = fingerprints.get('api_types', set())
        for cat in api_cats:
            vec.append(1.0 if cat in apis else 0.0)
        n_ops_imm = fingerprints.get('n_ops_imm', 0)
        n_ops_reg = fingerprints.get('n_ops_reg', 0)
        n_ops_mem = fingerprints.get('n_ops_mem', 0)
        total_ops = max(n_ops_imm + n_ops_reg + n_ops_mem, 1.0)
        op_imm_ratio = n_ops_imm / total_ops
        op_reg_ratio = n_ops_reg / total_ops
        op_mem_ratio = n_ops_mem / total_ops

        consts = fingerprints.get('consts', [])
        if consts:
            abs_consts = [abs(v) for v in consts]
            log_abs = [np.log1p(v) for v in abs_consts]
            mean_abs_log = float(np.mean(log_abs))
            max_abs_log = float(np.max(log_abs))
            pos_cnt = sum(1 for v in consts if v > 0)
            neg_cnt = sum(1 for v in consts if v < 0)
            const_pos_ratio = pos_cnt / (neg_cnt + 1.0)
            const_unique_ratio = len(set(consts)) / (len(consts) + 1.0)
            const_small_ratio = sum(1 for v in abs_consts if v <= 255) / (len(consts) + 1.0)
            n_consts_log = float(np.log1p(len(consts)))
        else:
            mean_abs_log = 0.0
            max_abs_log = 0.0
            const_pos_ratio = 0.0
            const_unique_ratio = 0.0
            const_small_ratio = 0.0
            n_consts_log = 0.0

        vec.extend([
            op_imm_ratio,
            op_reg_ratio,
            op_mem_ratio,
            n_consts_log,
            mean_abs_log,
            max_abs_log,
            const_pos_ratio,
            const_unique_ratio,
            const_small_ratio,
        ])
            
        sizes = [sum(b.get(k, 0) for k in effective_keys) for b in bbs]
        if sizes:
            vec.append(sum(1 for s in sizes if s < 2) / len(sizes)) # Tiny logic
            vec.append(sum(1 for s in sizes if 2 <= s < 10) / len(sizes)) 
            vec.append(sum(1 for s in sizes if 10 <= s < 30) / len(sizes))
            vec.append(sum(1 for s in sizes if s >= 30) / len(sizes))
            vec.append(np.max(sizes) / safe_eff_total)
        else:
            vec.extend([0.0] * 5)
            
        # 4. Global Logic Ratios (Logic/Arith etc.) (5 dims)
        vec.append(global_sums['n_arith'] / (global_sums['n_logic'] + 1.0))
        vec.append(global_sums['n_branch'] / (global_sums['n_arith'] + 1.0))
        vec.append(global_sums['n_consts'] / safe_eff_total)
        vec.append(1.0 if global_sums['n_consts'] > 3 else 0.0)
        vec.append(1.0 if global_sums['n_shift'] > 0 else 0.0) # Crypto hint
        
        # Section C Total: 8 + 22 + 5 + 5 = 40 dims
        # ACFG Total: 40 + 160 + 40 = 240 dims
        
        return vec


    
    def apply_mutation(self, seed_binary, action, target_addr):
        """
        
        """
        try:
            if self.function_name == 'main':
                logger.warning("Skip mutation for function 'main' (avoid unstable target)")
                return None, None
            current_step = getattr(self, 'step_count', 'unknown')
            logger.info("Applying mutation {} to {} (step={})".format(action, os.path.basename(seed_binary), current_step))
            
            tmp_bin = os.path.join(self.output_dir, 'mutant_' + str(int(time.time() * 1000)) + '.bin')
            
            fmode = 'mutated' if seed_binary != self.original_binary else 'original'
            
            tmp_id = str(int(time.time() * 1000))
            tmp_dir = os.path.join(self.save_path, 'tmp_' + tmp_id)
            os.makedirs(tmp_dir, exist_ok=True)
            
            cmd = [
                'python2',
                os.path.join(self.project_root, 'uroboros_automate-func-name.py'),
                seed_binary,
                '-i', '1',
                '-o', tmp_bin,
                '-d', str(action),
                '-m', fmode,
                '-f', tmp_dir,
                '--function', self.function_name
            ]
            
            if target_addr is not None:
                hex_addr = hex(target_addr) if isinstance(target_addr, int) else str(target_addr)
                cmd.extend(['--target_addr', hex_addr])
                # logger.debug(f"🎯 Targeting specific block: {hex_addr}")

            logger.debug("Command: " + " ".join(cmd))
            
            try:
                #   UROBOROS_TIMEOUT_SEC=600
                uroboros_mem_mb = None
                uroboros_timeout = None
                try:
                    uroboros_mem_mb = int(os.environ.get("UROBOROS_MEM_MB", "0"))
                except Exception:
                    uroboros_mem_mb = 0
                try:
                    uroboros_timeout = int(os.environ.get("UROBOROS_TIMEOUT_SEC", "0"))
                except Exception:
                    uroboros_timeout = 0

                def _limit_child_resources():
                    if not uroboros_mem_mb or uroboros_mem_mb <= 0:
                        return
                    try:
                        import resource
                        limit_bytes = int(uroboros_mem_mb) * 1024 * 1024
                        resource.setrlimit(resource.RLIMIT_AS, (limit_bytes, limit_bytes))
                    except Exception:
                        return

                output = subprocess.check_output(
                    cmd, 
                    stderr=subprocess.STDOUT,
                    cwd=self.project_root,
                    universal_newlines=True,
                    timeout=(uroboros_timeout if uroboros_timeout and uroboros_timeout > 0 else None),
                    preexec_fn=_limit_child_resources,
                )
                logger.debug("Uroboros output: {}".format(output))
            except subprocess.TimeoutExpired as e:
                logger.error(
                    "Uroboros timeout after {}s (action={}, step={})".format(
                        uroboros_timeout, action, current_step
                    )
                )
                raise Exception("Uroboros mutation timeout: {}".format(e))
            except subprocess.CalledProcessError as e:
                error_output = e.output if hasattr(e, 'output') else str(e)
                logger.error("Uroboros command failed with exit code {}: {}".format(e.returncode, error_output))
                logger.error("Command was: {}".format(" ".join(cmd)))
                raise Exception("Uroboros mutation failed: {}\nOutput: {}".format(e, error_output))
            
            if not os.path.exists(tmp_bin):
                raise FileNotFoundError("Mutation output not found: {}".format(tmp_bin))
            
            h = hashlib.md5(open(tmp_bin, 'rb').read()).hexdigest()
            container_path = os.path.join(self.save_path, h + '_container')
            
            if not os.path.exists(container_path):
                import shutil
                shutil.move(tmp_dir, container_path)
                shutil.move(tmp_bin, os.path.join(container_path, h))
            
            mutated_binary = os.path.join(container_path, h)
            logger.info("Mutation successful: {}".format(mutated_binary))
            
            return mutated_binary, h
            
        except Exception as e:
            logger.error("Mutation failed: {}".format(e))
            return None, None
    
    def evaluate(self, mutated_binary, checkdict):
        """
        
        """
        try:
            mutated_func_addr = None
            if self.detection_method == "safe":
                if self.original_func_addr is None:
                    self.original_func_addr = self._resolve_original_addr()
                # print(f"[evaluate]:mutated_binary: {mutated_binary}")
                mutated_func_addr, _ = self._resolve_mutated_address(mutated_binary)
                # print(f"[evaluate]:mutated_func_addr: {mutated_func_addr}")
            score, grad = run_one(
                self.original_binary,
                mutated_binary,
                self.model_original,
                checkdict,
                self.function_name,
                detection_method=self.detection_method,
                asm_work_dir=self._asm_work_dir,
                original_asm_cache=self._original_asm_cache,
                original_func_addr=self.original_func_addr,
                mutated_func_addr=mutated_func_addr,
                safe_checkpoint_dir=self.safe_checkpoint_dir,
                safe_i2v_dir=self.safe_i2v_dir,
                safe_use_gpu=self.safe_use_gpu,
                safe_cache=self.safe_cache,
                jtrans_model_dir=self.jtrans_model_dir,
                jtrans_tokenizer_dir=self.jtrans_tokenizer_dir,
                jtrans_use_gpu=self.jtrans_use_gpu,
                jtrans_cache=self._jtrans_cache,
                uniasm_root_dir=self.uniasm_root_dir,
                uniasm_model_path=self.uniasm_model_path,
                uniasm_vocab_path=self.uniasm_vocab_path,
                uniasm_use_gpu=self.uniasm_use_gpu,
                uniasm_cache=self._uniasm_cache,
            )
            if self.detection_method == "safe":
                logger.success(f"[SAFE] eval_score={score}")
            elif self.detection_method == "jtrans":
                logger.success(f"[JTRANS] eval_score={score}")
            elif self.detection_method == "uniasm":
                logger.success(f"[UNIASM] eval_score={score}")
            else:
                logger.debug(f"[ASM2VEC] eval_score={score}")
            if score is None or grad is None:
                logger.warning("Evaluation returned None")
                return 1.0, 0.0
            
            return abs(score), abs(grad)
            
        except Exception as e:
            logger.error("Evaluation failed: {}".format(e))
            return 1.0, 0.0
    
    def step(self, action, loc_idx):
        """
        
        
        """
        # input("Press Enter to continue step...")
        self.step_count += 1
        prev_score = self.mutation_history[-1]['score'] if self.mutation_history else 1.0
        target_addr = None

        loc_valid = False
        if self.current_critical_blocks:
            if 0 <= loc_idx < len(self.current_critical_blocks):
                target_addr = self.current_critical_blocks[loc_idx]
                loc_valid = True
            elif not self.strict_invalid_loc and self.current_all_blocks:
                target_addr = random.choice(self.current_all_blocks)
                loc_valid = True
        else:
            if self.current_all_blocks:
                target_addr = random.choice(self.current_all_blocks)
                loc_valid = True

        if not loc_valid and self.current_critical_blocks and self.strict_invalid_loc:
            logger.debug(
                f"Invalid loc_idx={loc_idx} for top_blocks={len(self.current_critical_blocks)}; strict penalty."
            )
            self.invalid_loc_streak += 1
            self.no_change_streak += 1
            state = self.extract_features(self.current_binary)
            reward = self.compute_reward_v2(
                prev_score,
                prev_score,
                self.step_count,
                invalid_loc=True,
                no_change=True,
                no_change_streak=self.no_change_streak,
                invalid_streak=self.invalid_loc_streak,
            )
            done = self.step_count >= self.max_steps
            info = {
                'score': prev_score,
                'grad': 0.0,
                'step': self.step_count,
                'binary': self.current_binary,
                'target_func': self.function_name,
                'loc_valid': False,
                'no_change': True,
                'no_change_streak': self.no_change_streak,
                'invalid_loc_streak': self.invalid_loc_streak,
                'score_delta': 0.0,
                'error': 'invalid_loc',
            }
            return state, reward, done, info

        mutated_binary, hash_val = self.apply_mutation(self.current_binary, action, target_addr)
        logger.info(f"[step] apply_mutation returned, step={self.step_count}")
        # input("press enter to continue")
        if mutated_binary is None:
            logger.warning("Mutation failed, will reset environment and switch to new file")
            state = self.extract_features(self.current_binary)
            return state, -10.0, True, {
                'error': 'mutation_failed',
                'should_reset': True,
                'score': 1.0,
                'grad': 0.0
            }
        
        checkdict = {}
        score, grad = self.evaluate(mutated_binary, checkdict)
        
        self.current_binary = mutated_binary
        self.mutation_history.append({
            'step': self.step_count,
            'action': action,
            'binary': mutated_binary,
            'hash': hash_val,
            'score': score,
            'grad': grad
        })
        
        state = self.extract_features(mutated_binary)
        
        score_delta = prev_score - score
        no_change = abs(score_delta) <= self.no_change_eps
        if no_change:
            self.no_change_streak += 1
        else:
            self.no_change_streak = 0
        if loc_valid:
            self.invalid_loc_streak = 0
        else:
            self.invalid_loc_streak += 1
        reward = self.compute_reward_v2(
            prev_score,
            score,
            self.step_count,
            invalid_loc=not loc_valid,
            no_change=no_change,
            no_change_streak=self.no_change_streak,
            invalid_streak=self.invalid_loc_streak,
        )
        # reward = self.compute_reward(score, grad)
        
        done = score < self.target_score or self.step_count >= self.max_steps

        info = {
            'score': score,
            'grad': grad,
            'step': self.step_count,
            'binary': mutated_binary,
            'target_func': self.function_name,
            'loc_valid': loc_valid,
            'no_change': no_change,
            'no_change_streak': self.no_change_streak,
            'invalid_loc_streak': self.invalid_loc_streak,
            'score_delta': score_delta,
        }
        
        if done:
            s_id = self.idx_to_id[self.current_sample_idx]
            final_score = info.get('score', 1.0)
            is_success = 1 if final_score < self.target_score else 0
            
            self.sample_history[s_id].append(is_success)
            
            
            history = self.sample_history[s_id]
            current_rate = sum(history) / len(history)
            new_weight = 1.0 + (1.0 - current_rate) * 2.0
            
            self.sample_weights[self.current_sample_idx] = new_weight

            best_score = self.sample_best_score.get(s_id)
            if is_success or best_score is None or final_score < (best_score - self.progress_eps):
                self.sample_best_score[s_id] = final_score
                self.sample_no_progress[s_id] = 0
            else:
                self.sample_no_progress[s_id] = self.sample_no_progress.get(s_id, 0) + 1

        
        return state, reward, done, info




    def compute_reward_v2(self, prev_score, current_score, step_count,
                          invalid_loc=False, no_change=False,
                          no_change_streak=0, invalid_streak=0):
        """Compute reward"""
        total_reward = 0.0
        diff = prev_score - current_score
       
        if diff > self.progress_reward_eps:
            incremental = diff * self.incremental_scale
            rel_drop = diff / max(prev_score, 1e-6)
            drop_bonus = min(self.drop_bonus_cap, rel_drop * self.drop_bonus_scale)
            total_reward += drop_bonus
            total_reward += self.effective_mutation_bonus
        elif diff < -self.progress_reward_eps:
            incremental = diff * self.incremental_scale
        else:
            incremental = 0.0
            no_change = True

        total_reward += incremental * self.reward_weights['incremental']

        if current_score < self.target_score:
            base_reward = self.ultimate_base_reward
            quality_bonus = (self.target_score - current_score) * self.ultimate_quality_scale
            efficiency_bonus = max(0, (self.max_steps - step_count) * self.ultimate_efficiency_scale)      # max_step - step_count
            
            ultimate = base_reward + quality_bonus + efficiency_bonus

            total_reward += ultimate * self.reward_weights['ultimate']

        penalty = 0.0
        step_ratio = step_count / max(float(self.max_steps), 1.0)
        if step_ratio < 0.33:
            time_penalty = self.time_penalty_schedule[0]
        elif step_ratio < 0.66:
            time_penalty = self.time_penalty_schedule[1]
        else:
            time_penalty = self.time_penalty_schedule[2]

        if no_change:
            s = max(int(no_change_streak), 1)
            if s <= 1:
                factor = self.no_change_penalty_factors[0]
            elif s <= 3:
                factor = self.no_change_penalty_factors[1]
            elif s <= 6:
                factor = self.no_change_penalty_factors[2]
            else:
                factor = self.no_change_penalty_factors[3]
            penalty += self.no_change_penalty * factor

        if invalid_loc:
            s = max(int(invalid_streak), 1)
            if s <= 1:
                factor = self.invalid_loc_penalty_factors[0]
            elif s <= 3:
                factor = self.invalid_loc_penalty_factors[1]
            else:
                factor = self.invalid_loc_penalty_factors[2]
            penalty += self.invalid_loc_penalty * factor

        penalty += time_penalty
        penalty = min(penalty, self.penalty_cap)


        total_reward -= penalty * self.reward_weights['penalty']
        
        clipped = float(np.clip(total_reward, -50.0, 100.0))
        self._record_reward_clip(total_reward, clipped)
        return clipped

    def _record_reward_clip(self, raw_reward, clipped_reward):
        self._reward_clip_total += 1
        if raw_reward > 80.0:
            self._reward_clip_hi += 1
        elif raw_reward < -40.0:
            self._reward_clip_lo += 1

        if self.reward_clip_log_interval > 0 and self._reward_clip_total % self.reward_clip_log_interval == 0:
            total = self._reward_clip_total
            hi_ratio = self._reward_clip_hi / total
            lo_ratio = self._reward_clip_lo / total
            logger.info(
                f"[reward_clip] total={total} hi={self._reward_clip_hi} ({hi_ratio:.1%}) "
                f"lo={self._reward_clip_lo} ({lo_ratio:.1%})"
            )

    def _refresh_current_difficulty(self):
        if self.current_sample_data is None:
            self.current_difficulty = 0.5
            return
        s_id = self.idx_to_id[self.current_sample_idx]
        history = self.sample_history.get(s_id, [])
        if len(history) > 0:
            success_rate = sum(history) / len(history)
            self.current_difficulty = 1.0 - success_rate
            self.current_difficulty = max(0.1, self.current_difficulty)
        else:
            self.current_difficulty = 0.5

    def _adaptive_hold_limit(self):
        if not self.adaptive_hold:
            return max(1, int(self.sample_hold_interval))
        hold = int(round(self.hold_min + self.current_difficulty * (self.hold_max - self.hold_min)))
        return max(self.hold_min, min(self.hold_max, hold))

    def _switch_next_target(self):
        """
        """
        probs = self.sample_weights / np.sum(self.sample_weights)
        self.current_sample_idx = np.random.choice(len(self.dataset), p=probs)
        self.current_sample_data = self.dataset[self.current_sample_idx]

        self.episodes_on_current = 0
        # Reset cached function address when switching targets.
        self.original_func_addr = None

        self._refresh_current_difficulty()
        self.current_hold_limit = self._adaptive_hold_limit()

        self.original_binary = self.current_sample_data['binary_path']
        self.function_name = self.current_sample_data['func_name']

    def reset(self, force_switch=False):
        """
        
        """
        if force_switch:
            self._switch_next_target()
            logger.warning(f"🔄 FORCE SWITCH (Error Recovery) -> {os.path.basename(self.original_binary)}::{self.function_name}")
            logger.warning(f"   Version: {self.current_sample_data.get('version')} | Opt: {self.current_sample_data.get('opt_level')}")
        elif self.current_sample_data is None:
            self._switch_next_target()
            logger.success(f"🔄 SWITCH TARGET -> {os.path.basename(self.original_binary)}::{self.function_name}")
            logger.success(f"   Version: {self.current_sample_data.get('version')} | Opt: {self.current_sample_data.get('opt_level')}")
        else:
            self._refresh_current_difficulty()
            self.current_hold_limit = self._adaptive_hold_limit()
            s_id = self.idx_to_id[self.current_sample_idx]
            stall_count = self.sample_no_progress.get(s_id, 0)
            should_switch = (
                self.episodes_on_current >= self.current_hold_limit or
                stall_count >= self.stall_limit
            )
            if should_switch:
                self._switch_next_target()
                reason = "stall" if stall_count >= self.stall_limit else "hold"
                logger.success(
                    f"🔄 SWITCH TARGET ({reason}) -> {os.path.basename(self.original_binary)}::{self.function_name} "
                    f"(hold={self.current_hold_limit}, stall={stall_count})"
                )
                logger.success(f"   Version: {self.current_sample_data.get('version')} | Opt: {self.current_sample_data.get('opt_level')}")
            else:
                self.episodes_on_current += 1
                logger.info(
                    f"🔄 KEEP TARGET ({self.episodes_on_current}/{self.current_hold_limit}) -> {self.function_name} "
                    f"(stall={stall_count})"
                )

        self.current_binary = self.original_binary
        self.mutation_history = []
        self.step_count = 0
        self.no_change_streak = 0
        self.invalid_loc_streak = 0
        
        state = self.extract_features(self.original_binary)
        return state

    def get_loc_mask(self, n_locs=3):
        """
        """
        try:
            n_locs = int(n_locs)
        except Exception:
            n_locs = 3
        if n_locs <= 0:
            return []
        if not self.current_critical_blocks:
            return [1] * n_locs
        valid = min(len(self.current_critical_blocks), n_locs)
        return [1] * valid + [0] * (n_locs - valid)
    
    def clear_acfg_cache(self):
        """
        
        """
        logger.info("ACFG cache disabled, nothing to clean")
    
    def get_cache_stats(self):
        """
        
        """
        return {
            'cache_size': 0,
            'cache_hits': 0,
            'cache_misses': 0,
            'hit_rate': 0.0
        }

if __name__ == '__main__':
    bin_path = './rl_framework/datasets/coreutils/bin/coreutils-8.15-O0/sort'
    DATASET_PATH = './rl_framework/utils/dataset_test.json'
    env = BinaryPerturbationEnv(save_path="/tmp/test_env", dataset_path=DATASET_PATH)
    state = env.extract_features_from_function(bin_path,'xstrtoumax')
    # print(len(state))
