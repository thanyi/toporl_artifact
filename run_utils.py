#!/usr/bin/env python3
"""
"""

import os
import sys
import pickle
import numpy as np
import pandas as pd
import ast
import subprocess
from loguru import logger
import random
import hashlib
import time
import tempfile
import shutil
import threading
from collections import OrderedDict

# Force transformers to skip TensorFlow; also drop any broken placeholder module.
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
if "tensorflow" in sys.modules and getattr(sys.modules["tensorflow"], "__spec__", None) is None:
    del sys.modules["tensorflow"]

logger.remove()
logger.add(sys.stderr, level="WARNING", format="{time:YYYY-MM-DD HH:mm:ss} | {level} | {message}")


# def only_success(record):
#     return record["level"].name == "SUCCESS"

# logger.add(
#     filter=only_success,
#     format="{time} | {level} | {message}"
# )

_asm2vec_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 
                             'detection_model', 'asm2vec-pytorch')
if _asm2vec_path not in sys.path:
    sys.path.insert(0, _asm2vec_path)

from scripts.compare_util import *
from scripts.bin2asm_util import *


# === Shared helpers ===
def _find_sym_to_addr(binary_path):
    """Best-effort lookup for sym_to_addr.pickle near a binary."""
    base_dir = os.path.dirname(os.path.abspath(binary_path))
    candidates = [
        os.path.join(base_dir, "sym_to_addr.pickle"),
        os.path.join(os.path.dirname(base_dir), "sym_to_addr.pickle"),
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    return None


def _load_sym_to_addr(path):
    try:
        return pickle.load(open(path, "rb"))
    except Exception as e:
        logger.warning(f"Failed to load sym_to_addr: {path}, {e}")
        return {}


def _normalize_addr(addr):
    """Return a hex string like 0x401000, or None."""
    if addr is None:
        return None
    try:
        if isinstance(addr, str):
            if addr.startswith("0x") or addr.startswith("0X"):
                return addr
            return hex(int(addr, 0))
        return hex(int(addr))
    except Exception:
        return None

def _normalize_addr_int(addr):
    """Return integer address, or None."""
    if addr is None:
        return None
    try:
        if isinstance(addr, str):
            return int(addr, 16) if addr.startswith("0x") or addr.startswith("0X") else int(addr, 0)
        return int(addr)
    except Exception:
        return None


def _resolve_function_addrs(
    original_binary,
    mutated_binary,
    function_name,
    simple_mode,
    original_func_addr=None,
    mutated_func_addr=None,
    sym_to_addr_path=None,
    sym_to_addr_map=None,
):
    """
    Resolve original/mutated function addresses using:
    - explicit addr params
    - sym_to_addr.pickle (maps original symbol -> current binary addr)

    NOTE: sym_to_addr is typically generated for mutated binaries, so it should
    be used to resolve mutated_addr, not original_addr. Original can fall back
    to name-based lookup when asm2vec extracts by function name.
    """
    addr_map = sym_to_addr_map
    if addr_map is None:
        if sym_to_addr_path and os.path.exists(sym_to_addr_path):
            addr_map = _load_sym_to_addr(sym_to_addr_path)
        else:
            auto_path = _find_sym_to_addr(original_binary)
            addr_map = _load_sym_to_addr(auto_path) if auto_path else {}

    original_addr = original_func_addr
    mutated_addr = mutated_func_addr
    if not simple_mode and function_name in addr_map and mutated_addr is None:
        mutated_addr = addr_map.get(function_name)

    # Fallback: try mapping near mutated binary for mutated_addr only.
    if not simple_mode and not addr_map:
        mutated_folder = os.path.dirname(mutated_binary)
        map_path = os.path.join(mutated_folder, "sym_to_addr.pickle")
        if os.path.exists(map_path):
            addr_map = _load_sym_to_addr(map_path)
            if function_name in addr_map and mutated_addr is None:
                mutated_addr = addr_map.get(function_name)

    return _normalize_addr(original_addr), _normalize_addr(mutated_addr), addr_map or {}


def prepare_original_asm(
    original_binary,
    function_name,
    asm_work_dir=None,
    original_func_addr=None,
    sym_to_addr_path=None,
    sym_to_addr_map=None,
    simple_mode=False,
    original_asm_cache=None,
):
    """Extract and cache original function asm once for reuse."""
    original_addr_hex, _mutated_addr_hex, _addr_map = _resolve_function_addrs(
        original_binary=original_binary,
        mutated_binary=original_binary,
        function_name=function_name,
        simple_mode=simple_mode,
        original_func_addr=original_func_addr,
        mutated_func_addr=None,
        sym_to_addr_path=sym_to_addr_path,
        sym_to_addr_map=sym_to_addr_map,
    )

    if asm_work_dir is None:
        asm_work_dir = tempfile.mkdtemp(prefix="asm2vec_", suffix="_tmp")
        need_cleanup = True
    else:
        need_cleanup = False
        os.makedirs(os.path.join(asm_work_dir, "original"), exist_ok=True)

    cache_key = (os.path.abspath(original_binary), function_name, original_addr_hex)
    if original_asm_cache is not None and cache_key in original_asm_cache:
        cached_path = original_asm_cache[cache_key]
        if cached_path and os.path.exists(cached_path):
            return cached_path, original_addr_hex, need_cleanup
        original_asm_cache.pop(cache_key, None)

    original_output_file = binfunc2asm(
        ipath=original_binary,
        target_func_name=function_name,
        opath=os.path.join(asm_work_dir, "original"),
        verbose=bool(os.environ.get("ASM2VEC_VERBOSE")),
        current_sym_addr=original_addr_hex,
    )
    if not original_output_file:
        logger.error(
            f"Failed to extract assembly for function {function_name} (addr={original_addr_hex})"
        )
        return None, original_addr_hex, need_cleanup

    if original_asm_cache is not None:
        original_asm_cache[cache_key] = original_output_file
    return original_output_file, original_addr_hex, need_cleanup


# === SAFE helpers (lazy import) ===


def _get_safe_paths(safe_root=None, checkpoint_dir=None, i2v_dir=None):
    base = safe_root or os.environ.get(
        "SAFE_ROOT",
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "detection_model", "SAFE"),
    )
    ckpt = checkpoint_dir or os.environ.get("SAFE_CHECKPOINT_DIR", os.path.join(base, "experiments", "output", "last_run"))
    i2v = i2v_dir or os.environ.get("SAFE_I2V_DIR", os.path.join(base, "data", "i2v"))
    return base, ckpt, i2v


def _get_safe_session(checkpoint_dir, i2v_dir, use_gpu=True, safe_cache=None):
    if safe_cache is not None:
        key = (checkpoint_dir, i2v_dir, bool(use_gpu))
        session_lock = safe_cache.setdefault("_session_lock", threading.Lock())
        with session_lock:
            sess = safe_cache.get("session")
            get_functions = safe_cache.get("get_functions")
            if sess is not None and safe_cache.get("session_key") == key and get_functions is not None:
                return sess, get_functions, False

            try:
                if sess is not None:
                    sess.close()
            except Exception:
                pass

    safe_root, _, _ = _get_safe_paths(checkpoint_dir=checkpoint_dir, i2v_dir=i2v_dir)
    if safe_root not in sys.path:
        sys.path.insert(0, safe_root)
    safe_parent = os.path.dirname(safe_root)
    if safe_parent not in sys.path:
        sys.path.insert(0, safe_parent)

    # Lazy import to avoid TF load when not needed.
    # inference_example.py lives at detection_model/inference_example.py (project-level file).
    from inference_example import SAFEInferenceSession, get_functions_from_binary

    sess = SAFEInferenceSession(checkpoint_dir, i2v_dir, use_gpu=use_gpu)
    if safe_cache is not None:
        session_lock = safe_cache.setdefault("_session_lock", threading.Lock())
        with session_lock:
            safe_cache["session"] = sess
            safe_cache["session_key"] = (checkpoint_dir, i2v_dir, bool(use_gpu))
            safe_cache["get_functions"] = get_functions_from_binary
            emb_cache = safe_cache.get("emb_cache")
            if not isinstance(emb_cache, OrderedDict):
                emb_cache = OrderedDict(emb_cache or {})
                safe_cache["emb_cache"] = emb_cache
            instr_cache = safe_cache.get("instr_cache")
            if not isinstance(instr_cache, OrderedDict):
                instr_cache = OrderedDict(instr_cache or {})
                safe_cache["instr_cache"] = instr_cache
            safe_cache.setdefault("_cache_lock", threading.Lock())
            safe_cache.setdefault("_infer_lock", threading.Lock())
            try:
                emb_cache_max = int(safe_cache.get("emb_cache_max", os.environ.get("SAFE_EMB_CACHE_MAX", "1024")))
            except Exception:
                emb_cache_max = 1024
            try:
                instr_cache_max = int(
                    safe_cache.get("instr_cache_max", os.environ.get("SAFE_INSTR_CACHE_MAX", "2048"))
                )
            except Exception:
                instr_cache_max = 2048
            safe_cache["emb_cache_max"] = max(0, emb_cache_max)
            safe_cache["instr_cache_max"] = max(0, instr_cache_max)
            return sess, get_functions_from_binary, False

    return sess, get_functions_from_binary, True


# === jTrans helpers (lazy import) ===


def _get_jtrans_paths(model_dir=None, tokenizer_dir=None):
    def _looks_like_jtrans_root(path):
        return bool(path) and os.path.isfile(os.path.join(path, "readidadata.py"))

    def _infer_root_from_model(path):
        # e.g. /x/jTrans/models/jTrans-finetune -> /x/jTrans
        if not path:
            return None
        p = os.path.abspath(path)
        if os.path.basename(os.path.dirname(p)) == "models":
            return os.path.dirname(os.path.dirname(p))
        return os.path.dirname(p)

    def _infer_root_from_tokenizer(path):
        # e.g. /x/jTrans/jtrans_tokenizer -> /x/jTrans
        if not path:
            return None
        return os.path.dirname(os.path.abspath(path))

    base_default = os.path.join(os.path.dirname(os.path.abspath(__file__)), "detection_model", "jTrans")
    base = os.environ.get("JTRANS_ROOT", base_default)

    model = model_dir or os.environ.get(
        "JTRANS_MODEL_DIR", os.path.join(base, "models", "jTrans-finetune")
    )
    tokenizer = tokenizer_dir or os.environ.get(
        "JTRANS_TOKENIZER_DIR", os.path.join(base, "jtrans_tokenizer")
    )

    if not _looks_like_jtrans_root(base):
        for cand in (_infer_root_from_model(model), _infer_root_from_tokenizer(tokenizer), base_default):
            if _looks_like_jtrans_root(cand):
                base = cand
                break

    return base, model, tokenizer


def _get_jtrans_session(model_dir, tokenizer_dir, use_gpu=True, jtrans_cache=None):
    os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
    if "tensorflow" in sys.modules and getattr(sys.modules["tensorflow"], "__spec__", None) is None:
        del sys.modules["tensorflow"]
    if jtrans_cache is not None:
        key = (model_dir, tokenizer_dir, bool(use_gpu))
        session_lock = jtrans_cache.setdefault("_session_lock", threading.Lock())
        with session_lock:
            model = jtrans_cache.get("model")
            tokenizer = jtrans_cache.get("tokenizer")
            device = jtrans_cache.get("device")
            if model is not None and tokenizer is not None and jtrans_cache.get("session_key") == key:
                return model, tokenizer, device

    try:
        import torch
        try:
            from transformers import BertTokenizer, BertModel
        except Exception:
            from transformers.models.bert.tokenization_bert import BertTokenizer
            from transformers.models.bert.modeling_bert import BertModel
    except Exception as e:
        logger.error(f"jTrans dependency missing: {e}")
        return None, None, None

    class BinBertModel(BertModel):
        def __init__(self, config, add_pooling_layer=True):
            super().__init__(config)
            self.config = config
            self.embeddings.position_embeddings = self.embeddings.word_embeddings

    device = "cuda" if use_gpu and torch.cuda.is_available() else "cpu"
    model = BinBertModel.from_pretrained(model_dir)
    model.eval()
    model.to(device)
    tokenizer = BertTokenizer.from_pretrained(tokenizer_dir)
    if jtrans_cache is not None:
        session_lock = jtrans_cache.setdefault("_session_lock", threading.Lock())
        with session_lock:
            jtrans_cache["model"] = model
            jtrans_cache["tokenizer"] = tokenizer
            jtrans_cache["device"] = device
            jtrans_cache["session_key"] = (model_dir, tokenizer_dir, bool(use_gpu))
            emb_cache = jtrans_cache.get("emb_cache")
            if not isinstance(emb_cache, OrderedDict):
                emb_cache = OrderedDict(emb_cache or {})
                jtrans_cache["emb_cache"] = emb_cache
            try:
                emb_cache_max = int(
                    jtrans_cache.get("emb_cache_max", os.environ.get("JTRANS_EMB_CACHE_MAX", "512"))
                )
            except Exception:
                emb_cache_max = 512
            jtrans_cache["emb_cache_max"] = max(0, emb_cache_max)
    return model, tokenizer, device


def _get_uniasm_paths(root_dir=None, model_path=None, vocab_path=None):
    base = root_dir or os.environ.get(
        "UNIASM_ROOT",
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "detection_model", "UniASM"),
    )
    model = model_path or os.environ.get(
        "UNIASM_MODEL_PATH",
        os.path.join(base, "data", "uniasm_base.h5"),
    )
    vocab = vocab_path or os.environ.get(
        "UNIASM_VOCAB_PATH",
        os.path.join(base, "data", "vocab_base.txt"),
    )
    return base, model, vocab


def _prepare_uniasm_import_path(uniasm_root):
    if not uniasm_root:
        return
    old_utils = sys.modules.get("utils")
    old_utils_file = os.path.abspath(getattr(old_utils, "__file__", "")) if old_utils else ""
    uniasm_prefix = os.path.abspath(uniasm_root) + os.sep
    if old_utils and old_utils_file and not old_utils_file.startswith(uniasm_prefix):
        for mod in list(sys.modules.keys()):
            if mod == "utils" or mod.startswith("utils."):
                sys.modules.pop(mod, None)
    if uniasm_root not in sys.path:
        sys.path.insert(0, uniasm_root)


def _get_uniasm_session(
    root_dir,
    model_path,
    vocab_path,
    use_gpu=True,
    uniasm_cache=None,
):
    if uniasm_cache is not None:
        key = (root_dir, model_path, vocab_path, bool(use_gpu))
        session_lock = uniasm_cache.setdefault("_session_lock", threading.Lock())
        with session_lock:
            sess = uniasm_cache.get("session")
            if sess is not None and uniasm_cache.get("session_key") == key:
                return sess

    _prepare_uniasm_import_path(root_dir)
    try:
        from utils.vocab import (
            check_vocab,
            generate_embeddings,
            init_tokenizer,
            load_asmfile,
        )
        from utils.model import load_weights_uniasm
        import tensorflow as tf
    except Exception as e:
        logger.error(f"UniASM dependency missing/import failed: {e}")
        return None

    try:
        if not use_gpu:
            tf.config.set_visible_devices([], "GPU")
    except Exception:
        pass

    config_json = """
{
    "hidden_act": "gelu",
    "hidden_size": 516,
    "intermediate_size": 3072,
    "max_position_embeddings": 256,
    "num_hidden_layers": 4,
    "vocab_size": 21000,
    "num_attention_heads": 12
}
"""
    model = load_weights_uniasm(model_path, config_json)
    tokenizer = init_tokenizer(vocab_path)
    session = {
        "model": model,
        "tokenizer": tokenizer,
        "load_asmfile": load_asmfile,
        "check_vocab": check_vocab,
        "generate_embeddings": generate_embeddings,
        "vocab_path": vocab_path,
    }

    if uniasm_cache is not None:
        session_lock = uniasm_cache.setdefault("_session_lock", threading.Lock())
        with session_lock:
            uniasm_cache["session"] = session
            uniasm_cache["session_key"] = (root_dir, model_path, vocab_path, bool(use_gpu))
            emb_cache = uniasm_cache.get("emb_cache")
            if not isinstance(emb_cache, OrderedDict):
                emb_cache = OrderedDict(emb_cache or {})
                uniasm_cache["emb_cache"] = emb_cache
            uniasm_cache.setdefault("_cache_lock", threading.Lock())
            uniasm_cache.setdefault("_infer_lock", threading.Lock())
            try:
                emb_cache_max = int(
                    uniasm_cache.get("emb_cache_max", os.environ.get("UNIASM_EMB_CACHE_MAX", "512"))
                )
            except Exception:
                emb_cache_max = 512
            uniasm_cache["emb_cache_max"] = max(0, emb_cache_max)
    return session


def _uniasm_embed_from_asm(asm_path, session, uniasm_cache=None):
    if not asm_path or not os.path.exists(asm_path) or session is None:
        return None

    cache_key = None
    if uniasm_cache is not None:
        try:
            cache_key = (os.path.abspath(asm_path), os.path.getmtime(asm_path))
            cache_lock = uniasm_cache.setdefault("_cache_lock", threading.Lock())
            with cache_lock:
                emb_cache = uniasm_cache.get("emb_cache")
                if not isinstance(emb_cache, OrderedDict):
                    emb_cache = OrderedDict(emb_cache or {})
                    uniasm_cache["emb_cache"] = emb_cache
                if cache_key in emb_cache:
                    emb = emb_cache.pop(cache_key)
                    emb_cache[cache_key] = emb
                    return emb
        except Exception:
            cache_key = None

    infer_lock = uniasm_cache.setdefault("_infer_lock", threading.Lock()) if uniasm_cache is not None else None
    if infer_lock is not None:
        with infer_lock:
            funcs = session["load_asmfile"](asm_path)
            if not funcs or len(funcs) != 1:
                return None
            session["check_vocab"](session["vocab_path"], funcs)
            session["generate_embeddings"](
                session["tokenizer"], session["model"], funcs, "liner", b_num=True
            )
    else:
        funcs = session["load_asmfile"](asm_path)
        if not funcs or len(funcs) != 1:
            return None
        session["check_vocab"](session["vocab_path"], funcs)
        session["generate_embeddings"](
            session["tokenizer"], session["model"], funcs, "liner", b_num=True
        )

    emb = np.asarray(funcs[0].embedding, dtype=np.float32)
    if emb.ndim != 1 or emb.size == 0:
        return None

    if uniasm_cache is not None and cache_key is not None:
        cache_lock = uniasm_cache.setdefault("_cache_lock", threading.Lock())
        with cache_lock:
            emb_cache = uniasm_cache.get("emb_cache")
            if not isinstance(emb_cache, OrderedDict):
                emb_cache = OrderedDict(emb_cache or {})
                uniasm_cache["emb_cache"] = emb_cache
            emb_cache[cache_key] = emb
            try:
                emb_cache_max = int(
                    uniasm_cache.get("emb_cache_max", os.environ.get("UNIASM_EMB_CACHE_MAX", "512"))
                )
            except Exception:
                emb_cache_max = 512
            if emb_cache_max <= 0:
                emb_cache.clear()
            else:
                while len(emb_cache) > emb_cache_max:
                    emb_cache.popitem(last=False)
    return emb


def _jtrans_tokens_from_asm(asm_path):
    try:
        from readidadata import parse_asm
    except Exception as e:
        try:
            from detection_model.jTrans.readidadata import parse_asm
        except Exception:
            return []

    tokens = []
    try:
        with open(asm_path, "r", errors="ignore") as f:
            for raw in f:
                line = raw.strip()
                if not line or line.endswith(":"):
                    continue
                operator, op1, op2, op3, _ann = parse_asm(line)
                if operator:
                    tokens.append(operator)
                if op1:
                    tokens.append(op1)
                if op2:
                    tokens.append(op2)
                if op3:
                    tokens.append(op3)
    except Exception as e:
    return tokens


def _jtrans_embed_from_asm(asm_path, model, tokenizer, device, jtrans_cache=None):
    try:
        import torch
    except Exception as e:
        return None

    cache_key = None
    if jtrans_cache is not None:
        try:
            cache_key = (os.path.abspath(asm_path), os.path.getmtime(asm_path))
            cache_lock = jtrans_cache.setdefault("_cache_lock", threading.Lock())
            with cache_lock:
                emb_cache = jtrans_cache.get("emb_cache")
                if not isinstance(emb_cache, OrderedDict):
                    emb_cache = OrderedDict(emb_cache or {})
                    jtrans_cache["emb_cache"] = emb_cache
                if cache_key in emb_cache:
                    emb = emb_cache.pop(cache_key)
                    emb_cache[cache_key] = emb
                    return emb
        except Exception:
            cache_key = None

    tokens = _jtrans_tokens_from_asm(asm_path)
    if not tokens:
        return None
    text = " ".join(tokens)
    encoded = tokenizer(
        [text],
        add_special_tokens=True,
        max_length=512,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    )
    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded["attention_mask"].to(device)
    with torch.no_grad():
        output = model(input_ids=input_ids, attention_mask=attention_mask)
        emb = output.pooler_output[0].detach().cpu().numpy()

    if jtrans_cache is not None and cache_key is not None:
        cache_lock = jtrans_cache.setdefault("_cache_lock", threading.Lock())
        with cache_lock:
            emb_cache = jtrans_cache.get("emb_cache")
            if not isinstance(emb_cache, OrderedDict):
                emb_cache = OrderedDict(emb_cache or {})
                jtrans_cache["emb_cache"] = emb_cache
            emb_cache[cache_key] = emb
            try:
                emb_cache_max = int(
                    jtrans_cache.get("emb_cache_max", os.environ.get("JTRANS_EMB_CACHE_MAX", "512"))
                )
            except Exception:
                emb_cache_max = 512
            if emb_cache_max <= 0:
                emb_cache.clear()
            else:
                while len(emb_cache) > emb_cache_max:
                    emb_cache.popitem(last=False)
    return emb


def _safe_get_embedding(
    binary_path,
    addr_int,
    checkpoint_dir,
    i2v_dir,
    use_gpu=True,
    safe_cache=None,
    session=None,
    get_functions=None,
):
    SAFE_INSTR_MAX_LEN = 150

    cache_key = (os.path.abspath(binary_path), addr_int)
    if safe_cache is not None:
        cache_lock = safe_cache.setdefault("_cache_lock", threading.Lock())
        with cache_lock:
            emb_cache = safe_cache.get("emb_cache")
            if not isinstance(emb_cache, OrderedDict):
                emb_cache = OrderedDict(emb_cache or {})
                safe_cache["emb_cache"] = emb_cache
            if cache_key in emb_cache:
                emb = emb_cache.pop(cache_key)
                emb_cache[cache_key] = emb
                return emb

    if session is None or get_functions is None:
        session, get_functions, _ephemeral = _get_safe_session(
            checkpoint_dir, i2v_dir, use_gpu=use_gpu, safe_cache=safe_cache
        )

    if safe_cache is not None:
        cache_lock = safe_cache.setdefault("_cache_lock", threading.Lock())
        with cache_lock:
            instr_cache = safe_cache.get("instr_cache")
            if not isinstance(instr_cache, OrderedDict):
                instr_cache = OrderedDict(instr_cache or {})
                safe_cache["instr_cache"] = instr_cache
            instr = instr_cache.get(cache_key)
            if instr is not None:
                instr_cache.move_to_end(cache_key)
    else:
        instr = None

    if instr is None:
        infer_lock = safe_cache.setdefault("_infer_lock", threading.Lock()) if safe_cache is not None else None
        if infer_lock is not None:
            with infer_lock:
                instr_list = get_functions(binary_path, addr_int)
        else:
            instr_list = get_functions(binary_path, addr_int)
        instr = instr_list[0] if instr_list else None
        if instr is not None:
            try:
                if len(instr) > SAFE_INSTR_MAX_LEN:
                    instr = instr[:SAFE_INSTR_MAX_LEN]
            except Exception:
                pass
        if safe_cache is not None:
            cache_lock = safe_cache.setdefault("_cache_lock", threading.Lock())
            with cache_lock:
                instr_cache = safe_cache.get("instr_cache")
                if not isinstance(instr_cache, OrderedDict):
                    instr_cache = OrderedDict(instr_cache or {})
                    safe_cache["instr_cache"] = instr_cache
                instr_cache[cache_key] = instr
                try:
                    instr_cache_max = int(
                        safe_cache.get("instr_cache_max", os.environ.get("SAFE_INSTR_CACHE_MAX", "2048"))
                    )
                except Exception:
                    instr_cache_max = 2048
                if instr_cache_max <= 0:
                    instr_cache.clear()
                else:
                    while len(instr_cache) > instr_cache_max:
                        instr_cache.popitem(last=False)

    if instr is None:
        return None

    infer_lock = safe_cache.setdefault("_infer_lock", threading.Lock()) if safe_cache is not None else None
    if infer_lock is not None:
        with infer_lock:
            emb = session.get_embedding(instr, verbose=False)
    else:
        emb = session.get_embedding(instr, verbose=False)
    if safe_cache is not None:
        cache_lock = safe_cache.setdefault("_cache_lock", threading.Lock())
        with cache_lock:
            emb_cache = safe_cache.get("emb_cache")
            if not isinstance(emb_cache, OrderedDict):
                emb_cache = OrderedDict(emb_cache or {})
                safe_cache["emb_cache"] = emb_cache
            emb_cache[cache_key] = emb
            try:
                emb_cache_max = int(safe_cache.get("emb_cache_max", os.environ.get("SAFE_EMB_CACHE_MAX", "1024")))
            except Exception:
                emb_cache_max = 1024
            if emb_cache_max <= 0:
                emb_cache.clear()
            else:
                while len(emb_cache) > emb_cache_max:
                    emb_cache.popitem(last=False)
    return emb

def run_one(
    original_binary,
    mutated_binary,
    model_original,
    checkdict,
    function_name,
    detection_method="asm2vec",
    asm_work_dir=None,
    original_asm_cache=None,
    simple_mode=False,
    original_func_addr=None,
    mutated_func_addr=None,
    sym_to_addr_path=None,
    sym_to_addr_map=None,
    safe_checkpoint_dir=None,
    safe_i2v_dir=None,
    safe_use_gpu=True,
    original_asm_path=None,
    mutated_asm_cache=None,
    safe_cache=None,
    jtrans_model_dir=None,
    jtrans_tokenizer_dir=None,
    jtrans_use_gpu=True,
    jtrans_cache=None,
    uniasm_root_dir=None,
    uniasm_model_path=None,
    uniasm_vocab_path=None,
    uniasm_use_gpu=True,
    uniasm_cache=None,
):
    """
    Evaluate similarity between the original and mutated binaries.

    Args:
        original_binary: path to the original binary
        mutated_binary: path to the mutated binary
        model_original: pretrained model object (unused, kept for interface compatibility)
        checkdict: function mapping dict (not used when simple_mode=True)
        function_name: target function name
        simple_mode: simple mode — extract assembly directly by function name, no pickle file needed
        detection_method: "asm2vec" / "safe" / "jtrans" / "uniasm"
        *_func_addr: optional function address (takes priority over symbol name)
        sym_to_addr_*: optional mapping file/dict for resolving mutated addresses
        safe_*: checkpoint and i2v directory required by the SAFE model
        original_asm_path: optional path to cached original assembly (for reuse)
        mutated_asm_cache: optional dict caching mutated function assembly
        safe_cache: optional SAFE cache dict (session/embedding/instr)
        jtrans_*: jTrans model and tokenizer paths/flags
        jtrans_cache: optional jTrans cache dict (model/tokenizer/emb)
        uniasm_*: UniASM paths/flags
        uniasm_cache: optional UniASM cache dict (session/embedding)

    Returns:
        score: cosine similarity (float) in [0, 1]; lower means less similar
        grad: gradient value (float) — always returns 0.0
    """
    try:
        
        if not os.path.exists(original_binary):
            return None, None
        
        if not os.path.exists(mutated_binary):
            return None, None
        
        # Resolve addresses once (shared by asm2vec/safe).
        original_addr_hex, mutated_addr_hex, _addr_map = _resolve_function_addrs(
            original_binary=original_binary,
            mutated_binary=mutated_binary,
            function_name=function_name,
            simple_mode=simple_mode,
            original_func_addr=original_func_addr,
            mutated_func_addr=mutated_func_addr,
            sym_to_addr_path=sym_to_addr_path,
            sym_to_addr_map=sym_to_addr_map,
        )

        if detection_method == "asm2vec":
            logger.info(f"[*] detection_method: {detection_method}")
            
            if simple_mode and original_addr_hex:
                logger.info(f"[*] simple_mode: using mapped addr {original_addr_hex}")
            elif simple_mode:
                logger.info(f"[*] simple_mode: using function name directly")
            logger.info(f"[*] original_addr: {original_addr_hex}")
            logger.info(f"[*] mutated_addr: {mutated_addr_hex}")
            
            if asm_work_dir is None:
                asm_work_dir = tempfile.mkdtemp(prefix='asm2vec_', suffix='_tmp')
                need_cleanup = True
            else:
                need_cleanup = False
                os.makedirs(os.path.join(asm_work_dir, 'mutated'), exist_ok=True)
                if original_asm_path is None:
                    os.makedirs(os.path.join(asm_work_dir, 'original'), exist_ok=True)
            
            try:
                if original_asm_path:
                    if not os.path.exists(original_asm_path):
                        return None, None
                    original_asm = original_asm_path
                else:
                    cache_key = (os.path.abspath(original_binary), function_name, original_addr_hex)
                    if original_asm_cache is not None and cache_key in original_asm_cache:
                        original_asm = original_asm_cache[cache_key]
                    else:
                        original_output_file = binfunc2asm(
                            ipath=original_binary,
                            target_func_name=function_name,
                            opath=os.path.join(asm_work_dir, 'original'), 
                            verbose=bool(os.environ.get("ASM2VEC_VERBOSE")),
                            current_sym_addr=original_addr_hex
                        )
                        if not original_output_file:
                            logger.error(
                                f"(addr={original_addr_hex})"
                            )
                            logger.error(
                            )
                            return None, None
                        original_asm = original_output_file
                        if original_asm_cache is not None:
                            original_asm_cache[cache_key] = original_asm
                
                mutate_output_file = None
                mutate_cache_key = None
                if mutated_asm_cache is not None:
                    mutate_cache_key = (
                        os.path.abspath(mutated_binary),
                        function_name,
                        mutated_addr_hex,
                    )
                    mutate_output_file = mutated_asm_cache.get(mutate_cache_key)
                    if mutate_output_file and not os.path.exists(mutate_output_file):
                        mutate_output_file = None
                        mutated_asm_cache.pop(mutate_cache_key, None)

                if mutate_output_file is None:
                    mutate_output_file = binfunc2asm(
                        ipath=mutated_binary,
                        target_func_name=function_name,
                        opath=os.path.join(asm_work_dir, 'mutated'),
                        verbose=bool(os.environ.get("ASM2VEC_VERBOSE")),
                        current_sym_addr=mutated_addr_hex
                    )
                    if not mutate_output_file:
                        logger.error(
                            f"(addr={mutated_addr_hex})"
                        )
                        logger.error(
                            mutated_binary,
                            os.path.exists(mutated_binary),
                            sym_to_addr_path,
                            simple_mode,
                        )
                        return None, None
                    if mutated_asm_cache is not None and mutate_cache_key is not None:
                        mutated_asm_cache[mutate_cache_key] = mutate_output_file
                score = compare_functions(original_asm, mutate_output_file)
                grad = 0.0
                
                if mutated_asm_cache is None:
                    try:
                        os.remove(mutate_output_file)
                    except Exception as e:
                
                return abs(score), abs(grad)
            finally:
                if need_cleanup:
                    try:
                        shutil.rmtree(asm_work_dir)
                    except Exception as e:
        elif detection_method == "safe":
            logger.info(f"[*] detection_method: {detection_method}")
            if original_addr_hex is None or mutated_addr_hex is None:
                logger.error(
                    f"original={original_addr_hex}, mutated={mutated_addr_hex}"
                )
                return None, None

            safe_root, ckpt_dir, i2v_dir = _get_safe_paths(
                checkpoint_dir=safe_checkpoint_dir,
                i2v_dir=safe_i2v_dir,
            )
            if not os.path.isdir(ckpt_dir) or not os.path.isdir(i2v_dir):
                return None, None

            addr1 = _normalize_addr_int(original_addr_hex)
            addr2 = _normalize_addr_int(mutated_addr_hex)
            if addr1 is None or addr2 is None:
                return None, None
            # print(f"SAFE function addrs: original={addr1}, mutated={addr2}")
            # input("[run_one]:Press Enter to continue...")
            sess = None
            get_functions = None
            ephemeral = False
            if safe_cache is None:
                sess, get_functions, ephemeral = _get_safe_session(
                    ckpt_dir, i2v_dir, use_gpu=safe_use_gpu, safe_cache=None
                )

            emb1 = _safe_get_embedding(
                original_binary,
                addr1,
                ckpt_dir,
                i2v_dir,
                use_gpu=safe_use_gpu,
                safe_cache=safe_cache,
                session=sess,
                get_functions=get_functions,
            )
            if emb1 is None:
                if ephemeral and sess is not None:
                    try:
                        sess.close()
                    except Exception:
                        pass
                return None, None
            emb2 = _safe_get_embedding(
                mutated_binary,
                addr2,
                ckpt_dir,
                i2v_dir,
                use_gpu=safe_use_gpu,
                safe_cache=safe_cache,
                session=sess,
                get_functions=get_functions,
            )
            if emb2 is None:
                if ephemeral and sess is not None:
                    try:
                        sess.close()
                    except Exception:
                        pass
                return None, None
            if ephemeral and sess is not None:
                try:
                    sess.close()
                except Exception:
                    pass

            score = float(np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2)))
            return abs(score), 0.0
        elif detection_method == "jtrans":
            logger.info(f"[*] detection_method: {detection_method}")

            jtrans_root, model_dir, tokenizer_dir = _get_jtrans_paths(
                model_dir=jtrans_model_dir, tokenizer_dir=jtrans_tokenizer_dir
            )
            if jtrans_root not in sys.path:
                sys.path.insert(0, jtrans_root)
            if not os.path.isdir(model_dir) or not os.path.isdir(tokenizer_dir):
                return None, None

            model, tokenizer, device = _get_jtrans_session(
                model_dir, tokenizer_dir, use_gpu=jtrans_use_gpu, jtrans_cache=jtrans_cache
            )
            if model is None or tokenizer is None:
                return None, None

            if asm_work_dir is None:
                jtrans_work_dir = tempfile.mkdtemp(prefix="jtrans_", suffix="_tmp")
                need_cleanup = True
            else:
                jtrans_work_dir = os.path.join(asm_work_dir, "jtrans")
                os.makedirs(os.path.join(jtrans_work_dir, "original"), exist_ok=True)
                os.makedirs(os.path.join(jtrans_work_dir, "mutated"), exist_ok=True)
                need_cleanup = False

            try:
                if original_asm_path:
                    if not os.path.exists(original_asm_path):
                        return None, None
                    original_asm = original_asm_path
                else:
                    original_asm, _ori_addr, _ = prepare_original_asm(
                        original_binary=original_binary,
                        function_name=function_name,
                        asm_work_dir=jtrans_work_dir,
                        original_func_addr=original_func_addr,
                        sym_to_addr_path=sym_to_addr_path,
                        sym_to_addr_map=sym_to_addr_map,
                        simple_mode=simple_mode,
                        original_asm_cache=original_asm_cache,
                    )
                    if not original_asm:
                        return None, None

                mutate_output_file = binfunc2asm(
                    ipath=mutated_binary,
                    target_func_name=function_name,
                    opath=os.path.join(jtrans_work_dir, "mutated"),
                    verbose=bool(os.environ.get("ASM2VEC_VERBOSE")),
                    current_sym_addr=mutated_addr_hex,
                )
                if not mutate_output_file:
                    return None, None

                emb1 = _jtrans_embed_from_asm(
                    original_asm, model, tokenizer, device, jtrans_cache=jtrans_cache
                )
                emb2 = _jtrans_embed_from_asm(
                    mutate_output_file, model, tokenizer, device, jtrans_cache=jtrans_cache
                )
                if emb1 is None or emb2 is None:
                    return None, None
                score = float(np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2)))
                if not need_cleanup:
                    try:
                        os.remove(mutate_output_file)
                    except Exception:
                        pass
                return abs(score), 0.0
            finally:
                if need_cleanup:
                    try:
                        shutil.rmtree(jtrans_work_dir)
                    except Exception as e:
        elif detection_method == "uniasm":
            logger.info(f"[*] detection_method: {detection_method}")

            uniasm_root, model_path, vocab_path = _get_uniasm_paths(
                root_dir=uniasm_root_dir,
                model_path=uniasm_model_path,
                vocab_path=uniasm_vocab_path,
            )
            if not os.path.isdir(uniasm_root):
                return None, None
            if not os.path.isfile(model_path) or not os.path.isfile(vocab_path):
                return None, None

            session = _get_uniasm_session(
                root_dir=uniasm_root,
                model_path=model_path,
                vocab_path=vocab_path,
                use_gpu=uniasm_use_gpu,
                uniasm_cache=uniasm_cache,
            )
            if session is None:
                return None, None

            if asm_work_dir is None:
                uniasm_work_dir = tempfile.mkdtemp(prefix="uniasm_", suffix="_tmp")
                need_cleanup = True
            else:
                uniasm_work_dir = os.path.join(asm_work_dir, "uniasm")
                os.makedirs(os.path.join(uniasm_work_dir, "original"), exist_ok=True)
                os.makedirs(os.path.join(uniasm_work_dir, "mutated"), exist_ok=True)
                need_cleanup = False

            try:
                if original_asm_path:
                    if not os.path.exists(original_asm_path):
                        return None, None
                    original_asm = original_asm_path
                else:
                    original_asm, _ori_addr, _ = prepare_original_asm(
                        original_binary=original_binary,
                        function_name=function_name,
                        asm_work_dir=uniasm_work_dir,
                        original_func_addr=original_func_addr,
                        sym_to_addr_path=sym_to_addr_path,
                        sym_to_addr_map=sym_to_addr_map,
                        simple_mode=simple_mode,
                        original_asm_cache=original_asm_cache,
                    )
                    if not original_asm:
                        return None, None

                mutate_output_file = None
                mutate_cache_key = None
                if mutated_asm_cache is not None:
                    mutate_cache_key = (
                        os.path.abspath(mutated_binary),
                        function_name,
                        mutated_addr_hex,
                    )
                    mutate_output_file = mutated_asm_cache.get(mutate_cache_key)
                    if mutate_output_file and not os.path.exists(mutate_output_file):
                        mutate_output_file = None
                        mutated_asm_cache.pop(mutate_cache_key, None)

                if mutate_output_file is None:
                    mutate_output_file = binfunc2asm(
                        ipath=mutated_binary,
                        target_func_name=function_name,
                        opath=os.path.join(uniasm_work_dir, "mutated"),
                        verbose=bool(os.environ.get("ASM2VEC_VERBOSE")),
                        current_sym_addr=mutated_addr_hex,
                    )
                    if not mutate_output_file:
                        return None, None
                    if mutated_asm_cache is not None and mutate_cache_key is not None:
                        mutated_asm_cache[mutate_cache_key] = mutate_output_file

                emb1 = _uniasm_embed_from_asm(original_asm, session, uniasm_cache=uniasm_cache)
                emb2 = _uniasm_embed_from_asm(mutate_output_file, session, uniasm_cache=uniasm_cache)
                if emb1 is None or emb2 is None:
                    return None, None

                denom = float(np.linalg.norm(emb1) * np.linalg.norm(emb2))
                if denom <= 1e-12:
                    return None, None
                score = float(np.dot(emb1, emb2) / denom)
                if not need_cleanup and mutated_asm_cache is None:
                    try:
                        os.remove(mutate_output_file)
                    except Exception:
                        pass
                return abs(score), 0.0
            finally:
                if need_cleanup:
                    try:
                        shutil.rmtree(uniasm_work_dir)
                    except Exception as e:
        else:
            logger.error(f"Unsupported detection_method: {detection_method}")
            return None, None
            
    except Exception as e:
        return None, None
