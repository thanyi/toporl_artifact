#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import json
import r2pipe
import hashlib
from tqdm import tqdm
import random

DATA_ROOT = "./rl_framework/datasets/coreutils"

TEST_VERSIONS = ["8.30", "8.32"]

VAL_RATIO = 0.1

MIN_INSTR = 15
MAX_INSTR = 800
MIN_BLOCKS = 2
BLACKLIST_FUNCS = [
    "_init", "_start", "_fini", "__libc_csu_init", 
    "entry0", "usage", "emit_bug_reporting_address",
    "version_etc", "version_etc_va",
    'deregister_tm_clones',
    'register_tm_clones',
    'frame_dummy',          # GCC frame setup
    'atexit',  
    'set_char_quoting',
    
]

# ===========================================

def get_binary_metadata(folder_name):
    """Parse metadata from folder name"""
    try:
        parts = folder_name.split('-')
        version = parts[1]
        opt = parts[2]
        return version, opt
    except:
        return "unknown", "unknown"

def extract_valid_functions(binary_path):
    """
    """
    valid_funcs = []
    
    try:
        r2 = r2pipe.open(binary_path, flags=['-2'])
        r2.cmd('e asm.arch=x86')
        r2.cmd('e asm.bits=64')
        r2.cmd('aa') 
        
        funcs = r2.cmdj('aflj')
        
        if not funcs:
            r2.quit()
            return []
            
        for f in funcs:
            f_name = f.get('name', '')
            f_size = f.get('size', 0)
            f_addr = f.get('addr', 0)

            raw_name = f.get('name', '')
            if raw_name.startswith("sym.imp."):
                continue
            if raw_name.startswith("sym."):
                f_name = raw_name[4:]
            else:
                f_name = raw_name
            
            if any(blk in f_name for blk in BLACKLIST_FUNCS):
                continue
            if f_name.startswith("imp"):
                continue
            
            if f_name.startswith('_') \
                or f_name.startswith('.') \
                or f_name.startswith('c_') \
                or f_name.startswith('rpl_') \
                or f_name.startswith('quotearg_'):
                continue
                
            if f_size < MIN_INSTR * 3 or f_size > MAX_INSTR * 5:
                continue
                
            valid_funcs.append({
                "func_name": f_name,
                "func_addr": f_addr,
                "func_size": f_size
            })
            
        r2.quit()
        return valid_funcs
        
    except Exception as e:
        print(f"Error processing {binary_path}: {e}")
        return []

def main():
    train_pool = []
    test_pool = []
    
    print(f"[*] Scanning directory: {DATA_ROOT}")
    
    dirs = [d for d in os.listdir(DATA_ROOT) if os.path.isdir(os.path.join(DATA_ROOT, d))]
    
    pbar = tqdm(dirs)
    
    for folder in pbar:
        version, opt = get_binary_metadata(folder)
        folder_path = os.path.join(DATA_ROOT, folder)
        
        pbar.set_description(f"Ver: {version} | Opt: {opt}")
        
        is_test_version = version in TEST_VERSIONS
        
        for bin_file in os.listdir(folder_path):
            bin_path = os.path.join(folder_path, bin_file)
            
            if not os.path.isfile(bin_path):
                continue
            if bin_file.endswith(".o") or bin_file.endswith(".so"):
                continue
                
            funcs = extract_valid_functions(bin_path)
            
            for f in funcs:
                sample = {
                    "binary_path": os.path.abspath(bin_path),
                    "binary_name": bin_file,
                    "version": version,
                    "opt_level": opt,
                    "func_name": f['func_name'],
                    "func_addr": f['func_addr'],
                    "size": f['func_size'],
                    "id": hashlib.md5(f"{bin_path}_{f['func_name']}".encode()).hexdigest()[:8]
                }
                
                if is_test_version:
                    test_pool.append(sample)
                else:
                    train_pool.append(sample)
    
    random.shuffle(train_pool)
    val_size = int(len(train_pool) * VAL_RATIO)
    val_pool = train_pool[:val_size]
    final_train_pool = train_pool[val_size:]
    
    print("\n" + "="*40)
    print(f"Summary:")
    print(f"  Training Samples:   {len(final_train_pool)}")
    print(f"  Validation Samples: {len(val_pool)}")
    print(f"  Testing Samples:    {len(test_pool)} (Versions: {TEST_VERSIONS})")
    print("="*40)
    
    with open("dataset_train.json", "w") as f:
        json.dump(final_train_pool, f, indent=2)
    with open("dataset_val.json", "w") as f:
        json.dump(val_pool, f, indent=2)
    with open("dataset_test.json", "w") as f:
        json.dump(test_pool, f, indent=2)
        
    print(f"[+] Datasets saved to current directory.")

if __name__ == "__main__":
    main()