#!/usr/bin/env python3
"""
"""
import re
import os
import sys
import r2pipe
import hashlib
import subprocess
import json
from pathlib import Path
from loguru import logger


def print(message):
    pass




def sha3(data):
    return hashlib.sha3_256(data.encode()).hexdigest()

def validEXE(filename):
    magics = [bytes.fromhex('7f454c46')]
    try:
        with open(filename, 'rb') as f:
            header = f.read(4)
            return header in magics
    except:
        return False

def normalize(opcode):
    """Normalize assembly instruction for similarity detection"""
    if not opcode: return ""
    opcode = opcode.replace(' - ', ' + ')
    opcode = re.sub(r'0x[0-9a-f]+', 'CONST', opcode)
    opcode = re.sub(r'\*[0-9]', '*CONST', opcode)
    opcode = re.sub(r' [0-9]', ' CONST', opcode)
    return opcode

def get_symbols_from_readelf(filename):
    """Get functions from symbol table (for unstripped binaries)"""
    symbols = {}
    try:
        result = subprocess.run(
            ['readelf', '-s', '-W', str(filename)],
            capture_output=True, text=True, check=False
        )
        for line in result.stdout.split('\n'):
            parts = line.strip().split()
            
            if len(parts) >= 8 and parts[3] == 'FUNC':
                try:
                    addr = int(parts[1], 16)
                    size = int(parts[2])
                    name = ' '.join(parts[7:])
                    if addr > 0:
                        symbols[addr] = {'name': name, 'size': size, 'offset': addr, 'source': 'symbol'}
                        # print(f"symbols[addr]: {symbols[addr]}")
                except: continue
    except: pass
    return symbols

def find_functions_from_calls(filename):
    """Infer functions from call instructions (for stripped binaries)"""
    functions = {}
    try:
        result = subprocess.run(
            ['objdump', '-d', str(filename)], 
            capture_output=True, text=True, timeout=30
        )
        for line in result.stdout.split('\n'):
            match = re.search(r'callq?\s+([0-9a-f]+)', line, re.IGNORECASE)
            if match:
                try:
                    addr = int(match.group(1), 16)
                    if addr > 0x1000: 
                        functions[addr] = {'name': f'func_{addr:x}', 'offset': addr, 'size': 0, 'source': 'objdump'}
                except: continue
    except: pass
    return functions

def _parse_addr(value):
    if value is None:
        return None
    try:
        if isinstance(value, str):
            return int(value, 16) if value.startswith(('0x', '0X')) else int(value)
        return int(value)
    except Exception:
        return None

def _emit_asm_file(opath, target_func_name, offset, asm_text):
    uid = sha3(asm_text)
    out_path = Path(opath) / uid
    with open(out_path, 'w') as f:
        f.write(f".name {target_func_name}\n.offset {int(offset):016x}\n")
        f.write(asm_text)
    return out_path

def _objdump_extract_by_addr(filename, offset, size, minlen=3, verbose=True):
    """
    """
    if offset is None:
        return None
    try:
        offset = int(offset)
    except Exception:
        return None

    if size and int(size) > 0:
        window = min(int(size), 0x2000)
    else:
        window = 0x300
    stop = offset + max(window, 0x80)

    cmd = [
        'objdump', '-M', 'intel',
        f'--start-address=0x{offset:x}',
        f'--stop-address=0x{stop:x}',
        '-d', str(filename)
    ]
    try:
        ret = subprocess.run(cmd, capture_output=True, text=True, check=False)
    except Exception as e:
        if verbose:
            logger.warning(f"[objdump-fallback] exec failed: {e}")
        return None

    if ret.returncode != 0 or not ret.stdout:
        if verbose:
            logger.warning(f"[objdump-fallback] objdump failed rc={ret.returncode}")
        return None

    lines = []
    for raw in ret.stdout.splitlines():
        line = raw.strip()
        if (not line or 'file format' in line or
                line.startswith('Disassembly of section') or
                line.endswith('>:')):
            continue
        if ':' not in line:
            continue

        parts = raw.split('\t')
        opcode = parts[-1].strip() if len(parts) >= 3 else ''
        if not opcode:
            m = re.match(r'^\s*[0-9a-fA-F]+:\s*(?:[0-9a-fA-F]{2}\s+)+(.+)$', raw)
            if m:
                opcode = m.group(1).strip()
        if not opcode:
            continue
        lines.append(f" {normalize(opcode)}")

    if len(lines) < minlen:
        if verbose:
            logger.warning(f"[objdump-fallback] too short ops={len(lines)} minlen={minlen}")
        return None
    return '\n'.join(lines)

def insts_to_asm(instructions):
    """
    """
    if not instructions: return None
    
    labels = {}
    known_offsets = set(inst.get('offset') for inst in instructions if 'offset' in inst)
    
    label_idx = 0
    for inst in instructions:
        jump_target = inst.get('jump')
        if jump_target and jump_target in known_offsets:
            if jump_target not in labels:
                labels[jump_target] = label_idx
                label_idx += 1
    
    lines = []
    for inst in instructions:
        offset = inst.get('offset')
        
        if offset in labels:
            lines.append(f"LABEL{labels[offset]}:")
            
        opcode = inst.get('opcode')
        if not opcode: 
            opcode = inst.get('disasm', '')
            
        if not opcode: continue
        
        jump_target = inst.get('jump')
        if jump_target and jump_target in labels:
            mnemonic = opcode.split()[0]
            lines.append(f" {mnemonic} LABEL{labels[jump_target]}")
        else:
            lines.append(f" {normalize(opcode)}")
            
    return '\n'.join(lines)

def bin2asm_ultimate(filename, opath, target_func_name, minlen=3, verbose=True, known_functions=None, current_sym_addr=None):
    if not validEXE(filename): 
        if verbose: logger.warning(f"Invalid EXE: {filename}")
        return None
    
    candidates = {}
    symbol_candidates = get_symbols_from_readelf(filename)
    symbol_count = len(symbol_candidates)
    current_sym_addr_int = _parse_addr(current_sym_addr)
    
    candidates.update(symbol_candidates)
    if current_sym_addr_int is not None:
        candidates[current_sym_addr_int] = {
            'name': f'func_{current_sym_addr_int:x}',
            'offset': current_sym_addr_int,
            'size': 0,
            'source': 'current_sym_addr'
        }
    # print(f"candidates after get_symbols_from_readelf: {candidates}")
    r = None
    r2_count = 0
    try:
        r = r2pipe.open(str(filename), flags=['-2'])
        r.cmd('e asm.arch=x86')
        r.cmd('e asm.bits=64')
        r.cmd('e anal.hasnext=1')
        r.cmd('aaa')
        
        r2_funcs = r.cmdj('aflj') or []
        r2_count = len(r2_funcs)
        for f in r2_funcs:
            f_addr = f.get('offset') or f.get('addr') or f.get('vaddr')
            if f_addr is None:
                continue
            try:
                f_addr = int(f_addr)
            except Exception:
                continue

            if f_addr not in candidates:
                f_name = f.get('name') or ''
                if f_name.startswith('sym.') or f_name.startswith('imp.'):
                    continue

                candidates[f_addr] = {
                    'name': f_name,
                    'offset': f_addr,
                    'size': f.get('size', 0),
                    'source': 'r2'
                }
        
    except Exception as e:
        logger.error(f"R2 Init failed: {e}")
        r = None
        

    known_count = 0
    if known_functions:
        known_count = len(known_functions)
        for addr in known_functions:
            candidates[addr] = {'name': f'func_{addr:x}', 'offset': addr, 'size': 0, 'source': 'user'}
    if verbose:
        logger.warning(
            f"[bin2asm] candidates={len(candidates)} sym={symbol_count} r2={r2_count if 'r2_count' in locals() else 0} user={known_count}"
        )

    target = None
    
    for addr, info in candidates.items():
        print(f"addr, info : {addr, info}")
        if info['name'] == target_func_name:
            target = info
            if verbose:
                logger.warning(
                    f"[bin2asm] target matched by name: {target_func_name} @ {info.get('offset')}"
                )
            break
            
    if not target and current_sym_addr_int is not None:
         for addr, info in candidates.items():
            if int(info.get('offset', -1)) == current_sym_addr_int:
                target = info
                if verbose:
                    logger.warning(
                        f"[bin2asm] target matched by addr: {current_sym_addr} name={info.get('name')}"
                    )
                break
    
    if not target:
        if verbose:
            logger.warning(
                f"Target '{target_func_name}' not found in {len(candidates)} candidates. current_sym_addr={current_sym_addr}"
            )
        if r is not None:
            try:
                r.quit()
            except Exception:
                pass
        return None
        
    offset = target['offset']
    size = target['size']
    try:
        ops = []
        if r is not None:
            r.cmd(f's {offset}')
            func_info = r.cmdj('afij')
            if not func_info:
                r.cmd('af')

            pdf = r.cmdj('pdfj')
            if pdf and 'ops' in pdf and len(pdf['ops']) > 0:
                ops = pdf['ops']
            else:
                if verbose:
                    logger.warning(f"pdfj failed for {target_func_name}, falling back to pDj")

                if size == 0:
                    sorted_offsets = sorted(candidates.keys())
                    try:
                        idx = sorted_offsets.index(offset)
                        if idx < len(sorted_offsets) - 1:
                            dist = sorted_offsets[idx + 1] - offset
                            size = min(dist, 2000)
                        else:
                            size = 200
                    except Exception:
                        size = 200

                ops = r.cmdj(f'pDj {size}')

        if ops and len(ops) >= minlen:
            clean_ops = [op for op in ops if op.get('type') != 'invalid']
            asm_text = insts_to_asm(clean_ops)
            if asm_text:
                out_path = _emit_asm_file(opath, target_func_name, offset, asm_text)
                if verbose:
                    logger.info(f"Extracted {target_func_name} -> {out_path.name}")
                return out_path

        if verbose:
            logger.warning(
                f"r2 extract failed/short for {target_func_name}, fallback to objdump (offset=0x{int(offset):x}, size={size})"
            )
        asm_text = _objdump_extract_by_addr(filename, offset, size, minlen=minlen, verbose=verbose)
        if asm_text:
            out_path = _emit_asm_file(opath, target_func_name, offset, asm_text)
            if verbose:
                logger.info(f"[objdump-fallback] Extracted {target_func_name} -> {out_path.name}")
            return out_path

        if verbose:
            logger.warning(f"Function empty or too short after fallback: {target_func_name}, minlen={minlen}, offset={offset}")
        return None
    finally:
        if r is not None:
            try:
                r.quit()
            except Exception:
                pass

def binfunc2asm(ipath, opath, target_func_name=None, minlen=3, verbose=True, minlen_0=False, known_functions=None, current_sym_addr=None):
    """
    """
    if minlen_0: minlen = 0
    
    known_addrs = []
    if known_functions:
        for s in known_functions.split(','):
            if s.strip(): known_addrs.append(int(s.strip(), 0))
        
    ipath = Path(ipath)
    opath = Path(opath)
    os.makedirs(opath, exist_ok=True)
    
    if os.path.isfile(ipath):
        return bin2asm_ultimate(ipath, opath, target_func_name, minlen, verbose, known_addrs, current_sym_addr)
    else:
        logger.error(f"File not found: {ipath}")
        return None

if __name__ == '__main__':
    output_file = binfunc2asm(ipath = './bin_bk/pwd',
    target_func_name = 'usage',
    opath='./bin_bk/pwd_asm/original_asm/', verbose= True, )

    logger.info(f"[*] output_file: {output_file}")
