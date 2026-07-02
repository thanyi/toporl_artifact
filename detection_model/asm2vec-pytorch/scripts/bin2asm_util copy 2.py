#!/usr/bin/env python3
"""
"""
import re
import os
import sys
import click
import r2pipe
import hashlib
import subprocess
from pathlib import Path
from loguru import logger

def sha3(data):
    return hashlib.sha3_256(data.encode()).hexdigest()

def validEXE(filename):
    magics = [bytes.fromhex('7f454c46')]
    with open(filename, 'rb') as f:
        header = f.read(4)
        return header in magics

def normalize(opcode):
    opcode = opcode.replace(' - ', ' + ')
    opcode = re.sub(r'0x[0-9a-f]+', 'CONST', opcode)
    opcode = re.sub(r'\*[0-9]', '*CONST', opcode)
    opcode = re.sub(r' [0-9]', ' CONST', opcode)
    return opcode

def get_symbols_from_readelf(filename):
    """Get all function symbols using readelf"""
    try:
        result = subprocess.run(
            ['readelf', '-s', '-W', str(filename)],
            capture_output=True,
            text=True,
            check=True
        )
        
        symbols = {}
        for line in result.stdout.split('\n'):
            parts = line.strip().split()
            if len(parts) >= 8 and parts[3] == 'FUNC':
                try:
                    addr = int(parts[1], 16)
                    size = int(parts[2])
                    name = ' '.join(parts[7:])
                    
                    if addr > 0 and size >= 4:
                        symbols[addr] = {
                            'name': name,
                            'size': size,
                            'offset': addr
                        }
                except (ValueError, IndexError):
                    continue
        
        return symbols
    except Exception as e:
        return {}

def find_functions_from_calls(filename, verbose=False):
    """Infer function addresses from call instructions (for stripped + CET binaries)"""
    functions = {}
    
    try:
        import subprocess
        import re
        
        result = subprocess.run(
            ['objdump', '-d', str(filename)],
            capture_output=True,
            text=True,
            timeout=30
        )
        
        if result.returncode == 0:
            for line in result.stdout.split('\n'):
                match = re.search(r'callq?\s+([0-9a-f]+)', line, re.IGNORECASE)
                if match:
                    addr_str = match.group(1)
                    try:
                        addr = int(addr_str, 16)
                        if 0x400000 <= addr < 0x500000:
                            if addr not in functions:
                                functions[addr] = {
                                    'name': f'func_{addr:x}',
                                    'offset': addr,
                                    'size': 0,
                                    'source': 'objdump_call'
                                }
                    except ValueError:
                        continue
        
        if verbose and functions:
            logger.info(f"[*] Inferred from call sites: {len(functions)} functions")
        
    except Exception as e:
        if verbose:
            logger.info(f"[!] Call-site inference failed: {e}")
    
    return functions

def disassemble_with_pd(r, offset, size, verbose=False):
    """Directly disassemble a range using pd (supports endbr64 and no-ret functions)"""
    try:
        r.cmd(f's 0x{offset:x}')
        
        if size > 0:
            approx_insts = max(size // 3, 100)
        else:
            approx_insts = 500
        
        result = r.cmdj(f'pdj {approx_insts} @ 0x{offset:x}')
        
        if not result or not isinstance(result, list):
            return None
        
        instructions = []
        seen_endbr64 = False
        last_offset = offset
        func_end_offset = offset + size if size > 0 else None
        
        for inst_idx, inst in enumerate(result):
            inst_type = inst.get('type', '')
            opcode = inst.get('opcode', '')
            bytes_str = inst.get('bytes', '')
            inst_offset = inst.get('offset', 0)
            inst_size = inst.get('size', 1)
            
            if bytes_str and len(bytes_str) >= 8:
                if offset <= inst_offset < offset + 4:
                    try:
                        hex_bytes = r.cmd(f'px 4 @ 0x{inst_offset:x}').split()
                        if len(hex_bytes) >= 5:
                            byte_str = ''.join(hex_bytes[1:5])
                            if byte_str.lower() == 'f30f1efa':
                                if not seen_endbr64:
                                    instructions.append({
                                        'offset': inst_offset,
                                        'type': 'nop',
                                        'opcode': 'endbr64',
                                        'bytes': 'f30f1efa',
                                        'size': 4
                                    })
                                    seen_endbr64 = True
                                    last_offset = inst_offset + 4
                                    continue
                    except:
                        pass
            
            if inst_type in ['invalid', 'null']:
                if inst_offset >= offset and inst_offset < offset + 4:
                    continue
                if len(instructions) > 10:
                    if verbose:
                        logger.info(f"    Encountered invalid instruction at 0x{inst_offset:x}, possibly a function boundary")
                    break
                continue
            
            if not opcode:
                continue
            
            if func_end_offset and inst_offset >= func_end_offset:
                if verbose:
                    logger.info(f"    Reached function end address 0x{func_end_offset:x}")
                break
            
            if inst_offset > last_offset + 50:
                if len(instructions) > 10:
                    if verbose:
                        logger.info(f"    Detected large address jump 0x{last_offset:x} -> 0x{inst_offset:x}, stopping")
                    break
            
            if len(instructions) > 20 and opcode == 'endbr64':
                if verbose:
                    logger.info(f"    Detected new endbr64 at 0x{inst_offset:x}, possibly a new function")
                break
            
            instructions.append(inst)
            last_offset = inst_offset + inst_size
            
            if inst_type == 'ret':
                next_expected = inst_offset + inst_size
                has_more = False
                for next_inst in result[inst_idx + 1:inst_idx + 6]:
                    next_offset = next_inst.get('offset', 0)
                    next_type = next_inst.get('type', '')
                    if next_type in ['invalid', 'null']:
                        continue
                    if next_offset == next_expected:
                        has_more = True
                        break
                    if next_offset > next_expected + 10:
                        break
                if not has_more:
                    if verbose:
                        logger.info(f"    Encountered ret at 0x{inst_offset:x}, no consecutive instructions follow, stopping")
                    break
            
            if inst_type == 'jmp':
                jump_target = inst.get('jump', 0)
                if jump_target > 0 and (jump_target < offset or jump_target > offset + 5000):
                    if verbose:
                        logger.info(f"    Encountered external jump to 0x{jump_target:x}, stopping")
                    break
        
        return instructions if instructions else None
    
    except Exception as e:
        if verbose:
            logger.info(f"    Disassembly failed: {e}")
        return None

def insts_to_asm(instructions, func_name="", verbose=False):
    """Convert instruction list to assembly text (same format as original bin2asm.py)"""
    if not instructions:
        return None, "No instructions"
    
    labels, scope = {}, [inst.get('offset') for inst in instructions if inst.get('offset')]
    
    for i, inst in enumerate(instructions):
        jump_target = inst.get('jump')
        if jump_target and jump_target in scope:
            labels.setdefault(jump_target, i)
    
    output = ''
    for inst in instructions:
        offset = inst.get('offset')
        
        if offset is not None and labels.get(offset) is not None:
            output += f'LABEL{labels[offset]}:\n'
        
        opcode = inst.get('opcode', '')
        if not opcode:
            continue
        
        jump_target = inst.get('jump')
        if jump_target is not None and labels.get(jump_target) is not None:
            inst_type = inst.get('type', 'jmp')
            output += f' {inst_type} LABEL{labels[jump_target]}\n'
        else:
            output += f' {normalize(opcode)}\n'
    
    if not output.strip():
        return None, "Generated assembly is empty"
    
    return output, None


def check_target_func_exist(functions, target_func_name):
    for offset, func_info in functions.items():
        if func_info['name'] == target_func_name:
            return func_info
    return None



def bin2asm_ultimate(filename, opath, target_func_name, minlen, verbose=True, known_functions=None, original_func_name=None):
    """Ultimate: multi-strategy function extraction"""
    logger.debug(f'target_func_name = {target_func_name}')
    if known_functions is None:
        known_functions = []
    
    if not validEXE(filename):
        if verbose:
            logger.info(f"[!] {filename} is not a valid ELF file")
        return None
    
    symbols = get_symbols_from_readelf(filename)
    if verbose:
        logger.info(f"[*] Symbol table: {len(symbols)} functions")
    
    r = r2pipe.open(str(filename), flags=['-2'])
    
    if verbose:
        logger.info("[*] Running basic analysis...")
    r.cmd('aaa')
    
    r2_functions = {}
    try:
        r2_funcs = r.cmdj('aflj') or []
        for fn in r2_funcs:
            offset = fn.get('offset')
            if offset:
                r2_functions[offset] = {
                    'name': fn.get('name', f'func_{offset:x}'),
                    'offset': offset,
                    'size': fn.get('size', 0),
                    'source': 'radare2'
                }
    except:
        pass
    
    if verbose:
        logger.info(f"[*] radare2: {len(r2_functions)} functions")
    
    inferred_functions = {}
    try:
        inferred_functions = find_functions_from_calls(filename, verbose)
    except:
        pass
    
    all_functions = dict(r2_functions)
    
    if not check_target_func_exist(all_functions, target_func_name):
        for addr, sym in symbols.items():
            if addr not in all_functions:
                all_functions[addr] = {
                    'name': sym['name'],
                    'offset': addr,
                    'size': sym['size'],
                    'source': 'symbol'
                }

    if not check_target_func_exist(all_functions, target_func_name):
        for addr, func_info in inferred_functions.items():
            if addr not in all_functions:
                all_functions[addr] = func_info
    
    if not check_target_func_exist(all_functions, target_func_name):
        for addr in known_functions:
            if addr not in all_functions:
                all_functions[addr] = {
                    'name': f'func_{addr:x}',
                    'offset': addr,
                    'size': 0,
                    'source': 'user_specified'
                }
                if verbose:
                    logger.info(f"[*] Adding user-specified function: 0x{addr:x}")
    # logger.info(f"[*] all_functions: {all_functions}")
    if verbose:
        logger.info(f"[*] Merged: {len(all_functions)} functions (radare2: {len(r2_functions)}, symbols: {len(symbols)}, inferred: {len(inferred_functions)}, user-specified: {len(known_functions)})")
    
    sorted_addrs = sorted(all_functions.keys())
    for i, addr in enumerate(sorted_addrs):
        if all_functions[addr].get('size', 0) == 0:
            if i + 1 < len(sorted_addrs):
                next_addr = sorted_addrs[i + 1]
                estimated_size = next_addr - addr
                if 10 <= estimated_size <= 10000:
                    all_functions[addr]['size'] = estimated_size
                    if verbose:
                        logger.info(f"  [*] Estimated size for {all_functions[addr]['name']} (0x{addr:x}) size: {estimated_size} bytes")

    if not check_target_func_exist(all_functions, target_func_name):
        if original_func_name:
            if check_target_func_exist(all_functions, original_func_name):
                target_func_name = original_func_name
            else:
                logger.info(f"[!] {original_func_name} not found, {target_func_name} not found")
                return None


    
    # for offset in sorted(all_functions.keys()):
    #     func_info = all_functions[offset]
    func_info = check_target_func_exist(all_functions, target_func_name)
    offset = func_info['offset']
    func_name = func_info['name']
    func_size = func_info.get('size', 0)
    func_source = func_info.get('source', 'unknown')
    
    try:
        instructions = None
        if func_source == 'radare2':
            try:
                r.cmd(f's 0x{offset:x}')
                pdf = r.cmdj('pdfj')
                if pdf and 'ops' in pdf:
                    instructions = pdf['ops']
            except:
                pass
        
        if not instructions:
            instructions = disassemble_with_pd(r, offset, func_size, verbose)
        
        if not instructions:
            return None
        
        if len(instructions) < minlen:
            if verbose:
                logger.info(f"  [-] {func_name} (0x{offset:x}): too short ({len(instructions)} < {minlen})")
            skipped += 1
            return None
        
        asm, reason = insts_to_asm(instructions, func_name, verbose)
        
        if asm is None:
            if verbose:
                logger.info(f"  [-] {func_name} (0x{offset:x}): {reason}")
            skipped += 1
            return None
        
        uid = sha3(asm)
        output_content = f''' .name {func_name}
.offset {offset:016x}
.file {filename.name}
''' + asm
        
        output_file = opath / uid
        with open(output_file, 'w') as f:
            f.write(output_content)
        
        if verbose:
    
    except Exception as e:
        
        if verbose:
            logger.info(f"  [!] {func_name} (0x{offset:x}): {e}")
    
    r.quit()
    return output_file if output_file else None


def binfunc2asm(ipath, opath, target_func_name = None, minlen = 3, verbose = True, minlen_0 = False, known_functions = None, original_func_name = None):
    '''
    Ultimate binary function extraction tool
    
    Features:
    - - Combines symbol table and radare2
    - - Uses direct disassembly (pd) as fallback
    - - More lenient filtering criteria
    
    Examples:
        python bin2asm_ultimate.py -i binary -o asm -v
        python bin2asm_ultimate.py -i /bin/ls -o asm --minlen-0
    '''
    if minlen_0:
        minlen = 0
        if verbose:
    
    known_addrs = []
    if known_functions:
        for addr_str in known_functions.split(','):
            try:
                known_addrs.append(addr)
            except ValueError:
                if verbose:
    
    ipath = Path(ipath)
    opath = Path(opath)
    
    os.makedirs(opath, exist_ok=True)
    
    fcount, total_skipped, total_errors = 0, 0, 0
    
    if os.path.isdir(ipath):
        files = [f for f in ipath.iterdir() if f.is_file() and not f.is_symlink()]
        if verbose:
        
        for filepath in files:
            if verbose:
            output_file = bin2asm_ultimate(ipath, opath, target_func_name, minlen, verbose, known_addrs, original_func_name)
            if not output_file:
    
    elif os.path.exists(ipath):
        output_file = bin2asm_ultimate(ipath, opath, target_func_name, minlen, verbose, known_addrs, original_func_name)
        if not output_file:
    else:
        sys.exit(1)
        
    return output_file if output_file else None



if __name__ == '__main__':
    # binfunc2asm(ipath = './rl_framework/rl_output/1_changed',
    # target_func_name = 'usage',
    # opath='./bin_bk/pwd_asm/changed_asm/', verbose= False)

    output_file = binfunc2asm(ipath = './bin_bk/pwd',
    target_func_name = 'usage',
    opath='./bin_bk/pwd_asm/original_asm/', verbose= True)

    logger.info(f"[*] output_file: {output_file}")