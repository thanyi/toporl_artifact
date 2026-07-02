# -*- coding: utf-8 -*-
"""
"""

def normalize_addr(addr):
    """
    
    
    """
    if addr is None:
        return None
    
    if isinstance(addr, int):
        return addr
    
    if isinstance(addr, (str, unicode)):
        addr_str = addr.strip()
        try:
            if addr_str.startswith('0x') or addr_str.startswith('0X'):
                return int(addr_str, 16)
            else:
                return int(addr_str, 10)
        except ValueError:
            return None
    
    return None


def addr_equals(addr1, addr2):
    """
    
    
    """
    norm1 = normalize_addr(addr1)
    norm2 = normalize_addr(addr2)
    
    if norm1 is None or norm2 is None:
        return False
    
    return norm1 == norm2


def addr_in_range(addr, start_addr, end_addr):
    """
    """
    norm = normalize_addr(addr)
    norm_start = normalize_addr(start_addr)
    norm_end = normalize_addr(end_addr)
    
    if norm is None or norm_start is None or norm_end is None:
        return False
    
    if norm_start > norm_end:
        norm_start, norm_end = norm_end, norm_start
    
    return norm_start <= norm <= norm_end


def select_block_by_addr(blocks, target_addr):
    """
    
    
    """
    if target_addr is None:
        return None, False
    
    for b in blocks:
        try:
            if addr_equals(b.bblock_begin_loc.loc_addr, target_addr):
                return b, True
        except Exception:
            continue
    
    for b in blocks:
        try:
            begin_addr = b.bblock_begin_loc.loc_addr
            end_addr = b.bblock_end_loc.loc_addr
            if addr_in_range(target_addr, begin_addr, end_addr):
                return b, False
        except Exception:
            continue
    
    return None, False

