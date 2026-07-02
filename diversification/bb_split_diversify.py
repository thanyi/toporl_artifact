# -*- coding: utf-8 -*-
"""
"""
from analysis.visit import *
from disasm.Types import *
from utils.ail_utils import *
from utils.pp_print import *
from junkcodes import get_junk_codes
from addr_utils import addr_equals, select_block_by_addr

# Note: no less than 3
split_threshold = 10
obfs_proportion = 1.0


class bb_split_diversify(ailVisitor):

    def __init__(self, funcs, fb_tbl, cfg_tbl):
        ailVisitor.__init__(self)
        self.fb_tbl = fb_tbl

    def split_bb(self, b_name, b_instrs, split_pos):
        instr = b_instrs[split_pos]
        split_symbol = b_name + '_split'

        loc = get_loc(instr)
        loc_without_label = self._get_loc(instr)
        loc_without_label.loc_label = ''

        loc_with_label = self._get_loc(instr)
        loc_with_label.loc_label = split_symbol + ':'

        i1 = DoubleInstr((self._ops['jmp'], Label(split_symbol), loc_without_label, None))
        # i2 should be replaced with a list of garbage code
        # i2 = SingleInstr((self._ops['nop'], loc_with_label, None))

        self.insert_instrs(i1, loc)
        # self.insert_instrs(i2, loc)

        junk = get_junk_codes(loc_with_label)
        if len(junk) == 0:
            junk.append(SingleInstr((self._ops['nop'], loc_with_label, None)))
            junk.append(SingleInstr((self._ops['nop'], loc_with_label, None)))
            junk.append(SingleInstr((self._ops['nop'], loc_with_label, None)))
            junk.append(SingleInstr((self._ops['nop'], loc_with_label, None)))
        junk[0][-2].loc_label = loc_with_label.loc_label
        for j in junk:
            self.insert_instrs(j, loc)

    def update_bb(self, b):
        instrs = self.bb_instrs(b)
        if len(instrs) > split_threshold:
            split_pos = random.randint(1, len(instrs) - 2)
            self.split_bb(b.bblock_name, instrs, split_pos)
            # self.update_process()
            return True
        else:
            return False

    def bb_div_split(self, target_addr=None):
        """
        
        """
        if target_addr is not None:
            found = False
            for f in self.fb_tbl.keys():
                bl = self.fb_tbl[f]
                b, exact = select_block_by_addr(bl, target_addr)
                if b is None:
                    continue
                found = True
                if exact:
                    print '[bb_split_diversify.py:bb_div_split] Found target_addr: %s (matched with 0x%X)' % (target_addr, b.bblock_begin_loc.loc_addr)
                else:
                    print '[bb_split_diversify.py:bb_div_split] Found target_addr: %s inside block (begin=0x%X)' % (target_addr, b.bblock_begin_loc.loc_addr)
                do_split = self.update_bb(b)
                if do_split:
                    self.update_process()
                    return
                print '[bb_split_diversify.py:bb_div_split] Warning: target_addr %s too small to split (< %d instrs), skip' % (target_addr, split_threshold)
                return
            if not found:
                print '[bb_split_diversify.py:bb_div_split] Warning: target_addr %s not found, skip' % target_addr
            return
        
        candidates = []
        for f in self.fb_tbl.keys():
            bl = self.fb_tbl[f]
            for b in bl:
                try:
                    if len(self.bb_instrs(b)) > split_threshold:
                        candidates.append(b)
                except Exception:
                    continue
        if not candidates:
            print '[bb_split_diversify.py:bb_div_split] Warning: no block is large enough to split, skip'
            return
        b = random.choice(candidates)
        do_split = self.update_bb(b)
        if do_split:
            self.update_process()
        else:
            print '[bb_split_diversify.py:bb_div_split] Warning: selected block too small to split, skip'

    def visit(self, instrs, target_addr = None):
        print 'start basic block split diversification'
        self.instrs = self._clone_instrs_for_edit(instrs)
        self.bb_div_split(target_addr)
        return self.instrs
