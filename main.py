#!/usr/bin/env python3
"""Futoshiki Blitz solver.

Reads a batch of Futoshiki puzzles (Latin square + neighbour inequality
constraints, unique solution) and writes the solved grids.

Method: bitmask domains, inequality-chain bounds for the initial domains,
queue propagation (singleton elimination in rows/columns plus inequality
bound trimming), hidden-single assignment in units touched by changes,
and MRV branching with a dynamic inequality-degree tie-break.  Branch
values are tried smallest-first, or largest-first when the cell must
exceed more neighbours than it must stay below (measured to shrink the
search tree on inequality-heavy puzzles).

Tail insurance: if a puzzle's search exceeds a node budget, it restarts
with a different value ordering (largest-first, then flipped direction),
finally falling back to the default ordering with no budget.  Normal
puzzles finish far below the first budget, so this costs nothing there;
it only bounds pathological search trees.
"""

import os
import sys


class _Restart(Exception):
    """Raised when a search exceeds its node budget."""

# Lookup tables indexed by domain mask (value v -> bit v-1, v in 1..8).
_MINV = [0] * 256   # smallest candidate value in the mask
_MAXV = [0] * 256   # largest candidate value in the mask
_PC = [0] * 256     # popcount
_BITS = [()] * 256  # candidate bits, ascending
_BITS_DESC = [()] * 256
_DIGIT = [""] * 256  # digit character for singleton masks
for _m in range(1, 256):
    _vals = [v + 1 for v in range(8) if _m >> v & 1]
    _MINV[_m] = _vals[0]
    _MAXV[_m] = _vals[-1]
    _PC[_m] = len(_vals)
    _BITS[_m] = tuple(1 << (v - 1) for v in _vals)
    _BITS_DESC[_m] = _BITS[_m][::-1]
    if len(_vals) == 1:
        _DIGIT[_m] = str(_vals[0])

# Per-N static structures, built once and reused across puzzles.
_cache = {}


def static_tables(n):
    """Peers, units, bound masks and bit tables for grid size n (cached)."""
    tab = _cache.get(n)
    if tab is not None:
        return tab
    peers = []
    for r in range(n):
        for c in range(n):
            ps = [r * n + cc for cc in range(n) if cc != c]
            ps += [rr * n + c for rr in range(n) if rr != r]
            peers.append(tuple(ps))
    units = []
    for r in range(n):
        units.append(tuple(r * n + c for c in range(n)))
    for c in range(n):
        units.append(tuple(r * n + c for r in range(n)))
    full = (1 << n) - 1
    # lt[v]: values strictly below v.  gt[v]: values strictly above v.
    lt = [0] * (n + 2)
    gt = [0] * (n + 2)
    for v in range(1, n + 1):
        lt[v] = (1 << (v - 1)) - 1
        gt[v] = full & ~((1 << v) - 1)
    # Dirty-unit bitmask per cell: bit r = row unit, bit n+c = column unit.
    dirty_mask = [(1 << (i // n)) | (1 << (n + i % n)) for i in range(n * n)]
    cell_bit = [1 << i for i in range(n * n)]
    tab = (peers, tuple(units), lt, gt, full, dirty_mask, cell_bit)
    _cache[n] = tab
    return tab


def solve_puzzle(n, givens, ineqs):
    """Return the solved domain list (singletons) for one puzzle.

    givens: flat list of n*n ints (0 = empty).
    ineqs: list of (small_cell, big_cell) flat indices, small < big.
    """
    peers, units, lt, gt, full, dirty_mask, cell_bit = static_tables(n)
    cells = n * n

    bigger = [[] for _ in range(cells)]   # cells that must exceed this one
    smaller = [[] for _ in range(cells)]  # cells that must be below this one
    for a, b in ineqs:
        bigger[a].append(b)
        smaller[b].append(a)

    # Chain bounds: the longest inequality chain below/above a cell bounds
    # its value.  Kahn topological order over the inequality DAG.
    lo = [1] * cells
    hi = [n] * cells
    if ineqs:
        indeg = [0] * cells
        for a, b in ineqs:
            indeg[b] += 1
        order = [i for i in range(cells) if indeg[i] == 0]
        for i in order:
            for b in bigger[i]:
                if lo[b] <= lo[i]:
                    lo[b] = lo[i] + 1
                indeg[b] -= 1
                if indeg[b] == 0:
                    order.append(b)
        for i in reversed(order):
            for s in smaller[i]:
                if hi[s] >= hi[i]:
                    hi[s] = hi[i] - 1

    dom = [0] * cells
    for i in range(cells):
        g = givens[i]
        if g:
            dom[i] = 1 << (g - 1)
        else:
            dom[i] = full & ~((1 << (lo[i] - 1)) - 1) & ((1 << hi[i]) - 1)

    minv, maxv, pc_tab = _MINV, _MAXV, _PC

    def propagate(dom, stack, dirty):
        """Drain the change stack.

        Returns the dirty-unit bitmask (units containing a changed cell,
        for the hidden-single scan), or -1 on contradiction.
        """
        peers_l, bigger_l, smaller_l = peers, bigger, smaller
        lt_l, gt_l, dm_l, cb_l = lt, gt, dirty_mask, cell_bit
        minv_l, maxv_l = minv, maxv
        inqueue = 0
        for i in stack:
            inqueue |= cb_l[i]
        push = stack.append
        while stack:
            i = stack.pop()
            inqueue &= ~cb_l[i]
            d = dom[i]
            if d == 0:
                return -1
            if d & (d - 1) == 0:
                # Singleton: remove its value from row/column peers.
                nd_mask = ~d
                for p in peers_l[i]:
                    pd = dom[p]
                    if pd & d:
                        pd &= nd_mask
                        if pd == 0:
                            return -1
                        dom[p] = pd
                        dirty |= dm_l[p]
                        bit_p = cb_l[p]
                        if not inqueue & bit_p:
                            inqueue |= bit_p
                            push(p)
            # Inequality trims from this cell's current min/max.
            mn = minv_l[d]
            if mn > 1:
                keep = gt_l[mn]
                for b in bigger_l[i]:
                    bd = dom[b]
                    nd = bd & keep
                    if nd != bd:
                        if nd == 0:
                            return -1
                        dom[b] = nd
                        dirty |= dm_l[b]
                        bit_b = cb_l[b]
                        if not inqueue & bit_b:
                            inqueue |= bit_b
                            push(b)
            mx = maxv_l[d]
            if mx < n:
                keep = lt_l[mx]
                for s in smaller_l[i]:
                    sd = dom[s]
                    nd = sd & keep
                    if nd != sd:
                        if nd == 0:
                            return -1
                        dom[s] = nd
                        dirty |= dm_l[s]
                        bit_s = cb_l[s]
                        if not inqueue & bit_s:
                            inqueue |= bit_s
                            push(s)
        return dirty

    def hidden_singles(dom, dirty):
        """Assign values with exactly one home in a dirty unit.

        Only units marked dirty are scanned; assigning a cell re-marks
        its units, since removing its other candidates can create a new
        hidden single there.  Returns changed cells, [] if none, or
        None on contradiction (a value with no home in some unit).
        """
        units_l, dm_l, full_l = units, dirty_mask, full
        changed_cells = []
        while dirty:
            u_bit = dirty & -dirty
            dirty ^= u_bit
            unit = units_l[u_bit.bit_length() - 1]
            once = 0
            twice = 0
            for i in unit:
                d = dom[i]
                twice |= once & d
                once |= d
            if once != full_l:
                return None
            singles = once & ~twice
            while singles:
                bit = singles & -singles
                singles ^= bit
                for i in unit:
                    if dom[i] & bit:
                        if dom[i] != bit:
                            dom[i] = bit
                            changed_cells.append(i)
                            dirty |= dm_l[i]
                        break
        return changed_cells

    # Restart state: [value-order strategy, node budget, nodes used].
    # Strategy 0 = direction-aware, 1 = flipped direction,
    # 2 = smallest-first, 3 = largest-first.
    state = [0, 10 ** 9, 0]

    def search(dom, stack, dirty):
        state[2] += 1
        if state[2] > state[1]:
            raise _Restart
        # Propagate, then hidden singles, until quiescent.  The parent
        # state is quiescent, so only units dirtied by this branch (or,
        # at the root, all units) need hidden-single scans.
        while True:
            dirty = propagate(dom, stack, dirty)
            if dirty < 0:
                return None
            changed_cells = hidden_singles(dom, dirty)
            if changed_cells is None:
                return None
            if not changed_cells:
                break
            stack = changed_cells
            dirty = 0

        # Branch cell: MRV; ties broken by the number of still-unsolved
        # inequality neighbours (dynamic degree).
        best_pc = 99
        cands = []
        for i in range(cells):
            d = dom[i]
            if d & (d - 1):
                pc = pc_tab[d]
                if pc < best_pc:
                    best_pc = pc
                    cands = [i]
                elif pc == best_pc:
                    cands.append(i)
        if not cands:
            return dom
        best = cands[0]
        if len(cands) > 1:
            best_score = -1
            for i in cands:
                score = 0
                for p in bigger[i]:
                    if dom[p] & (dom[p] - 1):
                        score += 1
                for p in smaller[i]:
                    if dom[p] & (dom[p] - 1):
                        score += 1
                if score > best_score:
                    best_score = score
                    best = i

        # Value order: largest first when the cell must exceed more
        # neighbours than it must stay below, else smallest first
        # (restart strategies override this; see state above).
        strat = state[0]
        if strat == 2:
            bits = _BITS[dom[best]]
        elif strat == 3:
            bits = _BITS_DESC[dom[best]]
        elif (len(smaller[best]) > len(bigger[best])) != (strat == 1):
            bits = _BITS_DESC[dom[best]]
        else:
            bits = _BITS[dom[best]]
        dirty0 = dirty_mask[best]
        for bit in bits:
            nd = dom.copy()
            nd[best] = bit
            res = search(nd, [best], dirty0)
            if res is not None:
                return res
        return None

    # Only restricted cells can trigger propagation at the root.
    stack = [i for i in range(cells) if dom[i] != full]
    # Restart portfolio: direction-aware, then largest-first, then
    # flipped direction, each with a node budget; finally the default
    # ordering with no budget, which always terminates the puzzle.
    for strat, budget in ((0, 250), (3, 250), (1, 750), (0, 10 ** 9)):
        state[0] = strat
        state[1] = budget
        state[2] = 0
        try:
            return search(dom.copy(), list(stack), (1 << (2 * n)) - 1)
        except _Restart:
            continue


def solve_all(data):
    """Parse the whole input batch and return the output text."""
    nums = list(map(int, data.split()))
    if not nums:
        return ""
    pos = 1
    out_lines = []
    digit = _DIGIT.__getitem__
    for _ in range(nums[0]):
        n = nums[pos]
        k = nums[pos + 1]
        pos += 2
        cells = n * n
        givens = nums[pos:pos + cells]
        pos += cells
        ineqs = []
        for _ in range(k):
            r1, c1, r2, c2 = nums[pos:pos + 4]
            pos += 4
            ineqs.append((r1 * n + c1, r2 * n + c2))
        dom = solve_puzzle(n, givens, ineqs)
        for r in range(n):
            base = r * n
            out_lines.append(" ".join(map(digit, dom[base:base + n])))
    return "\n".join(out_lines) + "\n"


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    if os.path.isdir(in_dir):
        names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
        if names:
            name = names[0]
            with open(os.path.join(in_dir, name), "rb") as fh:
                data = fh.read()
            out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
            os.makedirs(out_dir, exist_ok=True)
            with open(os.path.join(out_dir, name[:-3] + ".out"), "w") as fh:
                fh.write(solve_all(data))
            return
    sys.stdout.write(solve_all(sys.stdin.buffer.read()))


if __name__ == "__main__":
    main()
