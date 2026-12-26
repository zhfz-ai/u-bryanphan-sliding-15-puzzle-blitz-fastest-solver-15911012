"""Exact 15-puzzle solver: IDA* guided by additive pattern databases.

The board is split into three disjoint groups of five tiles:
(1, 2, 3, 5, 6), (4, 7, 8, 11, 12) and (9, 10, 13, 14, 15).  For each group
a table worked out beforehand gives, for every placement of its tiles and
the blank, the fewest slides of that group's tiles that bring them home
(sliding a tile of another group costs nothing in that group's table).
Every real move slides a tile of exactly one group, so the three table
values add up to a lower bound on the moves still needed.  The tables are
stored as half the excess over the group's Manhattan distance, capped at 3
and packed two bits to a value, in tables.txt (base64 of an LZMA stream);
the bound used is Manhattan distance plus twice the stored excesses, which
never overestimates.  IDA* with that bound, a transposition table and
children ordered by their bound therefore proves the fewest moves: it only
stops when a solution is found inside a bound that no shorter solution can
fit under.
"""
import base64
import lzma
import os
import sys

GROUPS = ((1, 2, 3, 5, 6), (4, 7, 8, 11, 12), (9, 10, 13, 14, 15))
GROUP_OF = [0] * 16
SLOT_OF = [0] * 16
for _gi, _tiles in enumerate(GROUPS):
    for _si, _t in enumerate(_tiles):
        GROUP_OF[_t] = _gi
        SLOT_OF[_t] = _si

NEIGHBORS = []
for _p in range(16):
    _r, _c = divmod(_p, 4)
    _ns = []
    if _r > 0:
        _ns.append(_p - 4)
    if _r < 3:
        _ns.append(_p + 4)
    if _c > 0:
        _ns.append(_p - 1)
    if _c < 3:
        _ns.append(_p + 1)
    NEIGHBORS.append(tuple(_ns))
NEIGHBORS = tuple(NEIGHBORS)

MD = tuple(
    tuple(abs(p // 4 - (t - 1) // 4) + abs(p % 4 - (t - 1) % 4) for p in range(16))
    if t else (0,) * 16
    for t in range(16)
)

TABLE_SIZE = 524160 * 16  # rank5(tile positions) * 16 + blank cell


# Byte-translation tables for unpacking the four 2-bit values packed into
# each stored byte, built once at import instead of on every load.
_UNPACK_TABLES = tuple(
    bytes(((b >> shift) & 3) for b in range(256)) for shift in (0, 2, 4, 6)
)


def load_tables():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tables.txt")
    with open(path, "rb") as f:
        packed = lzma.decompress(base64.b64decode(b"".join(f.read().split())))
    # Unpack four 2-bit values per byte with C-speed translate + interleave.
    out = bytearray(len(packed) * 4)
    for slot, table in enumerate(_UNPACK_TABLES):
        out[slot::4] = packed.translate(table)
    return (bytes(out[:TABLE_SIZE]),
            bytes(out[TABLE_SIZE:2 * TABLE_SIZE]),
            bytes(out[2 * TABLE_SIZE:3 * TABLE_SIZE]))


TABLES = load_tables()


def rank5(p):
    p0, p1, p2, p3, p4 = p
    m = 1 << p0
    r = p0 * 32760
    r += (p1 - (m & ((1 << p1) - 1)).bit_count()) * 2184
    m |= 1 << p1
    r += (p2 - (m & ((1 << p2) - 1)).bit_count()) * 156
    m |= 1 << p2
    r += (p3 - (m & ((1 << p3) - 1)).bit_count()) * 12
    m |= 1 << p3
    r += p4 - (m & ((1 << p4) - 1)).bit_count()
    return r


def solve(board):
    pos = [0] * 16
    for i, t in enumerate(board):
        pos[t] = i
    blank = pos[0]
    gp = [[pos[t] for t in tiles] for tiles in GROUPS]
    ranks = [rank5(gp[0]), rank5(gp[1]), rank5(gp[2])]
    md = 0
    for t in range(1, 16):
        md += MD[t][pos[t]]
    if md == 0:
        return 0
    t0, t1, t2 = TABLES
    bound = md + 2 * (t0[ranks[0] * 16 + blank] + t1[ranks[1] * 16 + blank]
                      + t2[ranks[2] * 16 + blank])
    bint = 0
    for i, t in enumerate(board):
        bint |= t << (4 * i)
    neighbors = NEIGHBORS
    group_of = GROUP_OF
    slot_of = SLOT_OF
    mdtab = MD
    rank = rank5  # local binding: dfs calls this for every generated child
    gp0, gp1, gp2 = gp

    while True:
        tt = {}
        found = False

        def dfs(g, bound, blank, prev, md, bint):
            nonlocal found
            seen = tt.get(bint)
            if seen is not None and seen <= g:
                return 999
            tt[bint] = g
            nxt = 999
            r0 = ranks[0] * 16
            r1 = ranks[1] * 16
            r2 = ranks[2] * 16
            children = []
            append = children.append
            for nb in neighbors[blank]:
                if nb == prev:
                    continue
                t = (bint >> (4 * nb)) & 15
                gi = group_of[t]
                si = slot_of[t]
                gpos = gp[gi]
                gpos[si] = blank
                nr = rank(gpos)
                gpos[si] = nb
                if gi == 0:
                    nd = t0[nr * 16 + nb] + t1[r1 + nb] + t2[r2 + nb]
                elif gi == 1:
                    nd = t0[r0 + nb] + t1[nr * 16 + nb] + t2[r2 + nb]
                else:
                    nd = t0[r0 + nb] + t1[r1 + nb] + t2[nr * 16 + nb]
                nmd = md + mdtab[t][blank] - mdtab[t][nb]
                f = g + 1 + nmd + 2 * nd
                if f <= bound:
                    append((f, nb, t, gi, si, nr, nmd))
                elif f < nxt:
                    nxt = f
            children.sort()
            for f, nb, t, gi, si, nr, nmd in children:
                if nmd == 0:
                    found = True
                    return -1
                old_rank = ranks[gi]
                ranks[gi] = nr
                gp[gi][si] = blank
                r = dfs(g + 1, bound, nb, blank, nmd,
                        bint + (t << (4 * blank)) - (t << (4 * nb)))
                gp[gi][si] = nb
                ranks[gi] = old_rank
                if found:
                    return -1
                if r < nxt:
                    nxt = r
            return nxt

        nxt = dfs(0, bound, blank, -1, md, bint)
        if found:
            return bound
        bound = nxt


def main():
    if len(sys.argv) > 2:
        with open(sys.argv[1], "rb") as f:
            data = f.read()
        out_path = sys.argv[2]
    elif os.path.isdir("/input") and os.listdir("/input"):
        name = os.listdir("/input")[0]
        with open(os.path.join("/input", name), "rb") as f:
            data = f.read()
        os.makedirs("/output", exist_ok=True)
        out_path = os.path.join("/output", os.path.splitext(name)[0] + ".out")
    else:
        data = sys.stdin.buffer.read()
        out_path = None
    nums = list(map(int, data.split()))
    answers = [str(solve(nums[i:i + 16])) for i in range(0, len(nums), 16)]
    text = "\n".join(answers) + ("\n" if answers else "")
    if out_path is None:
        sys.stdout.write(text)
    else:
        with open(out_path, "w") as f:
            f.write(text)
        os.chmod(out_path, 0o644)


if __name__ == "__main__":
    main()
