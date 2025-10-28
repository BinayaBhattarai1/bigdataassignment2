import sys
import math
import time
from typing import List, Tuple, Optional
import heapq
import numpy as np

Point = Tuple[int, float, float]  # (id, x, y)

# I/O utilities
def load_points(path: str) -> List[Point]:
    pts: List[Point] = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 3:
                continue
            pid = int(parts[0])
            x = float(parts[1])
            y = float(parts[2])
            pts.append((pid, x, y))
    return pts

def write_section(f, title: str):
    f.write("\n" + "=" * 72 + "\n")
    f.write(title + "\n")
    f.write("=" * 72 + "\n")

# Dominance logic (min-min)
def dominates(p: Point, q: Point) -> bool:
    # p dominates q if p is no worse (<=) in both dims and strictly better in at least one
    return (p[1] <= q[1] and p[2] <= q[2]) and (p[1] < q[1] or p[2] < q[2])

def prune_with_skyline(candidate: Point, skyline: List[Point]) -> bool:
    """
    Returns True if candidate is dominated by current skyline (i.e., should be discarded).
    Also removes any skyline points dominated by candidate.
    """
    to_remove = []
    for s in skyline:
        if dominates(s, candidate):
            return True  # dominated by an existing skyline point
        if dominates(candidate, s):
            to_remove.append(s)
    # remove dominated skyline points
    if to_remove:
        skyline[:] = [s for s in skyline if s not in to_remove]
    return False

# 1) Sequential Skyline
def skyline_sequential(points: List[Point]) -> List[Point]:
    # Sort by x asc, then y asc for a cache-friendly pass
    pts = sorted(points, key=lambda p: (p[1], p[2]))
    skyline: List[Point] = []
    for p in pts:
        if not prune_with_skyline(p, skyline):
            skyline.append(p)
    # Optional: keep skyline sorted by id or x
    skyline.sort(key=lambda p: p[0])
    return skyline


# Simple static R-Tree for 2D
class RTreeNode:
    __slots__ = ("is_leaf", "children", "entries", "mbr")
    def __init__(self, is_leaf: bool):
        self.is_leaf = is_leaf
        self.children: List["RTreeNode"] = []   # used if internal
        self.entries: List[Point] = []          # used if leaf
        self.mbr: Tuple[float, float, float, float] = (math.inf, math.inf, -math.inf, -math.inf)

    def update_mbr(self):
        if self.is_leaf:
            if not self.entries:
                self.mbr = (math.inf, math.inf, -math.inf, -math.inf)
                return
            xs = [p[1] for p in self.entries]
            ys = [p[2] for p in self.entries]
        else:
            if not self.children:
                self.mbr = (math.inf, math.inf, -math.inf, -math.inf)
                return
            xs = [ (c.mbr[0], c.mbr[2]) for c in self.children ]  # collect minx,maxx
            ys = [ (c.mbr[1], c.mbr[3]) for c in self.children ]  # collect miny,maxy
            minxs = [a for a,_ in xs]; maxxs = [b for _,b in xs]
            minys = [a for a,_ in ys]; maxys = [b for _,b in ys]
            self.mbr = (min(minxs), min(minys), max(maxxs), max(maxys))
            return
        self.mbr = (min(xs), min(ys), max(xs), max(ys))

def bulk_load_rtree(points: List[Point], leaf_capacity: int = 64, node_capacity: int = 64) -> RTreeNode:
    """
    Very simple bulk-load:
      1) Sort by x, slice into leaf pages (leaf_capacity)
      2) Build upper levels by grouping sequentially into node_capacity
    """
    # Build leaves
    pts_sorted = sorted(points, key=lambda p: (p[1], p[2]))
    leaves: List[RTreeNode] = []
    for i in range(0, len(pts_sorted), leaf_capacity):
        leaf = RTreeNode(is_leaf=True)
        leaf.entries = pts_sorted[i:i+leaf_capacity]
        leaf.update_mbr()
        leaves.append(leaf)
    # Build top-down
    level = leaves
    while len(level) > 1:
        next_level: List[RTreeNode] = []
        for i in range(0, len(level), node_capacity):
            parent = RTreeNode(is_leaf=False)
            parent.children = level[i:i+node_capacity]
            parent.update_mbr()
            next_level.append(parent)
        level = next_level
    return level[0] if level else RTreeNode(is_leaf=True)

def mbr_dominated_by_skyline(mbr: Tuple[float,float,float,float], skyline: List[Point]) -> bool:
    """
    If the lower-left corner of MBR (minx, miny) is dominated by any skyline point,
    and also the MBR can't possibly contain a non-dominated point (since all points inside have >= minx and >= miny),
    then we can prune. For min-min skyline, this is a safe and common bound.
    """
    minx, miny, _, _ = mbr
    # Construct a pseudo point at (minx, miny) with dummy id 0 for dominance checks
    corner = (0, minx, miny)
    for s in skyline:
        if dominates(s, corner):
            return True
    return False

def mbr_key(mbr: Tuple[float,float,float,float]) -> float:
    # Best-first key: L1 distance of lower-left corner to origin (0,0)
    minx, miny, _, _ = mbr
    return minx + miny

# 2) BBS Skyline
def skyline_bbs(points: List[Point], leaf_capacity: int = 64, node_capacity: int = 64) -> List[Point]:
    root = bulk_load_rtree(points, leaf_capacity, node_capacity)
    heap = []
    # push root
    heapq.heappush(heap, (mbr_key(root.mbr), id(root), root))  # tie-break by object id

    skyline: List[Point] = []
    while heap:
        _, _, node = heapq.heappop(heap)
        if mbr_dominated_by_skyline(node.mbr, skyline):
            continue
        if node.is_leaf:
            for p in node.entries:
                if not prune_with_skyline(p, skyline):
                    skyline.append(p)
        else:
            for ch in node.children:
                heapq.heappush(heap, (mbr_key(ch.mbr), id(ch), ch))
    skyline.sort(key=lambda p: p[0])
    return skyline

# 3) Divide-and-Conquer + BBS merge
def skyline_filter(points: List[Point]) -> List[Point]:
    # Small helper to filter a list into skyline by sequential pass
    return skyline_sequential(points)

def dac_skyline(points: List[Point], threshold: int = 4000) -> List[Point]:
    """
    Recursively split by median x until subsets are small, do local skylines,
    then merge (final filter).
    """
    n = len(points)
    if n <= threshold:
        return skyline_sequential(points)

    xs = np.array([p[1] for p in points])
    median = float(np.median(xs))
    left = [p for p in points if p[1] <= median]
    right = [p for p in points if p[1] > median]

    sky_left = dac_skyline(left, threshold)
    sky_right = dac_skyline(right, threshold)

    merged = sky_left + sky_right
    # Final filtering: we can use a quick BBS pass over merged to prune faster, but sequential is fine for merged size.
    return skyline_filter(merged)

def skyline_bbs_dac(points: List[Point], threshold: int = 4000) -> List[Point]:
    # First get a reduced candidate set via divide-and-conquer
    candidates = dac_skyline(points, threshold)
    # Then run a BBS on the (smaller) candidate set for optimal pruning on final frontier
    return skyline_bbs(candidates)

# Driver
def run_all(input_path: str, output_path: str):
    pts = load_points(input_path)
    n = len(pts)

    t0 = time.perf_counter()
    sky_seq = skyline_sequential(pts)
    t1 = time.perf_counter()

    t2 = time.perf_counter()
    sky_bbs = skyline_bbs(pts)
    t3 = time.perf_counter()

    t4 = time.perf_counter()
    sky_bbs_dac = skyline_bbs_dac(pts)
    t5 = time.perf_counter()

    # sanity check: all should produce the same set (by ids)
    ids_seq = {p[0] for p in sky_seq}
    ids_bbs = {p[0] for p in sky_bbs}
    ids_dac = {p[0] for p in sky_bbs_dac}

    consistent = (ids_seq == ids_bbs == ids_dac)

    with open(output_path, 'w', encoding='utf-8') as f:
        f.write("TASK 2: Skyline Search Results\n")
        f.write(f"DATASET: {input_path}\n")
        f.write(f"TOTAL_POINTS: {n}\n")
        f.write(f"CONSISTENT_RESULTS: {consistent}\n")

        write_section(f, "Sequential Scan")
        f.write(f"Runtime_ms: { (t1 - t0) * 1000:.3f}\n")
        f.write(f"Skyline_Count: {len(sky_seq)}\n")
        f.write("Points (id x y):\n")
        for p in sky_seq:
            f.write(f"{p[0]} {p[1]:.6f} {p[2]:.6f}\n")

        write_section(f, "BBS (R-Tree Best-First Search)")
        f.write(f"Runtime_ms: { (t3 - t2) * 1000:.3f}\n")
        f.write(f"Skyline_Count: {len(sky_bbs)}\n")
        f.write("Points (id x y):\n")
        for p in sky_bbs:
            f.write(f"{p[0]} {p[1]:.6f} {p[2]:.6f}\n")

        write_section(f, "BBS + Divide-and-Conquer")
        f.write(f"Runtime_ms: { (t5 - t4) * 1000:.3f}\n")
        f.write(f"Skyline_Count: {len(sky_bbs_dac)}\n")
        f.write("Points (id x y):\n")
        for p in sky_bbs_dac:
            f.write(f"{p[0]} {p[1]:.6f} {p[2]:.6f}\n")

    return {
        "n": n,
        "seq_ms": (t1 - t0) * 1000.0,
        "bbs_ms": (t3 - t2) * 1000.0,
        "dac_ms": (t5 - t4) * 1000.0,
        "consistent": consistent,
        "out": output_path
    }

if __name__ == "__main__":
    in_path = sys.argv[1] if len(sys.argv) > 1 else "city1.txt"
    out_path = sys.argv[2] if len(sys.argv) > 2 else "task2_output.txt"
    stats = run_all(in_path, out_path)
    print("Finished.")
    print(f"Dataset: {in_path}")
    print(f"Total points: {stats['n']}")
    print(f"Sequential Scan: {stats['seq_ms']:.3f} ms")
    print(f"BBS: {stats['bbs_ms']:.3f} ms")
    print(f"BBS + Divide-and-Conquer: {stats['dac_ms']:.3f} ms")
    print(f"Consistent results across algorithms: {stats['consistent']}")
    print(f"Output written to: {stats['out']}")
