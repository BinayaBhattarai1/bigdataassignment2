
import sys, time, math
import numpy as np
from tqdm import tqdm

def read_points_txt(path):
    pts = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s: continue
            parts = s.split()
            if len(parts) < 3: continue
            pid = int(parts[0]); x = float(parts[1]); y = float(parts[2])
            pts.append((pid, x, y))
    return pts

def euclid(x1,y1,x2,y2):
    dx=x1-x2; dy=y1-y2
    return math.sqrt(dx*dx+dy*dy)

def min_dist_point_to_mbr(qx,qy,m):
    minx,miny,maxx,maxy = m
    cx = qx if (minx <= qx <= maxx) else (minx if qx < minx else maxx)
    cy = qy if (miny <= qy <= maxy) else (miny if qy < miny else maxy)
    dx = qx - cx; dy = qy - cy
    return math.sqrt(dx*dx + dy*dy)

# Sequential 
def sequential_nn(dataset, qx, qy):
    best=None; bestd=float("inf")
    for p in dataset:
        d = euclid(qx,qy,p[1],p[2])
        if d < bestd:
            bestd = d; best = p
    return best

#  STR R-Tree (bulk load) 
class RTreeNode:
    __slots__=("is_leaf","bbox","children","points")
    def __init__(self, is_leaf):
        self.is_leaf = is_leaf
        self.bbox = None           # (minx,miny,maxx,maxy)
        self.children = []         # internal: list[RTreeNode]
        self.points = []           # leaf:    list[(id,x,y)]

def bbox_of_points(block):
    xs = [p[1] for p in block]; ys = [p[2] for p in block]
    return (min(xs), min(ys), max(xs), max(ys))

def bbox_of_nodes(nodes):
    minx=min(n.bbox[0] for n in nodes)
    miny=min(n.bbox[1] for n in nodes)
    maxx=max(n.bbox[2] for n in nodes)
    maxy=max(n.bbox[3] for n in nodes)
    return (minx,miny,maxx,maxy)

def str_build_leaves(points, M):
    # Sort by X, slice vertically, within each slice sort by Y, pack into leaves of size <= M
    n = len(points)
    if n == 0:
        node = RTreeNode(True); node.bbox = (0,0,0,0); return [node]
    # number of leaves L ~ ceil(n/M), number of vertical slices S ~ ceil(sqrt(L))
    L = (n + M - 1) // M
    S = int(math.ceil(math.sqrt(L)))
    pts = sorted(points, key=lambda p: p[1])       # by x
    slice_size = (n + S - 1) // S
    leaves = []
    for i in range(S):
        s = pts[i*slice_size : min((i+1)*slice_size, n)]
        s.sort(key=lambda p: p[2])                  # by y
        for j in range(0, len(s), M):
            block = s[j:j+M]
            leaf = RTreeNode(True)
            leaf.points = block
            leaf.bbox = bbox_of_points(block)
            leaves.append(leaf)
    return leaves

def str_build_tree(points, M=64):
    # Bottom level (leaves)
    level = str_build_leaves(points, M)
    if not level: 
        root = RTreeNode(True); root.bbox=(0,0,0,0); return root
    # Build upper levels with STR on nodes (by bbox centers)
    while len(level) > 1:
        L = len(level)
        S = int(math.ceil(math.sqrt((L + M - 1) // M)))
        # sort by center-x, slice, then within each slice sort by center-y, pack into parents of M
        level.sort(key=lambda n: ( (n.bbox[0]+n.bbox[2])*0.5 ))
        slice_size = (L + S - 1)//S
        next_level = []
        for i in range(S):
            chunk = level[i*slice_size : min((i+1)*slice_size, L)]
            chunk.sort(key=lambda n: ( (n.bbox[1]+n.bbox[3])*0.5 ))
            for j in range(0, len(chunk), M):
                group = chunk[j:j+M]
                parent = RTreeNode(False)
                parent.children = group
                parent.bbox = bbox_of_nodes(group)
                next_level.append(parent)
        level = next_level
    return level[0]

def rtree_bab_nn(root, qx, qy):
    # DFS with child ordering by lower bound (no heapq used)
    best=None; bestd=float("inf")
    stack=[root]
    while stack:
        node = stack.pop()
        if node.bbox is None: continue
        if min_dist_point_to_mbr(qx,qy,node.bbox) >= bestd:  # prune
            continue
        if node.is_leaf:
            for p in node.points:
                d = euclid(qx,qy,p[1],p[2])
                if d < bestd:
                    bestd = d; best = p
        else:
            ch = list(node.children)
            ch.sort(key=lambda c: min_dist_point_to_mbr(qx,qy,c.bbox))
            for c in reversed(ch):          # push worst first so best pops first
                if min_dist_point_to_mbr(qx,qy,c.bbox) < bestd:
                    stack.append(c)
    return best

#  KD-Tree (Divide & Conquer)
class KDNode:
    __slots__=("point","left","right","axis","bbox")
    def __init__(self, point=None, left=None, right=None, axis=0, bbox=None):
        self.point=point; self.left=left; self.right=right; self.axis=axis; self.bbox=bbox

def kd_build(points, depth=0):
    if not points: return None
    ax = depth % 2                   # 0=x, 1=y
    points.sort(key=lambda p: p[1+ax])
    mid = len(points)//2
    med = points[mid]
    left = kd_build(points[:mid], depth+1)
    right= kd_build(points[mid+1:], depth+1)
    xs=[med[1]]; ys=[med[2]]
    if left and left.bbox:  xs += [left.bbox[0], left.bbox[2]];  ys += [left.bbox[1], left.bbox[3]]
    if right and right.bbox:xs += [right.bbox[0], right.bbox[2]]; ys += [right.bbox[1], right.bbox[3]]
    bbox = (min(xs), min(ys), max(xs), max(ys))
    return KDNode(med,left,right,ax,bbox)

def kd_query(node, qx, qy, best, bestd):
    if node is None: return best, bestd
    d = euclid(qx,qy,node.point[1],node.point[2])
    if d < bestd: bestd=d; best=node.point
    ax = node.axis
    qv = qx if ax==0 else qy
    split = node.point[1+ax]
    first, second = (node.left,node.right) if qv < split else (node.right,node.left)
    best, bestd = kd_query(first, qx, qy, best, bestd)
    # prune secondary by bbox
    if second and min_dist_point_to_mbr(qx,qy,second.bbox) < bestd:
        best, bestd = kd_query(second, qx, qy, best, bestd)
    return best, bestd

#  Runner 
def run(dataset_path, queries_path, out_path):
    dataset = read_points_txt(dataset_path)
    queries = read_points_txt(queries_path)
    if not dataset: raise SystemExit("Dataset empty")
    if not queries: raise SystemExit("Queries empty")

    # 1) Sequential
    print("▶ Running Method 1 (Sequential NN) …", flush=True)
    t0=time.time()
    seq=[]
    for _,qx,qy in tqdm(queries, desc="Sequential NN"):
        seq.append(sequential_nn(dataset,qx,qy))
    seq_time = time.time()-t0

    # 2) R-Tree BaB (FAST STR bulk-loading)
    print("▶ Building R-Tree (STR bulk-load) …", flush=True)
    t0b=time.time()
    rroot = str_build_tree(dataset, M=64)      # larger node size = shallower tree = faster
    r_build = time.time()-t0b

    print("▶ Running Method 2 (R-Tree BaB) …", flush=True)
    t0=time.time()
    rres=[]
    for _,qx,qy in tqdm(queries, desc="R-Tree BaB NN"):
        rres.append(rtree_bab_nn(rroot,qx,qy))
    r_time=time.time()-t0

    # 3) Divide-and-Conquer (KD-Tree)
    print("▶ Building KD-Tree …", flush=True)
    t0b=time.time()
    kdroot = kd_build(list(dataset))
    kd_build_time = time.time()-t0b

    print("▶ Running Method 3 (KD-Tree BaB) …", flush=True)
    t0=time.time()
    kdres=[]
    for _,qx,qy in tqdm(queries, desc="KD-Tree BaB NN"):
        bp,_ = kd_query(kdroot,qx,qy,None,float("inf"))
        kdres.append(bp)
    kd_time=time.time()-t0

    # Agreement check
    agree = all(a[0]==b[0]==c[0] for a,b,c in zip(seq,rres,kdres))

    # Write output
    with open(out_path,"w",encoding="utf-8") as f:
        f.write("=== Task 1: Nearest Neighbor (Restaurant) ===\n")

        f.write("\n[Method 1] Sequential Scan\n")
        for i,p in enumerate(seq, start=1):
            f.write(f"Query {i} → id={p[0]}, x={p[1]:.6f}, y={p[2]:.6f}\n")
        f.write(f"Total running time (Method 1): {seq_time:.6f} seconds\n")

        f.write("\n[Method 2] Branch-and-Bound with STR R-Tree\n")
        for i,p in enumerate(rres, start=1):
            f.write(f"Query {i} → id={p[0]}, x={p[1]:.6f}, y={p[2]:.6f}\n")
        f.write(f"Index build time (Method 2): {r_build:.6f} seconds\n")
        f.write(f"Total running time (Method 2): {r_time:.6f} seconds\n")

        f.write("\n[Method 3] Branch-and-Bound + Divide-and-Conquer (KD-Tree)\n")
        for i,p in enumerate(kdres, start=1):
            f.write(f"Query {i} → id={p[0]}, x={p[1]:.6f}, y={p[2]:.6f}\n")
        f.write(f"Index build time (Method 3): {kd_build_time:.6f} seconds\n")
        f.write(f"Total running time (Method 3): {kd_time:.6f} seconds\n")

        f.write(f"\nAll methods agree on NN for all queries: {agree}\n")

    print(f" Wrote results to: {out_path}", flush=True)

# ---------------------- CLI ----------------------
if __name__ == "__main__":
    if len(sys.argv) != 4:
        print("Usage: python task1.py <dataset.txt> <queries.txt> <output.txt>")
        sys.exit(1)
    run(sys.argv[1], sys.argv[2], sys.argv[3])
