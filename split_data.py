import argparse
import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from PIL import Image

IMG_EXTS = {".jpg", ".jpeg", ".png"} #only count these as images


# Hashing helpers


def dhash(img: Image.Image, size: int = 8) -> str: # Takes an image and returns a short text fingerprint. Two copies of the same photo give the same fingerprint, even if one was resized or re-saved.
    small = img.convert("L").resize((size + 1, size), Image.BILINEAR) #convert("L") → grayscale (one brightness value per pixel)
    px = list(small.tobytes())  # one 0-255 value per pixel (grayscale)
    bits = []
    for row in range(size):
        for col in range(size):
            left = px[row * (size + 1) + col]
            right = px[row * (size + 1) + col + 1]
            bits.append("1" if left > right else "0")
    return f"{int(''.join(bits), 2):016x}" #join the 64 bits into a string, convert it to integer, then format it as a 16-character hex string. This is the fingerprint.


def hash_file(path: str): #reads files raw bytes and computes the MD5 hash. 
    #Return (path, md5, dhash) for one image. Runs in a worker process.
    data = Path(path).read_bytes()
    md5 = hashlib.md5(data).hexdigest()
    try:
        with Image.open(path) as img:
            dh = dhash(img)
    except Exception:
        dh = None  # unreadable image: it still gets its own group via MD5
    return path, md5, dh


def leaf_key(filename: str) -> str:
    """Turn an image filename into the key format used by leaf-map.json.

    Files look like: '0a1b...uuid___RS_Early.B 7557.JPG'
    The leaf map uses: 'rs_early.b 7557'  (part after '___', lowercase, no ext)
    """
    stem = filename.rsplit(".", 1)[0]
    return stem.split("___")[-1].strip().lower()


# Union-find: merges images into groups that must share a split

class UnionFind: #starts with every image as its own parent. everyone is their own group. when we find a duplicate, we merge them into one group by making one the parent of the other.
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]  # path halving
            x = self.parent[x]
        return x #whos the leader? follow the parent pointers up until you reach an image thats its own parent. that is the leader. 

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra #group a and b. find both leaders. if theyre differnt make one leader pint t the other. now they are in the same group.


def union_by_key(uf: UnionFind, keys) -> int: 
    """Union every pair of images that share a key. Returns how many merges."""
    #key is one value per image. first_seen remembers the first image that had that key. if we see the same key again, we merge the two images into one group.
    first_seen = {}
    merges = 0
    for idx, key in enumerate(keys): # go through every image.
        if key is None:
            continue
        if key in first_seen:
            if uf.find(first_seen[key]) != uf.find(idx):
                merges += 1
            uf.union(first_seen[key], idx)
        else:
            first_seen[key] = idx
    return merges # seen this key before? then the image matches an earlier one so merge it. count only if they werente arleady in same group 


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True, 
                    help="the 'color' folder: one subfolder per class") # the color folder
    ap.add_argument("--leaf-map", default=None,
                    help="defaults to leaf-map.json next to this script, or data/leaf-map.json") #None means look for it automatically. 
    ap.add_argument("--out-dir", default="splits") #where to write splits
    ap.add_argument("--val-frac", type=float, default=0.20) #20% of the data will be used for validation.
    ap.add_argument("--test-frac", type=float, default=0.20) #20% of the data will be used for testing. 60% will be used for training.
    ap.add_argument("--seed", type=int, default=42) #the same shuffle every run
    ap.add_argument("--workers", type=int, default=8) #8 parallel processes to hash images. more = faster, but uses more CPU and RAM.
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True) #turns the paths into Path objects and creates the output directory if it doesn't exist.

    #1. List every image and its class (folder name) 
    classes = sorted(d.name for d in data_dir.iterdir() if d.is_dir())
    paths, labels = [], []
    for cls in classes:
        for f in sorted((data_dir / cls).iterdir()):
            if f.suffix.lower() in IMG_EXTS:
                paths.append(str(f))
                labels.append(cls)
    n = len(paths)
    print(f"Found {n} images in {len(classes)} classes")

    #2. Hash every file (in parallel; ~1-3 min for 54k images)
    print("Hashing images to find duplicates...")
    md5s, dhashes = [None] * n, [None] * n
    index = {p: i for i, p in enumerate(paths)}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for k, (p, md5, dh) in enumerate(pool.map(hash_file, paths, chunksize=256)):
            md5s[index[p]] = md5
            dhashes[index[p]] = dh
            if (k + 1) % 5000 == 0:
                print(f"  hashed {k + 1}/{n}")

    #3. Look up each image's physical-leaf ID
    #find the leaf map whether files are flat or in src/ + data/ folders
    if args.leaf_map:
        leaf_map_path = Path(args.leaf_map)
    else:
        here = Path(__file__).resolve().parent
        candidates = [here / "leaf-map.json", here.parent / "data" / "leaf-map.json",
                      Path("leaf-map.json"), Path("data") / "leaf-map.json"]
        leaf_map_path = next((p for p in candidates if p.exists()), None)
        if leaf_map_path is None:
            raise SystemExit("leaf-map.json not found: put it next to split_data.py "
                             "or pass --leaf-map PATH")
    print(f"Using leaf map: {leaf_map_path}")
    leaf_map = json.loads(leaf_map_path.read_text())
    leaf_ids = []
    for p in paths:
        ids = leaf_map.get(leaf_key(Path(p).name))
        # A few filenames map to more than one leaf ID; the first is enough
        # to keep the image with (at least) one of its leaf's other photos.
        leaf_ids.append(ids[0] if ids else None)
    n_with_leaf = sum(x is not None for x in leaf_ids)

    #4. Merge images into group
    uf = UnionFind(n)
    merges_leaf = union_by_key(uf, leaf_ids)
    merges_md5 = union_by_key(uf, md5s)
    merges_dh = union_by_key(uf, dhashes)

    groups = defaultdict(list)  # root index -> image indices
    for i in range(n):
        groups[uf.find(i)].append(i)

    # 5. Stratified GROUP split 
    # Each group gets the label most of its images have (almost always all
    # of them), then within each class we fill test, then val, then train.
    rng = random.Random(args.seed)
    groups_by_class = defaultdict(list)
    for root, members in groups.items():
        major = Counter(labels[i] for i in members).most_common(1)[0][0]
        groups_by_class[major].append(members)

    split_of = [None] * n
    for cls in classes:
        cls_groups = groups_by_class[cls]
        rng.shuffle(cls_groups)
        total = sum(len(g) for g in cls_groups)
        test_target = round(total * args.test_frac)
        val_target = round(total * args.val_frac)
        n_test = n_val = 0
        for g in cls_groups:
            if n_test < test_target:
                split, n_test = "test", n_test + len(g)
            elif n_val < val_target:
                split, n_val = "val", n_val + len(g)
            else:
                split = "train"
            for i in g:
                split_of[i] = split

    #6. Doubles check: no group appears in two splits
    for members in groups.values():
        assert len({split_of[i] for i in members}) == 1, "group leaked across splits!"

    #7. Write the CSVs 
    class_to_idx = {c: i for i, c in enumerate(classes)}
    root_to_gid = {root: gid for gid, root in enumerate(groups)}
    rows = defaultdict(list)
    for i in range(n):
        rel = Path(paths[i]).relative_to(data_dir).as_posix()
        rows[split_of[i]].append(
            (rel, labels[i], class_to_idx[labels[i]], root_to_gid[uf.find(i)]))

    for split in ("train", "val", "test"):
        with open(out_dir / f"{split}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["path", "label", "label_idx", "group"])
            w.writerows(rows[split])

    (out_dir / "classes.json").write_text(json.dumps(classes, indent=2))

    # Per-class counts table (the spec asks to document classes + counts)
    with open(out_dir / "class_counts.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["class", "train", "val", "test", "total"])
        counts = {s: Counter(r[1] for r in rows[s]) for s in ("train", "val", "test")}
        for cls in classes:
            tr, va, te = (counts[s][cls] for s in ("train", "val", "test"))
            w.writerow([cls, tr, va, te, tr + va + te])

    sizes = [len(g) for g in groups.values()]
    summary = [
        f"images: {n}",
        f"classes: {len(classes)}",
        f"images with a leaf ID in leaf-map.json: {n_with_leaf}",
        f"merges from leaf IDs: {merges_leaf}",
        f"merges from identical files (MD5): {merges_md5}",
        f"merges from identical perceptual hashes (dHash): {merges_dh}",
        f"groups: {len(groups)} (largest has {max(sizes)} images, "
        f"{sum(s > 1 for s in sizes)} groups have 2+ images)",
        f"train / val / test images: {len(rows['train'])} / "
        f"{len(rows['val'])} / {len(rows['test'])}",
        f"seed: {args.seed}",
    ]
    (out_dir / "summary.txt").write_text("\n".join(summary) + "\n")
    print("\n".join(summary))
    print(f"Wrote splits to {out_dir}/")


if __name__ == "__main__": 
    main()
