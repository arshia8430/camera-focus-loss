"""Scan the downloaded InteriorGS scenes, keep every (scene, room) that scene_geometry.prepare() accepts, shuffle once with a
fixed seed and write <data>/index.json (seed i of exp8 == i-th pair).   CPU only.

  python build_index.py --data data
  python build_index.py --inspect data/0001_839920      # label vocabulary / file format of one scene (check this first!)
"""
import argparse, json, os, collections
import numpy as np
import scene_geometry as sg


def inspect(root):
    S = json.load(open(os.path.join(root, "structure.json")))
    raw = json.load(open(os.path.join(root, "labels.json")))
    print("structure keys:", list(S.keys()), "| rooms", len(S["rooms"]), "walls", len(S["walls"]), "holes", len(S["holes"]))
    print("labels.json key sets (count x keys, one example):")
    print(sg.key_summary(raw))
    L = sg.parse_labels(raw)
    cnt = collections.Counter(o["label"] for o in L)
    kept = collections.Counter(o["label"] for o in L if sg.keep_object(o))
    print(f"{len(L)} objects, {sum(kept.values())} kept as obstacles/focus candidates")
    print("excluded labels :", {k: v for k, v in cnt.items() if k not in kept})
    print("kept labels     :", dict(kept.most_common(40)))
    print("excluded when the LAST word is one of:", sg.EXCLUDE_LAST, "| or contains:", sg.EXCLUDE_PHRASE)
    print("(thin / tiny boxes are also dropped: height < 5 cm or a horizontal side < 3 cm; chandeliers etc. stay as obstacles but are never the focus)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--inspect", default=None)
    ap.add_argument("--min_area", type=float, default=8.0)
    a = ap.parse_args()
    if a.inspect:
        return inspect(a.inspect)
    pairs, skipped = [], []
    for d in sorted(os.listdir(a.data)):
        root = os.path.join(a.data, d)
        if not all(os.path.exists(os.path.join(root, f)) for f in ("scene.ply", "structure.json", "labels.json")):
            continue
        S = json.load(open(os.path.join(root, "structure.json")))
        for r in range(len(S["rooms"])):
            try:
                g = sg.prepare(root, r)
                if g["room_area"] < a.min_area:
                    raise RuntimeError(f"room area {g['room_area']:.1f} m2 < {a.min_area}")
                pairs.append([d, r])
            except Exception as e:                       # noqa: BLE001 - report every skipped room
                skipped.append((d, r, str(e)[:90]))
    order = np.random.RandomState(0).permutation(len(pairs))
    pairs = [pairs[i] for i in order]
    json.dump(pairs, open(os.path.join(a.data, "index.json"), "w"))
    print(f"{len(pairs)} usable (scene, room) pairs -> {a.data}/index.json   (skipped {len(skipped)})")
    for s in skipped[:15]:
        print("  skipped", s)
    print("exp8 needs seeds up to 105 (tuning 100-105, test 10-39): ", "OK" if len(pairs) > 105 else
          f"NOT ENOUGH, download more scenes (need >= 106 pairs, have {len(pairs)})")


if __name__ == "__main__":
    main()