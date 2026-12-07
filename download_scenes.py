"""Download N scenes of InteriorGS and convert the compressed ply into a standard 3DGS ply (scene.ply).
Needs: huggingface-cli login (and having accepted the dataset terms), node/npx.
   python download_scenes.py --n 60 --out data
"""
import argparse, os, subprocess
from huggingface_hub import HfApi, snapshot_download

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=60)
ap.add_argument("--out", default="data")
a = ap.parse_args()
repo = "spatialverse/InteriorGS"
files = HfApi().list_repo_files(repo, repo_type="dataset")
scenes = sorted({f.split("/")[0] for f in files if f.count("/") >= 1 and f.split("/")[0][:4].isdigit()})[: a.n]
print(len(scenes), "scenes:", scenes[:3], "...")
for s in scenes:
    snapshot_download(repo, repo_type="dataset", local_dir=a.out,
                      allow_patterns=[f"{s}/3dgs_compressed.ply", f"{s}/structure.json", f"{s}/labels.json"])
    src, dst = f"{a.out}/{s}/3dgs_compressed.ply", f"{a.out}/{s}/scene.ply"
    if not os.path.exists(dst):
        # check `npx @playcanvas/splat-transform --help` if this CLI changed
        subprocess.run(["npx", "-y", "@playcanvas/splat-transform", src, dst], check=True)
