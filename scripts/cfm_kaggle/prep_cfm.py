"""CPU-only: the original CFM preprocessing of MVTec 3D-AD point clouds.

Runs processing/preprocess_mvtec.py's preprocess_pc unchanged on each point cloud,
then stores what the original loader reads next: the cloud resized to 224 x 224 with
nearest-neighbour interpolation (utils/mvtec3d_utils.resize_organized_pc). Writing
that back as a 224 px tiff gives the loader identical input, because a nearest resize
from 224 to 224 is the identity.
"""

import glob
import shutil
import subprocess
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

CATS = __CATS__
CFM_COMMIT = "63288af858baf773ae56971e6c917b6f62d4afcc"
CFM = Path("/tmp/cfm")
OUT = Path("/kaggle/working")


def sh(cmd):
    print("+", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)


def one(path):
    sys.path.insert(0, str(CFM))
    import processing.preprocess_mvtec as pm
    from utils.mvtec3d_utils import read_tiff_organized_pc, resize_organized_pc

    pm.tiff.imsave = pm.tiff.imwrite  # imsave was removed from newer tifffile
    pm.preprocess_pc(path)
    return resize_organized_pc(read_tiff_organized_pc(path)).float().numpy()  # (3, 224, 224)


def main():
    sh("pip install -q open3d tifffile")
    sh(f"git clone -q https://github.com/CVLAB-Unibo/crossmodal-feature-mapping {CFM}")
    sh(f"git -C {CFM} checkout -q {CFM_COMMIT}")
    src = Path(glob.glob("/kaggle/input/**/mvtec_3d_anomaly_detection/bagel", recursive=True)[0]).parent
    for cat in CATS:
        t0 = time.time()
        dst = Path("/tmp/data") / cat
        shutil.copytree(src / cat, dst)
        tiffs = sorted(str(p) for p in dst.rglob("*.tiff"))
        with Pool(4) as pool:
            arrays = pool.map(one, tiffs, chunksize=4)
        keys = [str(Path(t).relative_to(dst)) for t in tiffs]
        np.savez_compressed(OUT / f"pc224_{cat}.npz", keys=np.array(keys), pcs=np.stack(arrays))
        shutil.rmtree(dst)
        print(f"{cat}: {len(tiffs)} clouds in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
