"""Original crossmodal feature mapping (CFM) under FactoryLens-C faults, on a Kaggle GPU.

Trains each category with the authors' unchanged cfm_training.py, then scores the
clean validation split and the test split under 13 conditions with the maps of the
original cfm_inference.py. See docs/prereg_crossmodal.md (amendment of 2026-12-16).
"""

import glob
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

CATS = __CATS__
CFM_COMMIT = "63288af858baf773ae56971e6c917b6f62d4afcc"
FL_TAG = "v1.4.0"
CONDITIONS = [
    "clean",
    "gaussian_noise", "defocus_blur", "brightness", "jpeg", "occlusion", "rgb_missing",
    "depth_noise", "holes", "quantise", "tilt", "misregister", "xyz_missing",
]
OUT = Path("/kaggle/working")
DATA = Path("/tmp/data")
CFM = Path("/tmp/cfm")
LOG = OUT / "log.txt"


def log(msg):
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def sh(cmd, **kw):
    log(f"+ {cmd}")
    subprocess.run(cmd, shell=True, check=True, **kw)


def setup():
    sh("nvidia-smi --query-gpu=name,memory.total --format=csv")
    sh("pip install -q open3d tifffile timm==1.0.3")
    sh("git clone -q https://github.com/erikwijmans/Pointnet2_PyTorch /tmp/p2")
    setup_py = Path("/tmp/p2/pointnet2_ops_lib/setup.py")
    s = setup_py.read_text()
    s = "\n".join(
        'os.environ["TORCH_CUDA_ARCH_LIST"] = "7.5"' if "TORCH_CUDA_ARCH_LIST" in line else line
        for line in s.splitlines()
    )
    setup_py.write_text(s)
    sh("pip install -q --no-build-isolation /tmp/p2/pointnet2_ops_lib")
    sh(f"git clone -q https://github.com/CVLAB-Unibo/crossmodal-feature-mapping {CFM}")
    sh(f"git -C {CFM} checkout -q {CFM_COMMIT}")
    (CFM / "checkpoints/feature_extractors").mkdir(parents=True, exist_ok=True)
    sh(
        "wget -q -O /tmp/cfm/checkpoints/feature_extractors/pointmae_pretrain.pth "
        "https://github.com/Pang-Yatian/Point-MAE/releases/download/main/pretrain.pth"
    )
    sh(f"git clone -q --depth 1 -b {FL_TAG} https://github.com/borabek/factorylens /tmp/fl")
    original = (CFM / "cfm_training.py").read_text()
    (CFM / "cfm_training_lowmem.py").write_text(patch(original))


def dataset_root():
    hits = glob.glob("/kaggle/input/**/mvtec_3d_anomaly_detection/bagel", recursive=True)
    assert hits, "MVTec 3D-AD not mounted"
    return Path(hits[0]).parent


def prepare(cat):
    """RGB and masks from the dataset; point clouds as preprocessed by prep_cfm.py."""
    import numpy as np
    import tifffile

    dst = DATA / cat
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(dataset_root() / cat, dst, ignore=shutil.ignore_patterns("*.tiff"))
    z = np.load(glob.glob(f"/kaggle/input/**/pc224_{cat}.npz", recursive=True)[0])
    for key, pc in zip(z["keys"], z["pcs"]):
        p = dst / str(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        tifffile.imwrite(p, np.ascontiguousarray(pc.transpose(1, 2, 0)))
    log(f"{cat}: wrote {len(z['keys'])} preprocessed point clouds")


def train(cat):
    env = dict(os.environ, WANDB_MODE="disabled", PYTHONUNBUFFERED="1")
    sh(
        f"cd {CFM} && python cfm_training_lowmem.py --dataset_path {DATA} --class_name {cat} "
        f"--epochs_no 50 --batch_size 4 --checkpoint_savepath {OUT}/checkpoints "
        f"> {OUT}/train_{cat}.txt 2>&1",
        env=env,
    )


def score(cat):
    os.chdir(CFM)
    for p in (str(CFM), "/tmp/fl/src"):
        if p not in sys.path:
            sys.path.insert(0, p)
    import numpy as np
    import pandas as pd
    import torch
    from PIL import Image
    from sklearn.metrics import roc_auc_score
    from torchvision import transforms

    from factorylens.corruptions import CORRUPTIONS, occlusion, rng_for
    from factorylens.data.mvtec3d import valid_points
    from models.feature_transfer_nets import FeatureProjectionMLP
    from models.features import MultimodalFeatures
    from utils.general_utils import SquarePad
    from utils.mvtec3d_utils import read_tiff_organized_pc, resize_organized_pc

    torch.manual_seed(42)
    np.random.seed(42)
    dev = "cuda"
    fe = MultimodalFeatures()
    m23 = FeatureProjectionMLP(in_features=768, out_features=1152)
    m32 = FeatureProjectionMLP(in_features=1152, out_features=768)
    ck = OUT / "checkpoints" / cat
    m23.load_state_dict(torch.load(ck / f"CFM_2Dto3D_{cat}_50ep_4bs.pth"))
    m32.load_state_dict(torch.load(ck / f"CFM_3Dto2D_{cat}_50ep_4bs.pth"))
    m23.to(dev).eval()
    m32.to(dev).eval()

    # the original rgb_transform, split so a fault can act on the 224 px uint8 image
    pre = transforms.Compose(
        [SquarePad(), transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC)]
    )
    post = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]
    )
    w_l, w_u = torch.ones(1, 1, 5, 5, device=dev) / 25, torch.ones(1, 1, 7, 7, device=dev) / 49

    def samples(split):
        out = []
        root = DATA / cat / split
        for defect in sorted(os.listdir(root)):
            for rgb in sorted(glob.glob(str(root / defect / "rgb" / "*.png"))):
                stem = Path(rgb).stem
                out.append((split, defect, stem, rgb, str(root / defect / "xyz" / f"{stem}.tiff")))
        return out

    def load(rgb_path, tiff_path):
        rgb = np.array(pre(Image.open(rgb_path).convert("RGB")))
        pc = resize_organized_pc(read_tiff_organized_pc(tiff_path)).float()
        return rgb, pc.permute(1, 2, 0).numpy().copy()

    def corrupt(cond, rgb, xyz, defect, stem):
        if cond == "clean":
            return rgb, xyz
        name, sev = cond
        c = CORRUPTIONS[name]
        rng = rng_for(0, name, sev, f"{defect}/{stem}")
        if c.sensor == "rgb":
            fg = valid_points(xyz)
            if name == "occlusion" and fg.any():
                rows, cols = np.nonzero(fg)
                j = rng.integers(len(rows))
                return occlusion(rgb, sev, rng, centre=np.array([rows[j], cols[j]])), xyz
            return c.apply(rgb, sev, rng), xyz
        return rgb, c.apply(xyz, sev, rng).astype(np.float32)

    def run(rgb, xyz):
        rgb_t = post(rgb).unsqueeze(0).to(dev)
        pc = torch.from_numpy(xyz).permute(2, 0, 1).unsqueeze(0).contiguous().to(dev)
        with torch.no_grad():
            rgb_patch, xyz_patch = fe.get_features_maps(rgb_t, pc)
            rgb_pred, xyz_pred = m32(xyz_patch), m23(rgb_patch)
            mask = xyz_patch.sum(axis=-1) == 0
            nrm = torch.nn.functional.normalize
            d3 = (nrm(xyz_pred, dim=1) - nrm(xyz_patch, dim=1)).pow(2).sum(1).sqrt()
            d3[mask] = 0.0
            d2 = (nrm(rgb_pred, dim=1) - nrm(rgb_patch, dim=1)).pow(2).sum(1).sqrt()
            d2[mask] = 0.0
            comb = (d2 * d3).reshape(1, 1, 224, 224)
            for _ in range(5):
                comb = torch.nn.functional.conv2d(comb, w_l, padding=2)
            for _ in range(3):
                comb = torch.nn.functional.conv2d(comb, w_u, padding=3)
            comb = comb.reshape(224, 224)
            image_score = (comb / torch.sqrt(comb[comb != 0].mean())).max().item()
        fg = ~mask.reshape(224, 224).cpu().numpy()
        d2, d3 = d2.reshape(224, 224).cpu().numpy(), d3.reshape(224, 224).cpu().numpy()
        q = (lambda m: float(np.quantile(m[fg], 0.25))) if fg.any() else (lambda m: float("nan"))
        return {
            "score": image_score,
            "max_d2d": float(d2.max()),
            "max_d3d": float(d3.max()),
            "q25_d2d": q(d2),
            "q25_d3d": q(d3),
            "n_object": int(fg.sum()),
        }

    rows = []
    graded = [n for n in CONDITIONS if n != "clean" and CORRUPTIONS[n].severities > 1]
    plan = [("validation", "clean")] + [("test", (n, v)) for v in (1, 2, 4, 5) for n in graded]
    cache = {s: [(m, load(m[3], m[4])) for m in samples(s)] for s in ("validation", "test")}
    for split, cond in plan:
        t0, failed = time.time(), 0
        for (sp, defect, stem, _, _), (rgb, xyz) in cache[split]:
            name, sev = (cond, 0) if cond == "clean" else cond
            r = {"category": cat, "split": sp, "condition": name, "severity": sev, "defect": defect, "stem": stem}
            try:
                r.update(run(*corrupt(cond, rgb, xyz, defect, stem)))
            except Exception as e:  # recorded, not worked around
                failed += 1
                r["error"] = f"{type(e).__name__}: {str(e)[:120]}"
            rows.append(r)
        df = pd.DataFrame([x for x in rows if x["condition"] == name and x["severity"] == sev and x["split"] == split])
        auroc = float("nan")
        if split == "test" and "score" in df and df["score"].notna().all():
            auroc = roc_auc_score(df["defect"] != "good", df["score"])
        log(f"{cat} {split} {cond}: {len(df)} parts, {failed} failed, AUROC {auroc:.3f}, {time.time() - t0:.0f}s")
    pd.DataFrame(rows).to_csv(OUT / f"scores_sev_{cat}.csv", index=False)


def worker(cats):
    # score-only rerun: checkpoints come from the factorylens-cfm-full output;
    # each category is scored in its own process (a second score() in one
    # process hit a CUDA illegal memory access in the full run)
    timing = {}
    me = os.path.abspath(globals().get("__file__", "/kaggle/src/script.py"))
    for cat in cats:
        t = {}
        try:
            src_ck = glob.glob(f"/kaggle/input/**/checkpoints/{cat}", recursive=True)[0]
            shutil.copytree(src_ck, OUT / "checkpoints" / cat, dirs_exist_ok=True)
            t0 = time.time(); prepare(cat); t["prepare"] = time.time() - t0
            t0 = time.time()
            subprocess.run([sys.executable, me, "score", cat], check=True)
            t["score"] = time.time() - t0
        except Exception:
            log(f"{cat} FAILED\n{traceback.format_exc()}")
            t["failed"] = True
        timing[cat] = t
        shutil.rmtree(DATA / cat, ignore_errors=True)
        log(f"{cat} done: {json.dumps({k: round(v) if isinstance(v, float) else v for k, v in t.items()})}")
        (OUT / f"timing_{cats[0]}.json").write_text(json.dumps(timing, indent=1))


def main():
    if len(sys.argv) > 2 and sys.argv[1] == "score":
        score(sys.argv[2])
        return
    if len(sys.argv) > 2 and sys.argv[1] == "worker":
        worker(sys.argv[2:])
        return
    t_all = time.time()
    setup()
    me = os.path.abspath(globals().get("__file__", "/kaggle/src/script.py"))
    procs = [
        subprocess.Popen([sys.executable, me, "worker", *half], env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu)))
        for gpu, half in enumerate([CATS[0::2], CATS[1::2]])
        if half
    ]
    for p in procs:
        p.wait()
    log(f"all done in {time.time() - t_all:.0f}s")


if __name__ == "__main__":
    main()
