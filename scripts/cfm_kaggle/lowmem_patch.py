"""Memory-only change to the original cfm_training.py, so a batch of 4 fits a 16 GB GPU.

The original computes both MLPs on all 4 x 50176 patches at once, then one loss per
direction: 1 - mean cosine similarity over the patches with 3D features. The patch
below runs the MLPs one part at a time, only on those patches, and back-propagates
-(sum of cosines of the part) / (valid patches in the whole batch). The gradients add
up to exactly the full-batch gradient (the MLPs act on each patch separately), and the
optimiser steps once per batch as before. The logged losses are the same numbers.
"""

OLD_START = "            # Predictions."
OLD_END = "            cos_sim_3Dto2D, cos_sim_2Dto3D ="
NEW = """            # Predictions and losses, one part at a time (memory only; same gradient).
            batched = xyz_patch.dim() == 3
            xyz_mask = (xyz_patch.sum(axis = -1)  == 0) # Mask only the feature vectors that are 0 everywhere.
            n_valid = (~xyz_mask).sum()
            optimizer.zero_grad()
            sum_2Dto3D = torch.zeros((), device = device)
            sum_3Dto2D = torch.zeros((), device = device)
            for j in (range(xyz_patch.shape[0]) if batched else [None]):
                xp = xyz_patch[j] if batched else xyz_patch
                rp = rgb_patch[j] if batched else rgb_patch
                keep = ~(xyz_mask[j] if batched else xyz_mask)
                c_2Dto3D = metric(CFM_2Dto3D(rp[keep]), xp[keep]).sum()
                c_3Dto2D = metric(CFM_3Dto2D(xp[keep]), rp[keep]).sum()
                (-(c_2Dto3D + c_3Dto2D) / n_valid).backward()
                sum_2Dto3D = sum_2Dto3D + c_2Dto3D.detach()
                sum_3Dto2D = sum_3Dto2D + c_3Dto2D.detach()
            loss_2Dto3D = 1 - sum_2Dto3D / n_valid
            loss_3Dto2D = 1 - sum_3Dto2D / n_valid

"""
OLD_OPT = "                optimizer.zero_grad()\n\n                loss_3Dto2D.backward(), loss_2Dto3D.backward()\n\n"


def patch(src: str) -> str:
    i, j = src.index(OLD_START), src.index(OLD_END)
    assert src.count(OLD_OPT) == 1
    return (src[:i] + NEW + src[j:]).replace(OLD_OPT, "")
