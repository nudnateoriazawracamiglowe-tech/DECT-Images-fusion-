import os
import time
import numpy as np
import SimpleITK as sitk
import matplotlib.pyplot as plt
from scipy.ndimage import shift as ndi_shift
from skimage.registration import phase_cross_correlation

folder_60 = "ct_świnia_1_60/pig_60kv-3s-280uas"
folder_90 = "ct_świnia_noga_90/pig_90kv-1.6s-280uas"
out_folder = "/home/horrorowna/Dokumenty/inżynierka/fusion_pigleg_60_90/fused_weighted"
tile_size = 100
stride = 1  # set e.g. 50 for a fast check across the stack

weight_60 = 0.5  # weight for 60 kV gray intensity (weight_90 = 1.0 - weight_60)
save_fused_tifs = True  # set False to preview without writing all fused slices

files_60 = sorted(f for f in os.listdir(folder_60) if f.lower().endswith(".tif"))
files_90 = sorted(f for f in os.listdir(folder_90) if f.lower().endswith(".tif"))

if len(files_60) != len(files_90):
    print(f"Warning: slice count mismatch ({len(files_60)} vs {len(files_90)})")

n_pairs = min(len(files_60), len(files_90))
sampled_pairs = list(enumerate(zip(files_60[:n_pairs], files_90[:n_pairs])))[::stride]
plot_indices = sorted({0, n_pairs // 3, (2 * n_pairs) // 3, max(0, n_pairs - 1)})


def ncc_score(a, b):
    a_f = a.astype(np.float64) - np.mean(a)
    b_f = b.astype(np.float64) - np.mean(b)
    denom = np.linalg.norm(a_f) * np.linalg.norm(b_f)
    return float(np.sum(a_f * b_f) / denom) if denom > 0 else 0.0


def norm_f32(arr):
    f = arr.astype(np.float32)
    return (f - f.mean()) / (f.std() + 1e-8)


def fuse_weighted_gray(arr_60, arr_90, dy_dx, w60=0.5):
    w90 = 1.0 - w60
    a60 = arr_60.astype(np.float32)
    a90 = arr_90.astype(np.float32)
    # Apply inverse of detected (dy, dx) offset so 90 kV aligns onto 60 kV
    a90_aligned = ndi_shift(a90, shift=(-float(dy_dx[0]), -float(dy_dx[1])), order=1, mode="nearest")
    fused = w60 * a60 + w90 * a90_aligned
    if np.issubdtype(arr_60.dtype, np.integer):
        info = np.iinfo(arr_60.dtype)
        return np.clip(np.rint(fused), info.min, info.max).astype(arr_60.dtype)
    return fused.astype(arr_60.dtype)


os.makedirs(out_folder, exist_ok=True)

mismatches = 0
mask = None
ncc_scores = []
shifts = []
saved_plots = []
fused_previews = []
t0 = time.perf_counter()

for step, (i, (fname_60, fname_90)) in enumerate(sampled_pairs, start=1):
    im_60 = sitk.ReadImage(os.path.join(folder_60, fname_60))
    im_90 = sitk.ReadImage(os.path.join(folder_90, fname_90))

    imarray_60 = sitk.GetArrayFromImage(im_60)
    imarray_90 = sitk.GetArrayFromImage(im_90)

    if imarray_60.shape != imarray_90.shape:
        raise ValueError(f"Image dimensions differ at pair {i}: {fname_60}, {fname_90}")

    if mask is None:
        rows, cols = np.indices(imarray_60.shape)
        mask = ((rows // tile_size) + (cols // tile_size)) % 2 == 0
        del rows, cols
    elif imarray_60.shape != mask.shape:
        raise ValueError(f"Shape changed at pair {i}: {fname_60}, {fname_90}")

    for name in ["GetSize", "GetSpacing", "GetOrigin", "GetDirection", "GetPixelIDTypeAsString"]:
        v60 = getattr(im_60, name)()
        v90 = getattr(im_90, name)()
        if v60 != v90:
            mismatches += 1
            print(f"{fname_60}: {name} differs: {v60} vs {v90}")

    ncc = ncc_score(imarray_60, imarray_90)
    shift, _, _ = phase_cross_correlation(
        norm_f32(imarray_60),
        norm_f32(imarray_90),
        upsample_factor=1,
    )
    ncc_scores.append(ncc)
    shifts.append(shift)

    fused_slice = fuse_weighted_gray(imarray_60, imarray_90, shift, w60=weight_60)

    if save_fused_tifs:
        out_im = sitk.GetImageFromArray(fused_slice)
        out_im.CopyInformation(im_60)
        sitk.WriteImage(out_im, os.path.join(out_folder, fname_60))

    if i in plot_indices:
        cb = np.where(mask, imarray_60, imarray_90)
        saved_plots.append((i, cb, ncc, shift))
        fused_previews.append((i, fused_slice))

    if step % 200 == 0 or step == len(sampled_pairs):
        elapsed = time.perf_counter() - t0
        print(f"Processed {step}/{len(sampled_pairs)} sampled pairs ({elapsed:.1f}s)")

    del im_60, im_90, imarray_60, imarray_90, fused_slice

shifts_arr = np.array(shifts)
ncc_arr = np.array(ncc_scores)
np.save(os.path.join(out_folder, "shifts.npy"), shifts_arr)
np.save(os.path.join(out_folder, "ncc.npy"), ncc_arr)

min_idx_pos = int(np.argmin(ncc_arr))
min_slice_idx = sampled_pairs[min_idx_pos][0]

print(f"Checked {len(sampled_pairs)} sampled pairs (total {n_pairs}), {mismatches} geometry mismatches")
print(f"NCC  -> min: {ncc_arr.min():.4f} (at slice {min_slice_idx}), median: {np.median(ncc_arr):.4f}, max: {ncc_arr.max():.4f}")
print(f"Shift (dy, dx) mean: ({shifts_arr[:, 0].mean():.2f}, {shifts_arr[:, 1].mean():.2f}) px")
print(f"Shift (dy, dx) std : ({shifts_arr[:, 0].std():.2f}, {shifts_arr[:, 1].std():.2f}) px")
# NCC= Normalized Cross-Correlation, shift in pixels (dy, dx)
fig, axes = plt.subplots(2, 2, figsize=(12, 12))
for ax, (idx, cb, ncc, shift) in zip(axes.ravel(), saved_plots):
    ax.imshow(cb, cmap="gray")
    ax.set_title(f"Slice {idx} | NCC={ncc:.3f} | shift=({shift[0]:.1f}, {shift[1]:.1f})")
    ax.axis("off")

plt.tight_layout()
plt.show()

fig_f, axes_f = plt.subplots(2, 2, figsize=(12, 12))
for ax, (idx, f_img) in zip(axes_f.ravel(), fused_previews):
    ax.imshow(f_img, cmap="gray")
    ax.set_title(f"Fused (w60={weight_60:.2f}) | Slice {idx}")
    ax.axis("off")

plt.tight_layout()
plt.show()