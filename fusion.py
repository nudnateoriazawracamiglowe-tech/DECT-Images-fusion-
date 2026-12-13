import os
from PIL import Image
import numpy as np
import SimpleITK as sitk

folder_60 = "ct_świnia_1_60/pig_60kv-3s-280uas"
folder_90 = "ct_świnia_noga_90/pig_90kv-1.6s-280uas"

files_60 = sorted(f for f in os.listdir(folder_60) if f.endswith(".tif"))
files_90 = sorted(f for f in os.listdir(folder_90) if f.endswith(".tif"))

mismatches = 0                                   

for fname_60, fname_90 in zip(files_60, files_90):
    im_60 = Image.open(os.path.join(folder_60, fname_60))
    im_90 = Image.open(os.path.join(folder_90, fname_90))

    imarray_60 = np.array(im_60)
    imarray_90 = np.array(im_90)

    # geometry check
    f_60 = sitk.ReadImage(os.path.join(folder_60, fname_60))
    f_90 = sitk.ReadImage(os.path.join(folder_90, fname_90))

    for name in ["GetSize", "GetSpacing", "GetOrigin", "GetDirection", "GetPixelIDTypeAsString"]:
        v60, v90 = getattr(f_60, name)(), getattr(f_90, name)()
        if v60 != v90:
            mismatches += 1
            print(f"{fname_60}: {name} differs: {v60} vs {v90}")

    fused = (imarray_60.astype(np.float32) + imarray_90.astype(np.float32)) / 2

    im_60.close()
    im_90.close()

    del im_60, im_90, imarray_60, imarray_90, fused

print(f"checked {len(files_60)} pairs, {mismatches} mismatches")