# -*- coding: utf-8 -*-
import sys, os
import numpy as np
import h5py

# Direct Chinese path - utf-8 encoded source
h5_path = "D:\\无人机\\2024.8\\EPS\\data\\Wifib_day1\\Envelope-files\\dev1.h5"
print("path:", h5_path)
print("exists:", os.path.exists(h5_path))
try:
    with h5py.File(h5_path, "r") as f:
        keys = list(f.keys())
        print("keys:", keys[:3])
        X = f[keys[0]][0]
        print("X shape:", X.shape, "dtype:", X.dtype)
        np.save("D:\\临时\\mycode\\gen_transitive_wavelet_pla\\paper_v2\\code\\attacks\\_dev1_sample.npy", X.astype(np.float32))
        print("saved _dev1_sample.npy")
except Exception as e:
    print("err:", e)
