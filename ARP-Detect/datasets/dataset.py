# -*- coding: utf-8 -*-
"""
datasets/dataset.py  (移除归一化版)
- [修改]：_proc_vector 中移除了 Max-Abs 归一化步骤。
- [修改]：_proc_vector 中移除了末尾的 np.clip 硬截断，防止原始数据范围超过 [-6, 6] 时被破坏。
"""

from typing import Optional, Dict, Any, Sequence, Tuple, Union
import h5py
import numpy as np
import torch
from torch.utils.data import Dataset
from dataprocessing3 import instant_features 

def _norm_label(x) -> str:
    """把 bytes/np.bytes_/numpy 标量 安全解码为 str"""
    if isinstance(x, (bytes, np.bytes_)):
        try:
            return x.decode("utf-8")
        except Exception:
            return x.decode("utf-8", "ignore")
    if isinstance(x, np.generic):
        return _norm_label(x.item())
    if isinstance(x, (list, tuple, np.ndarray)) and len(x) == 1:
        return _norm_label(x[0])
    return str(x)


class DataHDF5(Dataset):
    """
    约定 HDF5 结构：
      - /data: (N, L)  <-- L=4096 (拼接) 或 2048 (复数)
      - /label: (N,)
    """

    def __init__(
        self,
        h5_path: str,
        split: str = "all",
        transform: Optional[Any] = None,
        datatype: str = "vector",
        name_to_idx: Optional[Dict[str, int]] = None,
        use_mag: bool = True,
    ):
        super().__init__()
        self.h5_path = h5_path
        self.split = split
        self.transform = transform
        self.datatype = datatype.lower()
        self.name_to_idx = name_to_idx
        self.use_mag = use_mag
        self.h5_file = None

        # Determine length and other properties without keeping file open
        with h5py.File(self.h5_path, "r") as f:
            self._len = int(f["data"].shape[0])
            self._label_ds_dtype = f["label"].dtype

            self._class_names = None
            if "class_names" in f:
                cn = f["class_names"][()]
                try:
                    self._class_names = [ _norm_label(v) for v in list(cn) ]
                except Exception:
                    self._class_names = None

        self._label_is_int = np.issubdtype(self._label_ds_dtype, np.integer)

        if (not self._label_is_int) and (self.name_to_idx is None) and (self._class_names is not None):
            self.name_to_idx = { n:i for i, n in enumerate(self._class_names) }

    def __len__(self):
        return self._len

    def _proc_vector(self, x: Union[np.ndarray, "np.ndarray[complex]"]) -> np.ndarray:
        """
        修正后的处理逻辑：
        (逻辑已移动到 dataprocessing.py instant_features)
        """
        return instant_features(x)

    def _proc_spectrogram(self, x: np.ndarray) -> np.ndarray:
        return self._proc_vector(x)

    def _vector_like(self) -> bool:
        return self.datatype in {"vector", "iq", "timeseries", "1d", "signal"}

    def _load_item(self, f, idx: int) -> Tuple[np.ndarray, Union[int, str]]:
        raw = f["data"][idx]
        lbl = f["label"][idx]

        x = np.asarray(raw)
        if self._vector_like():
            x = self._proc_vector(x)
        else:
            x = self._proc_spectrogram(x)

        if self._label_is_int:
            y_idx = int(lbl)
        else:
            name = _norm_label(lbl)
            if self.name_to_idx is None:
                # Fallback hashing
                y_idx = int(np.int64(abs(hash(name)) % (1 << 31)))
            else:
                if name not in self.name_to_idx:
                    self.name_to_idx[name] = len(self.name_to_idx)
                y_idx = int(self.name_to_idx[name])

        return x, y_idx

    def _ensure_file_open(self):
        if self.h5_file is None:
            self.h5_file = h5py.File(self.h5_path, 'r', swmr=True, libver='latest')
        return self.h5_file

    def __getitem__(self, idx: int):
        f = self._ensure_file_open()
        x, y_idx = self._load_item(f, idx)

        x = torch.from_numpy(x)
        if self.transform is not None:
            x = self.transform(x)

        y = torch.tensor(y_idx, dtype=torch.long)
        return x, y

    def __del__(self):
        if hasattr(self, 'h5_file') and self.h5_file is not None:
            try:
                self.h5_file.close()
            except Exception:
                pass


class InferenceHDF5(DataHDF5):
    def __init__(self, h5_path: str, transform: Optional[Any] = None, datatype: str = "vector", use_mag: bool = True):
        super().__init__(h5_path=h5_path, transform=transform, datatype=datatype, use_mag=use_mag)

    def __getitem__(self, idx: int):
        f = self._ensure_file_open()
        raw = f["data"][idx]
        
        x = np.asarray(raw)
        if self._vector_like():
            x = self._proc_vector(x)
        else:
            x = self._proc_spectrogram(x)
            
        x = torch.from_numpy(x)
        if self.transform is not None:
            x = self.transform(x)
            
        return x, idx