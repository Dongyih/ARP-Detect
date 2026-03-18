import torch
import numpy as np
from torch.utils.data import Dataset
import os
import h5py

class OracleHDF5_Dataset(Dataset):
    """
    Oracle HDF5 数据集适配器，对齐 ADSB_Dataset_Poison 的返回值格式。
    返回值: (data_tensor, label_tensor, idx, scale_factor)
    """
    def __init__(self, root_dir,
                 select_icaos=None,
                 min_samples=200,
                 data_length=2048,   # Oracle数据通常较长，这里如果是feature_attack_update通常是200
                 transform=None,
                 training=False):
        
        self.root_dir = root_dir
        self.data_length = data_length
        self.training = training
        self.samples = []

        if not os.path.isfile(root_dir):
            raise FileNotFoundError(f"Oracle HDF5 file not found: {root_dir}")

        self._h5 = None # 延迟打开

        # 预读取标签和元数据
        with h5py.File(self.root_dir, 'r') as f:
            if 'data' not in f or 'label' not in f:
                raise KeyError(f"HDF5 must contain 'data' and 'label', got: {list(f.keys())}")

            labels_raw = f['label'][:]
            self._total_len = len(labels_raw)

        # 解码标签
        decoded_labels = [self._decode_label(x) for x in labels_raw.reshape(-1)]

        # 统计
        class_counter = {}
        for lbl in decoded_labels:
            class_counter[lbl] = class_counter.get(lbl, 0) + 1

        # 筛选有效类别
        valid_classes = sorted([name for name, cnt in class_counter.items() if cnt >= min_samples])
        self.class_to_idx = {name: i for i, name in enumerate(valid_classes)}
        self.idx_to_class = {i: name for i, name in enumerate(valid_classes)}

        # 类别过滤逻辑
        if select_icaos is None:
            self.active_icaos = list(valid_classes)
        else:
            self.active_icaos = [name for name in select_icaos if name in self.class_to_idx]
            if len(self.active_icaos) < len(select_icaos):
                print(f"Warning: Some request classes not found or insufficient samples.")

        self.num_classes = len(self.active_icaos)
        print(f"Oracle Dataset: Loaded {self.num_classes} classes from {root_dir}")

        # 收集样本索引
        for i, cls_name in enumerate(decoded_labels):
            if cls_name in self.class_to_idx and cls_name in self.active_icaos:
                # 重新映射 label 到 0...num_classes-1
                # 注意：这里我们使用我们在 active_icaos 中的排序作为 new_label
                # 但为了简单，如果 select_icaos 给定了顺序，应该遵循。
                # 由于 self.class_to_idx 是基于 valid_classes 排序的，而 active_icaos 是子集
                # 我们需要一个新的映射：active_icaos 中的 index
                
                # 其实更简单的做法：
                if cls_name in self.active_icaos:
                     # 找到它在 active_icaos 中的位置作为 label
                     final_label = self.active_icaos.index(cls_name)
                     self.samples.append((i, final_label))

    @staticmethod
    def _decode_label(label_value):
        if isinstance(label_value, np.ndarray):
            if label_value.size == 1:
                label_value = label_value.reshape(()).item()
            else:
                label_value = label_value.flat[0]

        if isinstance(label_value, (bytes, np.bytes_)):
            return label_value.decode('utf-8')
        return str(label_value)

    def _ensure_open(self):
        if self._h5 is None:
            self._h5 = h5py.File(self.root_dir, 'r')

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        self._ensure_open()
        
        h5_idx, label = self.samples[idx]
        
        # 读取数据 [2, L] 或 [L, 2] 或 [2L]
        raw_data = self._h5['data'][h5_idx]
        
        # 统一转为 [2, data_length]
        data = self._to_iq_2ch(raw_data)
        
        data_tensor = torch.from_numpy(data)
        
        # 归一化处理 (与 ADSB_Dataset_Poison 保持一致)
        re_mean = data_tensor[0].mean()
        im_mean = data_tensor[1].mean()
        
        re = data_tensor[0] - re_mean
        im = data_tensor[1] - im_mean
        rms = torch.sqrt(torch.mean(re**2 + im**2) + 1e-12)
        if rms < 1e-6: rms = 1.0
        
        data_tensor = torch.stack([re/rms, im/rms], dim=0)
        
        # return (data, label, idx, denorm_params)
        denorm_params = torch.tensor([rms, re_mean, im_mean], dtype=torch.float32)
        return data_tensor, torch.tensor(label, dtype=torch.long), idx, denorm_params

    def _to_iq_2ch(self, arr):
        arr = np.asarray(arr, dtype=np.float32)
        
        if arr.ndim == 2:
            if arr.shape[0] == 2:
                data = arr
            elif arr.shape[1] == 2:
                data = arr.T
            else:
                 # 未知 2D 形状，尝试 reshape
                 flat = arr.flatten()
                 half = flat.size // 2
                 data = np.stack([flat[:half], flat[half:]], axis=0)
        else:
             # 1D
            flat = arr.flatten()
            if flat.size == 4096:
                # 针对特定格式：前2048实部，后2048虚部
                data = np.stack([flat[:2048], flat[2048:]], axis=0)
            else:
                half = flat.size // 2
                data = np.stack([flat[:half], flat[half:]], axis=0)
            
        current_len = data.shape[1]
        target_len = self.data_length
        
        if current_len > target_len:
            data = data[:, :target_len]
        elif current_len < target_len:
            padding = np.zeros((2, target_len - current_len), dtype=np.float32)
            data = np.concatenate([data, padding], axis=1)
            
        return data

    def __del__(self):
        if self._h5 is not None:
            self._h5.close()
