# datasets/dataloader.py
import os, random, torch
import h5py
import numpy as np
from .dataset import DataHDF5 as DataFolder

# --------- 工具函数 ---------
def _norm_label(x):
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

def _get_class_to_idx(obj):
    """
    统一从 obj 中拿到 类名->索引 的映射：
      1) 优先 obj.class_to_idx
      2) 其次 obj.name_to_idx
      3) 再次用 obj._class_names 推断
      4) 实在不行返回 {}
    """
    mapping = getattr(obj, 'class_to_idx', None)
    if mapping:
        return mapping

    mapping = getattr(obj, 'name_to_idx', None)
    if mapping:
        return mapping

    class_names = getattr(obj, '_class_names', None)
    if class_names and len(class_names) > 0:
        return {n: i for i, n in enumerate(class_names)}

    return {}

# =================== 训练阶段数据封装 ===================
class Train_Filter(DataFolder):
    """
    继承 DataFolder（DataHDF5），并补齐：
      - imgs: [(orig_idx, original_label_idx), ...]
      - targets: [original_label_idx, ...]
      - labels_raw_str: [原始类别名字符串, ...]
      - class_to_idx: 类名->索引（优先引用底层，缺失则按 labels_raw_str 构建）
    提供 __Filter__ 用于已知/未知重映射与子集筛选。
    """
    def __init__(self, h5_path, datatype, transform=None):
        super().__init__(h5_path, datatype=datatype, transform=transform)

        # 读取原始标签（不加载 data），构建 labels_raw_str
        with h5py.File(self.h5_path, "r") as f:
            labels_ds = f["label"][()]
        # 逐样本字符串化
        self.labels_raw_str = [_norm_label(v) for v in labels_ds]

        # 类名集合（去重保持顺序）
        uniq_names = []
        seen = set()
        for n in self.labels_raw_str:
            if n not in seen:
                seen.add(n)
                uniq_names.append(n)

        # 尝试沿用底层的类名->索引映射，否则用 uniq_names 自建
        base_mapping = _get_class_to_idx(self)
        if base_mapping:
            self.class_to_idx = dict(base_mapping)
        else:
            self.class_to_idx = {n: i for i, n in enumerate(uniq_names)}

        # 根据 class_to_idx 把每条样本映射成原始 label_idx
        original_label_idx_list = []
        for n in self.labels_raw_str:
            if n not in self.class_to_idx:
                self.class_to_idx[n] = len(self.class_to_idx)
            original_label_idx_list.append(self.class_to_idx[n])

        # imgs/targets：供上游筛选与 DataLoader 直接使用
        N = len(self.labels_raw_str)
        self.imgs = [(i, original_label_idx_list[i]) for i in range(N)]
        self.samples = self.imgs
        self.targets = list(original_label_idx_list)
        self.length = len(self.targets)

        # 下游 __Filter__ 之后会写入：
        self.new_class_to_idx = {}
        self.new_classes = []

    def __len__(self):
        return self.length if hasattr(self, "length") else super().__len__()

    def __getitem__(self, index):
        """
        兼容被 __Filter__ 之后的 (orig_idx, new_label_idx)：
        - 用 orig_idx 从父类按原始索引读取 (x, _)
        - 返回 (x, new_label_idx)
        """
        # 若被过滤过，imgs/targets 已变为新子集
        orig_idx, y_new = self.imgs[index]
        # 直接用父类 __getitem__ 读取原始样本（该实现按“当前索引”取，
        # 因此这里用 orig_idx 访问父类数据）
        
        # [优化] 使用父类新增的 _ensure_file_open 避免频繁IO
        f = self._ensure_file_open()
        raw = f["data"][orig_idx]
        
        # 走与 DataFolder 相同的数据处理路径
        # 复用父类的处理函数：借助一个小技巧 —— 临时调用父类 __getitem__ 的核心逻辑
        # 这里直接调用父类的内部处理函数，保持与 DataFolder 一致的前处理
        # （DataFolder 的 _proc_vector/_proc_spectrogram 都在实例上）
        x_np = self._proc_vector(raw) if self.datatype in {"vector", "iq", "timeseries", "1d", "signal"} \
              else self._proc_spectrogram(raw)
        x = torch.from_numpy(x_np)
        if self.transform is not None:
            x = self.transform(x)
        y = torch.tensor(y_new, dtype=torch.long)
        return x, y

    def __Filter__(self, idx, known_labels_map, is_unknown_set=False, unknown_label_val=None):
        """
        idx: 选中的原始样本索引列表
        known_labels_map: {原始类名: 新索引}，例如 {'A':0,'B':1,...}
        is_unknown_set: 是否构造未知集
        unknown_label_val: 未知类统一使用的标签值（通常是已知类数）
        """
        idx_set = set(idx)

        new_imgs, new_targets = [], []
        self.new_class_to_idx, self.new_classes = {}, []

        # 建立原始 index->类名
        # 注意：这里用 self.labels_raw_str[orig_idx] 直接拿原始类名，避免依赖原始映射逆查
        for orig_idx, original_label_idx in self.imgs:
            if orig_idx not in idx_set:
                continue

            original_label_name = self.labels_raw_str[orig_idx]

            if not is_unknown_set:
                # 已知集：只保留在 known_labels_map 中的样本
                if original_label_name in known_labels_map:
                    new_label = known_labels_map[original_label_name]
                    new_imgs.append((orig_idx, new_label))
                    new_targets.append(new_label)
                    if original_label_name not in self.new_class_to_idx:
                        self.new_class_to_idx[original_label_name] = new_label
                        self.new_classes.append(original_label_name)
            else:
                # 未知集：全部样本统一打上 unknown_label_val
                if unknown_label_val is None:
                    raise ValueError("unknown_label_val required when is_unknown_set=True")
                new_imgs.append((orig_idx, unknown_label_val))
                new_targets.append(unknown_label_val)
                unk_name = f"UNKNOWN_{unknown_label_val}"
                if unk_name not in self.new_class_to_idx:
                    self.new_class_to_idx[unk_name] = unknown_label_val
                    self.new_classes.append(unk_name)

        # 覆盖为过滤后的子集
        self.samples = self.imgs = new_imgs
        self.targets = new_targets
        self.length = len(self.targets)

# =================== OSR 数据打包器 ===================
class Train_OSR(object):
    def __init__(self, known, unknown, dataroot, datatype, databyte, split_rate,
                 use_gpu=True, num_workers=os.cpu_count(), batch_size=128,
                 dataroot_unknown=None, dataroot_test=None):

        self.num_known_classes = len(known)
        self.unknown_label_value = self.num_known_classes

        print('Known Labels:', known)
        print('Unknown Labels:', unknown)
        if dataroot_unknown:
            print('==> Using SEPARATE unknown file:', dataroot_unknown)
        if dataroot_test:
            print('==> Using SEPARATE test file (Validation):', dataroot_test)

        pin_memory = True if use_gpu else False

        # 基础（已知文件）
        allset_base = Train_Filter(dataroot, datatype, transform=None)
        original_class_to_idx = _get_class_to_idx(allset_base)
        self.known_labels_map = {label: i for i, label in enumerate(known)}
        self.unknown_labels_map = {f"UNKNOWN_{self.unknown_label_value}": self.unknown_label_value}

        # 已知类在原始映射中的索引
        known_original_idx = [original_class_to_idx[k] for k in known if k in original_class_to_idx]

        # 所有样本 (orig_idx, original_label_idx)
        datas_info_all = [(img[0], img[1]) for img in allset_base.imgs]
        datas_id_in  = [i for (i, lab) in datas_info_all if lab in known_original_idx]

        # —— 未知索引：若提供单独文件，则“整包取”；否则在同文件按 unknown 类筛 —— #
        if dataroot_unknown:
            unknown_base = Train_Filter(dataroot_unknown, datatype, transform=None)
            datas_id_out = [img[0] for img in unknown_base.imgs]  # 直接用所有样本索引
        else:
            unknown_original_idx = [original_class_to_idx[u] for u in unknown if u in original_class_to_idx]
            datas_id_out = [i for (i, lab) in datas_info_all if lab in unknown_original_idx]

        # —— 划分已知 train/val —— #
        if dataroot_test:
            # 逻辑：dataroot 全部作为训练集，dataroot_test 全部作为验证集
            # 1. 训练集（来自 dataroot）
            datas_id_train = datas_id_in

            # 2. 验证集（来自 dataroot_test）
            # 需单独加载并解析索引
            testset_base = Train_Filter(dataroot_test, datatype, transform=None)
            test_orig_class_to_idx = _get_class_to_idx(testset_base)
            test_known_orig_idx = [test_orig_class_to_idx[k] for k in known if k in test_orig_class_to_idx]
            
            test_imgs = [(img[0], img[1]) for img in testset_base.imgs]
            # 找出 test root 中所有已知类样本的索引
            datas_id_val = [i for (i, lab) in test_imgs if lab in test_known_orig_idx]
            
        else:
            assert len(datas_id_in) > 0, "Known classes data is empty."
            random.seed(42); random.shuffle(datas_id_in)
            num_train = int(len(datas_id_in) * split_rate)
            datas_id_train, datas_id_val = datas_id_in[:num_train], datas_id_in[num_train:]

        # 训练（已知）
        trainset = Train_Filter(dataroot, datatype, transform=None)
        trainset.__Filter__(idx=datas_id_train, known_labels_map=self.known_labels_map, is_unknown_set=False)
        assert len(trainset.targets) > 0
        assert set(sorted(set(trainset.targets))) == set(range(self.num_known_classes))
        self.train_loader = torch.utils.data.DataLoader(
            trainset, batch_size=batch_size, shuffle=True,
            num_workers=num_workers, pin_memory=pin_memory
        )
        self.train_loader.dataset.new_class_to_idx = trainset.new_class_to_idx

        # 验证（已知）
        # 若有 dataroot_test，则使用之；否则沿用 dataroot
        test_root_path = dataroot_test if dataroot_test else dataroot
        testset = Train_Filter(test_root_path, datatype, transform=None)
        testset.__Filter__(idx=datas_id_val, known_labels_map=self.known_labels_map, is_unknown_set=False)
        self.test_loader = torch.utils.data.DataLoader(
            testset, batch_size=batch_size, shuffle=False,
            num_workers=num_workers, pin_memory=pin_memory
        )

        # 开集（未知）
        outset = Train_Filter(dataroot_unknown if dataroot_unknown else dataroot, datatype, transform=None)
        outset.__Filter__(idx=datas_id_out, known_labels_map=self.known_labels_map,
                          is_unknown_set=True, unknown_label_val=self.unknown_label_value)
        self.out_loader = torch.utils.data.DataLoader(
            outset, batch_size=batch_size, shuffle=False,
            num_workers=num_workers, pin_memory=pin_memory
        )
        self.out_loader.dataset.new_class_to_idx = outset.new_class_to_idx

        # 对外也暴露一次，便于上层取用
        self.class_to_idx = _get_class_to_idx(allset_base)

        # 打印
        print(' Train Samples:', len(trainset),
              '| Val Samples:', len(testset),
              '| Open-set Samples:', len(outset))
        print(' Known Classes:', self.num_known_classes)
        print("train targets uniq:", sorted(np.unique(trainset.targets)))
        print(" test targets uniq:", sorted(np.unique(testset.targets)))
        print("  out targets uniq:", sorted(np.unique(outset.targets)))

# =================== 推理阶段数据封装 ===================
class Inference_OSR(object):  # 仅用于推理阶段的数据读取
    def __init__(self, known, dataroot, datatype, databyte,
                 use_gpu=True, num_workers=os.cpu_count(), batch_size=128):

        # 已知类别数（用于后续模型输出维度等）
        self.num_classes = len(known)

        pin_memory = True if use_gpu else False

        allset = DataFolder(dataroot, datatype=datatype, transform=None)

        # ---- 兼容没有 imgs/targets 的 Dataset：动态构建 ----
        N = len(allset)

        # targets：如果没有，就用 0..N-1 占位（推理时仅用于占坑）
        if not hasattr(allset, 'targets') or allset.targets is None or len(getattr(allset, 'targets', [])) != N:
            try:
                if hasattr(allset, 'labels_raw') and hasattr(allset, 'class_to_idx'):
                    allset.targets = [allset.class_to_idx.get(lbl, -1) for lbl in allset.labels_raw]
                else:
                    allset.targets = list(range(N))
            except Exception:
                allset.targets = list(range(N))

        # imgs/samples：推理需要“把样本ID带出来”
        if not hasattr(allset, 'imgs') or not allset.imgs:
            allset.imgs = [(i, i) for i in range(N)]
        else:
            # 已存在 imgs，确保第二列也是原始索引，便于回写
            allset.imgs = [(allset.imgs[i][0], allset.imgs[i][0]) for i in range(len(allset.imgs))]

        allset.samples = allset.imgs
        allset.targets = [allset.imgs[i][0] for i in range(len(allset.imgs))]

        self.inference_loader = torch.utils.data.DataLoader(
            allset, batch_size=batch_size, shuffle=False,
            num_workers=num_workers, pin_memory=pin_memory,
        )
