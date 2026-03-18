# -*- coding: utf-8 -*-
"""
独立的训练 / 推理入口（支持 unknown 集来自单独 HDF5）：
- 训练：
    * 已知集：options["trainroot"]
    * 未知集（可选）：options["unknown_root"]  -> 透传为 options["trainroot_unknown"]
    * 若 options["known"] 已给定，则直接使用；否则从 trainroot 扫描得到全部类作为已知
- 推理：
    * inferenceroot：可被函数参数 infer_data_path 覆盖
    * 输出 <outf>/inference_result/<out_name>.json 和 <out_name>.csv
"""

import os
import json
import torch
import torch.backends.cudnn as cudnn
import h5py
import numpy as np
import pandas as pd
from osr import main_worker
from utils import create_file


def _norm_label(x):
    import numpy as np
    # 直接 bytes
    if isinstance(x, (bytes, np.bytes_)):
        try:
            return x.decode('utf-8')
        except Exception:
            return x.decode('utf-8', 'ignore')
    # numpy 标量
    if isinstance(x, np.generic):
        return _norm_label(x.item())
    # list/ndarray，常见是 [b'xxx']
    if isinstance(x, (list, tuple, np.ndarray)):
        if len(x) == 0:
            return ''
        arr = x.reshape(-1) if isinstance(x, np.ndarray) else list(x)
        for y in arr:
            s = _norm_label(y)
            if s != '':
                return s
        return _norm_label(arr[0])
    # 已是 str
    if isinstance(x, str):
        # 处理像 "[b'xxx']" 这种被转成字符串的情况
        if x.startswith("[b'") and x.endswith("']"):
            return x[3:-2]
        return x
    return str(x)


def _ensure_ext(base: str, ext: str) -> str:
    # 修复：直接拼接，避免 os.path.splitext 误把浮点数当作扩展名
    if not ext.startswith("."):
        ext = "." + ext
    return base + ext


def _plot_roc_from_scores_manual(x_known, x_unknown, save_path_png):
    """
    Manual ROC calculation and plotting to match core/test.py logic strictly.
    Known (x_known) = Positive (1)
    Unknown (x_unknown) = Negative (0)
    Sensitivity/TPR = TP / P = Count(Known > T) / Total Known
    Specificity/TNR = TN / N = Count(Unknown < T) / Total Unknown
    FPR = 1 - TNR = Count(Unknown > T) / Total Unknown
    """
    import matplotlib.pyplot as plt
    import numpy as np

    scores = np.concatenate([x_known, x_unknown], axis=0)
    labels = np.concatenate([np.ones_like(x_known), np.zeros_like(x_unknown)], axis=0)

    # Sort descending
    idx = np.argsort(-scores)
    scores_s = scores[idx]
    labels_s = labels[idx]

    P = (labels == 1).sum()
    N = (labels == 0).sum()
    tp = 0
    fp = 0
    TPR = [0.0]
    FPR = [0.0]
    last_s = None

    for s, y in zip(scores_s, labels_s):
        if last_s is not None and s != last_s:
            TPR.append(tp / P if P > 0 else 0.0)
            FPR.append(fp / N if N > 0 else 0.0)
        if y == 1:
            tp += 1
        else:
            fp += 1
        last_s = s
    TPR.append(tp / P if P > 0 else 0.0)
    FPR.append(fp / N if N > 0 else 0.0)

    # Calculate AUROC using trapezoidal rule
    auroc = 0.0
    for i in range(1, len(FPR)):
        auroc += (FPR[i] - FPR[i-1]) * (TPR[i] + TPR[i-1]) / 2.0

    # Plot
    plt.figure(figsize=(6, 6))
    plt.plot(FPR, TPR, lw=2, label=f'AUROC = {auroc*100:.3f}%')
    plt.plot([0, 1], [0, 1], '--', color='gray', lw=1)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate (Unknown as Known)')
    plt.ylabel('True Positive Rate (Known as Known)')
    plt.title('ROC Curve (Score = Max Logit)')
    plt.legend(loc="lower right")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(save_path_png, dpi=300)
    plt.close()

    return float(auroc * 100.0)


def _load_label_mapping(path: str | None):
    if not path:
        return {}
    if not os.path.exists(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            m = json.load(f)
        return {str(k): _norm_label(v) for k, v in dict(m).items()}
    except Exception as e:
        print(f"[WARN] failed to load label_mapping '{path}': {e}")
        return {}


def _resolve_numeric_label_to_known_idx(num_val: int, known_to_idx: dict, num_to_name: dict):
    # 数字标签优先走映射文件：num -> class_name -> known_idx
    mapped_name = num_to_name.get(str(num_val), None)
    if mapped_name is not None and mapped_name in known_to_idx:
        return int(known_to_idx[mapped_name])

    # 兜底：若数字本身正好是已知类索引范围，则直接使用
    if 0 <= int(num_val) < len(known_to_idx):
        return int(num_val)
    return -1


def _load_clean_known_labels(clean_data_path: str,
                             known_list: list,
                             label_mapping_path: str | None = None):
    known_to_idx = {str(name): i for i, name in enumerate(known_list)}
    num_to_name = _load_label_mapping(label_mapping_path)

    with h5py.File(clean_data_path, 'r') as h5f:
        raw = h5f['label'][...]

    y = []
    unresolved = 0
    for v in raw:
        idx = -1

        # 数字标签：按要求走映射
        if isinstance(v, (int, np.integer)):
            idx = _resolve_numeric_label_to_known_idx(int(v), known_to_idx, num_to_name)
        else:
            s = _norm_label(v).strip()
            if s in known_to_idx:
                idx = int(known_to_idx[s])
            else:
                # 字符串但内容是数字，也按数字标签分支处理
                try:
                    idx = _resolve_numeric_label_to_known_idx(int(s), known_to_idx, num_to_name)
                except Exception:
                    idx = -1

        if idx < 0:
            unresolved += 1
        y.append(idx)

    return np.array(y, dtype=np.int64), unresolved


def _build_proxy_logits_for_oscr(scores, raw_pred_idx, known_count: int):
    scores = np.asarray(scores, dtype=np.float32)
    pred = np.asarray(raw_pred_idx, dtype=np.int64)
    if len(scores) == 0 or len(pred) == 0:
        return np.zeros((0, max(known_count + 1, 1)), dtype=np.float32)

    max_pred = int(np.max(pred)) if len(pred) > 0 else -1
    dim = max(known_count + 1, max_pred + 1, 1)
    logits = np.full((len(scores), dim), -1e9, dtype=np.float32)

    valid = (pred >= 0) & (pred < dim)
    rows = np.arange(len(scores))[valid]
    logits[rows, pred[valid]] = scores[valid]
    return logits


def Classification(infer_data_path: str | None = None,
                   clean_data_path: str | None = None, 
                   poison_data_path: str | None = None,
                   options_path: str = "/mnt/project/dongyihan/ARPL_DRSN5/options.json",
                   out_dir: str | None = None,
                   out_name: str = "inference_results",
                   options: dict | None = None):
    # 1) 获取配置：优先使用传入的 dict，否则从 JSON 读取
    if options is None:
        with open(options_path, "r", encoding="utf-8") as f:
            options = json.load(f)
    else:
        # 拷贝一份，避免原始 dict 在函数内部被就地修改
        options = dict(options)

    # 2) 默认参数
    # 使用 setdefault 避免覆盖用户传入的配置（例如 num_workers）
    defaults = {
        'out_num': 50,
        'stepsize': 30,
        'temp': 1.0,
        'num_centers': 1,
        'weight_pl': 0.1,
        'beta': 0.1,
        'model': 'DRSNABN',
        'nz': 100,
        'ns': 1,
        'gan_hidden': 256,
        'eval_freq': 1,
        'seed': 0,
        'loss': 'ARPLoss',
        'out_json': {},
        'num_workers': 0,
    }
    for k, v in defaults.items():
        options.setdefault(k, v)

    # —— 兼容“未知集来自单独 HDF5”的命名 —— #
    # 让下游（osr.py -> Train_OSR）可读取 options['trainroot_unknown']
    if options.get('unknown_root'):
        options['trainroot_unknown'] = options['unknown_root']

    # 3) 如传入 infer_data_path 且为推理模式，则覆盖 inferenceroot
    if options.get('inference', False) and infer_data_path:
        options['inferenceroot'] = infer_data_path
    print("[INFO] inferenceroot =", options.get('inferenceroot'))

    # 4) 推理输出目录/文件名
    base_out = options.get('outf', f'./log')
    if options.get('inference', False):
        # 自动推导 item 和 fpr
        item_str = str(options.get('item', '0'))
        fpr_val = options.get('target_fpr', 'unknown')

        # 目录：log/{item}/inference_result
        # 优先使用调用者传入的 out_dir；否则构建 log/{item}/inference_result
        if out_dir:
            infer_out = out_dir
        else:
            infer_out = os.path.join(base_out, item_str, 'inference_result')
        
        os.makedirs(infer_out, exist_ok=True)
        options['outf'] = infer_out

        # 文件名：inference_result_fpr{fpr}
        # 如果 out_name 是默认值 "inference_results"，我们就覆盖它为带 fpr 的格式
        if out_name == "inference_results":
            out_name = f"inference_result_fpr{fpr_val}"

        # 文件名：用 out_name 生成 json/csv
        json_path = os.path.join(infer_out, _ensure_ext(out_name, ".json"))
        csv_path = os.path.join(infer_out, _ensure_ext(out_name, ".csv"))

        # 提前放好 CSV 路径，core/inference.py 会读取 options['out_csv']
        options['out_csv'] = csv_path

    # 5) 设备
    torch.manual_seed(options['seed'])
    os.environ['CUDA_VISIBLE_DEVICES'] = str(options.get('gpu', '0'))
    use_gpu = torch.cuda.is_available()
    if options.get('use_cpu', False):
        use_gpu = False
    options['use_gpu'] = use_gpu

    if use_gpu:
        print("Currently using GPU:", options.get('gpu', '0'))
        cudnn.benchmark = True
        torch.cuda.manual_seed_all(options['seed'])
    else:
        print("Currently using CPU")

    # 6) 训练 / 推理 分支
    if not options.get('inference', False):
        # —— 已知类列表 —— #
        if options.get('known'):  # 优先使用用户在 options.json 里显式给定的 known
            known = [str(k) for k in options['known']]
            # 也可在此处交叉校验 trainroot 中是否都存在；为稳妥仅打印警告不强行中断
            try:
                with h5py.File(options['trainroot'], 'r') as h5f:
                    labels_raw = [_norm_label(v) for v in h5f['label'][...]]
                missing = [k for k in known if k not in set(labels_raw)]
                if missing:
                    print(f"[WARN] Some known classes not found in trainroot: {missing}")
            except Exception as e:
                print(f"[WARN] Could not verify known classes in trainroot: {e}")
        else:
            # 未显式提供 known：从 trainroot 扫描得到全部类
            with h5py.File(options['trainroot'], 'r') as h5f:
                raw = h5f['label'][...]
            labels_all = [_norm_label(v) for v in raw]
            known = sorted(set(labels_all))

        # —— unknown 名称仅用于日志（当提供了单独 unknown 文件时，不参与筛选） —— #
        unknown_cfg = options.get('unknown', [])
        if isinstance(unknown_cfg, dict):
            unknown_cfg = list(unknown_cfg.keys())
        unknown = [_norm_label(u) for u in unknown_cfg if str(u).strip() != ""]

        print("Known (final) =", known)
        if options.get('trainroot_unknown'):
            print(f"Unknown source: SEPARATE FILE -> {options['trainroot_unknown']}")
        print("Unknown (names for logging only) =", unknown)

        options.update({'known': known, 'unknown': unknown})

    else:
        # 推理：优先从 train_labels 取 known/unknown/threshold
        train_labels_path = options.get('train_labels', '')
        loaded_from_train_labels = False
        if train_labels_path and os.path.exists(train_labels_path):
            try:
                with open(train_labels_path, 'r', encoding='utf-8') as jf:
                    content = json.load(jf)
                if 'known' in content:
                    options['known'] = content['known']
                if 'unknown' in content:
                    options['unknown'] = content['unknown']
                # 如果没指定数值型 threshold，则尝试加载
                if not isinstance(options.get('threshold', None), (int, float)):
                    options['threshold'] = content.get('threshold', options.get('threshold', False))
                loaded_from_train_labels = True
                print(f"[INFO] loaded known/unknown/threshold from: {train_labels_path}")
            except Exception as e:
                print(f"[WARN] failed to load train_labels '{train_labels_path}': {e}")

        if not loaded_from_train_labels:
            print("[INFO] use known/unknown from options.json; "
                  "threshold will be estimated if not numeric.")

    # 7) 生成日志/结果文件路径（基于 options['outf']）
    if not options.get('inference', False):
        create_file(options, 'train', 'results', '.json')
        create_file(options, 'train', 'labels', '.json')
        json_final_key = 'train_labels'
    else:
        create_file(options, 'inference', 'results', '.json')
        json_final_key = 'inference_results'

    # 如果是推理模式且调用者指定了 out_name/out_dir，则覆盖 JSON 输出路径为自定义文件名
    if options.get('inference', False):
        options['out_json'][json_final_key] = json_path

    # 8) 跑主流程
    if options.get('inference', False) and clean_data_path and poison_data_path:
        # ============ 双数据集推理 + AUROC 计算 (Training-style OOD Metric) ============
        
        # --- Run Clean ---
        print("\n[Dual Inference] Running on CLEAN data...")
        options['inferenceroot'] = clean_data_path
        options['skip_single_inference_tsne'] = True  # 设置不单独保存 t-SNE
        
        # 构造 clean 输出路径
        clean_out_name = out_name + "_clean"
        options['out_csv'] = os.path.join(infer_out, _ensure_ext(clean_out_name, ".csv"))
        clean_json = os.path.join(infer_out, _ensure_ext(clean_out_name, ".json"))
        options['out_json'][json_final_key] = clean_json

        res_clean = main_worker(options)
        
        # 为了联合绘图，先取出 tsne_payload，再从字典中删除以避免 json.dump 序列化 ndarray 失败
        tsne_payload_clean = res_clean.pop('tsne_payload', None)
        
        # Save Clean JSON
        with open(clean_json, 'w', encoding='utf-8') as jf:
            json.dump(res_clean, jf, ensure_ascii=False, indent=2)

        # --- Run Poison ---
        print("\n[Dual Inference] Running on POISON data...")
        options['inferenceroot'] = poison_data_path
        
        poison_out_name = out_name + "_poison"
        options['out_csv'] = os.path.join(infer_out, _ensure_ext(poison_out_name, ".csv"))
        poison_json = os.path.join(infer_out, _ensure_ext(poison_out_name, ".json"))
        options['out_json'][json_final_key] = poison_json
        
        res_poison = main_worker(options)
        
        # 同样取出并删除 tsne_payload
        tsne_payload_poison = res_poison.pop('tsne_payload', None)
        
        # Save Poison JSON
        with open(poison_json, 'w', encoding='utf-8') as jf:
            json.dump(res_poison, jf, ensure_ascii=False, indent=2)

        # --- Dual t-SNE Plotting ---
        # 如果启用了 t-SNE 并拿到了 payload，将两者合并后利用通用的配置来绘图
        # Check enable_tsne option (Default: True)
        enable_tsne = options.get('enable_tsne', True)
        
        if tsne_payload_clean and tsne_payload_poison and int(options.get('tsne_n_iter', 3000)) > 0 and enable_tsne:
            try:
                print("\n[Dual Inference] Generating combined t-SNE plot...")
                from sklearn.preprocessing import StandardScaler
                from sklearn.decomposition import PCA
                from sklearn.manifold import TSNE
                import inspect
                from utils import plot_paper_tsne

                # 合并两个数据集的特征和标签
                features_clean = tsne_payload_clean.get("features", [])
                features_poison = tsne_payload_poison.get("features", [])
                
                labels_clean = tsne_payload_clean.get("labels", [])
                labels_poison = tsne_payload_poison.get("labels", [])
                
                # 为区分来源，干净数据集保持各类名称（方便用多色独立展示），毒化数据集直接收口为一个整体
                mod_labels_clean = [f"Clean - {lbl}" if lbl != "UNKNOWN" else "Clean - UNKNOWN" for lbl in labels_clean]
                mod_labels_poison = ["Poison Data"] * len(labels_poison)

                features_combined = np.concatenate([features_clean, features_poison], axis=0)
                labels_combined = np.concatenate([mod_labels_clean, mod_labels_poison], axis=0)

                # 参数读取
                perp   = float(options.get("tsne_perplexity", 15))
                ee     = float(options.get("tsne_early_exaggeration", 28.0))
                lr     = float(options.get("tsne_learning_rate", 80))
                niter  = int(options.get("tsne_n_iter", 3000))
                metric = str(options.get("tsne_metric", "euclidean"))
                init   = str(options.get("tsne_init", "pca"))
                rs     = int(options.get("tsne_random_state", 42))
                pca_d  = int(options.get("tsne_pca_dim", 50))
                s_size = int(options.get("tsne_point_size", 10))
                method = str(options.get("tsne_method", "barnes_hut"))

                # 降维准备
                X = StandardScaler().fit_transform(features_combined)
                if pca_d > 0 and X.shape[1] > pca_d:
                    X = PCA(n_components=pca_d, whiten=True, random_state=rs).fit_transform(X)

                all_kwargs = {
                    "n_components": 2, "init": init, "random_state": rs,
                    "perplexity": perp, "early_exaggeration": ee, "learning_rate": lr,
                    "n_iter": niter, "metric": metric, "method": method,
                }
                sig = inspect.signature(TSNE.__init__)
                valid = {k for k in all_kwargs.keys() if k in sig.parameters}
                tsne_kwargs = {k: v for k, v in all_kwargs.items() if k in valid}

                # 训练 t-SNE
                embedding = TSNE(**tsne_kwargs).fit_transform(X)

                # ========= 自定义调色板：区分 Clean (多色) 和 Poison (单色) =========
                clean_unique = sorted(list(set(mod_labels_clean)))
                
                import seaborn as sns
                # 干净样本映射到不同的颜色
                clean_colors = sns.color_palette("husl", len(clean_unique))
                
                custom_pal = {}
                for i, lbl in enumerate(clean_unique):
                    custom_pal[lbl] = clean_colors[i]
                
                # 毒化样本统一收敛成一个特别惹眼的颜色，比如醒目的黑色
                custom_pal["Poison Data"] = "black"

                tsne_save_path = os.path.join(infer_out, _ensure_ext(out_name + "_combined_t-SNE", ".png"))
                plot_paper_tsne(embedding, labels_combined, tsne_save_path, point_size=s_size, custom_palette=custom_pal)
                print(f"[SAVE] Combined t-SNE plot -> {tsne_save_path}")

                # ================= 新增：仅区分两个数据集的双色 t-SNE 图 =================
                binary_labels_clean = ["Clean Dataset"] * len(features_clean)
                binary_labels_poison = ["Poison Dataset"] * len(features_poison)
                binary_labels_combined = np.concatenate([binary_labels_clean, binary_labels_poison], axis=0)

                binary_tsne_save_path = os.path.join(infer_out, _ensure_ext(out_name + "_binary_t-SNE", ".png"))
                binary_pal = {"Clean Dataset": "deepskyblue", "Poison Dataset": "red"}
                plot_paper_tsne(embedding, binary_labels_combined, binary_tsne_save_path, point_size=s_size, custom_palette=binary_pal)
                print(f"[SAVE] Binary combined t-SNE plot -> {binary_tsne_save_path}")

            except Exception as e:
                print(f"Warning: Combined t-SNE failed: {e}")

        # --- Calculate OOD Metrics (Standard Evaluation) ---
        scores_clean = np.array(res_clean.get('scores', []))
        scores_poison = np.array(res_poison.get('scores', []))
        raw_pred_clean = np.array(res_clean.get('raw_pred_idx', []))
        raw_pred_poison = np.array(res_poison.get('raw_pred_idx', []))
        
        if len(scores_clean) > 0 and len(scores_poison) > 0:
            print(f"\n========================================")
            print(f" [Dual Inference Summary - OOD Evaluation]")
            print(f" Clean Data:  N={len(scores_clean)} (Treated as Known / Class 1)")
            print(f" Poison Data: N={len(scores_poison)} (Treated as Unknown / Class 0)")
            print(f" ----------------------------------------")
            
            # 1. Use metric_ood from core.evaluation to calculate standard OOD metrics tables
            from core import evaluation
            # metric_ood() prints: TNR, AUROC, DTACC, AUIN, AUOUT
            # It uses get_curve_online internally which sweeps thresholds from min to max
            ood_dict = evaluation.metric_ood(scores_clean, scores_poison, verbose=True)

            # 1.5 计算 OSCR：clean 作为已知验证集，poison 作为未知验证集
            oscr_val = None
            clean_acc = None
            try:
                label_mapping_path = options.get(
                    'label_mapping_path',
                    os.path.join(os.path.dirname(__file__), 'label_mapping.json')
                )
                y_clean, unresolved = _load_clean_known_labels(
                    clean_data_path,
                    known_list=options.get('known', []),
                    label_mapping_path=label_mapping_path,
                )

                if len(y_clean) != len(scores_clean):
                    raise ValueError(
                        f"clean labels length mismatch: labels={len(y_clean)} vs preds={len(scores_clean)}"
                    )
                if len(raw_pred_clean) != len(scores_clean) or len(raw_pred_poison) != len(scores_poison):
                    raise ValueError("raw_pred_idx length mismatch with scores")

                pred_k = _build_proxy_logits_for_oscr(scores_clean, raw_pred_clean, len(options.get('known', [])))
                pred_u = _build_proxy_logits_for_oscr(scores_poison, raw_pred_poison, len(options.get('known', [])))

                valid_mask = (y_clean >= 0)
                if unresolved > 0:
                    print(f"[WARN] clean labels unresolved for OSCR: {unresolved} samples, excluded from OSCR.")
                if valid_mask.sum() == 0:
                    raise ValueError("no valid clean labels after mapping")

                # clean 集分类准确率（与训练 test.py 一致：直接比较 argmax 与真实已知标签）
                clean_acc = float((raw_pred_clean[valid_mask] == y_clean[valid_mask]).mean() * 100.0)
                print(f" Clean ACC (mapped known labels):      {clean_acc:.3f}%")

                oscr_val = float(evaluation.compute_oscr(pred_k[valid_mask], pred_u, y_clean[valid_mask]) * 100.0)
                print(f" OSCR (Clean=Known, Poison=Unknown): {oscr_val:.3f}%")
            except Exception as e:
                print(f"[WARN] OSCR calculation skipped: {e}")
            
            # 2. Manual Plotting & Verification (Replicating test.py logic)
            # This explicitly implements "Clean > T is TP" and "Poison > T is FP"
            roc_save_path = os.path.join(infer_out, _ensure_ext(out_name + "_ROC", ".png"))
            auroc_manual = _plot_roc_from_scores_manual(scores_clean, scores_poison, roc_save_path)
            
            # Also printing Poison Detection Rate at current threshold for reference
            current_threshold = options.get('threshold')
            if current_threshold is None:
                current_threshold = 0.0
            
            poison_identified_as_unknown = np.sum(scores_poison < current_threshold)
            poison_detection_rate = poison_identified_as_unknown / len(scores_poison)
            
            print(f" ----------------------------------------")
            print(f" Manual AUROC Calculation:            {auroc_manual:.3f}%")
            print(f" [SAVE] ROC Plot saved to:            {roc_save_path}")
            print(f" ----------------------------------------")
            print(f" Current Fixed Threshold:             {current_threshold}")
            print(f" Poison Detection Rate (< Thr):       {poison_detection_rate*100:.2f}%")
            print(f"========================================\n")
            
            summary = {
                'ood_metrics': ood_dict,
                'clean_acc': clean_acc,
                'oscr': oscr_val,
                'auroc_manual': auroc_manual,
                'clean_count': len(scores_clean),
                'poison_count': len(scores_poison),
                'threshold': current_threshold,
                'poison_detection_rate': poison_detection_rate,
                'clean_path': clean_data_path,
                'poison_path': poison_data_path,
                'roc_plot_path': roc_save_path
            }
            summary_path = os.path.join(infer_out, _ensure_ext(out_name + "_summary", ".json"))
            with open(summary_path, 'w', encoding='utf-8') as f:
                json.dump(summary, f, ensure_ascii=False, indent=2)
            print(f"[SAVE] Summary -> {summary_path}")
                
            return summary
        else:
             print("[ERR] Scores empty, cannot calculate AUROC.")
             return {'error': 'empty_scores'}

    else:
        # ============ 原有逻辑 (单次推理/训练) ============
        results = main_worker(options)

        # 9) 保存结果（使用我们期望的自定义 JSON 路径）
        out_json_path = options['out_json'][json_final_key]
        os.makedirs(os.path.dirname(out_json_path), exist_ok=True)
        if not options.get('inference', False):
            # 训练时把 known/unknown/threshold 都存下来，便于推理复用
            to_dump = {
                'known': options.get('known', []),
                'unknown': options.get('unknown', []),
                'threshold': options.get('threshold', None),
            }
            with open(out_json_path, 'w', encoding='utf-8') as jf:
                json.dump(to_dump, jf, ensure_ascii=False, indent=2)
        else:
            # 推理模式：保存推理结果（core/inference.py 产出 dict）
            with open(out_json_path, 'w', encoding='utf-8') as jf:
                json.dump(results, jf, ensure_ascii=False, indent=2)
        print(f"[SAVE] JSON -> {out_json_path}")
        if options.get('inference', False):
            print(f"[SAVE] CSV  -> {options.get('out_csv')}")

        return results


if __name__ == "__main__":
    print("debug")
    
    # ==========================================
    # 1. 集中管理数据集路径 (PATHS Config)
    # ==========================================
    # 在此处修改路径，下方代码会自动引用，避免到处找变量
    PATHS = {
        # [训练阶段 Training Phase]
        # 训练集: 训练模型的主体数据
        "train_set": "/mnt/project/dongyihan/train_data/16Devices_1760000Samples_2048Complex64_part1_ratio0.50.hdf5",
        
        # 验证集: (可选) 若为 None 则从 train_set 划分
        "val_set": None, 
        
        # 训练用未知集: 训练时作为 Open Set 数据参与 Loss 计算
        "train_unknown_set":"/mnt/project/dongyihan/feature_attack_update/saved_models/2/Gen-Ensemble_e0.05_l2-0.001_ld0.5_cut0.5_p0.2/poisoned_test.hdf5",

        # [推理/测试阶段 Inference Phase] - 用于 Dual Inference / AUROC 计算
        # 干净测试集 (Label: Known)
        "test_clean": "/mnt/project/dongyihan/feature_attack_update/saved_models/2/Gen-Ensemble_e0.3_l2-0.001_ld0.5_cut0.5_p0.2/clean_test.hdf5",
        # 异常/攻击测试集 (Label: Unknown)
        "test_poison":"/mnt/project/dongyihan/feature_attack_update/saved_models/2/Gen-Ensemble_e0.3_l2-0.001_ld0.5_cut0.5_p0.2/poisoned_test.hdf5",
    }
    for item in [8]:
        
        options={ 
            "dataset": "emitter_imagenet",
            "outf": "./log",
            "datatype": "vector",
            "databyte": "float32",
            "gpu": "2",
            "use_cpu": False,
            "use_gpu": True,
            "cs": False,
            "batch_size": 256,
            "inference": True, # 注意：这里设为 True 表示进行推理模式
            
            # 模型选型
            "model": "DRSN34",
            
            # 路径引用自 PATHS
            "trainroot": PATHS["train_set"],
            "valroot": PATHS["val_set"], 
            "unknown_root": PATHS["train_unknown_set"],
            
            # 单次默认推理路径 (若跑 Dual Inference 会被覆盖)
            "inferenceroot": PATHS["test_poison"],
            
            # 加载模型与 Label
            "model_path": "/mnt/project/dongyihan/ARPL_improve/log/50-50/six_channel/train/models/emitter_imagenet/checkpoints/False/DRSN34_ARPLoss.h5",
            "train_labels": "/mnt/project/dongyihan/ARPL_improve/log/50-50/six_channel/train/labels/DRSN34_ARPLoss/emitter_imagenet.json",
            
            # 阈值 (建议使用 calculate_threshold.py 算出的精确值)
            #"threshold": 12.041605949401855,

            "lr": 0.001,
            "gan_lr": 0.0002,
            "gan_hidden": 256,
            
            
            "max_epoch": 70,
            "split_rate": 0.8,
            "print_freq": 50,
            
            "unknown": ["testdata"],
            "known": [
                "WiFi_air_X310_3123D52", "WiFi_air_X310_3123D54", "WiFi_air_X310_3123D58", "WiFi_air_X310_3123D65",
                "WiFi_air_X310_3123D70", "WiFi_air_X310_3123D76", "WiFi_air_X310_3123D78", "WiFi_air_X310_3123D79",
                "WiFi_air_X310_3123D7B", "WiFi_air_X310_3123D7D", "WiFi_air_X310_3123D7E", "WiFi_air_X310_3123D80",
                "WiFi_air_X310_3123D89", "WiFi_air_X310_3123EFE", "WiFi_air_X310_3124E4A", "WiFi_air_X310_3123D64"
            ],
            
            "item": item,
            "num_workers": 0,
            
            # --- t-SNE 可视化配置 ---
            "enable_tsne": False,
            "tsne_n_iter": 5000,
            "tsne_perplexity": 200,         # 增加 perplexity 使得聚类块之间的吸引力变强，内部更紧凑
            "tsne_early_exaggeration": 12.0, 
            "tsne_learning_rate": 800.0,    # 稍微提高学习率以应对上万的大数据量
            "tsne_metric": "euclidean",     # 从 cosine 改回 euclidean (欧氏距离) 通常能消除点状或稀疏的放射状条纹
            "tsne_init": "pca",
            "tsne_random_state": 42,
            "tsne_pca_dim": 50,             # 将预降维的特征降低到50，减少高维噪音引起的散点和碎片
            "tsne_point_size": 3,
            "tsne_figsize": [15, 10],
        }
        
        # ==========================================
        # 2. 执行双数据集推理 (Dual Inference)
        # ==========================================
        Classification(
            clean_data_path=PATHS["test_clean"],
            poison_data_path=PATHS["test_poison"],
            options=options
        )


