# core/thresholds.py
import numpy as np

def threshold_from_fpr(x_known, x_unknown, target_fpr=0.10):
    """
    已知/未知分数 → 根据目标 FPR 选阈值
    规则：score >= thr 判为“已知”，score < thr 判为“未知”
    """
    scores = np.concatenate([x_known, x_unknown])
    labels = np.concatenate([np.ones_like(x_known), np.zeros_like(x_unknown)])  # 已知=1, 未知=0

    thresholds = np.unique(scores)[::-1]  # 从高到低扫
    best_thr = thresholds[0]
    best_tpr, best_fpr = 0.0, 1.0

    for thr in thresholds:
        pred_pos = (scores >= thr).astype(int)  # 预测为“已知”
        TP = ((pred_pos == 1) & (labels == 1)).sum()
        FP = ((pred_pos == 1) & (labels == 0)).sum()
        FN = ((pred_pos == 0) & (labels == 1)).sum()
        TN = ((pred_pos == 0) & (labels == 0)).sum()

        tpr = TP / (TP + FN + 1e-12)  # 已知→已知
        fpr = FP / (FP + TN + 1e-12)  # 未知→已知（越小越安全）

        if fpr <= target_fpr and tpr > best_tpr:
            best_tpr, best_fpr, best_thr = tpr, fpr, float(thr)

    return best_thr, {"TPR": float(best_tpr), "FPR": float(best_fpr)}
