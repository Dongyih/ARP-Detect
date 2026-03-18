# -*- coding: utf-8 -*-
import os
import numpy as np
import torch
from sklearn.metrics import confusion_matrix, precision_recall_curve, auc

from core import evaluation


def _to_float(x, default=0.0):
    try:
        if x is None:
            return default
        if isinstance(x, str):
            x = x.strip().rstrip('%')
        return float(x)
    except Exception:
        return default


def _normalize_bas_dict(bas_in):
    """
    规范化 Bas 字典的键与数值：
    - 键一律转大写且去除非字母符号（例如 'AUROC (%)' -> 'AUROC'）
    - 仅保留 TNR / AUROC / DTACC / AUIN / AUOUT
    - 值统一转为 float
    """
    want_keys = {'tnr': 'TNR', 'auroc': 'AUROC', 'dtacc': 'DTACC', 'auin': 'AUIN', 'auout': 'AUOUT'}
    out = {v: 0.0 for v in want_keys.values()}
    if not isinstance(bas_in, dict):
        return out

    import re
    def norm_key(s):
        return re.sub(r'[^a-z]', '', str(s).lower())

    for k, v in bas_in.items():
        nk = norm_key(k)
        if nk in want_keys:
            out[want_keys[nk]] = _to_float(v, 0.0)
    return out


def _ensure_dir(p):
    os.makedirs(p, exist_ok=True); return p


def _plot_roc_from_scores(x_known, x_unknown, save_path_png):
    """
    以“最大 logit 分数”为横向阈值，手工绘制 ROC 并保存；返回 AUROC(%)。
    已知=1，未知=0。
    """
    import matplotlib.pyplot as plt

    scores = np.concatenate([x_known, x_unknown], axis=0)
    labels = np.concatenate([np.ones_like(x_known), np.zeros_like(x_unknown)], axis=0)

    # 按分数降序扫描阈值
    idx = np.argsort(-scores)
    scores_s = scores[idx]; labels_s = labels[idx]

    P = (labels == 1).sum()
    N = (labels == 0).sum()
    tp = 0; fp = 0
    TPR = [0.0]; FPR = [0.0]
    last_s = None
    for s, y in zip(scores_s, labels_s):
        if last_s is not None and s != last_s:
            TPR.append(tp / P if P > 0 else 0.0)
            FPR.append(fp / N if N > 0 else 0.0)
        if y == 1: tp += 1
        else:      fp += 1
        last_s = s
    TPR.append(tp / P if P > 0 else 0.0)
    FPR.append(fp / N if N > 0 else 0.0)

    # 标准梯形法 AUROC（FPR 从 0→1 单调）
    auroc = 0.0
    for i in range(1, len(FPR)):
        auroc += (FPR[i] - FPR[i-1]) * (TPR[i] + TPR[i-1]) / 2.0

    plt.figure(figsize=(5, 5))
    plt.plot(FPR, TPR, lw=2, label=f'AUROC = {auroc*100:.2f}%')
    plt.plot([0, 1], [0, 1], '--', lw=1)
    plt.xlim(0, 1); plt.ylim(0, 1)
    plt.xlabel('False Positive Rate (Unknown→Known)')
    plt.ylabel('True Positive Rate (Known→Known)')
    plt.title('ROC (score = max logit)')
    plt.legend(loc='lower right')
    plt.tight_layout()
    plt.savefig(save_path_png, dpi=160)
    plt.close()

    return float(auroc * 100.0)


def _plot_pr_from_scores(x_known, x_unknown, save_path_png):
    """
    以已知为正类，基于“最大 logit 分数”绘制 PR 曲线并保存；返回 AUPR(%)。
    """
    import matplotlib.pyplot as plt

    scores = np.concatenate([x_known, x_unknown], axis=0)
    labels = np.concatenate([np.ones_like(x_known), np.zeros_like(x_unknown)], axis=0)
    precision, recall, _ = precision_recall_curve(labels, scores)
    aupr = auc(recall, precision)

    plt.figure(figsize=(5, 5))
    plt.plot(recall, precision, lw=2, label=f'AUPR = {aupr*100:.2f}%')
    plt.xlim(0, 1); plt.ylim(0, 1)
    plt.xlabel('Recall (Known)')
    plt.ylabel('Precision (Known)')
    plt.title('PR (score = max logit)')
    plt.legend(loc='lower left')
    plt.tight_layout()
    plt.savefig(save_path_png, dpi=160)
    plt.close()

    return float(aupr * 100.0)


def test(net, criterion, testloader, outloader, epoch=None, verbose=True, **options):
    """
    评测（只做实验评估版）：
    - 返回 results(dict)：包含 ACC / OSCR / AUROC / Bas 五指标
    - 返回 con_mat（list[list]）
    - 返回 features ([feat, labels])
    - 评估时自动保存 ROC/PR 曲线 PNG（基于最大 logit 分数）
    """
    net.eval()
    correct, total = 0, 0
    if options.get('use_gpu', False):
        torch.cuda.empty_cache()

    # 收集容器
    _pred_k, _pred_u, _labels = [], [], []
    _pred_l, _feat_k = [], []

    with torch.no_grad():
        # 已知类
        for data, labels in testloader:
            if options.get('use_gpu', False):
                data, labels = data.cuda(), labels.cuda()
            with torch.set_grad_enabled(False):
                x, y = net(data, True)
                logits, _ = criterion(x, y)

                preds = logits.data.max(1)[1]
                total += labels.size(0)
                correct += (preds == labels.data).sum()

                _pred_k.append(logits.data.cpu().numpy())
                _labels.append(labels.data.cpu().numpy())
                _pred_l.append(preds.cpu().numpy())
                _feat_k.append(x.detach().cpu().numpy())

        # 未知类（仅用于 OOD 评分）
        for data, labels in outloader:
            if options.get('use_gpu', False):
                data, labels = data.cuda(), labels.cuda()
            with torch.set_grad_enabled(False):
                x, y = net(data, True)
                logits, _ = criterion(x, y)
                _pred_u.append(logits.data.cpu().numpy())

    # Accuracy
    acc = float(correct) * 100.0 / float(total)
    if verbose:
        print('Acc: {:.5f}'.format(acc))

    # 汇总
    _pred_k = np.concatenate(_pred_k, 0)
    _pred_u = np.concatenate(_pred_u, 0)
    _labels = np.concatenate(_labels, 0)
    _pred_l = np.concatenate(_pred_l, 0)
    _feat_k = np.concatenate(_feat_k, 0)

    # Confusion matrix（仅已知类）
    con_mat = confusion_matrix(_labels, _pred_l).tolist()

    # OOD 指标：用最大 logit 作为分数（与你训练/评估流程对齐）
    x1, x2 = np.max(_pred_k, axis=1), np.max(_pred_u, axis=1)
    ood_dict = evaluation.metric_ood(x1, x2)  # 返回含 Bas：TNR / AUROC / DTACC / AUIN / AUOUT
    bas_raw = ood_dict.get('Bas', ood_dict.get('bas', {}))
    bas = _normalize_bas_dict(bas_raw)

    # OSCR
    oscr = float(evaluation.compute_oscr(_pred_k, _pred_u, _labels) * 100.0)

    # 保存 ROC / PR 曲线
    results_dir = options.get('out_json', {}).get('results_dir', '.')
    _ensure_dir(results_dir)
    roc_png = os.path.join(results_dir, 'ROC_max_logit.png')
    pr_png  = os.path.join(results_dir, 'PR_max_logit.png')
    auroc_png = _plot_roc_from_scores(x1, x2, roc_png)
    aupr_png  = _plot_pr_from_scores(x1, x2, pr_png)

    if verbose:
        print("       TNR    AUROC  DTACC  AUIN   AUOUT ")
        print("Bas {:7.3f} {:7.3f} {:7.3f} {:7.3f} {:7.3f}".format(
            bas['TNR'], bas['AUROC'], bas['DTACC'], bas['AUIN'], bas['AUOUT']
        ))
        print(f"[SAVE] ROC  -> {roc_png}  (AUROC={auroc_png:.3f}%)")
        print(f"[SAVE] PR   -> {pr_png}   (AUPR={aupr_png:.3f}%)")

    results = {
        'ACC': acc,
        'OSCR': oscr,
        'AUROC': bas['AUROC'],  # 顶层再放一份，读取方便
        'Bas': bas,
        'AUPR': aupr_png
    }
    features = [_feat_k, _labels]

    # ⚠️ 注意：不再返回 threshold
    return results, con_mat, features, (x1, x2)

