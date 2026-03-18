# core/inference.py
# -*- coding: utf-8 -*-
import os, csv, json
import torch
import numpy as np
from tqdm import tqdm

def _as_cpu(x):
    return x.detach().cpu().numpy() if torch.is_tensor(x) else x

def _build_idx_to_name(known):
    # known 可以是 list 或 dict(name->idx)
    if isinstance(known, list):
        return {i: str(n) for i, n in enumerate(known)}
    if isinstance(known, dict):
        return {int(v): str(k) for k, v in known.items()}
    return {}

def _get_numeric_threshold(options, fallback_from_logits=None):
    thr = options.get('threshold', None)

    # ✅ 布尔不当作数字处理；True 走分位数，False 已在上游被替换成训练阈值
    if isinstance(thr, bool):
        thr = None

    # 只有真正的数字才直接返回
    if isinstance(thr, (int, float)):
        return float(thr)

    thr_rate = float(options.get('threshold_rate', 0.5))
    if fallback_from_logits is not None and len(fallback_from_logits) > 0:
        xs = np.sort(np.asarray(fallback_from_logits))
        idx = int(np.clip(len(xs) * thr_rate, 0, max(len(xs) - 1, 0)))
        return float(xs[idx])

    return 0.0


def inference(net, criterion, inferenceloader, epoch=None, return_tsne_payload=False, **options):
    """
    与 test.py 对齐的推理逻辑：
    - 分数采用最大 logit（与 test.py 的 x1/x2 一致）
    - 阈值优先用 options['threshold']（训练阶段存下的数值阈值），没有则用 threshold_rate 在已知分数上估一个兜底
    - 判未知：score < threshold  → UNKNOWN
      （可选）若模型有未知头且 argmax == C 也判 UNKNOWN（更稳，默认开启）
    """
    net.eval()
    use_gpu = options.get('use_gpu', False)
    if use_gpu:
        torch.cuda.empty_cache()

    # 类名映射 & 类数
    idx_to_name = _build_idx_to_name(options.get('known', []))
    C = len(idx_to_name)
    assert C > 0, "[ERR] known 类为空，无法推理"

    # 收集所有批次的结果，最后统一处理（避免在循环中反复排序导致 O(N^2) 慢速）
    all_scores = []
    all_preds = []
    all_meta = []
    all_logits_unknown_head = []  # 用于存储是否 argmax==C
    all_features = []

    enable_tsne_payload = bool(return_tsne_payload)

    # 是否把“argmax==未知头”也视为 UNKNOWN（建议 True）
    respect_unknown_head = True

    print(f"[INFO] Starting inference on {len(inferenceloader)} batches...")
    with torch.no_grad():
        for data, meta in tqdm(inferenceloader, desc="Inference", unit="batch"):
            if use_gpu:
                data = data.cuda(non_blocking=True)

            # 前向
            x, y = net(data, True)
            logits, _ = criterion(x, y)        # 维度期望 [B, C(+1)]
            logits = logits.detach()

            # 分数：最大 logit（严格对齐 test.py 的做法）
            max_vals, max_idx = logits.max(dim=1)
            
            # 暂存当前批次结果
            all_scores.append(_as_cpu(max_vals))
            all_preds.append(_as_cpu(max_idx))
            if enable_tsne_payload:
                all_features.append(_as_cpu(x))
            
            # 处理 meta (可能是 tensor 也可能是 list)
            if torch.is_tensor(meta):
                all_meta.append(_as_cpu(meta))
            else:
                all_meta.append(np.array(meta))

            # 记录是否命中未知头 (argmax == C)
            has_unknown_head = (logits.size(1) > C)
            if respect_unknown_head and has_unknown_head:
                # max_idx == C
                all_logits_unknown_head.append(_as_cpu(max_idx == C))
            else:
                all_logits_unknown_head.append(np.zeros(len(max_vals), dtype=bool))

    # ============ 循环结束，统一计算阈值与生成结果 ============ #
    if len(all_scores) == 0:
        print("[WARN] No data in inferenceloader.")
        return {"state": "empty"}

    # 拼接所有批次
    scores_cat = np.concatenate(all_scores)
    preds_cat = np.concatenate(all_preds)
    meta_cat = np.concatenate(all_meta)
    unknown_head_cat = np.concatenate(all_logits_unknown_head)

    # 阈值计算（只做一次）
    # 优先数值；否则用 threshold_rate 在所有分数上估一个
    # 注意：这里 fallback_from_logits 传入的是全量分数
    threshold = _get_numeric_threshold(options, fallback_from_logits=scores_cat)
    print(f"[INFO] Inference threshold used: {threshold}")

    # 判定 UNKNOWN
    is_unknown_mask = scores_cat < threshold
    # 叠加未知头判定
    is_unknown_mask = np.logical_or(is_unknown_mask, unknown_head_cat)

    rows = []
    tsne_labels = []
    # 生成 rows
    print(f"[INFO] Generating results for {len(scores_cat)} samples...")
    for i in tqdm(range(len(scores_cat)), desc="Processing Results", unit="sample"):
        # 若未知，输出 UNKNOWN；否则输出已知类名（按 idx_to_name）
        if bool(is_unknown_mask[i]):
            pred_idx_out = C
            pred_name_out = "UNKNOWN"
        else:
            pi = int(preds_cat[i])
            # 若 argmax 指到未知头而被上面的规则盖掉，这里也会输出 UNKNOWN，不会走到这
            if pi >= C:
                pi = C - 1  # 理论不会发生；兜底避免越界
            pred_idx_out = pi
            pred_name_out = idx_to_name.get(pi, f"class_{pi}")

        sample_id = int(meta_cat[i]) if isinstance(meta_cat[i], (int, np.integer)) else str(meta_cat[i])
        rows.append({
            "sample_id": sample_id,
            "pred_idx": int(pred_idx_out),
            "pred_name": pred_name_out,
            "score_max_logit": float(scores_cat[i]),
            "threshold": float(threshold),
        })
        tsne_labels.append(pred_name_out)


    # 保存 CSV
    out_csv = options.get('out_csv', 'inference_results.csv')
    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"[SAVE] {out_csv}  (rows={len(rows)})")

    n_unknown = sum(1 for r in rows if r["pred_name"] == "UNKNOWN")
    result = {
        "state": "ok", 
        "total": len(rows), 
        "unknown_pred": n_unknown, 
        "csv": out_csv,
        "scores": scores_cat.tolist(),  # 返回原始分数供 AUROC/OSCR 计算
        "raw_pred_idx": preds_cat.tolist(),  # 返回阈值前 argmax 索引供 OSCR 计算
    }

    if enable_tsne_payload:
        if len(all_features) > 0:
            features_cat = np.concatenate(all_features, axis=0)
            tsne_payload = {
                "features": features_cat,
                "labels": np.array(tsne_labels, dtype=object),
            }
        else:
            tsne_payload = None
        return result, tsne_payload

    return result
