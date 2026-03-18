# -*- coding: utf-8 -*-
import os
import json
import time
import datetime
import importlib
import re

import torch
import torch.nn as nn
from torch.optim import lr_scheduler

from core import train, train_cs, test, inference
from datasets.dataloader import Train_OSR, Inference_OSR
from models import gan
from models.DRSN18 import DRSN18
from models.DRSN34 import DRSN34
from models.DRSNABN import DRSNABN
from models.ResNet34SE_1d import ResNet34SE_1D
from models.ResNet34_1d import ResNet34_1d
from utils import save_networks, load_networks, plot_paper_tsne

import matplotlib.pyplot as plt
import seaborn
import numpy as np
from sklearn.manifold import TSNE
from loss.ARPLoss import ARPLoss as ARPLossCls


def _to_float(x, default=0.0):
    try:
        if x is None: return default
        if isinstance(x, str): x = x.strip().rstrip('%')
        return float(x)
    except Exception:
        return default


def _pick_metric(results, aliases=('AUROC',), default=0.0):
    bas = results.get('Bas', results.get('bas', {}))
    def norm(s): return re.sub(r'[^a-z]', '', str(s).lower())

    if isinstance(bas, dict):
        want_norm = [norm(a) for a in aliases]
        for k, v in bas.items():
            if norm(k) in want_norm:
                return _to_float(v, default)
        for k, v in bas.items():
            nk = norm(k)
            if any(nk.find(w) >= 0 for w in want_norm):
                return _to_float(v, default)

    for a in aliases:
        if a in results: return _to_float(results[a], default)
        if a.lower() in results: return _to_float(results[a.lower()], default)
    return default


def main_worker(options):
    # ============ 通用输出目录 ============ #
    results_dir = os.path.join(options['outf'], str(options['item']), 'train', 'results')
    os.makedirs(results_dir, exist_ok=True)
    options.setdefault('out_json', {})
    options['out_json']['results_dir'] = results_dir
    options['out_json'].setdefault('train_results', os.path.join(results_dir, 'train_results.json'))

    # ============ Dataset ============ #
    if not options['inference']:  # 训练
        print("{} Preparation".format(options['dataset']))
        Data = Train_OSR(
            known=options['known'], unknown=options['unknown'],
            dataroot=options['trainroot'],
            datatype=options['datatype'], databyte=options['databyte'],
            split_rate=options['split_rate'], use_gpu=options['use_gpu'],
            batch_size=options['batch_size'],
            dataroot_unknown=options.get('trainroot_unknown', None),
            dataroot_test=options.get('valroot', None), # 新增：支持独立验证集
            num_workers=options.get('num_workers', 4)
        )
        trainloader, testloader, outloader = Data.train_loader, Data.test_loader, Data.out_loader
        options.update({
            'known_labels_map_for_logging': trainloader.dataset.new_class_to_idx,
            'unknown_labels_map_for_logging': outloader.dataset.new_class_to_idx,
            'num_classes': Data.num_known_classes  # 注意：这里保留为 K（仅已知）
        })
    else:  # 推理
        print("{} Preparation".format(options['dataset']))
        Data = Inference_OSR(
            known=options['known'], dataroot=options['inferenceroot'],
            datatype=options['datatype'], databyte=options['databyte'],
            use_gpu=options['use_gpu'], batch_size=options['batch_size'],
            num_workers=options.get('num_workers', 4)
        )
        inferenceloader = Data.inference_loader
        options.update({'num_classes': Data.num_classes})

    # ============ Model ============ #


    if not options['inference']:
        sample_loader = Data.train_loader
        num_known = int(Data.num_known_classes)
        num_outputs = num_known + 1  # 训练输出头：K(known)+1(unknown)
    else:
        sample_loader = Data.inference_loader
        num_outputs = int(options.get('num_classes', 0)) + 1  # 与训练保持一致

    # 1) 动态确定输入通道数 C（[B, C, L] -> C）
    _sample_x, _ = next(iter(sample_loader))
    in_channels = int(_sample_x.shape[1])
    seq_len = int(_sample_x.shape[2]) if _sample_x.dim() >= 3 else 1
    options['input_channels'] = in_channels
    options['seq_len'] = seq_len
    
    print(f"[Model Config] Input Channels: {in_channels}, Seq Length: {seq_len}")

    # 2) 构建模型（签名是 (input_dim, output_dim)）
    if options.get('model') == 'DRSN34':
        print("Creating model: DRSN34")
        net = DRSN34(input_dim=in_channels, output_dim=num_outputs)
    elif options.get('model') == 'DRSN18':
        print("Creating model: DRSN18")
        net = DRSN18(input_dim=in_channels, output_dim=num_outputs)
    elif options.get('model') == 'ResNet34SE_1D':
        print("Creating model: ResNet34SE_1D")
        net = ResNet34SE_1D(input_dim=in_channels, output_dim=num_outputs)
    elif options.get('model') == 'ResNet34_1d':
        print("Creating model: ResNet34_1d")
        net = ResNet34_1d(input_dim=in_channels, output_dim=num_outputs)
    else:
        print("Creating model: DRSNABN (Default)")
        net = DRSNABN(input_dim=in_channels, output_dim=num_outputs)

    # 3) 动态探测特征维度（在 CPU 前向一次即可）
    net.eval()
    with torch.no_grad():
        feat, logits = net(_sample_x, True)
        feat_dim = int(feat.shape[1])  # 例如 512

    # ============ Loss ============ #
    if options.get('loss', '').lower() == 'arploss':
        # 不修改全局 options，单独给损失做一份拷贝
        loss_opts = dict(options)
        loss_opts['feat_dim'] = feat_dim         # ★ 提供 ARPLoss 需要的 feat_dim
        loss_opts['num_classes'] = num_outputs   # ★ 提供 ARPLoss 需要的 C（K+1）
        criterion = ARPLossCls(**loss_opts)

        # 确保 points 维度 = (num_outputs, feat_dim)，防止内部默认维度不匹配
        if not hasattr(criterion, "points"):
            raise RuntimeError("ARPLoss 实例不含 'points' 属性，请检查实现。")
        if tuple(criterion.points.shape) != (num_outputs, feat_dim):
            device = next(net.parameters()).device if any(p.requires_grad for p in net.parameters()) else torch.device('cpu')
            dtype  = criterion.points.dtype if hasattr(criterion.points, 'dtype') else torch.float32
            criterion.points = torch.nn.Parameter(
                torch.randn(num_outputs, feat_dim, device=device, dtype=dtype)
            )
        print(f"[Check] feat_dim={feat_dim}, centers={tuple(criterion.points.shape)}, outputs={num_outputs}")
    else:
        Loss = importlib.import_module('loss.' + options['loss'])
        criterion = getattr(Loss, options['loss'])(**options)

    # ============ GAN（可选）=========== #
    if options.get('cs', False):
        print("Creating GAN")
        nz = options['nz']
        hidden_dim = options.get('gan_hidden', 256)

        if _sample_x.dim() >= 3 and _sample_x.shape[-1] > 1:
            options['gan_type'] = '1d'
            netG = gan.Generator1D(nz, hidden_dim, in_channels, seq_len)
            netD = gan.Discriminator1D(in_channels, hidden_dim, seq_len)
            fixed_noise = torch.randn(64, nz)
        else:
            options['gan_type'] = '2d'
            netG = gan.Generator32(1, nz, 64, 3)
            netD = gan.Discriminator32(1, 3, 64)
            fixed_noise = torch.FloatTensor(64, nz, 1, 1).normal_(0, 1)

        criterionD = nn.BCELoss()

    # ============ Device ============ #
    if options['use_gpu']:
        net = nn.DataParallel(net).cuda()
        criterion = criterion.cuda()
        if options.get('cs', False):
            dev_ids = [i for i in range(len(options['gpu'].split(',')))]
            netG = nn.DataParallel(netG, device_ids=dev_ids).cuda()
            netD = nn.DataParallel(netD, device_ids=dev_ids).cuda()
            fixed_noise = fixed_noise.cuda()
    else:
        net = net.cpu()
        criterion = criterion.cpu()
        if options.get('cs', False):
            netG.cpu(); netD.cpu()

    # ============ 推理模式 ============ #
    if options['inference']:
        if not os.path.exists(options['model_path']):
            print('Model dose not exist!')
            return {'state': 'Model dose not exist!'}
        net, criterion = load_networks(net, options['model_path'], criterion=criterion)
        # 增加 enable_tsne 用于全局控制 (Default: True)
        enable_infer_tsne = bool(options.get('enable_inference_tsne', True)) and bool(options.get('enable_tsne', True)) and int(options.get('tsne_n_iter', 3000)) > 0
        if enable_infer_tsne:
            results, tsne_payload = inference(
                net, criterion, inferenceloader, epoch=0,
                return_tsne_payload=True, **options
            )
            # ---- [新修改] ----
            # 我们将 tsne_payload 取出放入 results 里返回，由外层(main.py 双数据集联合绘图)统一调用 t-SNE。
            # 同时也保留原有直接在这里绘制单数据集的逻辑，仅在配置允许时。
            results['tsne_payload'] = tsne_payload

            if tsne_payload is not None and isinstance(tsne_payload, dict) and not options.get('skip_single_inference_tsne', False):
                try:
                    from sklearn.preprocessing import StandardScaler
                    from sklearn.decomposition import PCA
                    from sklearn.manifold import TSNE
                    import inspect

                    X = tsne_payload.get("features", None)
                    y = tsne_payload.get("labels", None)

                    if X is not None and y is not None and len(X) > 0 and len(y) > 0:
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

                        X = StandardScaler().fit_transform(X)
                        if pca_d > 0 and X.shape[1] > pca_d:
                            X = PCA(n_components=pca_d, whiten=True, random_state=rs).fit_transform(X)

                        all_kwargs = {
                            "n_components": 2,
                            "init": init,
                            "random_state": rs,
                            "perplexity": perp,
                            "early_exaggeration": ee,
                            "learning_rate": lr,
                            "n_iter": niter,
                            "metric": metric,
                            "method": method,
                        }
                        sig = inspect.signature(TSNE.__init__)
                        valid = {k for k in all_kwargs.keys() if k in sig.parameters}
                        tsne_kwargs = {k: v for k, v in all_kwargs.items() if k in valid}

                        embedding = TSNE(**tsne_kwargs).fit_transform(X)

                        out_csv = str(options.get('out_csv', 'inference_results.csv'))
                        out_dir = os.path.dirname(out_csv) or options.get('outf', '.')
                        out_stem = os.path.splitext(os.path.basename(out_csv))[0]
                        os.makedirs(out_dir, exist_ok=True)
                        tsne_save_path = os.path.join(out_dir, f"{out_stem}_t-SNE.png")

                        plot_paper_tsne(embedding, y, tsne_save_path, point_size=s_size)
                        print(f"[SAVE] Inference t-SNE -> {tsne_save_path}")
                        results['tsne_plot'] = tsne_save_path
                except ValueError as e:
                    print(f"Warning: Could not generate inference t-SNE plot: {e}")
                except Exception as e:
                    print(f"Warning: Inference t-SNE failed with unexpected error: {e}")
        else:
            results = inference(net, criterion, inferenceloader, epoch=0, **options)
        return results

    # ============ 模型存储 ============ #
    model_path = os.path.join(
        options['outf'], str(options['item']), 'train', 'models',
        options['dataset'], 'checkpoints', str(options.get('cs', False))
    )
    os.makedirs(model_path, exist_ok=True)
    file_name = '{}_{}'.format(options['model'], options['loss'])
    options['out_json']['train_model'] = os.path.join(model_path, file_name + '.h5')

    params_list = [{'params': net.parameters()}, {'params': criterion.parameters()}]
    optimizer = torch.optim.Adam(params_list, lr=options['lr'])
    if options.get('cs', False):
        optimizerD = torch.optim.Adam(netD.parameters(), lr=options['gan_lr'], betas=(0.5, 0.999))
        optimizerG = torch.optim.Adam(netG.parameters(), lr=options['gan_lr'], betas=(0.5, 0.999))

    scheduler = None
    if options['stepsize'] > 0:
        scheduler = lr_scheduler.MultiStepLR(optimizer, milestones=[30, 60, 90, 120])

    # ============ 训练循环 ============ #
    start_time = time.time()
    train_loss_list, test_acc_list, test_oscr_list = [], [], []
    options['out_json'].update({"Epoch": options['max_epoch']})

    con_mat, con_mat_title, features, results = None, None, None, {}

    for epoch in range(options['max_epoch']):
        print("==> Epoch {}/{}".format(epoch + 1, options['max_epoch']))
        options['out_json']['epoch'] = epoch + 1

        if options.get('cs', False):
            train_cs(net, netD, netG, criterion, criterionD,
                     optimizer, optimizerD, optimizerG,
                     trainloader, epoch=epoch, **options)

        train_loss = train(net, criterion, optimizer, trainloader, epoch=epoch, **options)
        options['out_json']["train_loss"] = train_loss / options['batch_size']
        train_loss_list.append(train_loss)

        need_eval = (options['eval_freq'] > 0 and (epoch + 1) % options['eval_freq'] == 0) or (epoch + 1) == options['max_epoch']
        if need_eval:
            print("==> Test", options['loss'])
            results, con_mat,  features, extra_scores = test(
                net, criterion, testloader, outloader, epoch=epoch, verbose=False, **options
            )

            acc   = _to_float(results.get('ACC', results.get('acc', 0.0)))
            auroc = _pick_metric(results, ('AUROC', 'AUC', 'ROC_AUC'))
            oscr  = _to_float(results.get('OSCR', results.get('oscr', 0.0)))
            print(f"Acc (%): {acc:.3f}\t AUROC (%): {auroc:.3f}\t OSCR (%): {oscr:.3f}")

            test_acc_list.append(acc)
            test_oscr_list.append(oscr)
            options['out_json']["results"] = results
            options['out_json']["con_mat"] = con_mat

            # ===== 仅在最后一轮保存 x_known / x_unknown 为 CSV =====
            if (epoch + 1) == options['max_epoch']:
                x_known, x_unknown = extra_scores
                import csv, shutil
                scores_dir = os.path.join(options['out_json']['results_dir'], 'scores_csv')
                if os.path.isdir(scores_dir):
                    shutil.rmtree(scores_dir)
                os.makedirs(scores_dir, exist_ok=True)

                csv_k = os.path.join(scores_dir, 'final_x_known.csv')
                csv_u = os.path.join(scores_dir, 'final_x_unknown.csv')

                def _write_scores_csv(path, vec, header="score_max_logit"):
                    with open(path, "w", newline="") as f:
                        w = csv.writer(f)
                        w.writerow([header])
                        for s in vec:
                            w.writerow([float(s)])

                _write_scores_csv(csv_k, x_known)
                _write_scores_csv(csv_u, x_unknown)
                print(f"[SAVE] known scores (final)   -> {csv_k}")
                print(f"[SAVE] unknown scores (final) -> {csv_u}")

                options['out_json']["scores_csv"] = {
                    "epoch": int(epoch + 1),
                    "x_known": csv_k,
                    "x_unknown": csv_u,
                }

            # ===== 混淆矩阵标题（仅已知类） =====
            con_mat_title = []
            if options.get('known_labels_map_for_logging'):
                reverse_known_map = {v: k for v, k in options['known_labels_map_for_logging'].items()}
                for i in range(options['num_classes']):  # 这里依然是 K（仅已知）
                    con_mat_title.append(reverse_known_map.get(i, f"Class_{i}"))
            else:
                con_mat_title = [f"Class_{i}" for i in range(options['num_classes'])]
            options['out_json']["con_mat_title"] = con_mat_title

            # 保存模型
            save_networks(net, model_path, file_name, criterion=criterion)

        if scheduler is not None:
            scheduler.step()

        with open(options['out_json']['train_results'], 'w') as json_file:
            json.dump(options['out_json'], json_file)

    elapsed = round(time.time() - start_time)
    print("Finished. Total elapsed time (h:m:s): {}".format(str(datetime.timedelta(seconds=elapsed))))

    # ============ 绘图保存 ============ #
    plt.figure(figsize=(8, 8))
    if con_mat is not None and len(np.array(con_mat).shape) == 2 and con_mat_title is not None:
        seaborn.heatmap(con_mat, annot=True, fmt='.20g', cmap='Blues',
                        xticklabels=con_mat_title, yticklabels=con_mat_title)
        plt.xlabel('Predicted labels'); plt.ylabel('True labels'); plt.title('Confusion Matrix')
        plt.tight_layout(); plt.savefig(os.path.join(results_dir, 'Confusion_Matrix.png'))
    plt.close()

    plt.figure(figsize=(8, 8))
    if train_loss_list:
        plt.plot(train_loss_list); plt.title('Model Loss'); plt.ylabel('Loss'); plt.xlabel('Epoch')
        plt.tight_layout(); plt.savefig(os.path.join(results_dir, 'loss.png'))
    plt.close()

    plt.figure(figsize=(8, 8))
    if test_acc_list:
        plt.plot(test_acc_list); plt.title('Model Accuracy'); plt.ylabel('Accuracy'); plt.xlabel('Epoch')
        plt.tight_layout(); plt.savefig(os.path.join(results_dir, 'accuracy.png'))
    plt.close()

    plt.figure(figsize=(8, 8))
    if test_oscr_list:
        plt.plot(test_oscr_list); plt.title('Model Open Ability'); plt.ylabel('Open Ability'); plt.xlabel('Epoch')
        plt.tight_layout(); plt.savefig(os.path.join(results_dir, 'open_ability.png'))
    plt.close()

        # ============ t-SNE 可视化（可配置版） ============ #
    # ============ t-SNE 可视化（可配置版，兼容不同 sklearn 版本） ============ #
    # 只有当 tsne_n_iter > 0 时才执行，设为 0 可跳过以加速推理
    if features is not None and isinstance(features, (list, tuple)) and len(features) >= 2 \
       and getattr(features[0], "size", 0) > 0 and getattr(features[1], "size", 0) > 0 \
       and int(options.get("tsne_n_iter", 3000)) > 0:
        try:
            from sklearn.preprocessing import StandardScaler
            from sklearn.decomposition import PCA
            from sklearn.manifold import TSNE
            import inspect

            X = features[0]
            y = features[1]

            # 读取可调参数（你可在 options.json 里新增这些键）
            perp   = float(options.get("tsne_perplexity", 15))
            ee     = float(options.get("tsne_early_exaggeration", 28.0))
            lr     = float(options.get("tsne_learning_rate", 80))
            niter  = int(options.get("tsne_n_iter", 3000))
            metric = str(options.get("tsne_metric", "euclidean"))
            init   = str(options.get("tsne_init", "pca"))
            rs     = int(options.get("tsne_random_state", 42))
            pca_d  = int(options.get("tsne_pca_dim", 50))
            s_size = int(options.get("tsne_point_size", 10))
            fsize  = tuple(options.get("tsne_figsize", (8, 8)))
            method = str(options.get("tsne_method", "barnes_hut"))  # 兼容：一些版本支持

            # 标准化
            X = StandardScaler().fit_transform(X)
            # 可选 PCA
            if pca_d > 0 and X.shape[1] > pca_d:
                X = PCA(n_components=pca_d, whiten=True, random_state=rs).fit_transform(X)

            # 构造 kwargs 并按 TSNE.__init__ 的签名过滤不支持的键（例如某些版本没有 n_iter / n_jobs）
            all_kwargs = {
                "n_components": 2,
                "init": init,
                "random_state": rs,
                "perplexity": perp,
                "early_exaggeration": ee,
                "learning_rate": lr,
                "n_iter": niter,
                "metric": metric,
                "method": method,
                # "n_jobs": -1,  # 多数 sklearn 版本不支持，故默认不传
                # 你也可以按需加入 'angle', 'verbose', 'square_distances'
            }
            sig = inspect.signature(TSNE.__init__)
            valid = {k for k in all_kwargs.keys() if k in sig.parameters}
            tsne_kwargs = {k: v for k, v in all_kwargs.items() if k in valid}

            tsne = TSNE(**tsne_kwargs)
            embedding = tsne.fit_transform(X)

            # --- 使用符合论文标准的绘图函数 ---
            tsne_save_path = os.path.join(results_dir, 't-SNE.png')
            plot_paper_tsne(embedding, y, tsne_save_path, point_size=s_size)
            print(f"[SAVE] t-SNE -> {tsne_save_path}")

        except ValueError as e:
            print(f"Warning: Could not generate t-SNE plot: {e}")
        except Exception as e:
            print(f"Warning: t-SNE failed with unexpected error: {e}")



    return results
