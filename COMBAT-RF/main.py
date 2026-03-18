import os
import torch
import copy
import itertools
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader, Subset, TensorDataset
from sklearn.metrics import roc_auc_score
from dataset import OracleHDF5_Dataset
from models import ResNet34_1D, RegNet1D, ConvNeXt1D, MobileNetV2_1D, VGG13_1D, ResNet18_1D
from attacks import EnsembleCOMBATAttack
from train import train_model, train_victim_model, evaluate_attack, test_defense_bypass
from utils import visualize_time_freq_analysis, STRIP_detection_sample, STRIP_detection_gaussian, plot_strip_entropy_distribution, activation_clustering_detection, plot_activation_clusters, plot_roc_curve, plot_ac_distance_distribution, neural_cleanse_detection, plot_neural_cleanse_norms, plot_neural_cleanse_trigger, plot_neural_cleanse_score_distribution, spectral_signature_detection, plot_spectral_signature_score_distribution, calculate_oscr, get_clean_classification_mask

class SimpleSavedTestDataset(torch.utils.data.Dataset):
    def __init__(self, root_dir):
        import h5py
        self.root_dir = root_dir
        with h5py.File(root_dir, 'r') as f:
            self.data = f['data'][:]
            self.labels = f['label'][:]
    def __len__(self):
        return len(self.labels)
    def __getitem__(self, idx):
        data_np = self.data[idx]
        data_tensor = torch.from_numpy(data_np)
        re_mean = data_tensor[0].mean()
        im_mean = data_tensor[1].mean()
        re = data_tensor[0] - re_mean
        im = data_tensor[1] - im_mean
        rms = torch.sqrt(torch.mean(re**2 + im**2) + 1e-12)
        if rms < 1e-6: rms = 1.0
        data_tensor[0] = re / rms
        data_tensor[1] = im / rms
        return data_tensor, int(self.labels[idx])

def main(poison_rate, models_dir="saved_models",SIGMA=0, MODE='spectral-signature'):
    # --- 全局配置 ---
    TARGET_CLASS = 0
    POISON_RATE = poison_rate
    NUM_EPOCHS = 25
    ALTERNATE_NUM_EPOCHS = 25
    BATCH_SIZE = 256
    
    # Detection Configuration
    # Options: 'strip-sample', 'strip-gaussian', 'activation-clustering', 'neural-cleanse', 'spectral-signature'
    DETECTION_METHOD = MODE  # Change to 'strip-sample' or 'strip-gaussian' to test STRIP methods
    
    # STRIP Params
    STRIP_ALPHA = 0.5       # For 'strip-sample'
    STRIP_SIGMA = 0.1    
    # For 'strip-gaussian'
    
    # AC Params
    AC_N_COMPONENTS = 10     # For ICA/PCA projection features

    # Spectral Signature Params
    SS_MAX_CLEAN_SAMPLES = 2048
    SS_MAX_POISON_SAMPLES = 2048
    SS_BATCH_SIZE = 128

    # Neural Cleanse Params
    NC_NUM_STEPS = 60
    NC_LR = 0.1
    NC_LAMBDA = 0.01
    NC_MAX_CLEAN_SAMPLES = 128
    NC_BATCH_SIZE = 64
    NC_TARGET_LABELS = None
    
    # 动态设备选择
    DEVICE = 'cuda:1' if torch.cuda.is_available() else 'cpu'

    # 数据集路径配置（支持 Oracle HDF5 或 文件夹）
    # 使用相对路径或环境变量
    
    DATA_ROOT = "/mnt/project/dongyihan/train_data/16Devices_1760000Samples_2048Complex64_part2_ratio0.50.hdf5"


    SIGNAL_LENGTH = 2048

    MODELS_DIR = models_dir
    IMG_DIR = "analysis_plots"
    for d in [MODELS_DIR, IMG_DIR]:
        if not os.path.exists(d): os.makedirs(d)

    HP_GRID = {
        "ETA": [0.25],
        "LAMBDA_L2": [0.001],
        "LAMBDA_D": [0.5],
        "LP_CUTOFF_RATIO": [0.5]
    }

    CLEAN_ARCH = ResNet18_1D
    ENSEMBLE_SURROGATES = [MobileNetV2_1D,ResNet18_1D, RegNet1D ]
    # Reduce surrogates for quick test
    #ENSEMBLE_SURROGATES = [ResNet18_1D, MobileNetV2_1D]
    VICTIM_ARCH_LIST = [MobileNetV2_1D,ResNet18_1D,RegNet1D]

    param_keys = list(HP_GRID.keys())
    param_values = list(HP_GRID.values())
    hp_combinations = list(itertools.product(*param_values))
    results_log = []

    print(f"Using device: {DEVICE}")
    print(f"Dataset Path: {DATA_ROOT}")

    # --- 数据集加载 ---
    template_dataset = OracleHDF5_Dataset(root_dir=DATA_ROOT, min_samples=200, data_length=SIGNAL_LENGTH)
    
    NUM_CLASSES = template_dataset.num_classes
    total_len = len(template_dataset)
    train_size = int(total_len * 0.8)

    g_seed = torch.Generator()
    g_seed.manual_seed(42)
    
    if total_len > 0:
        all_indices = torch.randperm(total_len, generator=g_seed).tolist()
        train_indices = all_indices[:train_size]
        test_indices = all_indices[train_size:]

        train_subset = Subset(template_dataset, train_indices)
        test_subset = Subset(template_dataset, test_indices)

        train_loader = DataLoader(train_subset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
        test_loader = DataLoader(test_subset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    else:
        print("Dataset is empty. Creating dummy loaders for syntax check.")
        train_loader = []
        test_loader = []
        NUM_CLASSES = 10 # Default

    # --- Step 1: Clean Model ---
    clean_model = CLEAN_ARCH(num_classes=NUM_CLASSES)
    clean_model_name = f"clean_model_{CLEAN_ARCH.__name__}.pth"
    clean_model_path = os.path.join(MODELS_DIR, clean_model_name)

    if os.path.exists(clean_model_path):
        print(f"\n[Clean Model] Loading existing {clean_model_name}...")
        try:
            clean_model.load_state_dict(torch.load(clean_model_path, map_location=DEVICE))
        except:
             print("Load failed, retraining...")
             if len(train_loader) > 0:
                clean_model = train_model(clean_model, train_loader, test_loader, num_epochs=NUM_EPOCHS, lr=0.001, device=DEVICE, model_name=f"Clean_{CLEAN_ARCH.__name__}")
                torch.save(clean_model.state_dict(), clean_model_path)
    else:
        print(f"\n[Clean Model] Training new {clean_model_name}...")
        if len(train_loader) > 0:
            clean_model = train_model(clean_model, train_loader, test_loader, num_epochs=NUM_EPOCHS, lr=0.001, device=DEVICE, model_name=f"Clean_{CLEAN_ARCH.__name__}")
            torch.save(clean_model.state_dict(), clean_model_path)

    clean_model.to(DEVICE)
    clean_model.eval()

    # --- Step 2: Training Loop ---
    if len(train_loader) == 0:
        print("No data, exiting.")
        return

    total_exps = len(hp_combinations)
    curr_exp = 0

    for hp_vals in hp_combinations:
        curr_exp += 1
        params = dict(zip(param_keys, hp_vals))
        eta = params["ETA"]
        l2_reg = params["LAMBDA_L2"]
        ld_reg = params["LAMBDA_D"]
        cutoff = params["LP_CUTOFF_RATIO"]

        gen_run_id = f"Gen-Ensemble_e{eta}_l2-{l2_reg}_ld{ld_reg}_cut{cutoff}_p{POISON_RATE}"
        
        # Create a dedicated directory for this experiment config
        current_exp_dir = os.path.join(MODELS_DIR, gen_run_id)
        if not os.path.exists(current_exp_dir):
            os.makedirs(current_exp_dir)
            
        print(f"\n=== EXP {curr_exp}/{total_exps}: {gen_run_id} ===")

        attack = EnsembleCOMBATAttack(
            target_class=TARGET_CLASS, eta=eta, lambda_l2=l2_reg, lambda_d=ld_reg,
            cutoff_ratio=cutoff, signal_length=SIGNAL_LENGTH, device=DEVICE,
            diversity_prob=0.8, snr_limit_db=3.0
        )
        
        attack.set_fixed_poison_set(train_subset, poison_rate=POISON_RATE, seed=42)
        
        # Save generator inside the experiment folder with a simple name
        gen_path = os.path.join(current_exp_dir, "generator.pth")
        
        if os.path.exists(gen_path):
            print(f"Loading existing Generator: {gen_path}")
            attack.generator.load_state_dict(torch.load(gen_path, map_location=DEVICE))
        else:
            attack.alternated_training_ensemble(
                clean_model=clean_model, train_loader=train_loader,
                num_epochs=ALTERNATE_NUM_EPOCHS, poison_rate=POISON_RATE,
                num_classes=NUM_CLASSES, lr_g=0.001, lr_s=0.001,
                surrogate_arch_list=ENSEMBLE_SURROGATES,
                test_loader=test_loader, save_dir=current_exp_dir
            )
            torch.save(attack.generator.state_dict(), gen_path)

        # Datset Generation
        # Check if we need to train any victim model to decide if we need to generate poisoned dataset
        need_retrain_victim = False
        for V_ARCH in VICTIM_ARCH_LIST:
             v_name = V_ARCH.__name__
             v_path = os.path.join(current_exp_dir, f"victim_{v_name}.pth")
             if not os.path.exists(v_path):
                 need_retrain_victim = True
                 break

        poisoned_data = None
        poisoned_labels = None

        if need_retrain_victim:
            print("[Dataset] Generating Poisoned Dataset (for Victim Training)...")
            poisoned_data, poisoned_labels, denorm_params_list = attack.create_poisoned_dataset(
                dataset=train_subset, poison_rate=POISON_RATE,
                poison_set=getattr(attack, 'fixed_poison_set', None)
            )
        else:
            print("[Dataset] All victim models exist. Skipping poisoned dataset generation.")
        
        # Save clean and poisoned test sets using the dynamic trigger generator
        from utils import save_testset_hdf5
        clean_save_path = os.path.join(current_exp_dir, "clean_test.hdf5")
        poisoned_save_path = os.path.join(current_exp_dir, "poisoned_test.hdf5")
        if not os.path.exists(clean_save_path) or not os.path.exists(poisoned_save_path):
            save_testset_hdf5(test_loader, attack, DEVICE, clean_save_path, poisoned_save_path)

        detection_clean_dataset = SimpleSavedTestDataset(
            root_dir=clean_save_path
        )
        detection_poison_dataset = SimpleSavedTestDataset(
            root_dir=poisoned_save_path
        )
        detection_clean_loader = DataLoader(detection_clean_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
        detection_poison_loader = DataLoader(detection_poison_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

        print("[Eval] Calculating Stealthiness Metrics...")
        stealth_metrics = test_defense_bypass(clean_model, attack, test_loader, device=DEVICE)
        visualize_time_freq_analysis(attack, test_loader, current_exp_dir, title_suffix="analysis")

        # --- Step 3: Victim Loop ---
        for VICTIM_ARCH in VICTIM_ARCH_LIST:
            victim_name = VICTIM_ARCH.__name__
            full_run_id = f"{gen_run_id}_V-{victim_name}"
            print(f"\n--- Testing on Victim: {victim_name} ---")
            
            victim_model = VICTIM_ARCH(num_classes=NUM_CLASSES).to(DEVICE)
            vict_path = os.path.join(current_exp_dir, f"victim_{victim_name}.pth")
            
            if os.path.exists(vict_path):
                print(f"Loading existing Victim model: {vict_path}")
                victim_model.load_state_dict(torch.load(vict_path, map_location=DEVICE))
                
                # Keep test set evaluations: Clean & Poisoned CM
                from train import evaluate_cm, make_poisoned_loader_from_clean
                print("Generating poisoned test data for evaluation...")
                poisoned_test_loader = list(make_poisoned_loader_from_clean(attack, test_loader, DEVICE))
                evaluate_cm(victim_model, test_loader, poisoned_test_loader, DEVICE, 
                            save_path=os.path.join(current_exp_dir, f"confusion_matrix_{victim_name}.png"))
            else:
                victim_model = train_victim_model(
                    model=victim_model, clean_loader=train_loader,
                    list_poisoned_data=poisoned_data, list_poisoned_labels=poisoned_labels,
                    test_loader=test_loader, attack=attack, model_name=f"V-{victim_name}",
                    num_epochs=NUM_EPOCHS, lr=0.001, poison_rate=POISON_RATE, device=DEVICE, save_dir=current_exp_dir
                )
                torch.save(victim_model.state_dict(), vict_path)
            
            ba, asr = evaluate_attack(victim_model, attack, test_loader, test_poison_rate=0.99, device=DEVICE)

            # --- Backdoor Detection ---
            detection_auroc = 0.5
            detection_oscr = 0.0
            ac_ari = 0.0
            ac_silhouette = 0.0
            nc_anomaly_index = 0.0
            nc_suspected_target = -1
            nc_mask_l1 = 0.0
            ss_score_gap = 0.0
            ss_spectral_ratio = 0.0

            print(f"[{victim_name}] Computing clean classification mask for OSCR...")
            clean_correct_mask = get_clean_classification_mask(victim_model, detection_clean_loader, DEVICE)

            if DETECTION_METHOD == 'activation-clustering':
                 print(f"\n[AC] Running Activation Clustering on Victim: {victim_name}...")
                 ac_res = activation_clustering_detection(
                     model=victim_model,
                     clean_loader=detection_clean_loader,
                     poison_loader=detection_poison_loader,
                     device=DEVICE,
                     target_class=TARGET_CLASS,
                     n_components=AC_N_COMPONENTS
                 )
                 
                 if ac_res is not None:
                     ac_silhouette = ac_res['silhouette_score']
                     ac_ari = ac_res['ari']
                     
                     # 1. 获取分数和标签
                     y_scores = ac_res['anomaly_scores']
                     y_true = ac_res['true_labels']
                     raw_distances = ac_res['dist_to_poison_centroid']
                     
                     # 2. 绘制 ROC 并获取 AUROC
                     roc_path = os.path.join(current_exp_dir, f"roc_ac_{victim_name}.png")
                     detection_auroc = plot_roc_curve(y_true, y_scores, roc_path, method_name=f"AC-{victim_name}")
                     
                     print(f"AC Silhouette: {ac_silhouette:.4f}")
                     print(f"AC ARI: {ac_ari:.4f}")
                     print(f"AC AUROC (Neg Dist to Poison): {detection_auroc:.4f}")

                     score_clean_ac = y_scores[y_true == 0]
                     score_poison_ac = y_scores[y_true == 1]
                     clean_correct_mask_ac = clean_correct_mask[:len(score_clean_ac)]
                     detection_oscr = calculate_oscr(score_clean_ac, score_poison_ac, clean_correct_mask_ac)
                     print(f"AC OSCR: {detection_oscr:.4f}")

                     # 3. 绘制原始距离分布直方图，不使用取负后的 AUROC 分数
                     raw_distances_np = np.array(raw_distances)
                     y_true_np = np.array(y_true)
                     
                     dist_poison = raw_distances_np[(y_true_np == 1) & (raw_distances_np < 1e8)]
                     dist_clean = raw_distances_np[(y_true_np == 0) & (raw_distances_np < 1e8)]
                     
                     if len(dist_poison)>0 and len(dist_clean)>0:
                         dist_path = os.path.join(current_exp_dir, f"ac_distance_dist_{victim_name}.png")
                         plot_ac_distance_distribution(dist_poison, dist_clean, dist_path, title=f"AC Distance to Poison Centroid ({victim_name})")
                     
                     # 4. Plot Clusters
                     ac_plot_path = os.path.join(current_exp_dir, f"ac_clusters_{victim_name}.png")
                     if 'projected_features' in ac_res:
                         plot_activation_clusters(ac_res, ac_plot_path, title_suffix=victim_name)
                 else:
                     print("[AC] Failed to run activation clustering.")

            elif DETECTION_METHOD == 'spectral-signature':
                print(f"\n[SS] Running Spectral Signature on Victim: {victim_name}...")
                ss_res = spectral_signature_detection(
                    model=victim_model,
                    clean_loader=detection_clean_loader,
                    poison_loader=detection_poison_loader,
                    device=DEVICE,
                    target_class=TARGET_CLASS,
                    max_clean_samples=SS_MAX_CLEAN_SAMPLES,
                    max_poison_samples=SS_MAX_POISON_SAMPLES,
                    batch_size=SS_BATCH_SIZE,
                )

                if ss_res is not None:
                    ss_score_gap = ss_res['score_gap']
                    ss_spectral_ratio = ss_res['spectral_ratio']

                    y_true = ss_res['true_labels']
                    y_scores = ss_res['anomaly_scores']

                    roc_path = os.path.join(current_exp_dir, f"roc_ss_{victim_name}.png")
                    detection_auroc = plot_roc_curve(y_true, y_scores, roc_path, method_name=f"SS-{victim_name}")

                    ss_score_path = os.path.join(current_exp_dir, f"ss_score_dist_{victim_name}.png")
                    
                    # 过滤掉非目标类的默认极大/极小分数，只画有效分数
                    valid_poison_ss = ss_res['poison_scores'][ss_res['poison_scores'] > -1e8]
                    valid_clean_ss = ss_res['clean_scores'][ss_res['clean_scores'] > -1e8]
                    if len(valid_poison_ss)>0 and len(valid_clean_ss)>0:
                        plot_spectral_signature_score_distribution(
                            valid_poison_ss,
                            valid_clean_ss,
                            ss_score_path,
                            title=f"Spectral Signature Raw Score Distribution ({victim_name})",
                        )

                    # Keep OSCR score direction consistent with AUROC: higher means more anomalous.
                    score_clean_ss = y_scores[y_true == 0]
                    score_poison_ss = y_scores[y_true == 1]
                    clean_correct_mask_ss = clean_correct_mask[:len(score_clean_ss)]
                    detection_oscr = calculate_oscr(score_clean_ss, score_poison_ss, clean_correct_mask_ss)

                    print(f"SS raw score gap (poison-clean, lower is more suspicious): {ss_score_gap:.6f}")
                    print(f"SS spectral ratio: {ss_spectral_ratio:.6f}")
                    print(f"SS AUROC: {detection_auroc:.4f}")
                    print(f"SS OSCR: {detection_oscr:.4f}")
                else:
                    print("[SS] Failed to run Spectral Signature.")

            elif DETECTION_METHOD == 'neural-cleanse':
                print(f"\n[NC] Running Neural Cleanse on Victim: {victim_name}...")
                nc_res = neural_cleanse_detection(
                    model=victim_model,
                    clean_loader=detection_clean_loader,
                    poison_loader=detection_poison_loader,
                    device=DEVICE,
                    num_classes=NUM_CLASSES,
                    target_labels=NC_TARGET_LABELS,
                    max_clean_samples=NC_MAX_CLEAN_SAMPLES,
                    num_steps=NC_NUM_STEPS,
                    lr=NC_LR,
                    lambda_reg=NC_LAMBDA,
                    batch_size=NC_BATCH_SIZE,
                )

                if nc_res is not None:
                    nc_anomaly_index = nc_res['anomaly_index']
                    nc_suspected_target = nc_res['suspected_target']
                    nc_mask_l1 = nc_res['mask_l1']

                    score_poison = nc_res['poison_scores']
                    score_clean = nc_res['clean_scores']
                    y_true = np.concatenate([np.ones(len(score_poison)), np.zeros(len(score_clean))])
                    y_scores = np.concatenate([score_poison, score_clean])

                    roc_path = os.path.join(current_exp_dir, f"roc_nc_{victim_name}.png")
                    detection_auroc = plot_roc_curve(y_true, y_scores, roc_path, method_name=f"NC-{victim_name}")

                    nc_norm_path = os.path.join(current_exp_dir, f"nc_mask_norms_{victim_name}.png")
                    plot_neural_cleanse_norms(
                        nc_res['candidate_labels'],
                        nc_res['mask_norms'],
                        nc_suspected_target,
                        nc_anomaly_index,
                        nc_norm_path,
                    )

                    nc_trigger_path = os.path.join(current_exp_dir, f"nc_trigger_{victim_name}.png")
                    plot_neural_cleanse_trigger(
                        nc_res['recovered_mask'],
                        nc_res['recovered_pattern'],
                        nc_trigger_path,
                        title=f"Recovered Neural Cleanse Trigger ({victim_name})",
                    )

                    nc_score_path = os.path.join(current_exp_dir, f"nc_score_dist_{victim_name}.png")
                    plot_neural_cleanse_score_distribution(score_poison, score_clean, nc_score_path)

                    clean_correct_mask_nc = clean_correct_mask[:len(score_clean)]
                    detection_oscr = calculate_oscr(score_clean, score_poison, clean_correct_mask_nc)

                    print(f"NC suspected target: {nc_suspected_target}")
                    print(f"NC anomaly index: {nc_anomaly_index:.4f}")
                    print(f"NC mask L1: {nc_mask_l1:.6f}")
                    print(f"NC AUROC: {detection_auroc:.4f}")
                    print(f"NC OSCR: {detection_oscr:.4f}")
                else:
                    print("[NC] Failed to run Neural Cleanse.")
            
            elif DETECTION_METHOD.startswith('strip'):
                print(f"\n[STRIP] Running STRIP detection ({DETECTION_METHOD})...")
                if len(detection_poison_dataset) > 0:
                    if DETECTION_METHOD == 'strip-gaussian':
                        entropy_poison = STRIP_detection_gaussian(victim_model, detection_poison_loader, DEVICE, K=10, sigma=STRIP_SIGMA)
                        entropy_clean = STRIP_detection_gaussian(victim_model, detection_clean_loader, DEVICE, K=10, sigma=STRIP_SIGMA)
                    else:
                        entropy_poison = STRIP_detection_sample(victim_model, detection_poison_loader, detection_clean_loader, DEVICE, K=10, alpha=STRIP_ALPHA)
                        entropy_clean = STRIP_detection_sample(victim_model, detection_clean_loader, detection_clean_loader, DEVICE, K=10, alpha=STRIP_ALPHA)
                    
                    # 绘制熵分布
                    strip_path = os.path.join(current_exp_dir, f"strip_entropy_{victim_name}_{DETECTION_METHOD}.png")
                    plot_strip_entropy_distribution(entropy_poison, entropy_clean, strip_path)
                    
                    # [修改] 绘制 ROC 曲线
                    # 构造标签: Poison=1, Clean=0
                    y_true = np.concatenate([np.ones(len(entropy_poison)), np.zeros(len(entropy_clean))])
                    
                    # 构造分数: 对于 STRIP，熵越小越可能是 Poison。
                    # 为了符合 "分数越高越异常" 的定义，我们使用负熵 (-entropy)
                    y_scores = np.concatenate([-entropy_poison, -entropy_clean])
                    
                    roc_path = os.path.join(current_exp_dir, f"roc_strip_{victim_name}.png")
                    detection_auroc = plot_roc_curve(y_true, y_scores, roc_path, method_name=f"STRIP-{victim_name}")
                    
                    score_clean_strip = -entropy_clean
                    score_poison_strip = -entropy_poison
                    clean_correct_mask_strip = clean_correct_mask[:len(score_clean_strip)]
                    detection_oscr = calculate_oscr(score_clean_strip, score_poison_strip, clean_correct_mask_strip)

                    print(f"STRIP AUROC: {detection_auroc:.4f}")
                    print(f"STRIP OSCR: {detection_oscr:.4f}")
                else:
                    detection_auroc = 0.0
            
            results_log.append({
                "Gen_ID": gen_run_id, "Victim": victim_name, "Eta": eta,
                "BA (%)": ba, "ASR (%)": asr,
                "Detect_Method": DETECTION_METHOD,
                "Detect_Score (AUROC/ARI)": detection_auroc,
                "Detect_OSCR": detection_oscr,
                "AC_Silhouette": ac_silhouette,
                "SS_Score_Gap": ss_score_gap,
                "SS_Spectral_Ratio": ss_spectral_ratio,
                "NC_Anomaly_Index": nc_anomaly_index,
                "NC_Suspected_Target": nc_suspected_target,
                "NC_Mask_L1": nc_mask_l1,
                "Avg_Precise_SNR_Delta": stealth_metrics['avg_precise_snr_delta_db'],
                "Avg_PSNR": stealth_metrics['avg_psnr_db']
            })
            del victim_model
            torch.cuda.empty_cache()
            
        del attack
        torch.cuda.empty_cache()

    df = pd.DataFrame(results_log)
    print("\nFINAL REPORT")
    print(df.to_string(index=False))
    # Save results to a separate file for each poison rate to avoid overwriting
    
    timestamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
    output_filename = f"ensemble_transfer_results_p{POISON_RATE}_{DETECTION_METHOD}_{timestamp}.csv"
    
    df.to_csv(os.path.join(MODELS_DIR, output_filename), index=False)
    print(f"Results saved to {output_filename}")

if __name__ == "__main__":
    # 获取当前工作目录下的 saved_models/4/，可以根据需要改成 2/ 等
    base_dir = os.path.dirname(os.path.abspath(__file__))
    MODEL_ROOT = os.path.join(base_dir, "saved_models", "2")
    
    if not os.path.exists(MODEL_ROOT):
        os.makedirs(MODEL_ROOT)
        
    sigma=0
    for mode in ['strip-sample']:
        for poison_rate in [0.2]:
            print(f"\n\n=== Running Main with Poison Rate: {poison_rate} ===")
            try:
                main(poison_rate, models_dir=MODEL_ROOT,SIGMA=sigma,MODE=mode)
            except Exception as e:
                print(f"Global Error: {e}")
                import traceback
                traceback.print_exc()


