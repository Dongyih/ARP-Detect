import numpy as np
import matplotlib.pyplot as plt
import os
import torch
import torch.nn.functional as F
from scipy import signal as scipy_signal
import scipy.io
from sklearn.decomposition import FastICA, PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score, roc_curve, auc

CONST_RAW_NOISE_FLOOR = 1.02265871e+04

def generate_run_id(surr_name, vict_name, eta, l2, ld, cut):
    """生成简化的唯一实验标识符"""
    s_short = surr_name.replace("ResNet", "Res").replace("_1D", "").replace("MobileNetV2", "MobV2")
    v_short = vict_name.replace("ResNet", "Res").replace("_1D", "").replace("MobileNetV2", "MobV2")
    param_str = f"e{eta}_l2-{l2}_ld{ld}_cut{cut}"
    return f"S-{s_short}_V-{v_short}_{param_str}"

def _compute_snr_like(signal_data: np.ndarray, thr_ratio: float = 0.3) -> float:
    sig = np.asarray(signal_data)
    if sig.ndim == 1:
        mag = np.abs(sig)
    else:
        mag = np.linalg.norm(sig, axis=0)

    max_mag = float(np.max(np.abs(mag)))
    if max_mag <= 1e-12: return float("inf")

    thr = thr_ratio * max_mag
    pulse_mask = mag >= thr
    bg_mask = ~pulse_mask

    if not np.any(pulse_mask) or not np.any(bg_mask):
        return float("inf")

    p_pulse_total = float(np.mean(mag[pulse_mask] ** 2))
    p_bg = float(np.mean(mag[bg_mask] ** 2))

    if p_bg <= 1e-12: return 100.0

    p_signal_pure = max(p_pulse_total - p_bg, 1e-12)
    return float(10.0 * np.log10(p_signal_pure / p_bg))

def _compute_precise_snr(signal_data: np.ndarray,
                         trigger_data: np.ndarray = None,
                         noise_floor: float = CONST_RAW_NOISE_FLOOR) -> float:
    sig = np.asarray(signal_data, dtype=float)
    p_received = float(np.mean(sig ** 2))
    p_signal_effective = max(p_received - noise_floor, 1e-12)

    if trigger_data is None:
        denominator = noise_floor
    else:
        trig = np.asarray(trigger_data, dtype=float)
        p_trigger = float(np.mean(trig ** 2))
        denominator = noise_floor + p_trigger

    if denominator <= 1e-12:
        return 100.0

    snr_val = 10.0 * np.log10(p_signal_effective / denominator)
    return float(snr_val)

def plot_comparison(original, injected, trigger, metrics, info, save_path):
    fig, axes = plt.subplots(2, 1, figsize=(10, 10), sharex=True)
    time_axis = np.arange(original.shape[1])
    channel_names = ["Real (I)", "Imag (Q)"]

    for ch in range(original.shape[0]):
        ax = axes[ch]
        ax.plot(time_axis, original[ch], label="Original", color="royalblue", alpha=0.6)
        ax.plot(time_axis, injected[ch], label="Injected", color="orange", alpha=0.6, linestyle='--')
        ax.plot(time_axis, trigger[ch], label="Trigger Only", color="red", alpha=0.8, linewidth=1)
        ax.set_title(f"Channel {channel_names[ch]}")
        ax.legend(loc='upper right')
        ax.set_xlim(0, min(300, original.shape[1]))

    title_str = (f"Trigger: {info.get('type')} | PSNR: {metrics['psnr_db']:.2f}dB\n"
                 f"NMSE: {metrics['nmse']:.4f} | SNR Delta: {metrics['snr_delta_db']:.2f}dB")
    plt.suptitle(title_str, fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close(fig)
    print(f"[Plot] 抽样对比图已保存: {save_path}")

def visualize_time_freq_analysis(attack, dataloader, save_dir, title_suffix=""):
    try:
        batch = next(iter(dataloader))
    except StopIteration:
        return
    
    if isinstance(batch, (list, tuple)):
        x, y = batch[0], batch[1]
    else:
        x, y = batch, None

    idx = torch.randint(0, len(x), (1,)).item()
    x_sample = x[idx:idx + 1].to(attack.device)

    with torch.no_grad():
        poisoned_x, _ = attack.generate_trigger(x_sample)

    clean_np = x_sample.squeeze().cpu().numpy()
    poison_np = poisoned_x.squeeze().cpu().numpy()

    z_clean = clean_np[0] + 1j * clean_np[1]
    z_poison = poison_np[0] + 1j * poison_np[1]

    fs = 500000.0  # 采样率设置为 500000

    # 统一尺寸和边距：确保所有图都有一模一样的大小和绘图边框
    plot_figsize = (10, 9)
    plot_margins = dict(left=0.12, right=0.82, bottom=0.12, top=0.92, hspace=0.35)

    # ================= 1. Time Domain Analysis =================
    t_axis = np.arange(clean_np.shape[1]) / fs  # 转换为时间(s)
    
    fig_time, axes_time = plt.subplots(2, 1, figsize=plot_figsize)
    fig_time.subplots_adjust(**plot_margins)
    
    axes_time[0].plot(t_axis, poison_np[0], label='I', alpha=0.8, color='orange')
    axes_time[0].plot(t_axis, poison_np[1], label='Q', alpha=0.8, color='purple', linestyle='--')
    axes_time[0].set_title("Poisoned Signal", fontsize=16)
    axes_time[0].set_ylabel("Amplitude", fontsize=14)
    axes_time[0].tick_params(labelsize=12)
    axes_time[0].legend(loc='upper right', fontsize=12)
    axes_time[0].grid(True, linestyle=":", alpha=0.6)

    axes_time[1].plot(t_axis, clean_np[0], label='I', alpha=0.8, color='blue')
    axes_time[1].plot(t_axis, clean_np[1], label='Q', alpha=0.8, color='green', linestyle='--')
    axes_time[1].set_title("Clean Signal", fontsize=16)
    axes_time[1].set_xlabel("Time [s]", fontsize=14)
    axes_time[1].set_ylabel("Amplitude", fontsize=14)
    axes_time[1].tick_params(labelsize=12)
    axes_time[1].legend(loc='upper right', fontsize=12)
    axes_time[1].grid(True, linestyle=":", alpha=0.6)

    # 统一 Y 轴尺度
    y_min_time = min(axes_time[0].get_ylim()[0], axes_time[1].get_ylim()[0])
    y_max_time = max(axes_time[0].get_ylim()[1], axes_time[1].get_ylim()[1])
    axes_time[0].set_ylim(y_min_time, y_max_time)
    axes_time[1].set_ylim(y_min_time, y_max_time)
    
    fig_time.savefig(os.path.join(save_dir, f"time_domain_{title_suffix}.png"), dpi=600)
    plt.close(fig_time)

    # ================= 2. Frequency Spectrum Analysis =================
    def calc_fft_mag(complex_sig):
        fft_res = np.fft.fft(complex_sig)
        return np.abs(np.fft.fftshift(fft_res))

    spec_clean = calc_fft_mag(z_clean)
    spec_poison = calc_fft_mag(z_poison)
    
    # 真实频率轴
    f_axis = np.fft.fftshift(np.fft.fftfreq(len(spec_clean), d=1/fs))

    fig_freq, axes_freq = plt.subplots(2, 1, figsize=plot_figsize)
    fig_freq.subplots_adjust(**plot_margins)
    
    axes_freq[0].semilogy(f_axis, spec_poison, color='orange')
    axes_freq[0].set_title("Poisoned Spectrum", fontsize=16)
    axes_freq[0].set_ylabel("Magnitude (Log)", fontsize=14)
    axes_freq[0].tick_params(labelsize=12)
    axes_freq[0].grid(True, linestyle=":", alpha=0.6)

    axes_freq[1].semilogy(f_axis, spec_clean, color='blue')
    axes_freq[1].set_title("Clean Spectrum", fontsize=16)
    axes_freq[1].set_xlabel("Frequency [Hz]", fontsize=14)
    axes_freq[1].set_ylabel("Magnitude (Log)", fontsize=14)
    axes_freq[1].tick_params(labelsize=12)
    axes_freq[1].grid(True, linestyle=":", alpha=0.6)

    # 统一 Y 轴尺度
    y_min_freq = min(axes_freq[0].get_ylim()[0], axes_freq[1].get_ylim()[0])
    y_max_freq = max(axes_freq[0].get_ylim()[1], axes_freq[1].get_ylim()[1])
    axes_freq[0].set_ylim(y_min_freq, y_max_freq)
    axes_freq[1].set_ylim(y_min_freq, y_max_freq)
    
    fig_freq.savefig(os.path.join(save_dir, f"freq_spec_{title_suffix}.png"), dpi=600)
    plt.close(fig_freq)

    # ================= 3. STFT Spectrogram =================
    def _compute_stft_normalized(x, fs=fs, nperseg=256, noverlap=240):
        if len(x) < nperseg:
            nperseg = len(x)
        if noverlap is None or noverlap >= nperseg:
            noverlap = nperseg // 2

        is_complex = np.iscomplexobj(x)
        f, t, Zxx = scipy_signal.stft(x, fs=fs, nperseg=nperseg, noverlap=noverlap, return_onesided=not is_complex)

        if is_complex:
            f = np.fft.fftshift(f)
            Zxx = np.fft.fftshift(Zxx, axes=0)

        mag = np.abs(Zxx) + 1e-12
        mag_db = 20 * np.log10(mag)
        mag_norm = (mag_db - np.min(mag_db)) / (np.max(mag_db) - np.min(mag_db) + 1e-12)
        return f, t, mag_norm

    fp, tp, stft_p_norm = _compute_stft_normalized(z_poison, fs=fs)
    fc, tc, stft_c_norm = _compute_stft_normalized(z_clean, fs=fs)

    fig_stft, axes_stft = plt.subplots(2, 1, figsize=plot_figsize)
    fig_stft.subplots_adjust(**plot_margins)
    
    pc1 = axes_stft[0].pcolormesh(tp, fp, stft_p_norm, shading="gouraud", cmap="viridis")
    axes_stft[0].set_title("Poisoned STFT Spectrogram", fontsize=16)
    axes_stft[0].set_ylabel("Frequency [Hz]", fontsize=14)
    axes_stft[0].tick_params(labelsize=12)
    axes_stft[0].grid(True, linestyle=":", alpha=0.6)
    
    pc2 = axes_stft[1].pcolormesh(tc, fc, stft_c_norm, shading="gouraud", cmap="viridis")
    axes_stft[1].set_title("Clean STFT Spectrogram", fontsize=16)
    axes_stft[1].set_xlabel("Time [s]", fontsize=14)
    axes_stft[1].set_ylabel("Frequency [Hz]", fontsize=14)
    axes_stft[1].tick_params(labelsize=12)
    axes_stft[1].grid(True, linestyle=":", alpha=0.6)
    
    # 为了不挤压主图的宽度（确保三张图对齐），我们在外侧单独添加 Colorbar
    fig_stft.canvas.draw()
    pos0 = axes_stft[0].get_position()
    cax1 = fig_stft.add_axes([pos0.x1 + 0.02, pos0.y0, 0.02, pos0.height])
    cb1 = fig_stft.colorbar(pc1, cax=cax1)
    cb1.set_label("Normalized Magnitude [0, 1]", fontsize=12)
    cb1.ax.tick_params(labelsize=10)

    pos1 = axes_stft[1].get_position()
    cax2 = fig_stft.add_axes([pos1.x1 + 0.02, pos1.y0, 0.02, pos1.height])
    cb2 = fig_stft.colorbar(pc2, cax=cax2)
    cb2.set_label("Normalized Magnitude [0, 1]", fontsize=12)
    cb2.ax.tick_params(labelsize=10)

    fig_stft.savefig(os.path.join(save_dir, f"stft_spec_{title_suffix}.png"), dpi=600)
    plt.close(fig_stft)

class DCTProcessor1D:
    """简化的1D DCT处理器，使用FFT实现近似DCT"""
    def __init__(self, signal_length=1024, device='cuda', cutoff_ratio=0.65):
        self.signal_length = signal_length
        self.device = device
        self.cutoff_ratio = float(cutoff_ratio)
    
    def low_pass_filter(self, x, cutoff_ratio=None):
        batch_size, channels, length = x.shape
        x_fft = torch.fft.rfft(x, dim=-1)
        
        n_freq = x_fft.shape[-1]
        ratio = self.cutoff_ratio if cutoff_ratio is None else float(cutoff_ratio)
        ratio = max(0.01, min(0.99, ratio))
        cutoff_idx = int(n_freq * ratio)
        
        mask = torch.ones_like(x_fft)
        mask[:, :, cutoff_idx:] = 0
        
        filtered_fft = x_fft * mask
        filtered_signal = torch.fft.irfft(filtered_fft, n=length, dim=-1)
        
        return filtered_signal

import h5py

def save_testset_hdf5(clean_loader, attack, device, clean_save_path, poisoned_save_path):
    print(f"Saving Clean and Poisoned Test Sets...")
    
    clean_data_list = []
    poisoned_data_list = []
    labels_list = []
    denorm_list = []
    
    for batch in clean_loader:
        # Extract data
        if len(batch) >= 4:
            x, y, _, scales = batch[0], batch[1], batch[2], batch[3]
        else:
            x, y = batch[0], batch[1]
            scales = torch.ones(len(x), 3)
            scales[:, 0] = 1.0 # rms
            scales[:, 1:] = 0.0 # means
            
        x = x.to(device)
        with torch.no_grad():
            poisoned_x, _ = attack.generate_trigger(x)
            
        clean_data_list.append(x.cpu())
        poisoned_data_list.append(poisoned_x.cpu())
        labels_list.append(y.cpu())
        denorm_list.append(scales.cpu())
        
    clean_data_all = torch.cat(clean_data_list, dim=0).numpy()
    poisoned_data_all = torch.cat(poisoned_data_list, dim=0).numpy()
    labels_all = torch.cat(labels_list, dim=0).numpy()
    denorm_all = torch.cat(denorm_list, dim=0).numpy()
    
    N = len(labels_all)
    signal_length = clean_data_all.shape[-1]
    
    def _save_to_h5(data_array, path):
        with h5py.File(path, 'w') as f:
            dset_data = f.create_dataset('data', shape=(N, 2, signal_length), dtype=np.float32)
            dset_label = f.create_dataset('label', shape=(N,), dtype=np.int64)
            for i in range(N):
                rms, re_mean, im_mean = denorm_all[i][:3]
                re = data_array[i, 0] * rms + re_mean
                im = data_array[i, 1] * rms + im_mean
                dset_data[i] = np.stack([re, im], axis=0)
                dset_label[i] = labels_all[i]
        print(f"Saved {N} samples to {path}")
        
    _save_to_h5(clean_data_all, clean_save_path)
    _save_to_h5(poisoned_data_all, poisoned_save_path)

# ==================== STRIP Detection Functions ====================
def plot_strip_comparison(original: np.ndarray, perturbation: np.ndarray, perturbed: np.ndarray, save_path: str, title: str, perturbation_label: str):
    """
    绘制STRIP叠加样本对比图
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    original = np.asarray(original, dtype=np.float32).reshape(-1)
    perturbation = np.asarray(perturbation, dtype=np.float32).reshape(-1)
    perturbed = np.asarray(perturbed, dtype=np.float32).reshape(-1)
    
    L = min(len(original), len(perturbation), len(perturbed))
    if L <= 0: return
    original = original[:L]
    perturbation = perturbation[:L]
    perturbed = perturbed[:L]
    t = np.arange(L)
    
    fig, axes = plt.subplots(3, 1, figsize=(10, 10), sharex=True)
    fig.suptitle(title, fontsize=16, fontweight='bold')
    
    axes[0].plot(t, perturbation, color="C1", linewidth=1.0, label=perturbation_label)
    axes[0].set_ylabel("Amplitude")
    axes[0].set_title(f"STRIP Perturbation ({perturbation_label})")
    axes[0].legend(loc="upper right")
    
    axes[1].plot(t, original, color="C0", linewidth=1.0, label="original")
    axes[1].set_ylabel("Amplitude")
    axes[1].set_title("Original Input")
    axes[1].legend(loc="upper right")
    
    axes[2].plot(t, original, color="C0", linewidth=1.0, label="original", alpha=0.5)
    axes[2].plot(t, perturbed, color="C3", linewidth=1.0, label="superimposed")
    axes[2].fill_between(t, original, perturbed, color="C1", alpha=0.25, label="added component")
    axes[2].set_xlabel("Sample")
    axes[2].set_ylabel("Amplitude")
    axes[2].set_title("Resulting Input for STRIP")
    axes[2].legend(loc="upper right")
    
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    plt.savefig(save_path, dpi=200)
    plt.close()


def plot_strip_entropy_distribution(entropy_poison, entropy_clean, save_path, title="STRIP Entropy Distribution"):
    """
    绘制STRIP熵分布直方图
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.figure(figsize=(10, 10))
    bins = np.arange(0, 3.2, 0.03) 
    
    plt.hist(entropy_clean, bins=bins, alpha=0.6, color='#1f77b4', edgecolor=None, label='Clean Samples', density=False, log=False, histtype='stepfilled')
    plt.hist(entropy_poison, bins=bins, alpha=0.6, color='#d62728', edgecolor=None, label='Poisoned Samples', density=False, log=False, histtype='stepfilled')
    plt.hist(entropy_clean, bins=bins, density=False, log=False, histtype='step', color='#1f77b4', linewidth=1.0)
    plt.hist(entropy_poison, bins=bins, density=False, log=False, histtype='step', color='#d62728', linewidth=1.0)
    
    x_ticks = np.arange(0, 3.3, 0.1)
    plt.xticks(x_ticks, rotation=45, fontsize=10)
    plt.minorticks_on()
    plt.grid(which='major', linestyle='-', linewidth='0.5', color='gray', alpha=0.5)
    plt.grid(which='minor', linestyle=':', linewidth='0.3', color='gray', alpha=0.3)
    
    plt.xlabel('Shannon Entropy', fontsize=12)
    plt.ylabel('Number of Samples (Count)', fontsize=12) 
    plt.title(title, fontsize=16, fontweight='bold')
    plt.legend(fontsize=12, loc='upper right')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300) 
    plt.close()


def STRIP_detection_sample(model, test_loader, clean_loader, device, K=10, alpha=1.0):
    """
    STRIP 检测 (Sample Superposition Mode)
    
    Args:
        model: 待检测模型
        test_loader: 待检测的数据集 Loader (可以是 Poisoned 或 Clean)
        clean_loader: 提供背景噪声的 Clean Set Loader (仅作为叠加源)
        device: 设备
        K: 叠加次数
        alpha: 叠加系数 (input + alpha * specific_clean_sample)
        
    Returns:
        entropy_val: 计算出的熵值列表 (numpy array)
    """
    model.eval()
    
    # 1. 预加载所有干净测试样本到内存池
    clean_pool = []
    print("[STRIP-Sample] Preloading clean TEST samples into pool for superposition...")
    
    with torch.no_grad():
        for batch in clean_loader:
            # 兼容不同 returns 长度的 loader
            if isinstance(batch, (list, tuple)):
                x = batch[0]
            else:
                x = batch
                
            if isinstance(x, torch.Tensor):
                clean_pool.append(x.cpu())
            else:
                clean_pool.append(torch.from_numpy(x).cpu())
    
    if len(clean_pool) == 0:
        raise ValueError("Clean loader provided for STRIP is empty!")
        
    # 拼接成一个大 Tensor池
    all_clean_x = torch.cat(clean_pool, dim=0)
    n_clean = len(all_clean_x)
    print(f"[STRIP-Sample] Pool size: {n_clean} samples (Source: Clean Test Set).")

    # 2. 熵计算核心函数
    def calculate_entropy(target_loader, desc="Calculating"):
        entropy_list = []
        with torch.no_grad():
            # 遍历待测数据
            for i, batch in enumerate(target_loader):
                if isinstance(batch, (list, tuple)):
                    x_batch = batch[0]
                else:
                    x_batch = batch
                
                x_batch = x_batch.to(device)
                
                # [关键修复] 确保 x_batch 是 [B, 1, L] 或 [B, C, L]
                # 假设输入可能是 [B, L]，这时需要 unsqueeze
                if x_batch.dim() == 2:
                    x_batch = x_batch.unsqueeze(1)
                
                batch_size = x_batch.size(0)
                
                preds_run = []
                for k in range(K):
                    # 随机从测试集池中抽取 batch_size 个样本作为背景噪声
                    idx = torch.randint(0, n_clean, (batch_size,))
                    
                    # 取出叠加源并放到 GPU
                    x_superpose = all_clean_x[idx].to(device)
                    
                    # [关键修复] 确保 x_superpose 维度匹配
                    if x_superpose.dim() == 2:
                        x_superpose = x_superpose.unsqueeze(1)
                    
                    # 叠加操作
                    # 注意: 这里一定要保证 x_superpose 和 x_batch 维度一致
                    if x_superpose.shape[1] != x_batch.shape[1]:
                         # 如果通道数不一致，尝试匹配
                         if x_superpose.shape[1] == 1:
                             x_superpose = x_superpose.repeat(1, x_batch.shape[1], 1)
                    
                    x_perturbed = 0.5 * x_batch + alpha * x_superpose
                    
                    # Logits 提取
                    outputs = model(x_perturbed)
                    
                    logits = None
                    if isinstance(outputs, (tuple, list)):
                        if outputs[0] is not None:
                            logits = outputs[0]
                        elif len(outputs) > 1 and outputs[1] is not None:
                            logits = outputs[1]
                        else:
                            for o in outputs:
                                if isinstance(o, torch.Tensor):
                                    logits = o
                                    break
                    else:
                        logits = outputs

                    if logits is None:
                        raise ValueError(f"Model extracted logits is None! Output structure: {type(outputs)}")

                    preds = F.softmax(logits, dim=1)
                    preds_run.append(preds) # [B, C]
                
                # 平均预测分布 (蒙特卡洛积分)
                preds_stack = torch.stack(preds_run, dim=0) # [K, B, C]
                mean_preds = torch.mean(preds_stack, dim=0) # [B, C]
                
                # 计算香农熵: H = -sum(p * log(p))
                epsilon = 1e-8
                entropy = -torch.sum(mean_preds * torch.log(mean_preds + epsilon), dim=1)
                entropy_list.extend(entropy.cpu().tolist())
                
        return np.array(entropy_list)

    print(f"[STRIP-Sample] Calculating entropy... (K={K}, Alpha={alpha})")
    entropy_val = calculate_entropy(test_loader, desc="Target")
    
    return entropy_val

# ==================== Activation Clustering Detection ====================

def activation_clustering_detection(model, clean_loader, poison_loader, device, target_class=0, n_components=2):
    """
    Activation Clustering (AC) 检测方法。
    提取预测为 target_class 的所有样本（混合 clean & poison），
    通过降维后聚类，将样本量较小的簇视为 Poison Cluster。
    未预测为 target_class 的样本将被置为极低的异常分数。
    """
    clean_features, _, clean_preds = _extract_loader_features_and_preds(model, clean_loader, device)
    poison_features, _, poison_preds = _extract_loader_features_and_preds(model, poison_loader, device)

    if clean_features is None or poison_features is None:
        return None

    # 平衡预测为目标类的样本：取两个集合中预测为 target_class 的较小值，防聚类偏移
    clean_target_idx = np.where(clean_preds == target_class)[0]
    poison_target_idx = np.where(poison_preds == target_class)[0]
    
    min_target_len = min(len(clean_target_idx), len(poison_target_idx))
    
    if min_target_len == 0:
        print("[AC] Warning: clean or poison target-class samples are empty.")
        return None

    # 截断特征，使得含有的 target_class 数量相等 (从后丢弃多余的数据)
    last_clean_valid = clean_target_idx[min_target_len - 1]
    last_poison_valid = poison_target_idx[min_target_len - 1]
    
    clean_features = clean_features[:last_clean_valid + 1]
    clean_preds = clean_preds[:last_clean_valid + 1]
    poison_features = poison_features[:last_poison_valid + 1]
    poison_preds = poison_preds[:last_poison_valid + 1]

    features = np.concatenate([clean_features, poison_features], axis=0)
    preds = np.concatenate([clean_preds, poison_preds], axis=0)
    true_labels = np.concatenate([np.zeros(len(clean_features)), np.ones(len(poison_features))])

    anomaly_scores = np.full(len(features), -1e9, dtype=np.float64)
    raw_distances = np.full(len(features), 1e9, dtype=np.float64)

    target_idx = np.where(preds == target_class)[0]
    
    sil_score = 0.0
    ari_score = 0.0
    projected = None
    cluster_labels_all = np.zeros(len(features))

    if len(target_idx) > n_components:
        target_features = features[target_idx]
        
        # 1. 降维 (ICA or PCA)
        try:
            reducer = FastICA(n_components=n_components, random_state=42, max_iter=200000)
            projected = reducer.fit_transform(target_features)
        except Exception as e:
            print(f"[AC] FastICA failed ({e}), falling back to PCA.")
            reducer = PCA(n_components=n_components, random_state=42)
            projected = reducer.fit_transform(target_features)

        # 2. KMeans Clustering (k=2)
        kmeans = KMeans(n_clusters=2, random_state=42, n_init=10)
        cluster_labels = kmeans.fit_predict(projected)
        cluster_labels_all[target_idx] = cluster_labels
        
        counts = np.bincount(cluster_labels)
        poison_cluster_idx = np.argmin(counts)
        poison_centroid = kmeans.cluster_centers_[poison_cluster_idx]

        dist = np.linalg.norm(projected - poison_centroid, axis=1)
        raw_distances[target_idx] = dist
        anomaly_scores[target_idx] = -dist
        
        # 3. Metrics
        if len(np.unique(cluster_labels)) >= 2:
            sil_score = silhouette_score(projected, cluster_labels)
            
        ari_score = adjusted_rand_score(true_labels[target_idx], cluster_labels)
    else:
        print("[AC] Not enough samples predicted as target class to perform clustering.")

    return {
        'silhouette_score': sil_score,
        'ari': ari_score,
        'projected_features': projected,
        'cluster_labels': cluster_labels_all,
        'true_labels': true_labels,
        'dist_to_poison_centroid': raw_distances,
        'anomaly_scores': anomaly_scores,
        'target_idx': target_idx
    }


def _extract_logits(outputs):
    if isinstance(outputs, (tuple, list)):
        for out in outputs:
            if isinstance(out, torch.Tensor):
                return out
        return None
    return outputs


def _get_last_linear_layer(model):
    for _, module in reversed(list(model.named_modules())):
        if isinstance(module, torch.nn.Linear):
            return module
    return None


def _extract_penultimate_features(model, inputs, device, batch_size=128):
    if inputs is None or inputs.numel() == 0:
        return None

    if inputs.dim() == 2:
        inputs = inputs.unsqueeze(1)

    model.eval()
    target_layer = _get_last_linear_layer(model)
    if target_layer is None:
        print("[Feature] Error: Could not find the last Linear layer for feature extraction.")
        return None

    features_list = []

    def hook_fn(module, layer_input, layer_output):
        features = layer_input[0]
        if features.dim() > 2:
            features = features.view(features.size(0), -1)
        features_list.append(features.detach().cpu())

    handle = target_layer.register_forward_hook(hook_fn)
    try:
        with torch.no_grad():
            for start in range(0, inputs.size(0), batch_size):
                batch = inputs[start:start + batch_size].to(device)
                model(batch)
    finally:
        handle.remove()

    if not features_list:
        return None

    return torch.cat(features_list, dim=0).numpy()


def _collect_inputs_from_loader(data_loader, max_samples=None):
    inputs = []
    labels = []
    total = 0

    for batch in data_loader:
        if isinstance(batch, (list, tuple)):
            x = batch[0]
            y = batch[1] if len(batch) > 1 else None
        else:
            x = batch
            y = None

        if x.dim() == 2:
            x = x.unsqueeze(1)

        inputs.append(x.detach().cpu())
        if y is not None:
            labels.append(y.detach().cpu())

        total += x.size(0)
        if max_samples is not None and total >= max_samples:
            break

    if not inputs:
        return None, None

    all_inputs = torch.cat(inputs, dim=0)
    all_labels = torch.cat(labels, dim=0) if labels else None

    if max_samples is not None and all_inputs.size(0) > max_samples:
        all_inputs = all_inputs[:max_samples]
        if all_labels is not None:
            all_labels = all_labels[:max_samples]

    return all_inputs, all_labels


def _extract_penultimate_features_and_preds(model, inputs, device, batch_size=128):
    if inputs is None or inputs.numel() == 0:
        return None, None

    if inputs.dim() == 2:
        inputs = inputs.unsqueeze(1)

    model.eval()
    target_layer = _get_last_linear_layer(model)
    if target_layer is None:
        print("[Feature] Error: Could not find the last Linear layer for feature extraction.")
        return None, None

    features_list = []
    preds_list = []

    def hook_fn(module, layer_input, layer_output):
        features = layer_input[0]
        if features.dim() > 2:
            features = features.view(features.size(0), -1)
        features_list.append(features.detach().cpu())

    handle = target_layer.register_forward_hook(hook_fn)
    try:
        with torch.no_grad():
            for start in range(0, inputs.size(0), batch_size):
                batch = inputs[start:start + batch_size].to(device)
                outputs = model(batch)
                
                # Get predictions
                if isinstance(outputs, (tuple, list)):
                    logits = outputs[0] if outputs[0] is not None else outputs[1]
                else:
                    logits = outputs
                preds = logits.argmax(dim=1).cpu()
                preds_list.append(preds)
    finally:
        handle.remove()

    if not features_list:
        return None, None

    return torch.cat(features_list, dim=0).numpy(), torch.cat(preds_list, dim=0).numpy()


def _extract_loader_penultimate_features(model, data_loader, device, max_samples=None, batch_size=128):
    inputs, labels = _collect_inputs_from_loader(data_loader, max_samples=max_samples)
    if inputs is None:
        return None, None

    features = _extract_penultimate_features(model, inputs, device=device, batch_size=batch_size)
    if features is None:
        return None, None

    labels_np = labels.numpy() if labels is not None else None
    return features.astype(np.float64, copy=False), labels_np


def _extract_loader_features_and_preds(model, data_loader, device, max_samples=None, batch_size=128):
    inputs, labels = _collect_inputs_from_loader(data_loader, max_samples=max_samples)
    if inputs is None:
        return None, None, None

    features, preds = _extract_penultimate_features_and_preds(model, inputs, device=device, batch_size=batch_size)
    if features is None:
        return None, None, None

    labels_np = labels.numpy() if labels is not None else None
    return features.astype(np.float64, copy=False), labels_np, preds


def spectral_signature_detection(
    model,
    clean_loader,
    poison_loader,
    device,
    target_class=None,
    max_clean_samples=None,
    max_poison_samples=None,
    batch_size=128,
):
    clean_features, _, clean_preds = _extract_loader_features_and_preds(
        model,
        clean_loader,
        device=device,
        max_samples=max_clean_samples,
        batch_size=batch_size,
    )
    poison_features, _, poison_preds = _extract_loader_features_and_preds(
        model,
        poison_loader,
        device=device,
        max_samples=max_poison_samples,
        batch_size=batch_size,
    )

    if clean_features is None or poison_features is None:
        print("[SS] Warning: clean or poison features are empty.")
        return None

    if clean_features.shape[0] == 0 or poison_features.shape[0] == 0:
        print("[SS] Warning: clean or poison feature matrix is empty.")
        return None

    # 平衡预测为目标类的样本：取两个集合中预测为 target_class 的较小值 (如果有指定的话)
    if target_class is not None:
        clean_target_idx = np.where(clean_preds == target_class)[0]
        poison_target_idx = np.where(poison_preds == target_class)[0]
        
        min_target_len = min(len(clean_target_idx), len(poison_target_idx))
        
        if min_target_len > 0:
            last_clean_valid = clean_target_idx[min_target_len - 1]
            last_poison_valid = poison_target_idx[min_target_len - 1]
            
            clean_features = clean_features[:last_clean_valid + 1]
            clean_preds = clean_preds[:last_clean_valid + 1]
            poison_features = poison_features[:last_poison_valid + 1]
            poison_preds = poison_preds[:last_poison_valid + 1]
        else:
            print("[SS] Warning: min target len is 0.")
            return None
    else:
        # 如果没有指定，退回之前的整体平衡
        min_len = min(len(clean_features), len(poison_features))
        clean_features = clean_features[:min_len]
        clean_preds = clean_preds[:min_len]
        poison_features = poison_features[:min_len]
        poison_preds = poison_preds[:min_len]

    features = np.concatenate([clean_features, poison_features], axis=0)
    preds = np.concatenate([clean_preds, poison_preds], axis=0)
    true_labels = np.concatenate([
        np.zeros(clean_features.shape[0], dtype=np.int64),
        np.ones(poison_features.shape[0], dtype=np.int64),
    ])

    anomaly_scores = np.full(len(features), -1e9, dtype=np.float64)
    raw_scores = np.zeros(len(features), dtype=np.float64)
    projection_energy_arr = np.zeros(len(features), dtype=np.float64)

    classes_to_check = np.unique(preds) if target_class is None else [target_class]
    
    spectral_ratio_sum = 0.0
    ratios_count = 0

    for c in classes_to_check:
        idx = np.where(preds == c)[0]
        if len(idx) < 2:
            continue
            
        class_features = features[idx]
        centered = class_features - np.mean(class_features, axis=0, keepdims=True)

        try:
            _, singular_values, vh = np.linalg.svd(centered, full_matrices=False)
            top_singular_vector = vh[0]
            projections = centered @ top_singular_vector
            projection_energy = np.square(projections)
            
            # 分数越大说明在此类的主成分上投影能量越大，越可能是 Poison
            anomaly_scores[idx] = projection_energy
            raw_scores[idx] = -projection_energy # 兼容旧接口，这里约定 raw 分数小代表怀疑
            projection_energy_arr[idx] = projection_energy

            if singular_values.shape[0] > 1:
                spectral_ratio_sum += float(singular_values[0] / (singular_values[1] + 1e-12))
                ratios_count += 1
        except np.linalg.LinAlgError as exc:
            print(f"[SS] SVD failed for class {c}: {exc}")

    spectral_ratio = spectral_ratio_sum / max(1, ratios_count)

    clean_scores = anomaly_scores[:clean_features.shape[0]]
    poison_scores = anomaly_scores[clean_features.shape[0]:]
    
    valid_poison = poison_scores[poison_scores > -1e8]
    valid_clean = clean_scores[clean_scores > -1e8]
    score_gap = 0.0
    if len(valid_poison) > 0 and len(valid_clean) > 0:
        score_gap = float(np.mean(valid_poison) - np.mean(valid_clean))

    return {
        'true_labels': true_labels,
        'raw_scores': raw_scores,
        'anomaly_scores': anomaly_scores,
        'clean_scores': clean_scores,
        'poison_scores': poison_scores,
        'projection_energy': projection_energy_arr,
        'projections': None,
        'top_singular_vector': top_singular_vector,
        'singular_values': singular_values,
        'spectral_ratio': spectral_ratio,
        'score_gap': score_gap,
    }


def reverse_engineer_trigger(
    model,
    clean_inputs,
    device,
    target_label,
    num_steps=60,
    lr=0.1,
    lambda_reg=0.01,
    batch_size=64,
):
    model.eval()

    if clean_inputs is None or clean_inputs.numel() == 0:
        return None

    clean_inputs = clean_inputs.to(device)
    channels = clean_inputs.size(1)
    signal_length = clean_inputs.size(2)

    mask_logits = torch.zeros((1, channels, signal_length), device=device, requires_grad=True)
    pattern_logits = torch.zeros((1, channels, signal_length), device=device, requires_grad=True)
    optimizer = torch.optim.Adam([mask_logits, pattern_logits], lr=lr)

    best = None
    num_samples = clean_inputs.size(0)

    for step in range(num_steps):
        perm = torch.randperm(num_samples, device=device)

        for start in range(0, num_samples, batch_size):
            idx = perm[start:start + batch_size]
            batch_x = clean_inputs[idx]

            mask = torch.sigmoid(mask_logits)
            pattern = torch.tanh(pattern_logits)
            patched_x = (1.0 - mask) * batch_x + mask * pattern

            logits = _extract_logits(model(patched_x))
            if logits is None:
                raise ValueError("Model extracted logits is None during Neural Cleanse optimization.")

            target_y = torch.full((batch_x.size(0),), target_label, device=device, dtype=torch.long)
            cls_loss = F.cross_entropy(logits, target_y)
            reg_loss = mask.abs().mean()
            loss = cls_loss + lambda_reg * reg_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        with torch.no_grad():
            mask = torch.sigmoid(mask_logits)
            pattern = torch.tanh(pattern_logits)
            patched_all = (1.0 - mask) * clean_inputs + mask * pattern
            logits_all = _extract_logits(model(patched_all))
            probs_all = F.softmax(logits_all, dim=1)
            target_conf = probs_all[:, target_label].mean().item()
            target_asr = (probs_all.argmax(dim=1) == target_label).float().mean().item()
            mask_l1 = mask.abs().mean().item()
            objective = mask_l1 + cls_loss.item()

            if best is None or objective < best['objective']:
                best = {
                    'mask': mask.detach().cpu(),
                    'pattern': pattern.detach().cpu(),
                    'mask_l1': mask_l1,
                    'target_confidence': target_conf,
                    'target_asr': target_asr,
                    'objective': objective,
                    'target_label': target_label,
                    'steps': step + 1,
                }

    return best


def neural_cleanse_detection(
    model,
    clean_loader,
    poison_loader,
    device,
    num_classes,
    target_labels=None,
    max_clean_samples=128,
    num_steps=60,
    lr=0.1,
    lambda_reg=0.01,
    batch_size=64,
):
    clean_inputs, _ = _collect_inputs_from_loader(clean_loader, max_samples=max_clean_samples)
    if clean_inputs is None:
        print("[NC] Warning: clean loader is empty.")
        return None

    scan_targets = list(range(num_classes)) if target_labels is None else list(target_labels)
    per_label_results = []

    for target_label in scan_targets:
        print(f"[NC] Reverse engineering target label {target_label}...")
        result = reverse_engineer_trigger(
            model=model,
            clean_inputs=clean_inputs,
            device=device,
            target_label=target_label,
            num_steps=num_steps,
            lr=lr,
            lambda_reg=lambda_reg,
            batch_size=batch_size,
        )
        if result is not None:
            per_label_results.append(result)

    if not per_label_results:
        print("[NC] Warning: failed to recover any candidate trigger.")
        return None

    norms = np.array([item['mask_l1'] for item in per_label_results], dtype=np.float64)
    labels = np.array([item['target_label'] for item in per_label_results], dtype=np.int64)

    min_idx = int(np.argmin(norms))
    suspected_target = int(labels[min_idx])
    median_norm = float(np.median(norms))
    mad = float(np.median(np.abs(norms - median_norm)))
    anomaly_index = float((median_norm - norms[min_idx]) / (mad + 1e-8))

    best_result = per_label_results[min_idx]
    recovered_mask = best_result['mask']
    recovered_pattern = best_result['pattern']

    def compute_sample_scores(data_loader):
        scores = []
        with torch.no_grad():
            mask = recovered_mask.to(device)
            pattern = recovered_pattern.to(device)
            mask_norm = mask.abs().mean().item() + 1e-8

            for batch in data_loader:
                if isinstance(batch, (list, tuple)):
                    x = batch[0]
                else:
                    x = batch

                if x.dim() == 2:
                    x = x.unsqueeze(1)
                x = x.to(device)

                masked_distance = (mask * (x - pattern)).abs().mean(dim=(1, 2)) / mask_norm
                scores.extend((-masked_distance).detach().cpu().tolist())

        return np.array(scores, dtype=np.float64)

    clean_scores = compute_sample_scores(clean_loader)
    poison_scores = compute_sample_scores(poison_loader)

    return {
        'suspected_target': suspected_target,
        'anomaly_index': anomaly_index,
        'mask_l1': float(best_result['mask_l1']),
        'median_mask_l1': median_norm,
        'mad_mask_l1': mad,
        'target_confidence': float(best_result['target_confidence']),
        'target_asr': float(best_result['target_asr']),
        'candidate_labels': labels,
        'mask_norms': norms,
        'recovered_mask': recovered_mask.numpy(),
        'recovered_pattern': recovered_pattern.numpy(),
        'clean_scores': clean_scores,
        'poison_scores': poison_scores,
    }


def plot_neural_cleanse_norms(candidate_labels, mask_norms, suspected_target, anomaly_index, save_path):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.figure(figsize=(10, 10))
    colors = ['#d62728' if int(label) == int(suspected_target) else '#1f77b4' for label in candidate_labels]
    plt.bar(candidate_labels.astype(str), mask_norms, color=colors, alpha=0.85)
    plt.xlabel('Candidate Target Label')
    plt.ylabel('Recovered Mask L1 Norm')
    plt.title(f'Neural Cleanse Mask Norm Scan\nSuspected Target={suspected_target}, Anomaly Index={anomaly_index:.4f}', fontsize=16, fontweight='bold')
    plt.grid(True, axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def plot_neural_cleanse_trigger(mask, pattern, save_path, title='Recovered Neural Cleanse Trigger'):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    mask = np.asarray(mask)
    pattern = np.asarray(pattern)
    
    # 移除批次维度 (1, C, L) -> (C, L)
    if mask.ndim == 3 and mask.shape[0] == 1:
        mask = mask[0]
        pattern = pattern[0]
        
    channels = mask.shape[0]
    x_axis = np.arange(mask.shape[-1])

    fig, axes = plt.subplots(channels, 2, figsize=(12, 4 * channels), sharex=True)
    if channels == 1:
        axes = np.expand_dims(axes, axis=0)

    for channel_idx in range(channels):
        axes[channel_idx, 0].plot(x_axis, mask[channel_idx], color='#d62728', linewidth=1.2)
        axes[channel_idx, 0].set_title(f'Mask Channel {channel_idx}')
        axes[channel_idx, 0].grid(True, alpha=0.3)

        axes[channel_idx, 1].plot(x_axis, pattern[channel_idx], color='#1f77b4', linewidth=1.2)
        axes[channel_idx, 1].set_title(f'Pattern Channel {channel_idx}')
        axes[channel_idx, 1].grid(True, alpha=0.3)

    fig.suptitle(title, fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close(fig)


def plot_neural_cleanse_score_distribution(score_poison, score_clean, save_path, title='Neural Cleanse Score Distribution'):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.figure(figsize=(10, 10))
    bins = np.linspace(min(np.min(score_clean), np.min(score_poison)), max(np.max(score_clean), np.max(score_poison)), 50)
    plt.hist(score_clean, bins=bins, alpha=0.6, color='#1f77b4', label='Clean Samples', histtype='stepfilled')
    plt.hist(score_poison, bins=bins, alpha=0.6, color='#d62728', label='Poisoned Samples', histtype='stepfilled')
    plt.hist(score_clean, bins=bins, color='#1f77b4', linewidth=1.0, histtype='step')
    plt.hist(score_poison, bins=bins, color='#d62728', linewidth=1.0, histtype='step')
    plt.xlabel('Recovered Trigger Matching Score')
    plt.ylabel('Count')
    plt.title(title, fontsize=16, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.legend(loc='upper right')
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def plot_spectral_signature_score_distribution(score_poison, score_clean, save_path, title='Spectral Signature Score Distribution'):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.figure(figsize=(10, 10))

    min_score = min(np.min(score_clean), np.min(score_poison))
    max_score = max(np.max(score_clean), np.max(score_poison))
    if np.isclose(min_score, max_score):
        min_score -= 1e-6
        max_score += 1e-6
    bins = np.linspace(min_score, max_score, 50)

    plt.hist(score_clean, bins=bins, alpha=0.6, color='#1f77b4', label='Clean Samples', histtype='stepfilled')
    plt.hist(score_poison, bins=bins, alpha=0.6, color='#d62728', label='Poisoned Samples', histtype='stepfilled')
    plt.hist(score_clean, bins=bins, color='#1f77b4', linewidth=1.0, histtype='step')
    plt.hist(score_poison, bins=bins, color='#d62728', linewidth=1.0, histtype='step')
    plt.xlabel('Spectral Signature Raw Score (Lower is More Suspicious)')
    plt.ylabel('Count')
    plt.title(title, fontsize=16, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.legend(loc='upper right')
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()

def plot_activation_clusters(ac_results, save_path, title_suffix=""):
    projected = ac_results.get('projected_features', None)
    if projected is None:
        print("[AC Plot] No projected features to plot.")
        return

    c_labels = ac_results['cluster_labels'] # Predicted clusters
    t_labels = ac_results['true_labels']    # Ground Truth (Clean vs Poison)
    target_idx = ac_results.get('target_idx', None)
    
    if target_idx is not None and len(projected) == len(target_idx):
        c_labels = c_labels[target_idx]
        t_labels = t_labels[target_idx]
    
    # 绘制两张图：左边是聚类结果，右边是真实分布
    fig, axes = plt.subplots(1, 2, figsize=(10, 10))
    
    # Plot 1: Standard AC View (Clustering Result)
    # 这里的颜色是 KMeans 赋予的 0/1
    axes[0].scatter(projected[c_labels==0, 0], projected[c_labels==0, 1], c='blue', label='Cluster A', alpha=0.6, s=20)
    axes[0].scatter(projected[c_labels==1, 0], projected[c_labels==1, 1], c='red', label='Cluster B', alpha=0.6, s=20)
    axes[0].set_title(f"AC Clustering Result\nSilhouette: {ac_results['silhouette_score']:.3f}")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Plot 2: Ground Truth View (Cheating View)
    # 用来验证 AC 是否真的把 Clean 和 Poison 分开了
    # t_labels: 0=Clean, 1=Poison
    axes[1].scatter(projected[t_labels==0, 0], projected[t_labels==0, 1], c='green', label='Clean', alpha=0.6, s=20, marker='o')
    axes[1].scatter(projected[t_labels==1, 0], projected[t_labels==1, 1], c='orange', label='Poisoned', alpha=0.6, s=20, marker='x')
    axes[1].set_title(f"Ground Truth Distribution\nARI: {ac_results['ari']:.3f}")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.suptitle(f"Activation Clustering Analysis - {title_suffix}", fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()

# [新增] 通用 ROC 曲线绘制函数
def plot_roc_curve(y_true, y_scores, save_path, method_name="Detection"):
    """
    绘制并保存 ROC 曲线
    Args:
        y_true: 真实标签 (0=Clean, 1=Poison)
        y_scores: 异常分数 (分数越高越可能是 Poison)
    """
    fpr, tpr, thresholds = roc_curve(y_true, y_scores)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(10, 10))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.4f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'Receiver Operating Characteristic - {method_name}', fontsize=16, fontweight='bold')
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    
    return roc_auc

def STRIP_detection_gaussian(model, test_loader, device, K=10, sigma=0.1):
    """
    STRIP 检测 (Gaussian Noise Superposition Mode - STRIP-ViTA)
    
    Args:
        model: 待检测模型
        test_loader: 待检测的数据集 Loader
        device: 设备
        K: 叠加次数
        sigma: 高斯噪声标准差
        
    Returns:
        entropy_val: 计算出的熵值列表 (numpy array)
    """
    model.eval()
    
    entropy_list = []
    print(f"[STRIP-ViTA] Calculating entropy... (K={K}, Sigma={sigma})")
    
    with torch.no_grad():
        for i, batch in enumerate(test_loader):
            if isinstance(batch, (list, tuple)):
                x_batch = batch[0]
            else:
                x_batch = batch
            
            x_batch = x_batch.to(device)
            # Ensure shape [B, C, L]
            if x_batch.dim() == 2:
                x_batch = x_batch.unsqueeze(1)
                
            batch_size = x_batch.size(0)
            preds_run = []
            
            for k in range(K):
                # 生成高斯噪声
                noise = torch.randn_like(x_batch) * sigma
                x_perturbed = x_batch + noise
                
                outputs = model(x_perturbed)
                logits = None
                if isinstance(outputs, (tuple, list)):
                    if outputs[0] is not None:
                        logits = outputs[0]
                    elif len(outputs) > 1 and outputs[1] is not None:
                        logits = outputs[1]
                    else:
                        for o in outputs:
                            if isinstance(o, torch.Tensor):
                                logits = o
                                break
                else:
                    logits = outputs
                
                if logits is None:
                     # Fallback if structure is unknown, though assumption is logits returned
                     raise ValueError(f"Model extracted logits is None! Output structure: {type(outputs)}")

                preds = F.softmax(logits, dim=1)
                preds_run.append(preds)
            
            # 平均预测分布 (蒙特卡洛积分)
            preds_stack = torch.stack(preds_run, dim=0) # [K, B, C]
            mean_preds = torch.mean(preds_stack, dim=0) # [B, C]
            
            # 计算香农熵: H = -sum(p * log(p))
            epsilon = 1e-8
            entropy = -torch.sum(mean_preds * torch.log(mean_preds + epsilon), dim=1)
            entropy_list.extend(entropy.cpu().tolist())
            
    return np.array(entropy_list)

def plot_ac_distance_distribution(dist_poison, dist_clean, save_path, title="AC Distance Distribution"):
    """
    绘制 AC 距离分布直方图
    """
    import os
    import numpy as np
    import matplotlib.pyplot as plt
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.figure(figsize=(10, 10))
    
    # 动态确定 bins，取两者的最小最大值
    min_val = min(np.min(dist_clean), np.min(dist_poison))
    max_val = max(np.max(dist_clean), np.max(dist_poison))
    bins = np.linspace(min_val, max_val, 50)
    
    plt.hist(dist_clean, bins=bins, alpha=0.6, color='#1f77b4', edgecolor=None, label='Clean Samples', density=False, log=False, histtype='stepfilled')
    plt.hist(dist_poison, bins=bins, alpha=0.6, color='#d62728', edgecolor=None, label='Poisoned Samples', density=False, log=False, histtype='stepfilled')
    plt.hist(dist_clean, bins=bins, density=False, log=False, histtype='step', color='#1f77b4', linewidth=1.0)
    plt.hist(dist_poison, bins=bins, density=False, log=False, histtype='step', color='#d62728', linewidth=1.0)
    
    plt.xticks(fontsize=10)
    plt.minorticks_on()
    plt.grid(which='major', linestyle='-', linewidth='0.5', color='gray', alpha=0.5)
    plt.grid(which='minor', linestyle=':', linewidth='0.5', color='gray', alpha=0.3)
    
    plt.title(title, fontsize=16, fontweight='bold')
    plt.xlabel('Distance to Poison Centroid', fontsize=14)
    plt.ylabel('Count', fontsize=14)
    plt.legend(loc='upper right', frameon=True, fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

def calculate_oscr(clean_scores, poison_scores, clean_correct_mask):
    """
    clean_scores: np.array of anomaly scores for clean samples (higher -> more anomalous)
    poison_scores: np.array of anomaly scores for poison samples
    clean_correct_mask: np.array of booleans indicating if the clean sample was correctly classified

    OSCR is computed in the standard "known-class confidence" form.
    Since callers provide anomaly scores, we first negate them so that
    higher confidence means more likely to be accepted as known/clean.
    """
    import numpy as np
    clean_scores = np.array(clean_scores)
    poison_scores = np.array(poison_scores)
    clean_correct_mask = np.array(clean_correct_mask, dtype=bool)

    if clean_scores.shape[0] != clean_correct_mask.shape[0]:
        raise ValueError(
            f"clean_scores length ({clean_scores.shape[0]}) does not match "
            f"clean_correct_mask length ({clean_correct_mask.shape[0]})."
        )

    clean_confidence = -clean_scores
    poison_confidence = -poison_scores
    
    # Sweep confidence threshold from strict to loose acceptance.
    # A sample is accepted as known when confidence >= threshold.
    all_confidence = np.concatenate([clean_confidence, poison_confidence])
    thresholds = np.unique(all_confidence)
    thresholds = np.concatenate([[np.inf], thresholds[::-1], [-np.inf]])
    
    n_clean = len(clean_confidence)
    n_poison = len(poison_confidence)
    
    fpr_list = []
    ccr_list = []
    
    for t in thresholds:
        accepted_clean_idx = (clean_confidence >= t)
        accepted_poison_idx = (poison_confidence >= t)
        
        fpr = np.sum(accepted_poison_idx) / n_poison if n_poison > 0 else 0.0
        ccr = np.sum(accepted_clean_idx & clean_correct_mask) / n_clean if n_clean > 0 else 0.0
        
        fpr_list.append(fpr)
        ccr_list.append(ccr)

    fpr_arr = np.asarray(fpr_list, dtype=np.float64)
    ccr_arr = np.asarray(ccr_list, dtype=np.float64)

    unique_fpr = np.unique(fpr_arr)
    upper_ccr = np.array([np.max(ccr_arr[fpr_arr == fpr]) for fpr in unique_fpr], dtype=np.float64)

    oscr_area = np.trapz(y=upper_ccr, x=unique_fpr)
    return oscr_area

def get_clean_classification_mask(model, clean_loader, device):
    import torch
    import numpy as np
    model.eval()
    correct_mask = []
    with torch.no_grad():
        for batch in clean_loader:
            x, y = batch[0].to(device), batch[1].to(device)
            outputs = model(x)
            preds = outputs.argmax(dim=1)
            correct_mask.extend((preds == y).cpu().numpy())
    return np.array(correct_mask)
