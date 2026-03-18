import emd
import numpy as np
from scipy import signal

def phase_from_complex_signal(complex_signal, smoothing=None):
    iphase = np.unwrap(np.angle(complex_signal), axis=0)
    orig_dim = iphase.ndim
    if iphase.ndim == 2:
        iphase = iphase[:, :, None]
    if smoothing is not None:
        iphase = signal.medfilt(iphase, smoothing)
    if orig_dim == 2:
        iphase = iphase[:, :, 0]
    iphase = iphase + np.pi / 2
    return iphase

def freq_from_phase(iphase, sample_rate, savgol_width=3):
    iphase = np.asarray(iphase)
    axis_len = iphase.shape[0] if iphase.ndim > 0 else 0
    window = savgol_width if savgol_width % 2 == 1 else savgol_width + 1
    window = min(window, axis_len if axis_len % 2 == 1 else axis_len - 1)

    if axis_len < 3 or window < 3:
        iphase_deriv = np.gradient(iphase, axis=0)
    else:
        iphase_deriv = signal.savgol_filter(
            iphase, window_length=window, polyorder=1, deriv=1, axis=0,
        )
    ifrequency = iphase_deriv / (2.0 * np.pi) * sample_rate
    return ifrequency

def frequency_transform(analytic_signal, sample_rate, smooth_freq=3, smooth_phase=5):
    iamp = np.abs(analytic_signal)
    iphase = phase_from_complex_signal(analytic_signal, smoothing=smooth_phase)
    ifreq = freq_from_phase(iphase, sample_rate, savgol_width=smooth_freq)
    try:
        iphase = emd.imftools.wrap_phase(iphase)
    except:
        iphase = (iphase + np.pi) % (2 * np.pi) - np.pi
    return iphase, ifreq, iamp

def get_mixed_freq_feature(complex_signal, keep_ratio=0.3, gain=5):
    """
    FFT 硬切法：
    1. 转到频域。
    2. 只保留 '中间' (低频/直流) 部分。
    3. 其他部分 (高频干扰) 强制置 0。
    4. 对保留部分进行放大 (Gain)。
    5. 转回时域取包络。
    
    :param keep_ratio: 0.20 表示保留频带中心 20% (低频)。
                       策略：保留 [-0.2, 0.2] (低频)。
    :param gain: 对保留下来的频率成分进行放大，增强特征。
    """
    # 1. FFT 变换
    # axis=-1 确保对最后一个维度 (时间轴) 操作
    fft_spectrum = np.fft.fft(complex_signal, axis=-1)
    
    # 2. FFT Shift: 将 0Hz 移到数组中心
    # 结果布局: [负高频 ... 负中频 ... 0Hz(低频) ... 正中频 ... 正高频]
    fft_shifted = np.fft.fftshift(fft_spectrum, axes=-1)
    
    N = fft_shifted.shape[-1]
    
    # 3. 构建掩膜 (Mask)
    # 我们生成一个 -0.5 到 0.5 的归一化频率坐标轴
    freqs = np.linspace(-0.5, 0.5, N)
    
    # 绝对值频率 (不分正负)
    abs_freqs = np.abs(freqs)
    
    # 定义保留区域：只保留低频部分（频谱中点附近），去除两端的高频分量
    # 注意：limit_low 对应 keep_ratio。比如 keep_ratio=0.15，则保留 [-0.15, 0.15] 范围内的频率
    limit_low = keep_ratio 
    
    # 掩膜逻辑：保留 低于 limit_low 的 (低频)
    mask = (abs_freqs <= limit_low).astype(np.float32)
    
    # 4. 应用掩膜 + 放大
    # 将 mask 转换为 float，保留区域为 gain，切除区域为 0
    fft_filtered = fft_shifted * mask * gain
    
    # 5. IFFT Shift (把 0Hz 移回去，为了做 IFFT)
    fft_unshifted = np.fft.ifftshift(fft_filtered, axes=-1)
    
    # 6. IFFT 反变换回时域
    time_filtered = np.fft.ifft(fft_unshifted, axis=-1)
    
    # 7. 取模 + 对数
    amp_filtered = np.abs(time_filtered)
    eps = 1e-12
    log_amp = np.log10(amp_filtered + eps)
    
    # 可选：简单的平滑，防止 FFT 硬切带来的剧烈振铃
    # log_amp = signal.medfilt(log_amp, 3) 
    
    return log_amp.astype(np.float32)

def instant_features(data, sample_rate=5000000, smooth_freq=3, smooth_phase=5):
    """
    输出：(6, L) 的特征矩阵。
    包含：解析 -> 特征提取 -> 归一化/修正。
    """
    x = np.asarray(data)
    
    # --- 1. 解析原始数据 (融合 dataset.py 逻辑) ---
    xc = None
    if np.iscomplexobj(x):
        xc = x
    elif x.ndim > 1:
        if x.shape[0] == 2: xc = x[0] + 1j * x[1]
        elif x.shape[-1] == 2: xc = x[..., 0] + 1j * x[..., 1]
    elif x.ndim == 1:
        # 针对 4096 长度的特定逻辑，或其他偶数长度进行拆分
        if x.size == 4096 or x.size % 2 == 0:
            half = x.size // 2
            xc = x[:half] + 1j * x[half:]
        else:
            xc = x.astype(np.float32) + 0j
            
    if xc is None: xc = x.astype(np.float32) + 0j
    if xc.ndim > 1: xc = xc.reshape(-1)
    
    complex_sig = xc
    real = np.real(complex_sig).astype(np.float32)
    imag = np.imag(complex_sig).astype(np.float32)

    # --- 2. 提取常规瞬时特征 ---
    iphase, ifreq, iamp = frequency_transform(
        complex_sig, sample_rate, smooth_freq=smooth_freq, smooth_phase=smooth_phase,
    )

    # --- 3. [修正] 提取中心频率特征 ( Low 20%) ---
    # 这里将 keep_ratio 设为 0.20
    log_mixed = get_mixed_freq_feature(complex_sig, keep_ratio=0.20)

    # 类型转换
    amp  = iamp.astype(np.float32)
    pha  = iphase.astype(np.float32)
    freq = ifreq.astype(np.float32)
    log_mixed = log_mixed.astype(np.float32)

    # --- 4. 堆叠 ---
    # [Real, Imag, Amp, Phase, Freq, MixedFreqLog]
    min_len = min(len(real), len(freq), len(log_mixed))
    
    feats = np.stack([
        real[:min_len], 
        imag[:min_len], 
        amp[:min_len], 
        pha[:min_len], 
        freq[:min_len], 
        log_mixed[:min_len]
    ], axis=0)
    
    # --- 5. 归一化 (Normalization) ---
    # 移动自 dataset.py
    # scale_amp = 0.15
    # feats[0] = feats[0] / scale_amp 
    # feats[1] = feats[1] / scale_amp
    # feats[2] = feats[2] / scale_amp 

    # [修改后]：自适应归一化
    # 检测信号包络，如果幅度过大（导致归一化后 > 2.0），则动态调整分母，避免硬截断。
    base_scale = 0.15
    curr_max = np.max(np.abs(complex_sig))
    
    # max(0.15, curr_max / 2.0) 确保大信号被线性映射到 [-2, 2] 区间内
    scale_amp = max(base_scale, curr_max / 2.0)

    feats[0] = feats[0] / scale_amp 
    feats[1] = feats[1] / scale_amp
    feats[2] = feats[2] / scale_amp 

    # 通道 3 (Phase): 原始范围 [0, 2pi] -> 映射到 [-1, 1]
    feats[3] = (feats[3] / np.pi) - 1

    # 通道 4 (Freq): 原始范围 [-2.5M, 2.5M] -> 映射到 [-1, 1]
    nyquist = 2500000.0
    feats[4] = feats[4] / nyquist

    # 通道 5 (LogMixed): 原始范围 [-6.6, -0.17]
    feats[5] = (feats[5] + 3.5) / 3.5

    # --- 6. 最终截断与检查 ---
    TARGET_CHANNELS = 6
    if feats.shape[0] != TARGET_CHANNELS:
        if feats.shape[0] > TARGET_CHANNELS:
            feats = feats[:TARGET_CHANNELS]
        else:
            pad = np.zeros((TARGET_CHANNELS - feats.shape[0], feats.shape[1]), dtype=np.float32)
            feats = np.concatenate([feats, pad], axis=0)

    # 现在的 feats 应该都在 [-1, 1] 附近了
    # 稍微放宽 clip 范围到 [-2, 2] 防止极个别离群点
    # feats = np.clip(feats, -2.0, 2.0)

    return feats.astype(np.float32)

