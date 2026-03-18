import torch
import torch.nn as nn
import torch.fft

class SpectralAmplitudeLoss(nn.Module):
    def __init__(self, weight=1.0, log_scale=True, active_channels=[0, 1]):
        """
        active_channels: 指定对哪些通道计算频域损失。
                         默认为 [0, 1] (即 Real 和 Imag)，避免对 Phase/Freq/LogMixed 做 FFT。
        """
        super(SpectralAmplitudeLoss, self).__init__()
        self.weight = weight
        self.log_scale = log_scale
        self.criterion = nn.L1Loss()
        self.active_channels = active_channels

    def forward(self, real_signals, fake_signals):
        # 确保输入在同一设备
        if real_signals.device != fake_signals.device:
            fake_signals = fake_signals.to(real_signals.device)

        # ==========================================
        # 修改点：只切片取出需要计算频谱的通道
        # 你的输入 shape 是 [Batch, 6, Length]
        # 我们只取 [Batch, 2, Length] (Real, Imag)
        # ==========================================
        if self.active_channels is not None:
            real_slice = real_signals[:, self.active_channels, :]
            fake_slice = fake_signals[:, self.active_channels, :]
        else:
            real_slice = real_signals
            fake_slice = fake_signals

        # RFFT: 只取正半轴频率
        real_fft = torch.fft.rfft(real_slice, dim=-1)
        fake_fft = torch.fft.rfft(fake_slice, dim=-1)

        real_amp = torch.abs(real_fft)
        fake_amp = torch.abs(fake_fft)

        if self.log_scale:
            epsilon = 1e-8
            real_amp = torch.log(real_amp + epsilon)
            fake_amp = torch.log(fake_amp + epsilon)

        loss = self.criterion(real_amp, fake_amp)
        return self.weight * loss