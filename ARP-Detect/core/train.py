import torch
from torch.autograd import Variable
import os
import matplotlib.pyplot as plt
import numpy as np
from utils import AverageMeter
from loss.SpectralLoss import SpectralAmplitudeLoss

def train(net, criterion, optimizer, trainloader, epoch=None, **options):
    """ 常规训练函数 """
    net.train()
    losses = AverageMeter()
    if options['use_gpu']: torch.cuda.empty_cache()

    loss_all = 0
    for batch_idx, (data, labels) in enumerate(trainloader):
        if options['use_gpu']:
            data, labels = data.cuda(), labels.cuda()

        with torch.set_grad_enabled(True):
            optimizer.zero_grad()
            x, y = net(data, True)
            logits, loss = criterion(x, y, labels)

            loss.backward()
            optimizer.step()

        losses.update(loss.item(), labels.size(0))

        if (batch_idx + 1) % options['print_freq'] == 0:
            print("Batch {}/{}\t Loss {:.6f} ({:.6f})" \
                  .format(batch_idx + 1, len(trainloader), losses.val, losses.avg))

        loss_all += losses.avg

    return loss_all


def save_gan_visualization(real_data, fake_data, epoch, save_dir):
    """
    可视化 6 通道信号对比：真实 vs 生成
    real_data, fake_data: numpy array [B, 6, L]
    """
    # 选取 Batch 中的第一个样本进行绘制
    real = real_data[0] # [6, L]
    fake = fake_data[0] # [6, L]
    
    # 定义 6 个通道的名称
    channels = ['Real', 'Imag', 'Amp', 'Phase', 'Freq', 'LogHighFreq']
    L = real.shape[1]
    
    plt.figure(figsize=(15, 12)) # 图片调高一点容纳 6 行
    
    for i in range(6):
        plt.subplot(6, 1, i+1)
        # 真实数据：实线
        plt.plot(real[i], label='Real Data', alpha=0.8, linewidth=1.2, color='tab:blue')
        # 生成数据：虚线
        plt.plot(fake[i], label='Generated (GAN)', alpha=0.8, linewidth=1.2, linestyle='--', color='tab:orange')
        
        plt.title(f"Channel {i}: {channels[i]}")
        plt.legend(loc='upper right')
        plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    save_path = os.path.join(save_dir, f'GAN_Epoch_{epoch}_FinalVis.png')
    plt.savefig(save_path)
    plt.close()
    print(f"[VIS] GAN visualization saved to: {save_path}")


def train_cs(net, netD, netG, criterion, criterionD, optimizer, optimizerD, optimizerG,
             trainloader, epoch=None, **options):
    """ 带 GAN 生成对抗的训练函数 (包含频域 Loss 和 可视化) """
    print('train with confusing samples (Spectral Enhanced + Label Smoothing)')
    losses, lossesG, lossesD = AverageMeter(), AverageMeter(), AverageMeter()

    # ==========================================
    # 修改 1：降低频域 Loss 权重 (0.5 -> 0.1)
    # 目的：防止 G_Loss 过大，平衡对抗损失和物理约束
    # ==========================================
    criterion_spec = SpectralAmplitudeLoss(weight=0.1, log_scale=True) 
    if options['use_gpu']:
        criterion_spec = criterion_spec.cuda()

    net.train()
    netD.train()
    netG.train()

    if options['use_gpu']: torch.cuda.empty_cache()

    # ==========================================
    # 修改 2：实施标签平滑 (Label Smoothing)
    # real_label 从 1.0 改为 0.9
    # 目的：防止判别器过度自信 (D_loss -> 0)，导致生成器梯度消失
    # ==========================================
    loss_all, real_label, fake_label = 0, 0.9, 0
    
    # 用于记录最后一个 batch 的数据以供可视化
    last_real_data = None
    last_fake_data = None

    for batch_idx, (data, labels) in enumerate(trainloader):
        # 构造 Target 张量，形状需与 Discriminator 输出 (B, 1) 匹配
        gan_target = torch.FloatTensor(labels.size(0), 1).fill_(0)
        
        if options['use_gpu']:
            data = data.cuda(non_blocking=True)
            labels = labels.cuda(non_blocking=True)
            gan_target = gan_target.cuda()

        data, labels = Variable(data), Variable(labels)

        # 生成假数据
        noise = torch.randn(data.size(0), options['nz'], device=data.device)
        fake = netG(noise)

        # 缓存最后一个 batch 用于 epoch 结束时的可视化
        if batch_idx == len(trainloader) - 1:
            last_real_data = data.detach().cpu().numpy()
            last_fake_data = fake.detach().cpu().numpy()

        # ===========================
        # (1) Update D network (判别器)
        # ===========================
        # Train with real (使用平滑标签 0.9)
        gan_target.fill_(real_label)
        targetv = Variable(gan_target)
        optimizerD.zero_grad()
        output = netD(data)
        errD_real = criterionD(output, targetv)
        errD_real.backward()

        # Train with fake (使用标签 0.0)
        targetv = Variable(gan_target.fill_(fake_label))
        output = netD(fake.detach())
        errD_fake = criterionD(output, targetv)
        errD_fake.backward()
        
        errD = errD_real + errD_fake
        optimizerD.step()

        # ===========================
        # (2) Update G network (生成器)
        # ===========================
        optimizerG.zero_grad()
        
        # A. 原始 GAN Loss (Adversarial)
        # 骗判别器：希望判别器认为 fake 是 real (0.9)
        targetv = Variable(gan_target.fill_(real_label))
        output = netD(fake)
        errG_adv = criterionD(output, targetv)

        # B. 边界生成 Loss (High Entropy, 让生成样本位于分类边界)
        if options['use_gpu']:
            x_fake_feat, _ = net(fake, True) 
        else:
            x_fake_feat, _ = net(fake, True)
        
        errG_F = criterion.fake_loss(x_fake_feat).mean()
        
        # C. 频域一致性 Loss (Spectral Consistency)
        # 强迫假数据在频域能量分布上接近真数据
        errG_Spec = criterion_spec(data, fake)

        # 总 Loss: 对抗 + 边界熵 + 频域约束
        generator_loss = errG_adv + options['beta'] * errG_F + errG_Spec
        
        generator_loss.backward()
        optimizerG.step()

        lossesG.update(generator_loss.item(), labels.size(0))
        lossesD.update(errD.item(), labels.size(0))

        # ===========================
        # (3) Update classifier (分类器)
        # ===========================
        optimizer.zero_grad()
        # 真实数据正常分类
        if options['use_gpu']:
            x, y = net(data, True, 0 * torch.ones(data.shape[0], dtype=torch.long).cuda())
        else:
            x, y = net(data, True, 0 * torch.ones(data.shape[0], dtype=torch.long))
        _, loss = criterion(x, y, labels)

        # 生成数据用于正则化 (Confusing Samples)
        # 重新生成噪声以保证独立性
        noise = torch.randn(data.size(0), options['nz'], device=data.device)
        fake = netG(noise)
        if options['use_gpu']:
            x, y = net(fake, True, 1 * torch.ones(data.shape[0], dtype=torch.long).cuda())
        else:
            x, y = net(fake, True, 1 * torch.ones(data.shape[0], dtype=torch.long))
        
        F_loss_fake = criterion.fake_loss(x).mean()
        
        total_loss = loss + options['beta'] * F_loss_fake
        total_loss.backward()
        optimizer.step()

        losses.update(total_loss.item(), labels.size(0))

        if (batch_idx + 1) % options['print_freq'] == 0:
            print("Batch {}/{}\t Net {:.3f} ({:.3f}) G {:.3f} ({:.3f}) D {:.3f} ({:.3f})" \
                  .format(batch_idx + 1, len(trainloader), losses.val, losses.avg, lossesG.val, lossesG.avg,
                          lossesD.val, lossesD.avg))

        loss_all += losses.avg
    
    # === 最后一轮进行可视化保存 ===
    is_last_epoch = (epoch + 1) == options['max_epoch']
    
    if is_last_epoch and last_real_data is not None:
        save_dir = options['out_json']['results_dir']
        if not os.path.exists(save_dir):
            os.makedirs(save_dir, exist_ok=True)
            
        print(f"==> [VIS] Saving Final GAN visualization for Epoch {epoch+1}")
        save_gan_visualization(last_real_data, last_fake_data, epoch+1, save_dir)

    return loss_all