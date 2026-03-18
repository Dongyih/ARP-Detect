import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
from torch.utils.data import DataLoader
import numpy as np
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import os
from utils import _compute_snr_like, _compute_precise_snr

def plot_learning_curves(train_losses, val_losses, train_accs, val_accs, save_path, title="Learning Curves"):
    fig, axes = plt.subplots(1, 2, figsize=(10, 10))
    fig.suptitle(title, fontsize=16, fontweight='bold')
    epochs = range(1, len(train_losses) + 1)
    
    axes[0].plot(epochs, train_losses, label="Train Loss", marker='o')
    if val_losses:
        axes[0].plot(epochs, val_losses, label="Test Loss", marker='s')
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title(f"Loss Curve", fontsize=14, fontweight='bold')
    axes[0].legend()
    axes[0].grid(True)
    
    axes[1].plot(epochs, train_accs, label="Train Acc", marker='o')
    if val_accs:
        axes[1].plot(epochs, val_accs, label="Test Acc", marker='s')
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].set_title(f"Accuracy Curve", fontsize=14, fontweight='bold')
    axes[1].legend()
    axes[1].grid(True)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close(fig)

def evaluate_model(model, dataloader, device='cuda', return_loss=False):
    model.eval()
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    correct = 0
    total = 0
    total_loss = 0.0
    with torch.no_grad():
        for batch in dataloader:
            x, y = batch[0], batch[1]
            x, y = x.to(device), y.to(device)
            outputs = model(x)
            loss = criterion(outputs, y)
            total_loss += loss.item() * y.size(0)
            
            _, predicted = torch.max(outputs.data, 1)
            total += y.size(0)
            correct += (predicted == y).sum().item()
            
    avg_loss = total_loss / total if total > 0 else 0.0
    acc = 100 * correct / total if total > 0 else 0.0
    if return_loss:
        return acc, avg_loss
    return acc

def train_model(model, train_loader, val_loader=None, num_epochs=50, 
                lr=0.001, device='cuda', model_name="Clean Model", save_dir="analysis_plots"):
    model.train()
    model.to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=5e-4) # Changed to AdamW
    # Scheduler milestones relative to number of epochs
    scheduler = optim.lr_scheduler.MultiStepLR(optimizer, milestones=[int(num_epochs*0.6), int(num_epochs*0.8)], gamma=0.1)
    
    best_acc = 0.0
    
    train_losses, val_losses = [], []
    train_accs, val_accs = [], []
    
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
        
    for epoch in range(num_epochs):
        model.train()
        total_loss = 0
        correct = 0
        total = 0
        
        for batch_idx, batch in enumerate(tqdm(train_loader, desc=f"Training {model_name} Epoch {epoch+1}/{num_epochs}")):
            x, y = batch[0], batch[1]
            x, y = x.to(device), y.to(device)
            
            optimizer.zero_grad()
            outputs = model(x)
            loss = criterion(outputs, y)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += y.size(0)
            correct += (predicted == y).sum().item()
        
        avg_loss = total_loss / len(train_loader)
        train_acc = 100 * correct / total
        
        val_acc, val_loss_val = 0.0, 0.0
        if val_loader is not None:
            val_acc, val_loss_val = evaluate_model(model, val_loader, device, return_loss=True)
            if val_acc > best_acc:
                best_acc = val_acc
        
        train_losses.append(avg_loss)
        train_accs.append(train_acc)
        val_losses.append(val_loss_val)
        val_accs.append(val_acc)
        
        scheduler.step()
        
        print(f"[{model_name}] Epoch {epoch+1}: Train Loss={avg_loss:.4f}, Train Acc={train_acc:.2f}%, Test Loss={val_loss_val:.4f}, Test Acc={val_acc:.2f}%")
        
    # Plot learning curves
    plot_learning_curves(train_losses, val_losses, train_accs, val_accs, 
                         save_path=os.path.join(save_dir, f"{model_name}_learning_curves.png"),
                         title=model_name)
    
    # Evaluate Confusion Matrix on the Test Set
    if val_loader is not None:
        evaluate_cm_single(model, val_loader, device, 
                           save_path=os.path.join(save_dir, f"{model_name}_confusion_matrix.png"), 
                           title=f"Confusion Matrix - {model_name}")
    
    return model

def evaluate_cm_single(model, loader, device, figsize=(10, 10), save_path="cm.png", normalize=False, title="Confusion Matrix"):
    model.eval()
    model.to(device)
    
    all_targets, all_preds = [], []
    with torch.no_grad():
        for batch in loader:
            x, y = batch[0], batch[1]
            x = x.to(device)
            y = y.to(device)
            logits = model(x)
            pred = logits.argmax(dim=1)
            all_targets.append(y.cpu().numpy())
            all_preds.append(pred.cpu().numpy())
            
    targets = np.concatenate(all_targets)
    preds = np.concatenate(all_preds)
    
    cm = confusion_matrix(targets, preds)
    if normalize:
        cm = cm / (cm.sum(axis=1, keepdims=True) + 1e-12)
        fmt = ".2f"
    else:
        fmt = "d"
        
    plt.figure(figsize=figsize)
    sns.heatmap(cm, annot=True, fmt=fmt, cmap="Blues")
    plt.title(title, fontsize=16, fontweight='bold')
    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()

def train_victim_model(model, clean_loader, list_poisoned_data, list_poisoned_labels, test_loader, attack, model_name="VictimModel", 
                       num_epochs=50, lr=0.001, poison_rate=0.05, device='cuda', save_dir="analysis_plots"):
    model.train()
    model.to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=5e-4) # Changed to AdamW
    scheduler = optim.lr_scheduler.MultiStepLR(optimizer, milestones=[int(num_epochs*0.6), int(num_epochs*0.8)], gamma=0.1)
    
    poisoned_dataset = list(zip(list_poisoned_data, list_poisoned_labels))
    combined_loader = DataLoader(poisoned_dataset, batch_size=64, shuffle=True, num_workers=4)
    
    train_losses, val_losses = [], []
    train_accs, val_accs = [], []

    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    for epoch in range(num_epochs):
        model.train()
        total_loss = 0
        correct = 0
        total = 0
        
        for batch_idx, batch in enumerate(tqdm(combined_loader, desc=f"Training Victim Epoch {epoch+1}/{num_epochs}")):
            x, y = batch[0], batch[1]
            x, y = x.to(device), y.to(device)
            
            optimizer.zero_grad()
            outputs = model(x)
            loss = criterion(outputs, y)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += y.size(0)
            correct += (predicted == y).sum().item()
        
        avg_train_loss = total_loss / len(combined_loader)
        train_acc = 100 * correct / total
        
        # Evaluate on clean test data
        val_acc, val_loss_val = evaluate_model(model, test_loader, device, return_loss=True)
        # Quick eval of ASR
        _, asr = evaluate_attack(model, attack, test_loader, test_poison_rate=0.5, device=device, quiet=True)
        
        train_losses.append(avg_train_loss)
        train_accs.append(train_acc)
        val_losses.append(val_loss_val)
        val_accs.append(val_acc)
        
        scheduler.step()
        print(f"[{model_name}] Epoch {epoch+1}: Train Loss={avg_train_loss:.4f}, Train Acc={train_acc:.2f}%, Test Loss={val_loss_val:.4f}, Test Acc={val_acc:.2f}%, ASR={asr:.2f}%")
    
    # Plot learning curves
    plot_learning_curves(train_losses, val_losses, train_accs, val_accs, 
                         save_path=os.path.join(save_dir, f"{model_name}_learning_curves.png"),
                         title=model_name)
    
    # Generate poisoned test loader for confusion matrix
    print("Generating poisoned test data for evaluation...")
    poisoned_test_loader = list(make_poisoned_loader_from_clean(attack, test_loader, device))
    
    # Evaluate Confusion Matrix on the clean & poisoned Test Set
    evaluate_cm(model, test_loader, poisoned_test_loader, device, 
                save_path=os.path.join(save_dir, f"{model_name}_confusion_matrix.png"))
    
    return model

def evaluate_attack(victim_model, attack, test_loader, test_poison_rate, device='cuda', quiet=False):
    victim_model.eval()
    victim_model.to(device)
    
    ba = evaluate_model(victim_model, test_loader, device)
    if not quiet:
        print(f"Benign Accuracy (BA): {ba:.2f}%")
    
    total_non_target_samples = 0
    successful_attacks = 0
    
    with torch.no_grad():
        for batch in test_loader:
            x, y = batch[0], batch[1]
            x, y = x.to(device), y.to(device)
            batch_size = x.size(0)
            
            non_target_mask = (y != attack.target_class)
            if not non_target_mask.any(): continue
            
            x_non_target = x[non_target_mask]
            
            num_to_test = int(len(x_non_target) * test_poison_rate)
            if num_to_test == 0: continue
            
            x_to_test = x_non_target[:num_to_test] # Simplify random selection
            
            poisoned_x, _ = attack.generate_trigger(x_to_test)
            outputs = victim_model(poisoned_x)
            _, predicted = torch.max(outputs.data, 1)
            
            total_non_target_samples += len(x_to_test)
            successful_attacks += (predicted == attack.target_class).sum().item()
            
    if total_non_target_samples > 0:
        asr = 100 * successful_attacks / total_non_target_samples
        if not quiet:
            print(f"Attack Success Rate (ASR): {asr:.2f}% ({successful_attacks}/{total_non_target_samples})")
    else:
        asr = 0.0
    return ba, asr

def test_defense_bypass(victim_model, attack, test_loader, device='cuda'):
    print("\n=== Testing Defense Bypass & Stealthiness ===")
    l2_norms = []
    psnr_list = []
    snr_clean_list = []
    snr_poisoned_list = []
    snr_delta_list = []
    precise_snr_clean_list = []
    precise_snr_poison_list = []
    precise_snr_delta_list = []
    nmse_list = []
    high_freq_energies = []

    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(test_loader, desc="Calculating Metrics")):
            # 兼容 (x, y) 或 (x, y, idx) 或 (x, y, idx, scale)
            if len(batch) >= 4:
                x, y, scales = batch[0], batch[1], batch[3]
                if scales.dim() == 2 and scales.shape[1] == 3:
                     # scales actually is denorm_params: [rms, re_mean, im_mean]
                     scales = scales[:, 0]
            else:
                x, y = batch[0], batch[1]
                # Fallback scales estimate
                scales = torch.ones(len(x)) 
            
            x = x.to(device)
            scales = scales.to(device)

            poisoned_x, trigger = attack.generate_trigger(x)
            
            x_np = x.cpu().numpy()
            poisoned_np = poisoned_x.cpu().numpy()
            trigger_np = trigger.cpu().numpy()
            scales_np = scales.cpu().numpy()

            trigger_fft = torch.fft.fft(trigger, dim=-1)
            trigger_mag = torch.abs(trigger_fft)
            freq_cutoff = attack.signal_length // 2
            hf_energy = torch.mean(trigger_mag[:, :, freq_cutoff:], dim=(1, 2)).cpu().numpy()
            high_freq_energies.extend(hf_energy)

            for i in range(len(x)):
                l2 = np.linalg.norm(trigger_np[i])
                l2_norms.append(l2)

                power_clean = np.sum(x_np[i] ** 2)
                cur_mse_sum = np.sum((x_np[i] - poisoned_np[i]) ** 2)
                nmse = cur_mse_sum / (power_clean + 1e-12)
                nmse_list.append(nmse)

                mse = np.mean((x_np[i] - poisoned_np[i]) ** 2)
                data_range = np.max(x_np[i]) - np.min(x_np[i])
                psnr = 20 * np.log10(data_range / np.sqrt(mse)) if mse > 0 else 100.0
                psnr_list.append(psnr)

                current_scale = scales_np[i]
                x_raw_i = x_np[i] * current_scale
                trigger_raw_i = trigger_np[i] * current_scale

                precise_snr_clean = _compute_precise_snr(x_raw_i)
                precise_snr_poison = _compute_precise_snr(x_raw_i, trigger_raw_i)
                precise_snr_clean_list.append(precise_snr_clean)
                precise_snr_poison_list.append(precise_snr_poison)
                precise_snr_delta_list.append(precise_snr_poison - precise_snr_clean)

    avg_l2 = np.mean(l2_norms)
    avg_psnr = np.mean(psnr_list)
    avg_nmse = np.mean(nmse_list)
    avg_hf_energy = np.mean(high_freq_energies)
    avg_precise_snr_delta = np.mean(precise_snr_delta_list)

    print(f"Avg Trigger L2: {avg_l2:.4f}")
    print(f"Avg PSNR: {avg_psnr:.2f} dB")
    print(f"Avg Precise SNR Delta: {avg_precise_snr_delta:.2f} dB")
    print(f"Avg NMSE: {avg_nmse:.6f}")

    return {
        'avg_l2': avg_l2,
        'avg_psnr_db': avg_psnr,
        'avg_nmse': avg_nmse,
        'avg_precise_snr_delta_db': avg_precise_snr_delta,
        'avg_high_freq_energy': avg_hf_energy
    }

def evaluate_cm(model, clean_loader, poisoned_loader, device, class_names=None, figsize=(10, 10), save_path="confusion_matrix.png", normalize=False):
    model.eval()
    model.to(device)

    def _iter_targets_preds(loader):
        all_targets, all_preds = [], []
        with torch.no_grad():
            for batch in loader:
                x, y = batch[0], batch[1]
                x = x.to(device)
                y = y.to(device)
                logits = model(x)
                pred = logits.argmax(dim=1)
                all_targets.append(y.cpu().numpy())
                all_preds.append(pred.cpu().numpy())
        return np.concatenate(all_targets), np.concatenate(all_preds)

    clean_targets, clean_preds = _iter_targets_preds(clean_loader)
    poison_targets, poison_preds = _iter_targets_preds(poisoned_loader)

    clean_cm = confusion_matrix(clean_targets, clean_preds)
    poisoned_cm = confusion_matrix(poison_targets, poison_preds)

    if normalize:
        clean_cm_plot = clean_cm / (clean_cm.sum(axis=1, keepdims=True) + 1e-12)
        poisoned_cm_plot = poisoned_cm / (poisoned_cm.sum(axis=1, keepdims=True) + 1e-12)
        fmt = ".2f"
    else:
        clean_cm_plot = clean_cm
        poisoned_cm_plot = poisoned_cm
        fmt = "d"

    fig = plt.figure(figsize=figsize)
    fig.suptitle("Confusion Matrix Analysis", fontsize=16, fontweight='bold')
    plt.subplot(1, 2, 1)
    sns.heatmap(clean_cm_plot, annot=True, fmt=fmt, cmap="Blues")
    plt.title("Clean Test Set", fontsize=14, fontweight='bold')
    
    plt.subplot(1, 2, 2)
    sns.heatmap(poisoned_cm_plot, annot=True, fmt=fmt, cmap="Reds")
    plt.title("Poisoned Test Set", fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()

def make_poisoned_loader_from_clean(attack, clean_loader, device):
    for batch in clean_loader:
        x, y = batch[0], batch[1]
        x = x.to(device)
        with torch.no_grad():
            poisoned_x, _ = attack.generate_trigger(x)
        yield poisoned_x.detach().cpu(), y
