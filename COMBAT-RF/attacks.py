import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
from tqdm import tqdm
from models import UNet1D, ResNet18_1D, VGG13_1D, RegNet1D
from utils import DCTProcessor1D

class COMBATAttack:
    def __init__(self, target_class=0, eta=10/255, lambda_l2=0.001, lambda_d=0.3,
                 r=0.5, signal_length=1024, device='cuda', cutoff_ratio=0.65,
                 blur_kernel_size=0, blur_sigma=1.0):
        self.target_class = target_class
        self.eta = eta
        self.lambda_l2 = lambda_l2
        self.lambda_d = lambda_d
        self.r = r
        self.signal_length = signal_length
        self.device = device

        self.generator = UNet1D(in_channels=2, out_channels=2).to(device)
        self.cutoff_ratio = float(cutoff_ratio)
        self.blur_kernel_size = int(blur_kernel_size)
        self.blur_sigma = float(blur_sigma)
        self.dct_processor = DCTProcessor1D(signal_length=signal_length, device=device, cutoff_ratio=self.cutoff_ratio)
        print(f"COMBAT Attack initialized: target_class={target_class}, eta={eta:.4f}, cutoff_ratio={self.cutoff_ratio:.3f}")

    def set_cutoff_ratio(self, cutoff_ratio: float):
        self.cutoff_ratio = float(cutoff_ratio)
        if hasattr(self, 'dct_processor') and self.dct_processor is not None:
            self.dct_processor.cutoff_ratio = self.cutoff_ratio

    @staticmethod
    def _resolve_base_dataset_and_indices(dataset):
        from torch.utils.data import Subset
        if isinstance(dataset, Subset):
            return dataset.dataset, list(dataset.indices)
        return dataset, list(range(len(dataset)))

    def set_fixed_poison_set(self, dataset, poison_rate: float, seed: int = 42):
        base_ds, base_indices = self._resolve_base_dataset_and_indices(dataset)
        # 兼容性：检查 dataset 是否返回 label
        # 假设 __getitem__ 返回 (data, label, ...)
        
        # 这种检查方式比较慢，优化：只检查部分或者假设 dataset 是我们已知的类型
        # 这里假设 base_ds 具有 samples 列表 (path, label_idx) 或类似结构
        # 针对 ADSB_Dataset_Poison: samples 是 [(path, idx), ...]
        # 针对 OracleHDF5_Dataset: samples 是 [(h5_idx, label), ...]
        
        candidate = []
        if hasattr(base_ds, 'samples'):
             for i in base_indices:
                 _, label_idx = base_ds.samples[i] # 假设第二个元素总是 label
                 if int(label_idx) == int(self.target_class):
                     candidate.append(i)
        else:
            print("Warning: Dataset structure not recognized for fast filtering. Fallback needed or implement 'samples' attribute.")
            return

        total_n = len(base_indices)
        num_target = len(candidate)
        num_poison = int(num_target * float(poison_rate))

        if num_poison > 0:
            rng = np.random.default_rng(seed)
            selected = rng.choice(np.array(candidate, dtype=np.int64), size=num_poison, replace=False)
            self.fixed_poison_set = set(int(x) for x in selected.tolist())
        else:
            self.fixed_poison_set = set()

        print(f"[Fixed Pc] total={total_n}, target_candidates={num_target}, |Pc|={len(self.fixed_poison_set)} (p_in_target={poison_rate})")

    def create_gaussian_kernel(self, kernel_size=3, sigma=1.0):
        kernel = torch.exp(-torch.arange(-kernel_size//2, kernel_size//2+1).float()**2 / (2*sigma**2))
        kernel = kernel / kernel.sum()
        return kernel.view(1, 1, -1).to(self.device)

    def apply_gaussian_blur_1d(self, x, kernel_size=3, sigma=1.0):
        kernel = self.create_gaussian_kernel(kernel_size, sigma)
        batch_size, channels, length = x.shape
        blurred = torch.zeros_like(x)
        for c in range(channels):
            blurred[:, c:c+1, :] = F.conv1d(x[:, c:c+1, :], kernel, padding=kernel_size//2)
        return blurred

    def generate_trigger(self, x):
        batch_size, channels, length = x.shape
        noise = self.generator(x)
        filtered_noise = self.dct_processor.low_pass_filter(noise, cutoff_ratio=self.cutoff_ratio)
        scaled_noise = self.eta * filtered_noise

        if self.blur_kernel_size is not None and self.blur_kernel_size > 1:
            scaled_noise = self.apply_gaussian_blur_1d(
                scaled_noise, kernel_size=self.blur_kernel_size, sigma=self.blur_sigma
            )
        poisoned = x + scaled_noise
        return poisoned, scaled_noise

    def compute_losses(self, generator, surrogate_model, clean_model, x, y, poisoned_indices=None):
        batch_size = x.size(0)
        poisoned_x, trigger = self.generate_trigger(x)
        non_target_mask = (y != self.target_class)
        
        if non_target_mask.any():
            pred_surrogate = surrogate_model(poisoned_x[non_target_mask])
            loss_attack = F.cross_entropy(pred_surrogate, torch.full((pred_surrogate.size(0),), self.target_class, device=self.device))
        else:
            pred_surrogate = surrogate_model(poisoned_x)
            loss_attack = F.cross_entropy(pred_surrogate, torch.full((batch_size,), self.target_class, device=self.device))

        loss_l2 = torch.norm(trigger, p=2) / batch_size if batch_size > 0 else torch.tensor(0.0, device=self.device)
        pred_clean = clean_model(poisoned_x)
        target_mask_avoid = (y == self.target_class)
        if target_mask_avoid.any():
            loss_avoid = F.cross_entropy(pred_clean[target_mask_avoid], y[target_mask_avoid])
        else:
            loss_avoid = torch.tensor(0.0, device=self.device)
            
        total_loss = loss_attack + self.lambda_l2 * loss_l2 + self.lambda_d * loss_avoid
        return total_loss, loss_attack, loss_l2, loss_avoid

    def train_generator(self, generator, surrogate_model, clean_model, dataloader,
                        optimizer, num_epochs=3, target_class=0, poison_rate=0.05):
        generator.train()
        surrogate_model.eval()
        clean_model.eval()

        for epoch in range(num_epochs):
            total_loss = 0
            for batch in dataloader:
                if len(batch) >= 3:
                     x, y, batch_indices = batch[0], batch[1], batch[2]
                else: 
                     x, y = batch[0], batch[1]
                     batch_indices = None
                
                x, y = x.to(self.device), y.to(self.device)
                
                poison_indices = [] # Logic for specific poison indices simplified for brevity as it was complex in original
                
                optimizer.zero_grad()
                loss, _, _, _ = self.compute_losses(generator, surrogate_model, clean_model, x, y, poison_indices)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()

    def train_surrogate(self, surrogate_model, generator, dataloader, optimizer, num_epochs=2, poison_rate=0.05):
        surrogate_model.train()
        generator.eval()
        criterion = nn.CrossEntropyLoss()
        
        for epoch in range(num_epochs):
            for batch in dataloader:
                if len(batch) >= 3:
                     x, y, batch_indices = batch[0], batch[1], batch[2]
                else: 
                     x, y = batch[0], batch[1]
                     batch_indices = None
                
                x, y = x.to(self.device), y.to(self.device)

                # 简单随机投毒逻辑 (适配 batch)
                target_mask = (y == self.target_class)
                target_indices = torch.where(target_mask)[0]
                num_target = len(target_indices)
                num_poison = int(num_target * poison_rate)
                
                x_combined = x.clone()
                if num_poison > 0:
                    perm = torch.randperm(num_target)
                    poison_idx = target_indices[perm[:num_poison]]
                    with torch.no_grad():
                        poisoned_x, _ = self.generate_trigger(x[poison_idx])
                    x_combined[poison_idx] = poisoned_x

                optimizer.zero_grad()
                outputs = surrogate_model(x_combined)
                loss = criterion(outputs, y)
                loss.backward()
                optimizer.step()

    def alternated_training(self, clean_model, train_loader, num_classes=10, num_epochs=20,
                            poison_rate=0.05, lr_g=0.001, lr_s=0.01, surrogate_arch=None):
        if surrogate_arch is None: surrogate_model = ResNet18_1D(num_classes=num_classes).to(self.device)
        else: surrogate_model = surrogate_arch(num_classes=num_classes).to(self.device)

        g_optimizer = optim.AdamW(self.generator.parameters(), lr=lr_g)
        s_optimizer = optim.AdamW(surrogate_model.parameters(), lr=lr_s, weight_decay=5e-4)

        for epoch in range(num_epochs):
            self.train_generator(self.generator, surrogate_model, clean_model, train_loader, g_optimizer, num_epochs=1, target_class=self.target_class, poison_rate=poison_rate)
            self.train_surrogate(surrogate_model, self.generator, train_loader, s_optimizer, num_epochs=1, poison_rate=poison_rate)
        return surrogate_model

    def create_poisoned_dataset(self, dataset, poison_rate=0.05, poison_set=None, seed=42):
        poisoned_data = []
        poisoned_labels = []
        base_indices = []
        denorm_params_list = []

        for i in range(len(dataset)):
            item = dataset[i]
            x = item[0]
            label = item[1]
            idx = item[2] if len(item) > 2 else i
            if len(item) > 3:
                denorm_params_list.append(item[3])
            else:
                denorm_params_list.append(torch.tensor([1.0, 0.0, 0.0]))
            
            poisoned_data.append(x)
            poisoned_labels.append(label)
            base_indices.append(int(idx))

        if poison_set is None: poison_set = getattr(self, 'fixed_poison_set', None)
        
        target_positions = [i for i, lab in enumerate(poisoned_labels) if int(lab) == int(self.target_class)]
        
        if poison_set is not None and len(poison_set) > 0:
             poison_positions = [i for i, bi in enumerate(base_indices) if int(bi) in poison_set]
             poison_positions = [i for i in poison_positions if i in target_positions]
        else:
             num_poison = min(int(float(poison_rate) * len(target_positions)), len(target_positions))
             if num_poison > 0:
                rng = np.random.default_rng(seed)
                poison_positions = rng.choice(np.array(target_positions, dtype=np.int64), size=num_poison, replace=False).tolist()
             else: poison_positions = []

        poisoned_data = [item.clone() for item in poisoned_data]
        for pos in tqdm(poison_positions, desc="Generating poisoned samples"):
            x = poisoned_data[pos].unsqueeze(0).to(self.device)
            with torch.no_grad():
                poisoned_x, _ = self.generate_trigger(x)
            poisoned_data[pos] = poisoned_x.squeeze().cpu().clone()

        return poisoned_data, poisoned_labels, denorm_params_list

class EnsembleCOMBATAttack(COMBATAttack):
    def __init__(self, target_class=0, eta=0.2, lambda_l2=0.001, lambda_d=0.3,
                 r=0.5, signal_length=200, device='cuda', cutoff_ratio=0.65,
                 blur_kernel_size=0, blur_sigma=1.0,
                 diversity_prob=0.8, snr_limit_db=3.0):
        super().__init__(target_class, eta, lambda_l2, lambda_d, r, signal_length,
                         device, cutoff_ratio, blur_kernel_size, blur_sigma)
        self.diversity_prob = diversity_prob
        self.snr_limit_db = snr_limit_db

    def apply_channel_effects(self, x, phase_range=(-np.pi, np.pi), noise_std=0.01):
        if torch.rand(1).item() > self.diversity_prob: return x
        B, C, L = x.shape
        phi = torch.empty(B, 1, 1, device=self.device).uniform_(*phase_range)
        cos_val = torch.cos(phi)
        sin_val = torch.sin(phi)
        x_rot_re = x[:, 0:1, :] * cos_val - x[:, 1:2, :] * sin_val
        x_rot_im = x[:, 0:1, :] * sin_val + x[:, 1:2, :] * cos_val
        x_aug = torch.cat([x_rot_re, x_rot_im], dim=1)
        noise = torch.randn_like(x_aug) * noise_std
        return x_aug + noise

    def compute_ensemble_losses(self, generator, surrogate_models_list, clean_model, x, y):
        batch_size = x.size(0)
        poisoned_x, trigger = self.generate_trigger(x)
        poisoned_x_aug = self.apply_channel_effects(poisoned_x)
        
        total_attack_loss = 0.0
        non_target_mask = (y != self.target_class)
        
        valid_inputs = poisoned_x_aug if not non_target_mask.any() else poisoned_x_aug[non_target_mask]
        target_labels = torch.full((valid_inputs.size(0),), self.target_class, device=self.device)
        
        for surr_model in surrogate_models_list:
            pred = surr_model(valid_inputs)
            total_attack_loss += F.cross_entropy(pred, target_labels)
            
        avg_attack_loss = total_attack_loss / len(surrogate_models_list)
        loss_l2 = torch.norm(trigger, p=2) / batch_size
        
        pred_clean = clean_model(poisoned_x)
        target_mask_avoid = (y == self.target_class)
        loss_avoid = F.cross_entropy(pred_clean[target_mask_avoid], y[target_mask_avoid]) if target_mask_avoid.any() else torch.tensor(0.0, device=self.device)
        
        total_loss = avg_attack_loss + self.lambda_l2 * loss_l2 + self.lambda_d * loss_avoid
        return total_loss, avg_attack_loss, loss_l2, loss_avoid

    def train_generator_ensemble(self, generator, surrogate_models_list, clean_model, dataloader, optimizer):
        generator.train()
        clean_model.eval() 
        for m in surrogate_models_list: m.eval()
        total_loss_avg = 0
        from tqdm import tqdm
        for batch in tqdm(dataloader, desc="Training Generator", leave=False):
            x, y = batch[0].to(self.device), batch[1].to(self.device)
            optimizer.zero_grad()
            loss, _, _, _ = self.compute_ensemble_losses(generator, surrogate_models_list, clean_model, x, y)
            loss.backward()
            optimizer.step()
            total_loss_avg += loss.item()
        return total_loss_avg / len(dataloader)

    def train_surrogates_ensemble(self, surrogate_models_list, generator, dataloader, optimizers_list, poison_rate):
        generator.eval()
        criterion = nn.CrossEntropyLoss()
        for m in surrogate_models_list: m.train()
        
        total_losses = [0.0] * len(surrogate_models_list)
        total_correct = [0] * len(surrogate_models_list)
        total_samples = 0
        from tqdm import tqdm
        for batch in tqdm(dataloader, desc="Training Surrogates", leave=False):
            x, y = batch[0].to(self.device), batch[1].to(self.device)
            target_mask = (y == self.target_class)
            target_indices = torch.where(target_mask)[0]
            num_poison = int(len(target_indices) * poison_rate)
            
            x_combined = x.clone()
            if num_poison > 0:
                perm = torch.randperm(len(target_indices))
                poison_idx = target_indices[perm[:num_poison]]
                with torch.no_grad():
                     p_x, _ = self.generate_trigger(x[poison_idx])
                     x_combined[poison_idx] = p_x
            
            total_samples += y.size(0)
            for i, model in enumerate(surrogate_models_list):
                opt = optimizers_list[i]
                opt.zero_grad()
                outputs = model(x_combined)
                loss = criterion(outputs, y)
                loss.backward()
                opt.step()
                
                total_losses[i] += loss.item() * y.size(0)
                _, pred = torch.max(outputs.data, 1)
                total_correct[i] += (pred == y).sum().item()
                
        return [l / total_samples for l in total_losses], [100.0 * c / total_samples for c in total_correct]

    def alternated_training_ensemble(self, clean_model, train_loader, num_classes=10,
                                     num_epochs=20, poison_rate=0.05, lr_g=0.001, lr_s=0.01,
                                     surrogate_arch_list=None, test_loader=None, save_dir="analysis_plots"):
        if surrogate_arch_list is None: surrogate_arch_list = [ResNet18_1D, VGG13_1D, RegNet1D]
        surrogate_models = []
        surrogate_opts = []
        for Arch in surrogate_arch_list:
            model = Arch(num_classes=num_classes).to(self.device)
            surrogate_models.append(model)
            surrogate_opts.append(optim.AdamW(model.parameters(), lr=lr_s, weight_decay=5e-4))
        
        g_optimizer = optim.AdamW(self.generator.parameters(), lr=lr_g)
        
        # Tracking metrics for each surrogate
        surrogate_train_loss = {i: [] for i in range(len(surrogate_arch_list))}
        surrogate_train_acc = {i: [] for i in range(len(surrogate_arch_list))}
        surrogate_test_loss = {i: [] for i in range(len(surrogate_arch_list))}
        surrogate_test_acc = {i: [] for i in range(len(surrogate_arch_list))}
        
        from train import evaluate_model, plot_learning_curves, evaluate_cm_single
        import os
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)
            
        for epoch in range(num_epochs):
            loss_g = self.train_generator_ensemble(self.generator, surrogate_models, clean_model, train_loader, g_optimizer)
            s_losses, s_accs = self.train_surrogates_ensemble(surrogate_models, self.generator, train_loader, surrogate_opts, poison_rate)
            
            s_test_losses = []
            s_test_accs = []
            for i, model in enumerate(surrogate_models):
                surrogate_train_loss[i].append(s_losses[i])
                surrogate_train_acc[i].append(s_accs[i])
                if test_loader is not None:
                    test_acc, test_loss = evaluate_model(model, test_loader, device=self.device, return_loss=True)
                    s_test_losses.append(test_loss)
                    s_test_accs.append(test_acc)
                    surrogate_test_loss[i].append(test_loss)
                    surrogate_test_acc[i].append(test_acc)
            
            if test_loader is not None:
                s_str = ", ".join([f"S{i} TestAcc={s_test_accs[i]:.2f}%" for i in range(len(surrogate_models))])
            else:
                s_str = "No test loader"
                
            print(f"Epoch {epoch + 1}/{num_epochs} | Gen Loss: {loss_g:.4f} | {s_str}")
        
        # Plot curves and CM for each surrogate
        for i, Arch in enumerate(surrogate_arch_list):
            m_name = f"Surrogate_{Arch.__name__}"
            plot_learning_curves(surrogate_train_loss[i], surrogate_test_loss[i] if test_loader else [], 
                                 surrogate_train_acc[i], surrogate_test_acc[i] if test_loader else [], 
                                 save_path=os.path.join(save_dir, f"{m_name}_learning_curves.png"),
                                 title=m_name)
            if test_loader is not None:
                evaluate_cm_single(surrogate_models[i], test_loader, self.device, 
                                   save_path=os.path.join(save_dir, f"{m_name}_confusion_matrix.png"), 
                                   title=f"Confusion Matrix - {m_name}")
                                   
        return surrogate_models
