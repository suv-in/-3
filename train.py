#!/usr/bin/env python3
"""
植物分类模型训练脚本
"""

import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from model import create_model
from utils import Config, setup_logging, get_transform, create_label_mapping, save_config

class EarlyStopping:
    """早停机制"""
    
    def __init__(self, patience=10, min_delta=0.001, restore_best_weights=True):
        self.patience = patience
        self.min_delta = min_delta
        self.restore_best_weights = restore_best_weights
        self.counter = 0
        self.best_loss = None
        self.best_accuracy = None
        self.best_model_state = None
        self.early_stop = False
    
    def __call__(self, val_loss, val_accuracy, model):
        if self.best_loss is None:
            self.best_loss = val_loss
            self.best_accuracy = val_accuracy
            if self.restore_best_weights:
                self.best_model_state = model.state_dict().copy()
        elif val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.best_accuracy = val_accuracy
            self.counter = 0
            if self.restore_best_weights:
                self.best_model_state = model.state_dict().copy()
        elif val_accuracy > self.best_accuracy + self.min_delta:
            self.best_loss = val_loss
            self.best_accuracy = val_accuracy
            self.counter = 0
            if self.restore_best_weights:
                self.best_model_state = model.state_dict().copy()
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
                if self.restore_best_weights and self.best_model_state is not None:
                    model.load_state_dict(self.best_model_state)
        
        return self.early_stop

class PlantDataset:
    """植物图像数据集"""
    
    def __init__(self, img_dir, label_file, transform=None):
        self.img_dir = img_dir
        self.img_labels = []
        self.transform = transform
        self.label_mapping = {}
        self.reverse_mapping = {}
        
        # 创建标签映射
        self.label_mapping, self.reverse_mapping = create_label_mapping(label_file)
        
        # 读取标签文件
        with open(label_file, 'r', encoding='utf-8') as f:
            reader = csv.reader(f)
            next(reader)  # 跳过头部
            for row in reader:
                if len(row) >= 2:
                    img_name, label = row[0], int(row[1])
                    img_path = os.path.join(img_dir, img_name)
                    if os.path.exists(img_path):
                        # 应用标签映射
                        mapped_label = self.label_mapping[label]
                        self.img_labels.append((img_name, mapped_label))
        
        self.logger = setup_logging()
        self.logger.info(f"✅ 加载了 {len(self.img_labels)} 个训练样本")
    
    def __len__(self):
        return len(self.img_labels)
    
    def __getitem__(self, idx):
        img_name, label = self.img_labels[idx]
        img_path = os.path.join(self.img_dir, img_name)
        
        try:
            image = Image.open(img_path).convert('RGB')
            if self.transform:
                image = self.transform(image)
            return image, label
        except Exception as e:
            self.logger.warning(f"⚠️ 加载图像失败 {img_path}: {e}")
            # 返回一个空白图像
            return torch.zeros(3, 224, 224), label

def train():
    """训练函数"""
    logger = setup_logging()
    logger.info("🚀 开始训练植物分类模型...")
    
    # 配置参数
    config = Config()
    
    # 初始化早停机制
    early_stopping = EarlyStopping(
        patience=config.patience,  # 容忍轮数
        min_delta=config.min_delta,  # 最小改进阈值
        restore_best_weights=True  # 恢复最佳权重
    )
    
    # 创建完整数据集
    full_dataset = PlantDataset(
        img_dir='/workspace/train',
        label_file='/workspace/train_labels00000.csv',
        transform=get_transform(config.img_size, is_train=True)
    )
    
    if len(full_dataset) == 0:
        logger.error("❌ 没有找到有效数据，训练终止")
        return
    
    # 分割训练集和验证集（80%训练，20%验证）
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(
        full_dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(42)  # 固定随机种子
    )
    
    # 为验证集设置不同的变换
    val_dataset.dataset.transform = get_transform(config.img_size, is_train=False)
    
    logger.info(f"📊 数据集分割: 训练集 {len(train_dataset)} 样本, 验证集 {len(val_dataset)} 样本")
    
    # 创建数据加载器（优化GPU使用率）
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=config.batch_size * 4,  # 增加批处理大小
        shuffle=True,
        num_workers=8,  # 增加数据加载线程
        pin_memory=True,  # 启用内存锁定
        persistent_workers=True,  # 保持工作进程
        prefetch_factor=2  # 预取因子
    )
    
    val_dataloader = DataLoader(
        val_dataset,
        batch_size=config.batch_size * 4,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )
    
    # 创建模型
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = create_model(config.to_dict())
    model = model.to(device)
    
    # 优化器和损失函数
    criterion = nn.CrossEntropyLoss(label_smoothing=config.label_smoothing)  # 标签平滑
    optimizer = optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    
    # 混合精度训练
    scaler = GradScaler() if device.type == 'cuda' else None
    
    # 改进的余弦退火学习率调度器
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, 
        T_max=config.num_epochs,  # 整个训练周期的余弦退火
        eta_min=1e-7  # 最小学习率
    )
    
    logger.info(f"📊 训练配置（GPU优化版）:")
    logger.info(f"  设备: {device}")
    logger.info(f"  批次大小: {config.batch_size * 4}")
    logger.info(f"  学习率: {config.learning_rate}")
    logger.info(f"  总轮数: {config.num_epochs}")
    logger.info(f"  类别数: {config.num_classes}")
    logger.info(f"  混合精度训练: {scaler is not None}")
    logger.info(f"  数据加载线程: 8")
    
    def validate(model, dataloader, criterion, device):
        """验证函数"""
        model.eval()
        val_loss = 0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for data, target in dataloader:
                data, target = data.to(device, non_blocking=True), target.to(device, non_blocking=True)
                
                if scaler:
                    with autocast():
                        output = model(data)
                        loss = criterion(output, target)
                else:
                    output = model(data)
                    loss = criterion(output, target)
                
                val_loss += loss.item()
                _, predicted = output.max(1)
                total += target.size(0)
                correct += predicted.eq(target).sum().item()
        
        val_loss /= len(dataloader)
        val_accuracy = 100. * correct / total if total > 0 else 0
        
        model.train()
        return val_loss, val_accuracy
    
    # 训练循环（GPU优化）
    model.train()
    best_acc = 0.0
    
    for epoch in range(config.num_epochs):
        total_loss = 0
        correct = 0
        total = 0
        epoch_start_time = time.time()
        
        for batch_idx, (data, target) in enumerate(train_dataloader):
            batch_start_time = time.time()
            data, target = data.to(device, non_blocking=True), target.to(device, non_blocking=True)
            
            optimizer.zero_grad()
            
            # 混合精度训练
            if scaler:
                with autocast():
                    output = model(data)
                    loss = criterion(output, target)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                output = model(data)
                loss = criterion(output, target)
                loss.backward()
                optimizer.step()
            
            total_loss += loss.item()
            _, predicted = output.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()
            
            batch_time = time.time() - batch_start_time
            
            if batch_idx % 10 == 0:
                accuracy = 100. * correct / total if total > 0 else 0
                
                # GPU使用率监控（安全版本）
                if device.type == 'cuda':
                    try:
                        gpu_memory = torch.cuda.memory_allocated() / 1024**3  # GB
                        # 安全的GPU利用率获取
                        gpu_util = 0
                        try:
                            import pynvml
                            pynvml.nvmlInit()
                            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
                            gpu_util = pynvml.nvmlDeviceGetUtilizationRates(handle).gpu
                            pynvml.nvmlShutdown()
                        except:
                            gpu_util = 0
                        
                        logger.info(f'Epoch: {epoch+1}/{config.num_epochs}, '
                                  f'Batch: {batch_idx}/{len(train_dataloader)}, '
                                  f'Loss: {loss.item():.4f}, '
                                  f'Acc: {accuracy:.2f}%, '
                                  f'Time: {batch_time:.3f}s, '
                                  f'GPU: {gpu_memory:.1f}GB/{gpu_util}%')
                    except Exception as e:
                        logger.info(f'Epoch: {epoch+1}/{config.num_epochs}, '
                                  f'Batch: {batch_idx}/{len(train_dataloader)}, '
                                  f'Loss: {loss.item():.4f}, '
                                  f'Acc: {accuracy:.2f}%, '
                                  f'Time: {batch_time:.3f}s')
                else:
                    logger.info(f'Epoch: {epoch+1}/{config.num_epochs}, '
                              f'Batch: {batch_idx}/{len(train_dataloader)}, '
                              f'Loss: {loss.item():.4f}, '
                              f'Acc: {accuracy:.2f}%, '
                              f'Time: {batch_time:.3f}s')
        
        # 验证阶段
        val_loss, val_accuracy = validate(model, val_dataloader, criterion, device)
        
        train_accuracy = 100. * correct / total
        avg_loss = total_loss / len(train_dataloader)
        epoch_time = time.time() - epoch_start_time
        
        # 学习率调度
        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]
        
        # 早停机制检查
        if early_stopping(val_loss, val_accuracy, model):
            logger.info(f"🛑 早停触发! 在 {epoch+1} 轮停止训练")
            logger.info(f"   最佳验证损失: {early_stopping.best_loss:.4f}")
            logger.info(f"   最佳验证准确率: {early_stopping.best_accuracy:.2f}%")
            break
        
        # 保存最佳模型（基于验证集准确率）
        if val_accuracy > best_acc:
            best_acc = val_accuracy
            os.makedirs('../model', exist_ok=True)
            torch.save(model.state_dict(), '../model/best_model.pth')
            
            # 保存配置和标签映射
            config_dict = config.to_dict()
            config_dict['label_mapping'] = {str(k): v for k, v in full_dataset.label_mapping.items()}
            config_dict['reverse_mapping'] = {str(k): v for k, v in full_dataset.reverse_mapping.items()}
            save_config(config_dict, '../model/config.json')
            logger.info(f"💾 保存最佳模型，验证准确率: {val_accuracy:.2f}%")
            logger.info(f"💾 保存标签映射: {len(full_dataset.label_mapping)} 类映射到 {len(set(full_dataset.label_mapping.values()))} 类")
        
        # GPU性能统计
        if device.type == 'cuda':
            gpu_memory = torch.cuda.max_memory_allocated() / 1024**3  # GB
            torch.cuda.reset_peak_memory_stats()
            logger.info(f'✅ Epoch {epoch+1}完成 - 训练损失: {avg_loss:.4f}, 训练准确率: {train_accuracy:.2f}%')
            logger.info(f'  验证损失: {val_loss:.4f}, 验证准确率: {val_accuracy:.2f}%, 时间: {epoch_time:.1f}s')
            logger.info(f'  学习率: {current_lr:.6f}, GPU峰值: {gpu_memory:.1f}GB, 早停计数: {early_stopping.counter}/{early_stopping.patience}')
        else:
            logger.info(f'✅ Epoch {epoch+1}完成 - 训练损失: {avg_loss:.4f}, 训练准确率: {train_accuracy:.2f}%')
            logger.info(f'  验证损失: {val_loss:.4f}, 验证准确率: {val_accuracy:.2f}%, 时间: {epoch_time:.1f}s')
            logger.info(f'  学习率: {current_lr:.6f}, 早停计数: {early_stopping.counter}/{early_stopping.patience}')
    
    logger.info(f"🎉 训练完成! 最佳验证准确率: {best_acc:.2f}%")
    logger.info(f"📊 早停统计: 最终轮数 {epoch+1}, 容忍计数 {early_stopping.counter}")

if __name__ == "__main__":
    train()