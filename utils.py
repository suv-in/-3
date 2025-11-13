import os
import csv
import json
import logging
from PIL import Image, ImageFile
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms

# 允许加载截断的图像
ImageFile.LOAD_TRUNCATED_IMAGES = True

class Config:
    """配置类"""
    
    def __init__(self):
        self.img_size = 224
        self.batch_size = 32
        self.num_epochs = 50
        self.learning_rate = 0.001
        self.weight_decay = 0.0001
        self.num_classes = 100
        self.model_name = 'mobilenet_v3_small'
        self.momentum = 0.9
        self.nesterov = True
        self.label_smoothing = 0.1
        self.patience = 10
        self.min_delta = 0.001
    
    def to_dict(self):
        return {
            'img_size': self.img_size,
            'batch_size': self.batch_size,
            'num_epochs': self.num_epochs,
            'learning_rate': self.learning_rate,
            'weight_decay': self.weight_decay,
            'num_classes': self.num_classes,
            'model_name': self.model_name,
            'momentum': self.momentum,
            'nesterov': self.nesterov,
            'label_smoothing': self.label_smoothing,
            'patience': self.patience,
            'min_delta': self.min_delta
        }

def setup_logging(log_file='training.log'):
    """设置日志"""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)

def get_transform(img_size=224, is_train=True):
    """获取数据预处理变换"""
    if is_train:
        return transforms.Compose([
            transforms.Resize((img_size + 32, img_size + 32)),
            transforms.RandomCrop((img_size, img_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.2),
            transforms.RandomRotation(degrees=20),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
            transforms.RandomGrayscale(p=0.1),
            transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    else:
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

def create_label_mapping(label_file):
    """创建标签映射"""
    labels_set = set()
    
    with open(label_file, 'r', encoding='utf-8') as f:
        reader = csv.reader(f)
        next(reader)  # 跳过头部
        for row in reader:
            if len(row) >= 2:
                label = int(row[1])
                labels_set.add(label)
    
    # 创建映射
    sorted_labels = sorted(labels_set)
    label_mapping = {old_label: new_label for new_label, old_label in enumerate(sorted_labels)}
    reverse_mapping = {new_label: old_label for old_label, new_label in label_mapping.items()}
    
    return label_mapping, reverse_mapping

def save_config(config, filepath):
    """保存配置到JSON文件"""
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(config, f, indent=2, ensure_ascii=False)

def load_config(filepath):
    """从JSON文件加载配置"""
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)