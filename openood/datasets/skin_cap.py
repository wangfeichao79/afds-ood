import os
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset

class SkinCAPDataset(Dataset):
    def __init__(self, root_dir, split='train', transform=None):
        """
        SkinCAP 数据集类（19 类版本）
        """
        self.root_dir = root_dir
        self.split = split
        self.transform = transform
        
        # 检查元数据文件是否存在
        metadata_path = os.path.join(root_dir, 'metadata.csv')
        if not os.path.exists(metadata_path):
            raise FileNotFoundError(
                f"元数据文件不存在: {metadata_path}\n"
                "请先运行 scripts/create_skin_cap_metadata.py 创建元数据文件"
            )
        
        # 读取数据集元数据
        self.metadata = pd.read_csv(metadata_path)
        
        # 根据分割筛选数据
        if split == 'train':
            self.data = self.metadata[self.metadata['split'] == 'train']
        elif split == 'val':
            self.data = self.metadata[self.metadata['split'] == 'val']
        elif split == 'test':
            self.data = self.metadata[self.metadata['split'] == 'test']
        else:
            raise ValueError(f"Invalid split: {split}. Must be 'train', 'val', or 'test'")
        
        # 创建类别映射
        self.classes = sorted(self.metadata['sample_type'].unique())
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}
        
        print(f"SkinCAP {split} 数据集: {len(self.data)} 个样本, {len(self.classes)} 个类别")
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        img_name = os.path.join(self.root_dir, 'images', self.data.iloc[idx]['image_id'])
        
        # 检查图像文件是否存在
        if not os.path.exists(img_name):
            raise FileNotFoundError(f"图像文件不存在: {img_name}")
        
        image = Image.open(img_name).convert('RGB')
        
        # 使用样本类型作为标签
        sample_type = self.data.iloc[idx]['sample_type']
        label = self.class_to_idx[sample_type]
        
        if self.transform:
            image = self.transform(image)
        
        return image, label, idx
    
    def get_label(self, idx):
        sample_type = self.data.iloc[idx]['sample_type']
        return self.class_to_idx[sample_type]
    
    def get_class_names(self):
        return self.classes
