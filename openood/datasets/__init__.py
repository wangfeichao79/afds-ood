from .utils import get_dataloader, get_feature_dataloader, get_feature_opengan_dataloader, get_ood_dataloader
from .skin_cap import SkinCAPDataset

def get_dataset(dataset_name, split, **kwargs):
    """
    获取数据集实例
    
    参数:
        dataset_name (str): 数据集名称
        split (str): 数据集分割
        **kwargs: 其他参数
    """
    if dataset_name == 'skin_cap':
        return SkinCAPDataset(split=split, **kwargs)
    # 其他数据集处理保持不变
    # ...
