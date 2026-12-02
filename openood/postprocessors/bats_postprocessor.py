from typing import Any
import numpy as np
import torch
import torch.nn as nn
from torchvision import models  # 新增模型导入
from tqdm import tqdm

from .base_postprocessor import BasePostprocessor
from typing import Any
import torch
import torch.nn as nn
from torchvision import models  # 新增关键导入
from tqdm import tqdm
from openood.networks.resnet50 import ResNet50
from torchvision.models import ResNet50_Weights


class BATSPostprocessor(BasePostprocessor):
    def __init__(self, config, feature_extractor):
        super().__init__(config)
        # 动态类型检查
        if not isinstance(feature_extractor, nn.Module):
            raise TypeError(f"feature_extractor应为nn.Module，但收到 {type(feature_extractor)}")
        self.feature_extractor = feature_extractor
        self.args = config.postprocessor.postprocessor_args
        self.lam = self.args.lam  # 确保配置参数路径正确

        # 特征提取器初始化（关键修复）
        self.feature_extractor = ResNet50()
        self.feature_extractor = nn.Sequential(
            *list(self.feature_extractor.children())[:-2]  # 移除最后两层
        )

        # 设备与模式设置
        self.feature_extractor.eval()
        self.feature_extractor.requires_grad_(False)
        self.feature_extractor = self.feature_extractor.to('cuda')

        # 统计量存储
        self.id_mean = None
        self.id_var = None
        self.lam = self.args.get('lam', 3.0)  # 默认lambda=3.0
        self.setup_flag = False

    # def postprocess(self, net, data):
    #     # 显式设备同步
    #     data = data.to(next(self.feature_extractor.parameters()).device)
    #
    #     # 实际处理逻辑（示例）
    #     with torch.no_grad():
    #         features = self.feature_extractor(data)
    #         conf = torch.norm(features, p=2, dim=1)  # 示例：用L2范数作为置信度
    #     return None, conf  # 根据实际需求调整

    # def setup(self, net: nn.Module, id_loader_dict, ood_loader_dict):
    #     if not self.setup_flag:
    #         self.feature_extractor = self.feature_extractor.to('cuda')
    #
    #         all_features = []
    #         with torch.no_grad():
    #             for batch in tqdm(id_loader_dict['val'], desc="提取ID特征"):
    #                 data = batch['data'].cuda()
    #                 features = self.feature_extractor(data)
    #                 features = nn.functional.adaptive_avg_pool2d(features, (1, 1))
    #                 all_features.append(features.squeeze())
    #
    #         all_features = torch.cat(all_features, dim=0)
    #         self.id_mean = all_features.mean(dim=0)
    #         self.id_var = all_features.var(dim=0)
    #         self.setup_flag = True
    #         lower = self.id_mean - self.lam * self.id_var
    #         upper = self.id_mean + self.lam * self.id_var
    #         # new_features = torch.clamp(all_features, min=lower, max=upper)
    #         return lower, upper

    # def setup(self, data):
    #     if not self.setup_flag:
    #         with torch.no_grad():
    #             data = data.cuda()
    #             features = self.feature_extractor(data)
    #             features = nn.functional.adaptive_avg_pool2d(features, (1, 1))
    #
    #         self.id_mean = features.mean(dim=0)
    #         self.id_var = features.var(dim=0)
    #         self.setup_flag = True
    #         lower = self.id_mean - self.lam * self.id_var
    #         upper = self.id_mean + self.lam * self.id_var
    #         new_features = torch.clamp(features, min=lower, max=upper)
    #         return new_features

    # def postprocess(self, net: nn.Module, data: Any):
    #     # 设备对齐检查
    #     if data.device != next(self.feature_extractor.parameters()).device:
    #         data = data.to(next(self.feature_extractor.parameters()).device)
    #
    #     # 特征提取
    #     with torch.no_grad():
    #         features = self.feature_extractor(data)
    #         features = nn.functional.adaptive_avg_pool2d(features, (1, 1)).squeeze()
    #
    #     # 计算截断边界
    #     std = torch.sqrt(self.id_var)
    #     lower = self.id_mean - self.lam * std
    #     upper = self.id_mean + self.lam * std
    #
    #     # 应用截断
    #     truncated = torch.clamp(features, min=lower, max=upper)
    #
    #     # 计算异常分数
    #     anomaly_score = torch.norm(features - truncated, p=2, dim=1)
    #     return data.argmax(1), -anomaly_score  # 返回预测和置信度

    def set_hyperparam(self, hyperparam: list):
        """设置截断系数λ"""
        self.lam = hyperparam[0]
        print(f'BATS截断系数更新为λ={self.lam}')

    def get_hyperparam(self):
        return self.lam
