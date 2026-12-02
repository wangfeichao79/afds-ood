"""Adapted from: https://github.com/facebookresearch/odin."""
from typing import Any

import torch
import torch.nn as nn

from .base_postprocessor import BasePostprocessor
from openood.preprocessors.transform import normalization_dict


class ODINPostprocessor(BasePostprocessor):
    def __init__(self, config):
        super().__init__(config)
        self.args = self.config.postprocessor.postprocessor_args

        self.temperature = self.args.temperature
        self.noise = self.args.noise
        try:
            dataset_norm = normalization_dict[self.config.dataset.name]
            self.input_mean = dataset_norm[0]  # 均值，例如 [0.5071, 0.4867, 0.4408]
            self.input_std = dataset_norm[1]   # 标准差，例如 [0.2675, 0.2565, 0.2761]
        except KeyError:
            self.input_mean = [0.5, 0.5, 0.5]
            self.input_std = [0.5, 0.5, 0.5]
            print('No normalization found for dataset. Using default values.')
        self.args_dict = self.config.postprocessor.postprocessor_sweep

    def postprocess(self, net: nn.Module, data: Any):
        data.requires_grad = True
        output = net(data)

        # Calculating the perturbation we need to add, that is,
        # the sign of gradient of cross entropy loss w.r.t. input
        criterion = nn.CrossEntropyLoss()

        labels = output.detach().argmax(axis=1)

        # Using temperature scaling
        output = output / self.temperature

        loss = criterion(output, labels)
        loss.backward()

        # Normalizing the gradient to binary in {0, 1}
        gradient = torch.ge(data.grad.detach(), 0)
        gradient = (gradient.float() - 0.5) * 2

        # Scaling values taken from original code
        # 3D Data with one channel
        if gradient.shape[1] == 1 and len(gradient.shape) == 5:
            gradient[:, 0] = (gradient[:, 0]) / self.input_std[0]
        else: 
            gradient[:, 0] = (gradient[:, 0]) / self.input_std[0]
            gradient[:, 1] = (gradient[:, 1]) / self.input_std[1]
            gradient[:, 2] = (gradient[:, 2]) / self.input_std[2]

        # Adding small perturbations to images
        tempInputs = torch.add(data.detach(), gradient, alpha=-self.noise)
        output = net(tempInputs)
        
        # 1. 应用温度缩放
        scaled_output = output / self.temperature
        # 2. 使用 PyTorch 内置的稳定 softmax 函数计算概率
        prob = torch.softmax(scaled_output, dim=1)
        # 3. 置信度是最大概率，预测是其索引
        conf, pred = prob.max(dim=1)
        # Calculating the confidence after adding perturbations
        
        return pred, conf

    def set_hyperparam(self, hyperparam: list):
        self.temperature = hyperparam[0]
        self.noise = hyperparam[1]

    def get_hyperparam(self):
        return [self.temperature, self.noise]
