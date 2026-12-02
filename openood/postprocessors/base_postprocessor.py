from typing import Any
from tqdm import tqdm

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import logging
import openood.utils.comm as comm
from typing import Tuple, Any
import numpy as np  # 添加这一行
class BasePostprocessor:
    def __init__(self, config):


        self.config = config
        # 确保初始化 logger
        self.logger = logging.getLogger(self.__class__.__name__)
        self.logger.setLevel(logging.INFO)
        # 确保日志处理器存在
        if not self.logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
            handler.setFormatter(formatter)
            self.logger.addHandler(handler)
    def setup(self, net: nn.Module, id_loader_dict, ood_loader_dict):
        self.net = net
        self.logger.info("后处理器设置完成")

    @torch.no_grad()
    def postprocess(self, net: nn.Module, data: Any):
        output = net(data)
        score = torch.softmax(output, dim=1)
        conf, pred = torch.max(score, dim=1)
        return pred, conf

    def inference(self, net: nn.Module, data_loader: DataLoader, progress: bool = True) -> Tuple[
        np.ndarray, np.ndarray, np.ndarray]:

        """推理函数"""
        self.logger.info("开始推理过程...")
        pred_list, conf_list, label_list = [], [], []

        for batch in tqdm(data_loader, disable=not progress):
            data = batch['data'].cuda()
            label = batch['label'].cuda()

            try:
                # 调用后处理方法
                result = self.postprocess(net, data)

                # 确保只获取两个值
                if isinstance(result, tuple) and len(result) == 2:
                    pred, conf = result
                else:
                    # 处理异常情况
                    self.logger.warning(f"postprocess返回了{len(result)}个值，期望2个")
                    pred = result[0] if len(result) > 0 else torch.zeros(data.size(0), dtype=torch.long,
                                                                         device=data.device)
                    conf = result[1] if len(result) > 1 else torch.zeros(data.size(0), device=data.device)

                # 关键修复：添加 detach() 和 cpu()
                pred_list.append(pred.detach().cpu())
                conf_list.append(conf.detach().cpu())
                label_list.append(label.detach().cpu())

            except Exception as e:
                self.logger.error(f"批次处理失败: {e}")
                # 添加默认值
                default_pred = torch.zeros(data.size(0), dtype=torch.long, device=data.device)
                default_conf = torch.zeros(data.size(0), device=data.device)
                pred_list.append(default_pred.detach().cpu())
                conf_list.append(default_conf.detach().cpu())
                label_list.append(label.detach().cpu())

        # 转换为numpy数组
        pred_list = torch.cat(pred_list).numpy().astype(int)
        conf_list = torch.cat(conf_list).numpy()
        label_list = torch.cat(label_list).numpy().astype(int)

        self.logger.info("推理完成")
        return pred_list, conf_list, label_list
