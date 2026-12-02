import torch
import torch.nn as nn
from typing import Any
from torch.utils.data import DataLoader
from tqdm import tqdm

import openood.utils.comm as comm

# 导入 BasePostprocessor
try:
    from .base_postprocessor import BasePostprocessor
except ImportError:
    try:
        from openood.postprocessors.base_postprocessor import BasePostprocessor
    except ImportError:
        # 基类定义（与文档1一致，作为备用）
        class BasePostprocessor:
            def __init__(self, config):
                self.config = config

            def setup(self, net, id_loader_dict, ood_loader_dict):
                pass

            def postprocess(self, net, data):
                output = net(data)
                score = torch.softmax(output, dim=1)
                conf, pred = torch.max(score, dim=1)
                return pred, conf

            def inference(self, net, data_loader, progress=True):
                pred_list, conf_list, label_list = [], [], []
                for batch in tqdm(data_loader, disable=not progress or not comm.is_main_process()):
                    data = batch['data'].cuda()
                    label = batch['label'].cuda()
                    pred, conf = self.postprocess(net, data)
                    pred_list.append(pred.cuda())
                    conf_list.append(conf.cuda())
                    label_list.append(label.cuda())

                pred_list = torch.cat(pred_list).cpu().numpy().astype(int)
                conf_list = torch.cat(conf_list).cpu().numpy()
                label_list = torch.cat(label_list).cpu().numpy().astype(int)
                return pred_list, conf_list, label_list


class LogitGapPostprocessor(BasePostprocessor):
    def __init__(self, config):
        super().__init__(config)
        self.top_n = getattr(config.postprocessor, 'logitgap_top_n', 100)
        self.adaptive_n = getattr(config.postprocessor, 'logitgap_adaptive', False)
        # 新增：允许配置中指定类别数（可选）
        self.config_num_classes = getattr(config.postprocessor, 'num_classes', None)

    def setup(self, net: nn.Module, id_loader_dict, ood_loader_dict):
        super().setup(net, id_loader_dict, ood_loader_dict)
        self.net = net

        # 方式1: 如果配置中指定了类别数，优先使用
        if self.config_num_classes is not None:
            k = self.config_num_classes
            print(f"Using configured num_classes: {k}")
        else:
            # 方式2: 尝试从数据加载器的数据集获取类别数
            sample_loader = id_loader_dict.get('val', id_loader_dict.get('train', None))
            if sample_loader is None:
                raise ValueError("No ID data loader found for setup.")

            # 获取数据集对象（可能被包装，如DataLoader）
            dataset = sample_loader.dataset
            if hasattr(dataset, 'num_classes'):
                k = dataset.num_classes
            elif hasattr(dataset, 'classes') and isinstance(dataset.classes, list):
                k = len(dataset.classes)
            else:
                # 方式3: 回退到网络输出获取
                sample_batch = next(iter(sample_loader))
                data = sample_batch['data'].cuda()
                with torch.no_grad():
                    output = net(data)
                    k = output.shape[1]
            print(f"Dynamically acquired num_classes: {k}")

        # 处理自适应N选择或固定N（原逻辑）
        if self.adaptive_n:
            self.top_n = self.adaptive_select_n(net, id_loader_dict, k)
            print(f"Adaptively selected top_n: {self.top_n}")
        else:
            if self.top_n is None or self.top_n > k:
                self.top_n = k
            elif self.top_n < 1:
                self.top_n = 1
            print(f"Using fixed top_n: {self.top_n}")



    def adaptive_select_n(self, net, id_loader_dict, k):
        """自适应选择最佳 N，基于论文方法：使用 ID 样本和合成 OOD 样本最大化分数差异。"""
        # 获取 ID 样本的 logits（约 100 个）
        id_logits_list = []
        loader = id_loader_dict.get('val', id_loader_dict.get('train', None))
        if loader is None:
            raise ValueError("No ID data loader available for adaptive N selection.")

        max_samples = 100  # 论文中使用小验证集
        count = 0
        for batch in loader:
            data = batch['data'].cuda()
            with torch.no_grad():
                output = net(data)
                id_logits_list.append(output.cpu())
            count += output.shape[0]
            if count >= max_samples:
                break
        id_logits = torch.cat(id_logits_list)[:max_samples]  # [num_samples, k]

        # 合成 OOD 样本：在 logit 空间进行插值和添加噪声（简化版，论文使用特征空间）
        # 由于 LogitGap 只依赖 logits，这里直接在 logit 空间操作
        num_ood = max_samples  # 合成相同数量的 OOD 样本
        ood_logits_list = []
        for i in range(num_ood):
            # 随机选择两个 ID 样本的 logits
            idx1, idx2 = torch.randint(0, len(id_logits), (2,))
            logit1 = id_logits[idx1]
            logit2 = id_logits[idx2]
            # 插值参数：α 为随机权重，β 控制噪声
            alpha = torch.rand(1).item()  # [0,1]
            beta = 0.8  # 噪声权重，可配置为超参数
            noise = torch.randn_like(logit1) * beta
            ood_logit = alpha * logit1 + (1 - alpha) * logit2 + noise
            ood_logits_list.append(ood_logit)
        ood_logits = torch.stack(ood_logits_list)  # [num_ood, k]

        # 候选 N 值：从 1 到 K，但为减少计算，使用关键点（如百分比）
        n_candidates = [1]  # 包括 N=1
        # 添加基于 K 的百分比候选：10%, 20%, ..., 100%
        percentages = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
        n_candidates.extend([int(k * p) for p in percentages])
        n_candidates = sorted(set([n for n in n_candidates if 1 <= n <= k]))  # 去重并确保在范围内

        best_n = 1
        best_diff = -float('inf')
        for n in n_candidates:
            # 计算 ID 和 OOD 样本的 LogitGap-topN 平均分数
            s_id = self.compute_logitgap(id_logits, n)
            s_ood = self.compute_logitgap(ood_logits, n)
            diff = abs(s_id.mean() - s_ood.mean())  # 最大化绝对差异
            if diff > best_diff:
                best_diff = diff
                best_n = n

        return best_n

    def compute_logitgap(self, logits, n):
        """批量计算 LogitGap-topN 分数。logits: [batch_size, k]"""
        sorted_logits, _ = torch.sort(logits, dim=1, descending=True)
        max_logit = sorted_logits[:, 0]
        if n == 1:
            logit_gap = max_logit
        else:
            # 确保 n 不超过 logits 维度
            k = logits.shape[1]
            if n > k:
                n = k
            avg_remaining = torch.mean(sorted_logits[:, 1:n], dim=1)
            logit_gap = max_logit - avg_remaining
        return logit_gap

    @torch.no_grad()
    def postprocess(self, net: nn.Module, data: Any):
        output = net(data)
        sorted_logits, _ = torch.sort(output, dim=1, descending=True)

        # 使用配置或自适应的 top_n
        n = self.top_n
        k = output.shape[1]
        if n > k:
            n = k
        if n < 1:
            n = 1

        # 计算 logit gap
        if n == 1:
            logit_gap = sorted_logits[:, 0]  # 当 n=1 时，直接使用最大 logit
        else:
            max_logit = sorted_logits[:, 0]
            avg_remaining = torch.mean(sorted_logits[:, 1:n], dim=1)
            logit_gap = max_logit - avg_remaining

        _, pred = torch.max(output, dim=1)
        return pred, logit_gap

    def inference(self, net: nn.Module, data_loader: DataLoader, progress: bool = True):
        """重写 inference 方法以返回 LogitGap 分数"""
        pred_list, logitgap_list, label_list = [], [], []
        for batch in tqdm(data_loader, disable=not progress or not comm.is_main_process()):
            data = batch['data'].cuda()
            label = batch['label'].cuda()
            pred, logit_gap = self.postprocess(net, data)
            pred_list.append(pred.cpu())
            logitgap_list.append(logit_gap.cpu())
            label_list.append(label.cpu())

        pred_list = torch.cat(pred_list).numpy().astype(int)
        logitgap_list = torch.cat(logitgap_list).numpy()
        label_list = torch.cat(label_list).numpy().astype(int)
        return pred_list, logitgap_list, label_list