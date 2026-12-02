# openood/trainers/logitnorm_staged_trainer.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, Any
from .base_trainer import BaseTrainer
from .logitnorm_trainer import LogitNormTrainer  # 导入原始训练器
from openood.utils import Config


class LogitNormStagedTrainer(BaseTrainer):
    def __init__(self, net: nn.Module, train_loader, config: Config):
        super().__init__(net, train_loader, config)
        self.tau = config.trainer.trainer_args.get('tau', 1.0)
        self.start_epoch = config.trainer.trainer_args.get('start_epoch', 20)
        
        # 创建原始LogitNormTrainer实例用于复用其方法
        self.logitnorm_trainer = LogitNormTrainer(net, train_loader, config)
        
    def train_step(self, epoch: int) -> Dict[str, Any]:
        """训练步骤，根据epoch决定是否使用LogitNorm"""
        self.net.train()
        
        train_loss = 0
        correct = 0
        total = 0
        
        for batch in self.train_loader:
            data = batch['data'].cuda()
            target = batch['label'].cuda()
            
            # 前向传播
            logits = self.net(data)
            
            if epoch < self.start_epoch:
                # 标准交叉熵损失
                loss = F.cross_entropy(logits, target)
            else:
                # 使用与原始LogitNormTrainer完全相同的实现
                # 确保与原始实现一致
                loss = self._logitnorm_loss(logits, target)
            
            # 反向传播
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            # 计算准确率
            train_loss += loss.item()
            _, predicted = logits.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()
        
        return {
            'train_loss': train_loss / len(self.train_loader),
            'train_acc': 100. * correct / total,
            'stage': 'standard' if epoch < self.start_epoch else 'logitnorm',
            'learning_rate': self.optimizer.param_groups[0]['lr']
        }
    
    def _logitnorm_loss(self, logits, target):
        """与原始LogitNormTrainer完全一致的损失计算"""
        # 直接从原始LogitNormTrainer复制
        norms = torch.norm(logits, p=2, dim=-1, keepdim=True) + 1e-7
        logit_norm = torch.div(logits, norms) / self.tau
        return F.cross_entropy(logit_norm, target)
    
    def train(self) -> None:
        """完整的训练循环"""
        for epoch in range(self.config.optimizer.num_epochs):
            # 训练一个epoch
            train_metrics = self.train_step(epoch)
            
            # 学习率调度
            if self.scheduler is not None:
                self.scheduler.step()
            
            # 验证
            if (epoch + 1) % 10 == 0 or epoch == 0:
                val_metrics = self.validate()
            
            # 记录指标
            self.recorder.record(epoch, train_metrics, val_metrics)
            
            # 保存检查点
            if (epoch + 1) % 20 == 0:
                self.save_checkpoint(epoch)
            
            # 打印训练信息
            stage = train_metrics['stage']
            print(f'Epoch [{epoch+1:3d}/{self.config.optimizer.num_epochs}], '
                  f'Stage: {stage:8s}, '
                  f'Train Loss: {train_metrics["train_loss"]:.4f}, '
                  f'Train Acc: {train_metrics.get("train_acc", 0):.2f}%, '
                  f'LR: {train_metrics["learning_rate"]:.6f}')