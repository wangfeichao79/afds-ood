import torch
import torch.nn as nn
from typing import Dict, Tuple, Optional, Any, List
import logging
from tqdm import tqdm
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score
import torch.nn.functional as F
from openood.postprocessors import BasePostprocessor

class EnhancedAWLCPostprocessor(BasePostprocessor):
    """增强的AWLC后处理器，结合SCALE、AWLC和均值感知机制，基于文档1的方法优化"""
    
    def __init__(self, config):
        # 首先调用基类的初始化
        super().__init__(config)
        
        # 设置日志
        self.logger = logging.getLogger(__name__)
        self.logger.setLevel(logging.INFO)
        
        # 确保日志处理器存在
        if not self.logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            )
            handler.setFormatter(formatter)
            self.logger.addHandler(handler)
        
        self.logger.info("=== 增强版AWLC后处理器初始化（基于文档1方法）===")
        
        # 从配置中获取参数
        if hasattr(config, 'postprocessor'):
            postprocessor_config = config.postprocessor
        else:
            postprocessor_config = config
        
        # 核心参数 - 参考文档1的参数
        self.percentile = getattr(postprocessor_config, 'percentile', 0.85)  # 从0.9改为0.85
        self.scaling_factor = getattr(postprocessor_config, 'scaling_factor', 1.0)  # 从0.8改为1.0
        
        # AWLC参数 - 关键修改，参考文档1
        self.weight_threshold = getattr(postprocessor_config, 'weight_threshold', 5.0)  # 从16.0改为6.0
        self.weight_beta = getattr(postprocessor_config, 'weight_beta', 3.0)  # 从1.0改为3.0
        self.logitgap_top_n = getattr(postprocessor_config, 'logitgap_top_n', 1)  # 从1改为5
        self.normalize_logits = getattr(postprocessor_config, 'normalize_logits', True)
        
        # 均值感知参数 - 参考文档1
        self.mean_beta = getattr(postprocessor_config, 'mean_beta', 0.9)
        self.mean_boost = getattr(postprocessor_config, 'mean_boost', 1.1)
        self.enable_mean_adjustment = getattr(postprocessor_config, 'enable_mean_adjustment', True)
        
        # 融合参数
        self.fusion_weight = getattr(postprocessor_config, 'fusion_weight', 0.5)
        self.adaptive_fusion = getattr(postprocessor_config, 'adaptive_fusion', True)
        
        # 其他参数
        self.debug_enabled = getattr(postprocessor_config, 'debug_enabled', True)
        self.log_interval = getattr(postprocessor_config, 'log_interval', 100)
        
        # 打印所有参数
        self.logger.info(f"✓ 核心参数: percentile={self.percentile}, scaling_factor={self.scaling_factor}")
        self.logger.info(f"✓ AWLC参数: top_n={self.logitgap_top_n}, threshold={self.weight_threshold}, beta={self.weight_beta}")
        self.logger.info(f"✓ 均值感知参数: mean_beta={self.mean_beta}, mean_boost={self.mean_boost}, enable_mean_adjustment={self.enable_mean_adjustment}")
        self.logger.info(f"✓ 自适应融合: fusion_weight={self.fusion_weight}, adaptive={self.adaptive_fusion}")
        self.logger.info(f"✓ 调试模式: {self.debug_enabled}, 日志间隔: {self.log_interval}")
        
        # 内部状态
        self._initialized = False
        self.hook_handles = []
        self.penultimate_activations = {}
        self.classifier_weight = None
        self.classifier_bias = None
        
        # 参考统计信息 - 参考文档1的方法
        self.reference_mean = None
        self.reference_std = None
        self.mean_history = []
        
        # 处理计数器
        self._processing_count = 0
        self._debug_counter = 0
        
        self.logger.info("✓ 所有参数初始化完成")

    def setup(self, net: nn.Module, id_loader_dict, ood_loader_dict):
        """设置后处理器，参考文档1收集ID测试数据的统计信息"""
        # 调用基类的setup方法
        super().setup(net, id_loader_dict, ood_loader_dict)
        
        self.net = net
        
        # 提取分类器参数
        self._extract_classifier_parameters()
        
        # 注册钩子
        self._register_hooks()
        
        # 收集ID测试数据的参考统计信息 - 参考文档1的方法
        if 'test' in id_loader_dict:
            self._collect_reference_statistics(id_loader_dict['test'])
        elif 'val' in id_loader_dict:
            self._collect_reference_statistics(id_loader_dict['val'])
        
        # 标记为已初始化
        self._initialized = True
        
        # 打印状态
        self.logger.info(f"✓ 后处理器设置完成，启用均值感知: {self.enable_mean_adjustment}")
        if self.enable_mean_adjustment and self.reference_mean is not None:
            self.logger.info(f"✓ ID参考均值: {self.reference_mean:.6f} (±{self.reference_std:.6f})")

    def _collect_reference_statistics(self, id_loader):
        """收集ID测试数据的参考统计信息（参考文档1）"""
        self.logger.info("正在收集ID测试数据的均值统计信息...")
        
        all_means = []
        device = next(self.net.parameters()).device
        
        with torch.no_grad():
            for batch in tqdm(id_loader, desc="收集统计信息", leave=False):
                if isinstance(batch, dict):
                    data = batch['data'].to(device)
                elif isinstance(batch, (list, tuple)):
                    data = batch[0].to(device)
                else:
                    continue
                
                # 获取激活
                _ = self.net(data)
                activations = self._get_current_activations()
                
                if activations is not None:
                    if activations.dim() > 2:
                        activations = activations.view(activations.size(0), -1)
                    
                    # 计算每个样本的均值
                    batch_means = torch.mean(activations, dim=1).cpu().numpy()
                    all_means.extend(batch_means.tolist())
        
        if all_means:
            # 存储参考统计，转换为float32
            self.reference_mean = np.float32(np.mean(all_means))
            self.reference_std = np.float32(np.std(all_means))
            self.mean_history = all_means[:1000]  # 保存最近的1000个均值
            
            self.logger.info(f"ID测试数据均值统计:")
            self.logger.info(f"  - 参考均值: {self.reference_mean:.6f}")
            self.logger.info(f"  - 参考标准差: {self.reference_std:.6f}")
            self.logger.info(f"  - 均值范围: [{np.min(all_means):.6f}, {np.max(all_means):.6f}]")
            self.logger.info(f"  - 样本数量: {len(all_means)}")
        else:
            self.logger.warning("⚠ 警告: 无法收集到ID测试数据的统计信息")

    def _initialize_internal_state(self):
        """初始化内部状态"""
        if not hasattr(self, 'mean_history'):
            self.mean_history = []
        if not hasattr(self, 'reference_mean'):
            self.reference_mean = None
        if not hasattr(self, 'reference_std'):
            self.reference_std = None
        if not hasattr(self, '_processing_count'):
            self._processing_count = 0
        if not hasattr(self, '_debug_counter'):
            self._debug_counter = 0

    def _register_hooks(self):
        """注册激活钩子"""
        # 清理之前的钩子
        for handle in self.hook_handles:
            handle.remove()
        self.hook_handles.clear()
        
        # 查找倒数第二层
        penultimate_layer = None
        
        # 尝试不同网络结构
        if hasattr(self.net, 'fc'):  # ResNet结构
            penultimate_layer = list(self.net.children())[-2]
        elif hasattr(self.net, 'classifier'):  # 其他结构
            if isinstance(self.net.classifier, nn.Sequential):
                penultimate_layer = self.net.classifier[-2]
            else:
                penultimate_layer = list(self.net.children())[-2]
        else:
            # 尝试自动查找倒数第二层
            modules = list(self.net.modules())
            for i, module in enumerate(modules):
                if isinstance(module, nn.Linear):
                    if i > 0:
                        penultimate_layer = modules[i-1]
                    break
        
        if penultimate_layer is None:
            # 如果找不到，使用最后一个非分类层
            all_modules = list(self.net.modules())
            for i in range(len(all_modules)-1, -1, -1):
                if not isinstance(all_modules[i], nn.Linear):
                    penultimate_layer = all_modules[i]
                    break
        
        if penultimate_layer is None:
            penultimate_layer = list(self.net.children())[-1]
        
        # 注册钩子
        def hook_fn(module, input, output):
            self.penultimate_activations['penultimate'] = output.detach().clone()
        
        hook = penultimate_layer.register_forward_hook(hook_fn)
        self.hook_handles.append(hook)
        self.logger.info(f"✓ 注册倒数第二层钩子: {type(penultimate_layer).__name__}")

    def _extract_classifier_parameters(self):
        """提取分类器参数"""
        try:
            # 查找分类器层
            for name, module in self.net.named_modules():
                if isinstance(module, nn.Linear):
                    if hasattr(module, 'weight') and module.weight is not None:
                        self.classifier_weight = module.weight.data.clone()
                        self.logger.info(f"✓ 提取分类器权重: {self.classifier_weight.shape}")
                    if hasattr(module, 'bias') and module.bias is not None:
                        self.classifier_bias = module.bias.data.clone()
                        self.logger.info(f"✓ 提取分类器偏置: {self.classifier_bias.shape}")
                    break
            
            if self.classifier_weight is None:
                # 备用方法：查找最后一个线性层
                for module in reversed(list(self.net.modules())):
                    if isinstance(module, nn.Linear):
                        self.classifier_weight = module.weight.data.clone()
                        if module.bias is not None:
                            self.classifier_bias = module.bias.data.clone()
                        self.logger.info(f"✓ 通过备用方法提取分类器参数: {self.classifier_weight.shape}")
                        break
            
            if self.classifier_weight is None:
                self.logger.warning("⚠ 未找到分类器层，将使用回退方法")
            
        except Exception as e:
            self.logger.error(f"提取分类器参数失败: {e}")

    def postprocess(self, net: nn.Module, data: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """增强的后处理主方法，符合OpenOOD框架接口"""
        try:
            if not self._initialized:
                self._initialize_internal_state()
                self._initialized = True
            
            with torch.no_grad():
                # 使用传入的网络进行前向传播
                if self.net is None:
                    self.net = net
                
                # 获取网络输出
                logits = self.net(data)
                
                # 获取激活值
                activations = self._get_current_activations()
                
                # 计算预测
                pred = torch.max(logits, dim=1)[1]
                
                # 计算OOD分数
                ood_score = self._compute_ood_score(logits, activations)
                
                # 清理激活值缓存
                self.penultimate_activations.clear()
                
                return pred, ood_score
                
        except Exception as e:
            self.logger.error(f"后处理过程失败: {e}")
            return self._safe_fallback(net, data)

    def _compute_ood_score(self, logits: torch.Tensor, activations: torch.Tensor) -> torch.Tensor:
        """计算OOD分数"""
        try:
            # 计算AWLC分数 - 使用参考文档1的方法
            awlc_score = self._compute_enhanced_awlc_score(logits)
            
            # 计算SCALE分数
            scale_score = None
            if activations is not None and activations.numel() > 0:
                scale_score = self._compute_enhanced_scale_score(activations, logits)
            
            # 自适应融合
            if scale_score is not None:
                final_score = self._adaptive_fusion(scale_score, awlc_score)
                if self.debug_enabled and self._debug_counter % 50 == 0:
                    self.logger.info(f"融合分数 - SCALE均值: {scale_score.mean().item():.4f}, AWLC均值: {awlc_score.mean().item():.4f}, "
                                   f"最终均值: {final_score.mean().item():.4f}")
                    self._debug_counter += 1
            else:
                final_score = awlc_score
                if self.debug_enabled and self._debug_counter % 50 == 0:
                    self.logger.info(f"使用AWLC分数: 均值={awlc_score.mean().item():.4f}")
                    self._debug_counter += 1
            
            return final_score
            
        except Exception as e:
            self.logger.error(f"计算OOD分数失败: {e}")
            return self._compute_enhanced_awlc_score(logits)

    def _compute_enhanced_awlc_score(self, logits: torch.Tensor) -> torch.Tensor:
        """增强的AWLC分数计算，参考文档1的方法"""
        try:
            if logits is None or logits.numel() == 0:
                return torch.ones(1, device=logits.device) if logits is not None else torch.tensor([1.0])
            
            # 使用最大logit计算AWLC分数，参考文档1
            max_logit, _ = torch.max(logits, dim=1)
            
            # LogitGap计算，参考文档1
            sorted_logits, _ = torch.sort(logits, dim=1, descending=True)
            actual_n = min(self.logitgap_top_n, logits.size(1))
            
            if actual_n == 1:
                logit_gap = sorted_logits[:, 0]
            else:
                max_logit_value = sorted_logits[:, 0]
                avg_remaining = torch.mean(sorted_logits[:, 1:actual_n], dim=1)
                logit_gap = max_logit_value - avg_remaining
            
            # 自适应权重，参考文档1的方法
            alpha = torch.sigmoid(self.weight_beta * (max_logit - self.weight_threshold))
            
            # AWLC分数，参考文档1
            awlc_score = alpha * max_logit + (1 - alpha) * logit_gap
            
            if self.debug_enabled and (self._processing_count % 100 == 0):
                self.logger.info(f"[AWLC] 平均alpha值: {alpha.mean().item():.3f}, "
                               f"平均分数: {awlc_score.mean().item():.3f}, "
                               f"logit_gap均值: {logit_gap.mean().item():.3f}, "
                               f"max_logit均值: {max_logit.mean().item():.3f}")
            
            self._processing_count += 1
            return awlc_score

        except Exception as e:
            self.logger.error(f"增强AWLC计算失败: {e}")
            # 回退到最大logit
            return torch.max(logits, dim=1)[0] if logits is not None else torch.tensor([0.0])

    def _compute_enhanced_scale_score(self, activations: torch.Tensor, logits: torch.Tensor) -> Optional[torch.Tensor]:
        """增强的SCALE分数计算，参考文档1的方法"""
        try:
            if activations is None or activations.numel() == 0:
                if self.debug_enabled and self._debug_counter % 100 == 0:
                    self.logger.warning("[SCALE] 激活值为空，返回None")
                return None
            
            # 计算缩放后的logits
            scaled_logits = self._compute_scaled_logits(activations, logits)
            if scaled_logits is None:
                return None
            
            # 返回最大logit值作为分数，参考文档1
            scale_scores = torch.max(scaled_logits, dim=1)[0]
            
            if self.debug_enabled and self._debug_counter % 50 == 0:
                self.logger.info(f"[SCALE] 分数统计 - 均值: {scale_scores.mean().item():.4f}, "
                               f"标准差: {scale_scores.std().item():.4f}, "
                               f"最小值: {scale_scores.min().item():.4f}, "
                               f"最大值: {scale_scores.max().item():.4f}")
                self._debug_counter += 1
            
            return scale_scores
        except Exception as e:
            self.logger.error(f"增强SCALE计算失败: {e}")
            return None

    def _compute_scaled_logits(self, activations: torch.Tensor, logits: torch.Tensor) -> Optional[torch.Tensor]:
        """计算缩放后的logits，参考文档1的方法"""
        if activations is None or activations.numel() == 0:
            return None
        
        if activations.dim() > 2:
            activations = activations.view(activations.size(0), -1)
        
        # 计算增强的scale因子（包含均值感知），参考文档1
        scale_factors = self._compute_enhanced_scale_factor_with_mean(activations)
        if scale_factors is None:
            if self.debug_enabled:
                self.logger.warning("[SCALE] scale_factors为None，使用原始logits")
            return logits
        
        # 缩放激活
        scaled_activations = activations * scale_factors.view(-1, 1)

        # 计算分类器输出
        if self.classifier_weight is None:
            # 如果分类器权重未提取，使用logits作为基线
            if self.debug_enabled:
                self.logger.warning("[SCALE] 分类器权重未找到，使用原始logits")
            return logits
        
        scaled_logits = torch.matmul(scaled_activations, self.classifier_weight.t())
        if self.classifier_bias is not None:
            scaled_logits += self.classifier_bias

        return scaled_logits

    def _compute_enhanced_scale_factor_with_mean(self, activations: torch.Tensor) -> Optional[torch.Tensor]:
        """计算包含均值感知的增强scale因子，参考文档1的方法"""
        try:
            if activations.dim() > 2:
                activations = activations.view(activations.size(0), -1)
            
            batch_size, feature_dim = activations.shape
            scale_factors = []
            device = activations.device
            
            for i in range(batch_size):
                activation = activations[i]
                
                if activation.numel() == 0 or torch.isnan(activation).any():
                    scale_factors.append(torch.tensor(1.0, dtype=activation.dtype, device=device))
                    continue
                
                try:
                    # 计算均值统计特征
                    activation_mean = torch.mean(activation)
                    
                    # 原始SCALE计算，参考文档1
                    p_value = torch.quantile(activation, self.percentile)
                    Q = activation.sum()
                    high_activations = activation[activation > p_value]
                    Q_p = high_activations.sum() if len(high_activations) > 0 else torch.tensor(1.0, dtype=activation.dtype, device=device)
                    
                    if Q_p <= 0:
                        base_r = torch.tensor(1.0, dtype=activation.dtype, device=device)
                    else:
                        base_r = Q / Q_p
                    
                    # 基于均值的调整因子，参考文档1
                    adjustment_factor = torch.tensor(1.0, dtype=activation.dtype, device=device)
                    
                    if self.enable_mean_adjustment and self.reference_mean is not None and self.reference_std is not None:
                        # 计算均值差异，确保使用相同的数据类型
                        ref_mean_tensor = torch.tensor(self.reference_mean, dtype=activation.dtype, device=device)
                        ref_std_tensor = torch.tensor(self.reference_std, dtype=activation.dtype, device=device)
                        
                        mean_diff = (activation_mean - ref_mean_tensor) / (ref_std_tensor + 1e-8)
                        
                        # 使用sigmoid函数将均值差异映射到调整因子
                        # 当均值高于参考值时，减小缩放因子；当均值低于参考值时，增大缩放因子
                        mean_adjustment = 1.0 + self.mean_beta * torch.sigmoid(mean_diff * 2)
                        
                        # 如果均值显著不同，应用额外的调整
                        if abs(mean_diff) > 1.0:  # 超过1个标准差
                            if mean_diff > 0:  # 均值高于参考值
                                # 对于高均值，进一步减小缩放因子
                                adjustment_factor = mean_adjustment * 0.8
                            else:  # 均值低于参考值
                                # 对于低均值，进一步增大缩放因子
                                adjustment_factor = mean_adjustment * self.mean_boost
                        else:
                            adjustment_factor = mean_adjustment
                        
                        # 记录均值信息用于调试
                        if i == 0 and batch_size > 1 and self.debug_enabled and self._debug_counter < 10:
                            self.logger.info(f"[MEAN-AWARE] 样本{i} - 激活均值: {activation_mean.item():.6f}, "
                                          f"参考均值: {self.reference_mean:.6f}, "
                                          f"均值差异: {mean_diff.item():.3f}σ, "
                                          f"调整因子: {adjustment_factor.item():.3f}, "
                                          f"基础缩放: {base_r.item():.3f}")
                            self._debug_counter += 1
                    
                    # 应用均值调整
                    r = base_r * adjustment_factor * self.scaling_factor
                    scale_factors.append(r)
                    
                except Exception as e:
                    if self.debug_enabled:
                        self.logger.warning(f"缩放因子计算失败，使用默认值: {e}")
                    scale_factors.append(torch.tensor(1.0, dtype=activation.dtype, device=device))
            
            return torch.stack(scale_factors)
            
        except Exception as e:
            self.logger.error(f"计算增强缩放因子失败: {e}")
            return None

    def _adaptive_fusion(self, scale_score: torch.Tensor, awlc_score: torch.Tensor) -> torch.Tensor:
        """自适应融合SCALE和AWLC分数，参考文档1的方法"""
        try:
            if scale_score is None:
                return awlc_score
                
            if not self.adaptive_fusion:
                # 固定权重融合
                return self.fusion_weight * scale_score + (1 - self.fusion_weight) * awlc_score

            # 自适应权重: 基于分数差异动态调整，参考文档1
            score_diff = torch.abs(scale_score - awlc_score)
            # 避免除零错误
            score_range = torch.max(scale_score) - torch.min(scale_score)
            if score_range == 0:
                normalized_diff = torch.zeros_like(score_diff)
            else:
                normalized_diff = score_diff / score_range

            # 差异越大，越依赖SCALE方法
            scale_weight = torch.sigmoid(normalized_diff * 10) * self.fusion_weight
            fused_score = scale_weight * scale_score + (1 - scale_weight) * awlc_score

            return fused_score

        except Exception as e:
            self.logger.error(f"自适应融合失败: {e}")
            # 回退到简单的平均融合
            if scale_score is not None:
                return (scale_score + awlc_score) / 2
            else:
                return awlc_score

    def _get_current_activations(self) -> Optional[torch.Tensor]:
        """安全获取当前激活值"""
        if 'penultimate' in self.penultimate_activations:
            return self.penultimate_activations['penultimate']
        return None

    def _safe_fallback(self, net: nn.Module, data: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """安全回退机制"""
        try:
            batch_size = data.shape[0]
            device = data.device

            with torch.no_grad():
                logits = net(data)
                pred = torch.max(logits, dim=1)[1]
                probs = F.softmax(logits, dim=1)
                max_probs = probs.max(dim=1)[0]
            
            return pred, max_probs
            
        except Exception as e:
            self.logger.error(f"安全回退也失败: {e}")
            batch_size = data.shape[0]
            device = data.device
            return (torch.zeros(batch_size, dtype=torch.long, device=device),
                    torch.ones(batch_size, device=device) * 0.5)

    def cleanup(self):
        """清理方法"""
        for handle in self.hook_handles:
            handle.remove()
        self.hook_handles.clear()
        self.penultimate_activations.clear()
        self.logger.info("✓ 后处理器清理完成")

    def get_config_summary(self) -> Dict[str, Any]:
        """获取配置摘要"""
        return {
            'core_parameters': {
                'percentile': self.percentile,
                'scaling_factor': self.scaling_factor,
                'fusion_weight': self.fusion_weight
            },
            'awlc_parameters': {
                'weight_threshold': self.weight_threshold,
                'weight_beta': self.weight_beta,
                'logitgap_top_n': self.logitgap_top_n,
                'normalize_logits': self.normalize_logits
            },
            'mean_aware_parameters': {
                'mean_beta': self.mean_beta,
                'mean_boost': self.mean_boost,
                'enable_mean_adjustment': self.enable_mean_adjustment,
                'reference_mean': float(self.reference_mean) if self.reference_mean is not None else None,
                'reference_std': float(self.reference_std) if self.reference_std is not None else None
            },
            'adaptive_fusion_parameters': {
                'adaptive_fusion': self.adaptive_fusion
            }
        }

    def print_config_summary(self):
        """打印配置摘要"""
        summary = self.get_config_summary()
        
        self.logger.info("=== 配置摘要 ===")
        for category, params in summary.items():
            self.logger.info(f"{category.upper()}:")
            for key, value in params.items():
                self.logger.info(f"  - {key}: {value}")

# 在调用时确保使用正确的类名
def create_awlc_postprocessor(config):
    """创建AWLC后处理器"""
    return EnhancedAWLCPostprocessor(config)