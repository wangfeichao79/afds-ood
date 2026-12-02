import torch
import torch.nn as nn
import numpy as np
import logging
from typing import Optional, Dict, Tuple, Any
from tqdm import tqdm

class AWLC_postprocessor():
    def __init__(self, config, **kwargs):
        """修复后的初始化方法，支持均值感知机制"""
        self.config = config
        
        # 设置日志
        self.logger = logging.getLogger(__name__)
        
        # 设置默认参数
        self._set_default_parameters()
        
        # 从配置中加载参数
        if hasattr(config, 'postprocessor'):
            self._load_parameters_from_config()
        
        # 记录初始化的参数
        self.logger.info("=== 修复版SCALE-AWLC后处理器初始化 ===")
        self.logger.info(f"✓ 核心参数: percentile={self.percentile}, scaling_factor={self.scaling_factor}")
        self.logger.info(f"✓ AWLC参数: top_n={self.logitgap_top_n}, threshold={self.weight_threshold}")
        self.logger.info(f"✓ 均值感知参数: mean_beta={self.mean_beta}, mean_boost={self.mean_boost}, "
                        f"enable_mean_adjustment={self.enable_mean_adjustment}")
        
        # 初始化内部状态
        self._initialize_internal_state()

    def _set_default_parameters(self):
        """设置默认参数，包含均值感知参数"""
        # 核心参数
        self.percentile = 0.85
        self.scaling_factor = 0.45
        self.fusion_weight = 0.8
        
        # AWLC参数
        self.weight_threshold = 16.0
        self.weight_beta = 1.0
        self.logitgap_top_n = 3
        self.normalize_logits = True
        
        # 自适应融合参数
        self.adaptive_fusion = True
        self.confidence_threshold_low = 0.3
        self.confidence_threshold_high = 0.7
        self.low_confidence_boost = 1.5
        self.high_confidence_reduce = 0.5
        
        # 均值感知参数
        self.mean_beta = 0.2
        self.mean_boost = 1.5
        self.enable_mean_adjustment = True
        self.mean_history_size = 100
        
        # 其他
        self.use_scale_mechanism = True
        self.adaptive_mean_beta = True
        
        # 调试参数
        self.debug_enabled = True
        self.log_interval = 100

    def _load_parameters_from_config(self):
        """从配置加载参数"""
        postprocessor_config = self.config.postprocessor
        
        # 加载核心参数
        if hasattr(postprocessor_config, 'percentile'):
            self.percentile = postprocessor_config.percentile
        if hasattr(postprocessor_config, 'scaling_factor'):
            self.scaling_factor = postprocessor_config.scaling_factor
        if hasattr(postprocessor_config, 'fusion_weight'):
            self.fusion_weight = postprocessor_config.fusion_weight
        
        # 加载AWLC参数
        if hasattr(postprocessor_config, 'weight_threshold'):
            self.weight_threshold = postprocessor_config.weight_threshold
        if hasattr(postprocessor_config, 'weight_beta'):
            self.weight_beta = postprocessor_config.weight_beta
        if hasattr(postprocessor_config, 'logitgap_top_n'):
            self.logitgap_top_n = postprocessor_config.logitgap_top_n
        if hasattr(postprocessor_config, 'normalize_logits'):
            self.normalize_logits = postprocessor_config.normalize_logits
        
        # 加载均值感知参数
        if hasattr(postprocessor_config, 'mean_beta'):
            self.mean_beta = postprocessor_config.mean_beta
        if hasattr(postprocessor_config, 'mean_boost'):
            self.mean_boost = postprocessor_config.mean_boost
        if hasattr(postprocessor_config, 'enable_mean_adjustment'):
            self.enable_mean_adjustment = postprocessor_config.enable_mean_adjustment
        if hasattr(postprocessor_config, 'mean_history_size'):
            self.mean_history_size = postprocessor_config.mean_history_size
        
        # 记录加载的参数
        self.logger.info(f"✓ 从配置加载均值感知参数: mean_beta={self.mean_beta}, mean_boost={self.mean_boost}")
        
        # 加载自适应融合参数
        if hasattr(postprocessor_config, 'adaptive_fusion'):
            self.adaptive_fusion = postprocessor_config.adaptive_fusion
        if hasattr(postprocessor_config, 'confidence_threshold_low'):
            self.confidence_threshold_low = postprocessor_config.confidence_threshold_low
        if hasattr(postprocessor_config, 'confidence_threshold_high'):
            self.confidence_threshold_high = postprocessor_config.confidence_threshold_high
        if hasattr(postprocessor_config, 'low_confidence_boost'):
            self.low_confidence_boost = postprocessor_config.low_confidence_boost
        if hasattr(postprocessor_config, 'high_confidence_reduce'):
            self.high_confidence_reduce = postprocessor_config.high_confidence_reduce
        
        # 加载调试参数
        if hasattr(postprocessor_config, 'debug'):
            if hasattr(postprocessor_config.debug, 'enable_debug'):
                self.debug_enabled = postprocessor_config.debug.enable_debug
            if hasattr(postprocessor_config.debug, 'log_frequency'):
                self.log_interval = postprocessor_config.debug.log_frequency

    def _initialize_internal_state(self):
        """初始化内部状态"""
        # 初始化均值感知参数
        self._initialize_mean_parameters()
        
        # 其他初始化
        self.penultimate_activations = {}
        self.hook_handles = []
        self.classifier_weight = None
        self.classifier_bias = None
        self._initialized = False
        self._processing_count = 0

    def _initialize_mean_parameters(self):
        """初始化均值感知参数"""
        if not hasattr(self, 'mean_beta'):
            self.mean_beta = 0.2
        if not hasattr(self, 'mean_boost'):
            self.mean_boost = 1.5
        if not hasattr(self, 'enable_mean_adjustment'):
            self.enable_mean_adjustment = True
        if not hasattr(self, 'mean_history_size'):
            self.mean_history_size = 100
        
        # 记录均值感知参数
        self.logger.info(f"✓ 均值感知参数初始化完成: mean_beta={self.mean_beta}, mean_boost={self.mean_boost}, "
                        f"enable_mean_adjustment={self.enable_mean_adjustment}")
        
        # 均值历史记录
        self.mean_history = []
        self.reference_mean = None

    def setup(self, net: nn.Module, id_loader_dict, ood_loader_dict):
        """修复后的设置方法"""
        try:
            self.logger.info("开始设置后处理器...")
            
            # 设置网络
            self.net = net
            self.net.eval()
            
            # 确保参数有效
            self._validate_parameters()
            
            # 打印所有参数
            self.logger.info("=== 后处理器参数汇总 ===")
            self.logger.info(f"1. 核心参数:")
            self.logger.info(f"   - percentile: {self.percentile}")
            self.logger.info(f"   - scaling_factor: {self.scaling_factor}")
            self.logger.info(f"   - fusion_weight: {self.fusion_weight}")
            
            self.logger.info(f"2. AWLC参数:")
            self.logger.info(f"   - weight_threshold: {self.weight_threshold}")
            self.logger.info(f"   - weight_beta: {self.weight_beta}")
            self.logger.info(f"   - logitgap_top_n: {self.logitgap_top_n}")
            self.logger.info(f"   - normalize_logits: {self.normalize_logits}")
            
            self.logger.info(f"3. 均值感知参数:")
            self.logger.info(f"   - mean_beta: {self.mean_beta}")
            self.logger.info(f"   - mean_boost: {self.mean_boost}")
            self.logger.info(f"   - enable_mean_adjustment: {self.enable_mean_adjustment}")
            self.logger.info(f"   - mean_history_size: {getattr(self, 'mean_history_size', 100)}")
            
            self.logger.info(f"4. 自适应融合参数:")
            self.logger.info(f"   - adaptive_fusion: {self.adaptive_fusion}")
            self.logger.info(f"   - confidence_threshold_low: {self.confidence_threshold_low}")
            self.logger.info(f"   - confidence_threshold_high: {self.confidence_threshold_high}")
            self.logger.info(f"   - low_confidence_boost: {self.low_confidence_boost}")
            self.logger.info(f"   - high_confidence_reduce: {self.high_confidence_reduce}")
            
            # 初始化激活值字典
            if not hasattr(self, 'penultimate_activations'):
                self.penultimate_activations = {}
            
            # 注册激活钩子
            self._register_activation_hooks()
            
            # 提取分类器参数
            self._extract_classifier_parameters()
            
            # 初始化内部状态
            self._initialize_internal_state()
            
            self._initialized = True
            self.logger.info("✓ 后处理器设置完成，所有组件已正确初始化")

        except Exception as e:
            self.logger.error(f"设置过程中发生错误: {e}")
            # 即使部分组件失败，也尽量保持可用
            self._initialized = True
            self.logger.info("✓ 后处理器以回退模式运行")

    def _validate_parameters(self):
        """增强参数验证，确保所有参数有效"""
        # 检查数值型参数
        numerical_params = {
            'weight_threshold': self.weight_threshold,
            'weight_beta': self.weight_beta,
            'fusion_weight': self.fusion_weight,
            'percentile': self.percentile,
            'logitgap_top_n': self.logitgap_top_n,
            'mean_beta': getattr(self, 'mean_beta', 0.2),
            'mean_boost': getattr(self, 'mean_boost', 1.5)
        }
        
        for param_name, param_value in numerical_params.items():
            if param_value is None:
                # 设置默认值
                defaults = {
                    'weight_threshold': 16.0,
                    'weight_beta': 1.0,
                    'fusion_weight': 0.8,
                    'percentile': 0.85,
                    'logitgap_top_n': 3,
                    'mean_beta': 0.2,
                    'mean_boost': 1.5
                }
                setattr(self, param_name, defaults[param_name])
                self.logger.warning(f"参数 {param_name} 为 None，使用默认值 {defaults[param_name]}")
            elif not isinstance(param_value, (int, float, torch.Tensor)):
                self.logger.error(f"参数 {param_name} 类型错误: {type(param_value)}")
        
        # 记录最终的均值感知参数
        self.logger.info(f"✓ 最终参数: percentile={self.percentile}, scaling_factor={self.scaling_factor}, "
                        f"mean_beta={self.mean_beta}, mean_boost={self.mean_boost}")

    def _register_activation_hooks(self):
        """注册激活钩子"""
        try:
            # 找到倒数第二层
            penultimate_layer = None
            
            # 尝试查找AdaptiveAvgPool2d层
            for name, module in self.net.named_modules():
                if isinstance(module, nn.AdaptiveAvgPool2d):
                    penultimate_layer = module
                    self.logger.info(f"找到AdaptiveAvgPool2d层: {name}")
                    break
            
            if penultimate_layer is None:
                # 尝试查找最后一个卷积层
                for name, module in self.net.named_modules():
                    if isinstance(module, nn.Conv2d):
                        penultimate_layer = module
                        self.logger.info(f"找到Conv2d层: {name}")
            
            if penultimate_layer is None:
                # 回退方案：使用最后一个模块
                self.logger.warning("未找到合适的倒数第二层，尝试使用最后一个模块")
                for name, module in self.net.named_modules():
                    penultimate_layer = module
                if penultimate_layer is None:
                    raise ValueError("无法找到任何模块")
            
            # 注册钩子
            def forward_hook(module, input, output):
                self.penultimate_activations['penultimate'] = output
            
            hook = penultimate_layer.register_forward_hook(forward_hook)
            self.hook_handles.append(hook)
            self.logger.info(f"✓ 注册倒数第二层钩子: {type(penultimate_layer).__name__}")
            
        except Exception as e:
            self.logger.error(f"注册激活钩子失败: {e}")
            # 清理钩子
            for handle in self.hook_handles:
                handle.remove()
            self.hook_handles.clear()

    def _extract_classifier_parameters(self):
        """提取分类器参数"""
        try:
            # 查找分类器层
            for name, module in self.net.named_modules():
                if isinstance(module, (nn.Linear, nn.Conv2d)):
                    if hasattr(module, 'weight'):
                        self.classifier_weight = module.weight.data.clone()
                        self.logger.info(f"提取分类器权重: {self.classifier_weight.shape}")
                    if hasattr(module, 'bias') and module.bias is not None:
                        self.classifier_bias = module.bias.data.clone()
                        self.logger.info(f"提取分类器偏置: {self.classifier_bias.shape}")
                    break
            
            if self.classifier_weight is None:
                self.logger.warning("未找到分类器层，将使用回退方法")
            
        except Exception as e:
            self.logger.error(f"提取分类器参数失败: {e}")

    def postprocess(self, data: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """增强的后处理主方法"""
        try:
            if not self._initialized:
                self.logger.warning("后处理器未初始化，使用默认参数运行")
                self._initialized = True
                self._initialize_internal_state()
            
            self.logger.info("开始推理过程...")
            with torch.no_grad():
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
                
                self.logger.info("推理完成")
                return pred, ood_score
                
        except Exception as e:
            self.logger.error(f"后处理过程失败: {e}")
            return self._enhanced_safe_fallback(data, e)

    def _compute_ood_score(self, logits: torch.Tensor, activations: torch.Tensor) -> torch.Tensor:
        """计算OOD分数"""
        try:
            # 计算AWLC分数
            awlc_score = self._compute_enhanced_awlc_score(logits)
            
            # 计算SCALE分数
            scale_score = self._compute_enhanced_scale_score(activations)
            
            # 自适应融合
            if getattr(self, 'use_scale_mechanism', True):
                final_score = self._adaptive_fusion_with_confidence(scale_score, awlc_score, logits)
            else:
                final_score = awlc_score
            
            # 应用场景优化
            final_score = self._apply_scenario_optimization(final_score, logits, activations)
            
            # 记录处理统计
            self._log_processing_stats(logits, awlc_score, final_score)
            
            return final_score
            
        except Exception as e:
            self.logger.error(f"计算OOD分数失败: {e}")
            # 回退到AWLC-only
            return self._compute_enhanced_awlc_score(logits)

    def _compute_enhanced_awlc_score(self, logits: torch.Tensor) -> torch.Tensor:
        """增强的AWLC分数计算"""
        try:
            if logits is None or logits.numel() == 0:
                return torch.ones(1, device=logits.device) if logits is not None else torch.tensor([1.0])
            
            # 归一化logits
            if getattr(self, 'normalize_logits', True):
                normalized_logits = torch.softmax(logits, dim=1)
            else:
                normalized_logits = logits
            
            # 获取top-n logit差异
            sorted_logits, _ = torch.sort(normalized_logits, dim=1, descending=True)
            logit_gaps = sorted_logits[:, 0] - sorted_logits[:, 1:self.logitgap_top_n+1].mean(dim=1)
            
            # 计算alpha参数
            weight_beta = getattr(self, 'weight_beta', 1.0)
            weight_threshold = getattr(self, 'weight_threshold', 16.0)
            
            with torch.no_grad():
                alpha = torch.sigmoid(weight_beta * (weight_threshold - logit_gaps))
            
            # 计算AWLC分数
            awlc_score = 1.0 - alpha
            
            if self.debug_enabled and (self._processing_count % self.log_interval == 0):
                self.logger.info(f"平均alpha值: {alpha.mean().item():.3f}")
                self.logger.info(f"平均AWLC分数: {awlc_score.mean().item():.3f}")

            return awlc_score

        except Exception as e:
            self.logger.error(f"增强AWLC计算失败: {e}")
            return torch.ones(logits.shape[0], device=logits.device) if logits is not None else torch.tensor([1.0])

    def _compute_enhanced_scale_score(self, activations: torch.Tensor) -> torch.Tensor:
        """增强的SCALE分数计算，包含均值感知"""
        try:
            if activations is None or activations.numel() == 0:
                return torch.ones(1, device=activations.device) if activations is not None else torch.tensor([1.0])
            
            # 打印当前均值感知参数
            if self.debug_enabled and (self._processing_count % 100 == 0):
                self.logger.info(f"计算SCALE分数 - 均值感知参数: mean_beta={self.mean_beta:.3f}, mean_boost={self.mean_boost:.3f}, "
                               f"启用均值调整: {self.enable_mean_adjustment}")
            
            scaled_logits = self._compute_scaled_logits(activations)
            return torch.max(scaled_logits, dim=1)[0]
        except Exception as e:
            self.logger.error(f"增强SCALE计算失败: {e}")
            return self._compute_simple_scale_score(activations)

    def _compute_simple_scale_score(self, activations: torch.Tensor) -> torch.Tensor:
        """简单的SCALE分数计算（回退方法）"""
        if activations is None or activations.numel() == 0:
            return torch.tensor([1.0], device=activations.device) if activations is not None else torch.tensor([1.0])
        
        if activations.dim() > 2:
            activations = activations.view(activations.size(0), -1)
        
        # 计算百分位数
        p_value = torch.quantile(activations, self.percentile, dim=1, keepdim=True)
        
        # 计算Q和Q_p
        Q = activations.sum(dim=1, keepdim=True)
        mask = activations > p_value
        Q_p = torch.where(mask, activations, torch.zeros_like(activations)).sum(dim=1, keepdim=True)
        
        # 避免除零
        Q_p = torch.where(Q_p == 0, torch.ones_like(Q_p), Q_p)
        
        # 计算scale因子
        scale_factors = Q / Q_p
        scale_factors = scale_factors * self.scaling_factor
        
        # 应用scale因子
        scaled_activations = activations * scale_factors
        
        # 计算logits
        if self.classifier_weight is not None:
            scaled_logits = torch.matmul(scaled_activations, self.classifier_weight.t())
            if self.classifier_bias is not None:
                scaled_logits += self.classifier_bias
        else:
            scaled_logits = torch.sum(scaled_activations, dim=1, keepdim=True)
        
        return torch.max(scaled_logits, dim=1)[0]

    def _adaptive_fusion_with_confidence(self, scale_score: torch.Tensor,
                                         awlc_score: torch.Tensor,
                                         logits: torch.Tensor) -> torch.Tensor:
        """修复后的自适应融合方法"""
        try:
            max_logits = torch.max(logits, dim=1)[0]

            if not getattr(self, 'adaptive_fusion', True):
                # 固定权重融合
                fusion_weight = getattr(self, 'fusion_weight', 0.8)
                if fusion_weight is None:
                    fusion_weight = 0.8

                base_score = (fusion_weight * scale_score +
                            (1 - fusion_weight) * awlc_score)
            else:
                # 自适应权重调整
                confidence_weights = self._compute_confidence_weights(max_logits)
                fusion_weight = getattr(self, 'fusion_weight', 0.8)
                if fusion_weight is None:
                    fusion_weight = 0.8

                adaptive_weight = fusion_weight * confidence_weights
                base_score = adaptive_weight * scale_score + (1 - adaptive_weight) * awlc_score

            # 应用置信度调整
            return self._apply_confidence_adjustment(base_score, max_logits)

        except Exception as e:
            self.logger.error(f"自适应融合失败: {e}")
            # 回退到简单的平均融合
            return (scale_score + awlc_score) / 2

    def _compute_confidence_weights(self, max_logits: torch.Tensor) -> torch.Tensor:
        """计算置信度权重"""
        try:
            # 参数安全检查和默认值设置
            required_params = {
                'confidence_threshold_low': 0.3,
                'confidence_threshold_high': 0.7
            }

            for param, default in required_params.items():
                if not hasattr(self, param) or getattr(self, param) is None:
                    setattr(self, param, default)
                    self.logger.warning(f"参数 {param} 无效，使用默认值 {default}")

            # 确保参数是Tensor类型且在同一设备上
            threshold_low = torch.tensor(self.confidence_threshold_low,
                                         device=max_logits.device,
                                         dtype=max_logits.dtype)
            threshold_high = torch.tensor(self.confidence_threshold_high,
                                         device=max_logits.device,
                                         dtype=max_logits.dtype)

            # 安全的比较操作
            low_conf_mask = max_logits < threshold_low
            high_conf_mask = max_logits > threshold_high

            weights = torch.ones_like(max_logits)
            weights[low_conf_mask] = 0.3
            weights[high_conf_mask] = 0.7

            return weights

        except Exception as e:
            self.logger.error(f"置信度权重计算失败: {e}")
            # 回退到固定权重
            return torch.ones_like(max_logits) * 0.5

    def _apply_confidence_adjustment(self, scores: torch.Tensor,
                                     max_logits: torch.Tensor) -> torch.Tensor:
        """应用置信度调整"""
        try:
            # 参数安全检查和默认值设置
            required_params = {
                'confidence_threshold_low': 0.3,
                'confidence_threshold_high': 0.7,
                'low_confidence_boost': 1.5,
                'high_confidence_reduce': 0.5
            }

            for param, default in required_params.items():
                if not hasattr(self, param) or getattr(self, param) is None:
                    setattr(self, param, default)
                    self.logger.warning(f"参数 {param} 无效，使用默认值 {default}")

            # 转换为Tensor并确保设备一致
            threshold_low = torch.tensor(self.confidence_threshold_low,
                                         device=max_logits.device,
                                         dtype=max_logits.dtype)
            threshold_high = torch.tensor(self.confidence_threshold_high,
                                         device=max_logits.device,
                                         dtype=max_logits.dtype)

            # 安全的比较操作
            low_conf_mask = max_logits < threshold_low
            high_conf_mask = max_logits > threshold_high

            adjusted_scores = scores.clone()

            # 安全的应用调整因子
            if torch.any(low_conf_mask):
                adjusted_scores[low_conf_mask] = adjusted_scores[low_conf_mask] * self.low_confidence_boost

            if torch.any(high_conf_mask):
                adjusted_scores[high_conf_mask] = adjusted_scores[high_conf_mask] * self.high_confidence_reduce

            return adjusted_scores

        except Exception as e:
            self.logger.error(f"置信度调整失败: {e}")
            return scores  # 返回原始分数作为回退

    def _apply_scenario_optimization(self, scores: torch.Tensor,
                                     logits: torch.Tensor,
                                     activations: torch.Tensor) -> torch.Tensor:
        """应用特定场景优化"""
        max_logits = torch.max(logits, dim=1)[0]

        # 如果配置中包含near_ood检测参数，则应用
        if hasattr(self.config, 'postprocessor') and hasattr(self.config.postprocessor, 'scenario_optimization'):
            scenario_conf = self.config.postprocessor.scenario_optimization
            if hasattr(scenario_conf, 'enable_near_ood_boost'):
                near_ood_mask = max_logits < scenario_conf.near_ood_detection_threshold
                if torch.any(near_ood_mask):
                    boost_factor = scenario_conf.scale_weight_boost
                    scores[near_ood_mask] *= boost_factor

        return scores

    def _get_current_activations(self) -> Optional[torch.Tensor]:
        """安全获取当前激活值"""
        if 'penultimate' in self.penultimate_activations:
            return self.penultimate_activations['penultimate']
        return None

    def _log_processing_stats(self, logits: torch.Tensor,
                              awlc_score: torch.Tensor,
                              final_score: torch.Tensor):
        """记录处理统计信息"""
        if hasattr(self, 'debug_enabled') and self.debug_enabled:
            if hasattr(self, '_processing_count'):
                self._processing_count += 1
            else:
                self._processing_count = 1

            if self._processing_count % getattr(self, 'log_interval', 100) == 0:
                self.logger.info(
                    f"处理统计 - AWLC均值: {awlc_score.mean().item():.3f}, "
                    f"最终分数均值: {final_score.mean().item():.3f}, "
                    f"最大logit均值: {logits.max(dim=1)[0].mean().item():.3f}"
                )

    def _compute_scaled_logits(self, activations: torch.Tensor) -> torch.Tensor:
        """计算缩放后的logits，包含均值感知调整"""
        if activations is None or activations.numel() == 0:
            return torch.zeros((1, 1), device=activations.device) if activations is not None else torch.tensor([[0.0]])
        
        if activations.dim() > 2:
            activations = activations.view(activations.size(0), -1)

        # 计算增强的scale因子（包含均值感知）
        scale_factors = self._compute_enhanced_scale_factor_with_mean(activations)
        scaled_activations = activations * scale_factors.view(-1, 1)

        # 计算分类器输出
        if self.classifier_weight is None:
            # 如果分类器权重未提取，使用简单计算
            return torch.sum(scaled_activations, dim=1, keepdim=True)
        
        scaled_logits = torch.matmul(scaled_activations, self.classifier_weight.t())
        if self.classifier_bias is not None:
            scaled_logits += self.classifier_bias

        return scaled_logits

    def _compute_enhanced_scale_factor_with_mean(self, activations: torch.Tensor) -> torch.Tensor:
        """计算包含均值感知的增强scale因子"""
        device = activations.device

        # 检查参数是否存在
        if not hasattr(self, 'mean_beta'):
            self.mean_beta = 0.2
            self.logger.warning("mean_beta参数缺失，使用默认值0.2")
        if not hasattr(self, 'mean_boost'):
            self.mean_boost = 1.5
            self.logger.warning("mean_boost参数缺失，使用默认值1.5")
        if not hasattr(self, 'enable_mean_adjustment'):
            self.enable_mean_adjustment = True
        
        # 打印当前参数值
        if self.debug_enabled and (not hasattr(self, '_debug_counter') or self._debug_counter % 100 == 0):
            self.logger.info(f"均值感知参数: mean_beta={self.mean_beta}, mean_boost={self.mean_boost}, "
                           f"enable_mean_adjustment={self.enable_mean_adjustment}")
            if not hasattr(self, '_debug_counter'):
                self._debug_counter = 0
            self._debug_counter += 1

        if activations.dim() > 2:
            activations = activations.view(activations.size(0), -1)

        batch_size = activations.size(0)
        scale_factors = []

        for i in range(batch_size):
            activation = activations[i]

            if activation.numel() == 0 or torch.isnan(activation).any():
                scale_factors.append(torch.tensor(1.0, device=device))
                continue

            try:
                # 计算激活值的均值
                current_mean = activation.mean()
                
                # 计算基线的SCALE因子
                base_r = self._compute_base_scale_factor(activation)
                
                # 如果启用了均值感知调整
                if getattr(self, 'enable_mean_adjustment', True):
                    # 更新均值历史
                    if not hasattr(self, 'mean_history'):
                        self.mean_history = []
                    
                    self.mean_history.append(current_mean.item())
                    if len(self.mean_history) > getattr(self, 'mean_history_size', 100):
                        self.mean_history.pop(0)
                    
                    # 计算参考均值（历史均值的滑动平均）
                    if not hasattr(self, 'reference_mean') or self.reference_mean is None:
                        self.reference_mean = current_mean.item()
                    else:
                        # 使用指数移动平均更新参考均值
                        self.reference_mean = 0.9 * self.reference_mean + 0.1 * current_mean.item()
                    
                    # 计算均值差异
                    mean_diff = current_mean.item() - self.reference_mean
                    
                    # 计算均值调整因子
                    mean_beta = getattr(self, 'mean_beta', 0.2)
                    mean_boost = getattr(self, 'mean_boost', 1.5)
                    
                    adjustment_factor = 1.0
                    if mean_diff > 0:
                        # 当前均值高于参考均值，增加缩放因子
                        adjustment_factor = 1.0 + mean_beta * (mean_diff / (abs(self.reference_mean) + 1e-8))
                        if adjustment_factor > mean_boost:
                            adjustment_factor = mean_boost
                    elif mean_diff < 0:
                        # 当前均值低于参考均值，减小缩放因子
                        adjustment_factor = 1.0 / (1.0 + mean_beta * (-mean_diff / (abs(self.reference_mean) + 1e-8)))
                        if adjustment_factor < 1.0 / mean_boost:
                            adjustment_factor = 1.0 / mean_boost
                    
                    # 应用均值调整
                    r = base_r * adjustment_factor
                    
                    # 调试信息
                    if self.debug_enabled and i == 0:  # 只打印第一个样本的调试信息
                        self.logger.debug(f"样本0均值感知: 当前均值={current_mean.item():.4f}, "
                                        f"参考均值={self.reference_mean:.4f}, "
                                        f"均值差异={mean_diff:.4f}, "
                                        f"调整因子={adjustment_factor:.4f}, "
                                        f"基础缩放={base_r.item():.4f}, "
                                        f"最终缩放={r.item():.4f}")
                else:
                    r = base_r
                    if self.debug_enabled and i == 0:
                        self.logger.debug(f"均值感知已禁用，使用基础缩放: {r.item():.4f}")
                
                # 应用全局缩放因子
                scaling_factor = getattr(self, 'scaling_factor', 0.45)
                r = r * scaling_factor
                scale_factors.append(r)

            except Exception as e:
                if self.debug_enabled:
                    self.logger.warning(f"缩放因子计算失败，使用默认值: {e}")
                scale_factors.append(torch.tensor(1.0, device=device))

        return torch.stack(scale_factors)

    def _compute_activation_statistics(self, activation: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        计算激活值的统计特征
        注意：这里我们只计算均值，因为我们将基于方差的感知改为基于均值的感知
        """
        # 确保激活值有效
        if activation.numel() == 0:
            return {
                'mean': torch.tensor(0.0)
            }

        # 只计算均值
        mean = torch.mean(activation)

        return {
            'mean': mean
        }

    def _compute_base_scale_factor(self, activation: torch.Tensor) -> torch.Tensor:
        """计算基础SCALE因子"""
        p_value = torch.quantile(activation, self.percentile)
        Q = activation.sum()
        high_activations = activation[activation > p_value]
        Q_p = high_activations.sum() if len(high_activations) > 0 else torch.tensor(1.0)

        return Q / Q_p if Q_p > 0 else torch.tensor(1.0)

    def cleanup(self):
        """增强的清理方法"""
        for handle in self.hook_handles:
            handle.remove()
        self.hook_handles.clear()
        self.penultimate_activations.clear()
        self.logger.info("✓ 后处理器清理完成")

    def _process_awlc_only(self, logits: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """仅使用AWLC的处理"""
        awlc_score = self._compute_enhanced_awlc_score(logits)
        pred = torch.max(logits, dim=1)[1]
        return pred, awlc_score

    def _minimal_fallback_simple(self, data: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """最小化回退方法"""
        batch_size = data.shape[0]
        device = data.device
        pred = torch.zeros(batch_size, dtype=torch.long, device=device)
        score = torch.ones(batch_size, device=device) * 0.5
        return pred, score

    def _minimal_fallback(self, logits: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """最小化回退"""
        if logits is None or logits.numel() == 0:
            batch_size = 1
            device = torch.device('cpu')
        else:
            batch_size = logits.shape[0]
            device = logits.device
            
        pred = torch.zeros(batch_size, dtype=torch.long, device=device)
        score = torch.softmax(logits, dim=1).max(dim=1)[0] if logits is not None else torch.ones(batch_size, device=device) * 0.5
        return pred, score

    def _safe_fallback(self, data: torch.Tensor, error: Exception) -> Tuple[torch.Tensor, torch.Tensor]:
        """安全回退机制，确保在任何错误情况下都能返回有效结果"""
        try:
            batch_size = data.shape[0]
            device = data.device

            # 创建安全的默认值
            pred = torch.zeros(batch_size, dtype=torch.long, device=device)

            # 根据错误类型选择不同的回退策略
            if "NoneType" in str(error):
                # 对于 None 类型错误，使用简单策略
                score = torch.ones(batch_size, device=device) * 0.5
            else:
                # 其他错误使用随机分数
                score = torch.rand(batch_size, device=device)

            self.logger.warning(f"使用安全回退策略，错误: {error}")
            return pred, score

        except Exception as fallback_error:
            # 终极回退
            self.logger.critical(f"安全回退也失败: {fallback_error}")
            return torch.tensor([0]), torch.tensor([0.5])

    def _enhanced_safe_fallback(self, data: torch.Tensor, error: Exception) -> Tuple[torch.Tensor, torch.Tensor]:
        """增强的安全回退机制"""
        try:
            batch_size = data.shape[0]
            device = data.device

            # 根据错误类型选择不同的回退策略
            error_str = str(error)

            if 'NoneType' in error_str or 'attribute' in error_str:
                # 参数缺失错误，使用简单但稳定的策略
                pred = torch.zeros(batch_size, dtype=torch.long, device=device)

                # 尝试获取网络输出
                try:
                    with torch.no_grad():
                        logits = self.net(data)
                        score = torch.softmax(logits, dim=1).max(dim=1)[0]
                except:
                    score = torch.ones(batch_size, device=device) * 0.7

                self.logger.warning(f"使用参数缺失回退策略: {error}")

            elif 'Tensor' in error_str and 'NoneType' in error_str:
                # 类型比较错误，使用AWLC-only回退
                try:
                    with torch.no_grad():
                        logits = self.net(data)
                    return self._safe_process_awlc_only(logits)
                except:
                    pred = torch.zeros(batch_size, dtype=torch.long, device=device)
                    score = torch.ones(batch_size, device=device) * 0.6

                self.logger.warning(f"使用类型错误回退策略: {error}")

            else:
                # 其他错误使用基础回退
                pred = torch.zeros(batch_size, dtype=torch.long, device=device)
                score = torch.rand(batch_size, device=device) * 0.5 + 0.3  # 0.3-0.8之间的随机分数
                self.logger.warning(f"使用通用回退策略: {error}")

            return pred, score

        except Exception as fallback_error:
            # 终极回退
            self.logger.critical(f"增强安全回退也失败: {fallback_error}")
            return torch.tensor([0]), torch.tensor([0.5])

    def _safe_process_awlc_only(self, logits: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """安全的AWLC-only处理"""
        try:
            awlc_score = self._compute_enhanced_awlc_score(logits)
            pred = torch.max(logits, dim=1)[1]
            return pred, awlc_score
        except Exception as e:
            self.logger.error(f"AWLC-only处理失败: {e}")
            return self._minimal_fallback(logits)
    def inference(self, data_loader, **kwargs):
        """推理接口，兼容OpenOOD框架"""
        self.logger.info(f"开始推理，数据集大小: {len(data_loader.dataset)}")
        
        all_preds = []
        all_scores = []
        all_labels = []
        
        with torch.no_grad():
            for batch in tqdm(data_loader, desc="推理进度"):
                if isinstance(batch, dict):
                    data = batch['data'].cuda()
                    label = batch['label'].cuda() if 'label' in batch else None
                elif isinstance(batch, (list, tuple)):
                    data = batch[0].cuda()
                    label = batch[1].cuda() if len(batch) > 1 else None
                else:
                    data = batch.cuda()
                    label = None
                
                # 进行后处理
                pred, ood_score = self.postprocess(data)
                
                all_preds.append(pred.cpu())
                all_scores.append(ood_score.cpu())
                if label is not None:
                    all_labels.append(label.cpu())
        
        # 合并结果
        all_preds = torch.cat(all_preds, dim=0)
        all_scores = torch.cat(all_scores, dim=0)
        
        if all_labels:
            all_labels = torch.cat(all_labels, dim=0)
            return all_preds, all_scores, all_labels
        else:
            return all_preds, all_scores

    def extract_features(self, data_loader, **kwargs):
        """提取特征"""
        self.logger.info("开始提取特征...")
        
        all_features = []
        all_logits = []
        all_labels = []
        
        with torch.no_grad():
            for batch in tqdm(data_loader, desc="特征提取"):
                if isinstance(batch, dict):
                    data = batch['data'].cuda()
                    label = batch['label'].cuda() if 'label' in batch else None
                elif isinstance(batch, (list, tuple)):
                    data = batch[0].cuda()
                    label = batch[1].cuda() if len(batch) > 1 else None
                else:
                    data = batch.cuda()
                    label = None
                
                # 前向传播
                logits = self.net(data)
                activations = self._get_current_activations()
                
                # 获取特征
                if activations is not None:
                    if activations.dim() > 2:
                        features = activations.view(activations.size(0), -1)
                    else:
                        features = activations
                else:
                    # 回退：使用logits作为特征
                    features = logits
                
                all_features.append(features.cpu())
                all_logits.append(logits.cpu())
                if label is not None:
                    all_labels.append(label.cpu())
                
                # 清理激活值缓存
                self.penultimate_activations.clear()
        
        # 合并结果
        all_features = torch.cat(all_features, dim=0)
        all_logits = torch.cat(all_logits, dim=0)
        
        if all_labels:
            all_labels = torch.cat(all_labels, dim=0)
            return all_features, all_logits, all_labels
        else:
            return all_features, all_logits

    def compute_confidence_scores(self, logits: torch.Tensor) -> torch.Tensor:
        """计算置信度分数"""
        try:
            if logits is None or logits.numel() == 0:
                return torch.tensor([0.5])
            
            # 使用softmax概率
            probs = torch.softmax(logits, dim=1)
            confidence = probs.max(dim=1)[0]
            
            return confidence
            
        except Exception as e:
            self.logger.error(f"计算置信度分数失败: {e}")
            return torch.ones(logits.shape[0], device=logits.device) * 0.5

    def compute_uncertainty_scores(self, logits: torch.Tensor) -> torch.Tensor:
        """计算不确定性分数"""
        try:
            if logits is None or logits.numel() == 0:
                return torch.tensor([0.5])
            
            # 使用负熵作为不确定性
            probs = torch.softmax(logits, dim=1)
            log_probs = torch.log(probs + 1e-8)
            entropy = -torch.sum(probs * log_probs, dim=1)
            
            # 归一化
            max_entropy = torch.log(torch.tensor(logits.shape[1], dtype=torch.float32))
            uncertainty = entropy / max_entropy
            
            return uncertainty
            
        except Exception as e:
            self.logger.error(f"计算不确定性分数失败: {e}")
            return torch.ones(logits.shape[0], device=logits.device) * 0.5

    def compute_ood_score_with_uncertainty(self, 
                                         scale_score: torch.Tensor,
                                         awlc_score: torch.Tensor,
                                         logits: torch.Tensor) -> torch.Tensor:
        """结合不确定性的OOD分数计算"""
        try:
            # 计算不确定性
            uncertainty = self.compute_uncertainty_scores(logits)
            
            # 根据不确定性调整融合权重
            uncertainty_weight = 1.0 - uncertainty
            fusion_weight = getattr(self, 'fusion_weight', 0.8)
            
            # 不确定性加权融合
            base_score = (fusion_weight * scale_score + 
                         (1 - fusion_weight) * awlc_score)
            
            # 不确定性校正
            corrected_score = base_score * uncertainty_weight
            
            return corrected_score
            
        except Exception as e:
            self.logger.error(f"结合不确定性的OOD分数计算失败: {e}")
            # 回退到标准融合
            return self._adaptive_fusion_with_confidence(scale_score, awlc_score, logits)

    def evaluate_ood_detection(self, id_scores: torch.Tensor, 
                              ood_scores: torch.Tensor, 
                              id_labels: torch.Tensor = None) -> Dict[str, float]:
        """评估OOD检测性能"""
        try:
            from sklearn.metrics import roc_auc_score, average_precision_score
            import numpy as np
            
            # 准备标签
            id_labels_np = torch.ones(id_scores.shape[0]).numpy()
            ood_labels_np = torch.zeros(ood_scores.shape[0]).numpy()
            
            scores = torch.cat([id_scores, ood_scores], dim=0).cpu().numpy()
            labels = np.concatenate([id_labels_np, ood_labels_np], axis=0)
            
            # 计算AUROC
            auroc = roc_auc_score(labels, scores)
            
            # 计算AUPR
            aupr_in = average_precision_score(labels, scores, pos_label=1)
            aupr_out = average_precision_score(1 - labels, 1 - scores, pos_label=1)
            
            # 计算FPR@95TPR
            sorted_indices = np.argsort(scores)
            sorted_labels = labels[sorted_indices]
            
            n_id = np.sum(sorted_labels == 1)
            n_ood = np.sum(sorted_labels == 0)
            
            tp = np.cumsum(sorted_labels[::-1])[::-1]
            fp = n_ood - (len(sorted_labels) - np.arange(len(sorted_labels)) - tp)
            
            tpr = tp / n_id
            fpr = fp / n_ood
            
            # 找到TPR >= 0.95的最小阈值
            idx = np.where(tpr >= 0.95)[0]
            if len(idx) > 0:
                fpr_at_95 = fpr[idx[0]] * 100
            else:
                fpr_at_95 = 100.0
            
            return {
                'fpr@95': fpr_at_95,
                'auroc': auroc * 100,
                'aupr_in': aupr_in * 100,
                'aupr_out': aupr_out * 100
            }
            
        except Exception as e:
            self.logger.error(f"OOD检测评估失败: {e}")
            return {
                'fpr@95': 0.0,
                'auroc': 0.0,
                'aupr_in': 0.0,
                'aupr_out': 0.0
            }

    def analyze_activation_statistics(self, data_loader) -> Dict[str, Any]:
        """分析激活值统计信息"""
        self.logger.info("开始分析激活值统计信息...")
        
        all_means = []
        all_maxs = []
        all_mins = []
        
        with torch.no_grad():
            for batch in tqdm(data_loader, desc="统计信息分析"):
                if isinstance(batch, dict):
                    data = batch['data'].cuda()
                elif isinstance(batch, (list, tuple)):
                    data = batch[0].cuda()
                else:
                    data = batch.cuda()
                
                # 前向传播
                _ = self.net(data)
                activations = self._get_current_activations()
                
                if activations is not None:
                    if activations.dim() > 2:
                        activations = activations.view(activations.size(0), -1)
                    
                    # 计算统计信息
                    means = activations.mean(dim=1)
                    maxs = activations.max(dim=1)[0]
                    mins = activations.min(dim=1)[0]
                    
                    all_means.append(means.cpu())
                    all_maxs.append(maxs.cpu())
                    all_mins.append(mins.cpu())
                
                # 清理激活值缓存
                self.penultimate_activations.clear()
        
        if all_means:
            all_means = torch.cat(all_means, dim=0)
            all_maxs = torch.cat(all_maxs, dim=0)
            all_mins = torch.cat(all_mins, dim=0)
            
            stats = {
                'mean_activation': all_means.mean().item(),
                'std_activation': all_means.std().item(),
                'max_activation': all_maxs.mean().item(),
                'min_activation': all_mins.mean().item(),
                'activation_range': (all_mins.mean().item(), all_maxs.mean().item())
            }
            
            self.logger.info(f"激活值统计: 均值={stats['mean_activation']:.4f}, "
                           f"标准差={stats['std_activation']:.4f}, "
                           f"范围=[{stats['activation_range'][0]:.4f}, {stats['activation_range'][1]:.4f}]")
            
            return stats
        else:
            return {}

    def get_mean_history(self) -> list:
        """获取均值历史记录"""
        if hasattr(self, 'mean_history'):
            return self.mean_history.copy()
        else:
            return []

    def reset_mean_history(self):
        """重置均值历史记录"""
        if hasattr(self, 'mean_history'):
            self.mean_history.clear()
        if hasattr(self, 'reference_mean'):
            self.reference_mean = None
        self.logger.info("均值历史记录已重置")

    def save_state(self, path: str):
        """保存状态"""
        state = {
            'mean_beta': self.mean_beta,
            'mean_boost': self.mean_boost,
            'mean_history': getattr(self, 'mean_history', []),
            'reference_mean': getattr(self, 'reference_mean', None),
            'scaling_factor': self.scaling_factor,
            'percentile': self.percentile,
            'fusion_weight': self.fusion_weight
        }
        
        torch.save(state, path)
        self.logger.info(f"状态已保存到: {path}")

    def load_state(self, path: str):
        """加载状态"""
        try:
            state = torch.load(path)
            
            self.mean_beta = state.get('mean_beta', 0.2)
            self.mean_boost = state.get('mean_boost', 1.5)
            self.mean_history = state.get('mean_history', [])
            self.reference_mean = state.get('reference_mean', None)
            self.scaling_factor = state.get('scaling_factor', 0.45)
            self.percentile = state.get('percentile', 0.85)
            self.fusion_weight = state.get('fusion_weight', 0.8)
            
            self.logger.info(f"状态已从 {path} 加载")
            self.logger.info(f"均值感知参数: beta={self.mean_beta}, boost={self.mean_boost}")
            
        except Exception as e:
            self.logger.error(f"加载状态失败: {e}")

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
                'mean_history_size': getattr(self, 'mean_history_size', 100)
            },
            'adaptive_fusion_parameters': {
                'adaptive_fusion': self.adaptive_fusion,
                'confidence_threshold_low': self.confidence_threshold_low,
                'confidence_threshold_high': self.confidence_threshold_high,
                'low_confidence_boost': self.low_confidence_boost,
                'high_confidence_reduce': self.high_confidence_reduce
            },
            'debug_parameters': {
                'debug_enabled': self.debug_enabled,
                'log_interval': self.log_interval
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

    def __del__(self):
        """析构函数，清理资源"""
        self.cleanup()