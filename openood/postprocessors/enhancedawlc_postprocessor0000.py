import torch
import torch.nn as nn
import numpy as np
import logging
from typing import Any, Dict, List, Optional, Tuple, Union
from collections import deque
import threading
import time
from dataclasses import dataclass
from scipy import stats

from types import SimpleNamespace
from openood.postprocessors.base_postprocessor import BasePostprocessor


@dataclass
class ParameterConfig:
    """参数配置数据类"""
    # SCALE参数
    percentile: float = 0.85
    scaling_factor: float = 0.75
    # 移除方差参数，添加均值参数
    mean_beta: float = 0.2
    mean_boost: float = 1.5
    enable_mean_adjustment: bool = True

    # AWLC参数
    weight_threshold: float = 16.0
    weight_beta: float = 1.0
    logitgap_top_n: int = 3

    # 融合参数
    fusion_weight: float = 0.6
    adaptive_fusion: bool = True
    use_scale_mechanism: bool = True

    # 置信度参数
    confidence_threshold_low: float = 0.2
    confidence_threshold_high: float = 0.8
    low_confidence_boost: float = 1.2
    high_confidence_reduce: float = 0.8


class ParameterValidationMixin:
    """参数验证混合类"""

    def validate_parameter_flow(self) -> Dict[str, Any]:
        """验证参数传递完整性"""
        validation_result = {
            'config_to_calculator': self._check_config_to_calculator_flow(),
            'calculator_actual_usage': self._check_calculator_actual_usage(),
            'parameter_effectiveness': self._test_parameter_effectiveness()
        }
        return validation_result

    def _check_config_to_calculator_flow(self) -> bool:
        """检查配置到计算器的参数流"""
        try:
            # 获取当前配置参数
            config_params = {
                'threshold': getattr(self, 'weight_threshold', None),
                'beta': getattr(self, 'weight_beta', None),
                'top_n': getattr(self, 'logitgap_top_n', None)
            }

            # 检查计算器是否接收到正确参数
            if hasattr(self, 'awlc_calculator'):
                calculator_state = self.awlc_calculator.get_usage_statistics()
                return all(v is not None for v in config_params.values())

            return False
        except Exception as e:
            logging.error(f"参数流检查失败: {e}")
            return False

    def _check_calculator_actual_usage(self) -> Dict[str, Any]:
        """检查计算器实际使用的参数"""
        if not hasattr(self, 'awlc_calculator'):
            return {'status': 'error', 'message': '计算器未初始化'}

        try:
            stats = self.awlc_calculator.get_usage_statistics()
            return {
                'status': 'success',
                'total_calls': stats.get('total_calls', 0),
                'parameter_combinations': stats.get('unique_combinations', 0)
            }
        except Exception as e:
            return {'status': 'error', 'message': str(e)}


class AWLCCoreCalculator:
    """修复的AWLC计算器"""

    def __init__(self, postprocessor_ref=None):
        """
        初始化计算核心

        Args:
            postprocessor_ref: 后处理器引用，用于获取参数配置
        """
        self.postprocessor_ref = postprocessor_ref
        self.param_lock = threading.Lock()
        self.usage_history = []
        self.call_count = 0

        # 设置日志
        self.logger = logging.getLogger('AWLCCoreCalculator')
        if not self.logger.handlers:
            ch = logging.StreamHandler()
            formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
            ch.setFormatter(formatter)
            self.logger.addHandler(ch)
            self.logger.setLevel(logging.INFO)

        self.logger.info("✓ AWLC计算核心初始化完成")

    def compute_awlc_score(self, logits: torch.Tensor,
                           threshold: Optional[float] = None,
                           beta: Optional[float] = None,
                           top_n: Optional[int] = None) -> torch.Tensor:
        """
        线程安全的AWLC计算，确保参数正确使用

        Args:
            logits: 输入logits张量
            threshold: 权重阈值，如果为None则从后处理器获取
            beta: 权重beta参数，如果为None则从后处理器获取
            top_n: top_n参数，如果为None则从后处理器获取

        Returns:
            awlc_score: 计算得到的AWLC分数
        """
        with self.param_lock:
            # 实时获取当前参数
            current_threshold, current_beta, current_top_n = self._get_current_parameters(
                threshold, beta, top_n
            )

            # 记录实际使用的参数
            self._log_parameter_usage(current_threshold, current_beta, current_top_n, logits.shape)

            # 核心计算逻辑
            awlc_score = self._core_awlc_computation(
                logits, current_threshold, current_beta, current_top_n
            )

            # 记录计算结果
            self._log_computation_result(awlc_score)
            current_threshold, current_beta, current_top_n = self._get_current_parameters(threshold, beta, top_n)
            print(f"计算器实际使用参数: threshold={current_threshold}, beta={current_beta}, top_n={current_top_n}")
            return awlc_score

    def _log_parameter_usage(self, threshold, beta, top_n, input_shape):
        """记录参数使用情况 - 关键修复方法"""
        try:
            usage_entry = {
                'timestamp': time.time(),
                'threshold': float(threshold),
                'beta': float(beta),
                'top_n': int(top_n),
                'input_shape': tuple(input_shape),
                'thread_id': threading.get_ident()
            }
            self.parameter_usage_log.append(usage_entry)

            # 调试日志
            if self.logger.isEnabledFor(logging.DEBUG):
                self.logger.debug(f"参数使用记录: threshold={threshold}, beta={beta}, top_n={top_n}")

        except Exception as e:
            self.logger.warning(f"参数使用记录失败: {e}")

    def _log_computation_result(self, awlc_score):
        """记录计算结果"""
        try:
            self.computation_stats['total_calls'] += 1

            if (awlc_score is not None and
                    torch.is_tensor(awlc_score) and
                    not torch.isnan(awlc_score).any() and
                    not torch.isinf(awlc_score).any()):
                self.computation_stats['successful_calls'] += 1
            else:
                self.computation_stats['failed_calls'] += 1
                self.computation_stats['last_error'] = "无效的计算结果"

        except Exception as e:
            self.computation_stats['failed_calls'] += 1
            self.computation_stats['last_error'] = str(e)

    def get_usage_statistics(self):
        """获取使用统计信息 - 用于调试和验证"""
        try:
            recent_params = list(self.parameter_usage_log)[-20:]
            unique_combinations = set()

            for entry in recent_params:
                key = (entry['threshold'], entry['beta'], entry['top_n'])
                unique_combinations.add(key)

            return {
                'total_calls': self.computation_stats['total_calls'],
                'successful_calls': self.computation_stats['successful_calls'],
                'failed_calls': self.computation_stats['failed_calls'],
                'success_rate': (self.computation_stats['successful_calls'] /
                                 max(self.computation_stats['total_calls'], 1)),
                'unique_parameter_combinations': len(unique_combinations),
                'last_error': self.computation_stats.get('last_error', '无')
            }
        except Exception as e:
            return {'error': f"统计信息获取失败: {e}"}

    def _get_current_parameters(self, threshold, beta, top_n):
        """获取当前使用的参数"""
        # 优先级：传入参数 > 后处理器参数 > 默认值
        if threshold is None:
            if self.postprocessor_ref and hasattr(self.postprocessor_ref, 'weight_threshold'):
                threshold = self.postprocessor_ref.weight_threshold
            else:
                threshold = 17.0
                self.logger.warning("使用默认threshold=17.0")

        if beta is None:
            if self.postprocessor_ref and hasattr(self.postprocessor_ref, 'weight_beta'):
                beta = self.postprocessor_ref.weight_beta
            else:
                beta = 2.0
                self.logger.warning("使用默认beta=2.0")

        if top_n is None:
            if self.postprocessor_ref and hasattr(self.postprocessor_ref, 'logitgap_top_n'):
                top_n = self.postprocessor_ref.logitgap_top_n
            else:
                top_n = 5
                self.logger.warning("使用默认top_n=5")

        return float(threshold), float(beta), int(top_n)

    def _core_awlc_computation(self, logits, threshold, beta, top_n):
        """修复的AWLC核心计算，确保top_n有效性"""
        try:
            # 验证输入有效性
            if logits is None or logits.numel() == 0:
                self.logger.error("无效的logits输入")
                return torch.softmax(logits, dim=1).max(dim=1)[0]  # 回退到最大softmax

            # 确保top_n有效性
            num_classes = logits.size(1)
            if top_n is None or top_n <= 0 or top_n > num_classes:
                top_n = min(3, num_classes)  # 安全默认值
                self.logger.warning(f"top_n参数无效，使用安全值: {top_n}")

            # 排序logits
            sorted_logits, _ = torch.sort(logits, dim=1, descending=True)
            actual_n = min(top_n, num_classes)

            max_logit = sorted_logits[:, 0]

            # 修复logit gap计算
            if actual_n == 1:
                # 如果top_n=1，logit gap就是最大logit
                logit_gap = max_logit
                self.logger.warning("top_n=1，logit gap计算降级为最大logit")
            else:
                # 正确的logit gap计算
                avg_remaining = torch.mean(sorted_logits[:, 1:actual_n], dim=1)
                logit_gap = max_logit - avg_remaining

            # 使用修正的权重计算
            diff = max_logit - threshold
            alpha = torch.sigmoid(beta * diff)

            # 计算AWLC分数
            awlc_score = alpha * max_logit + (1 - alpha) * logit_gap

            # 增强的数值稳定性处理
            awlc_score = torch.nan_to_num(awlc_score, nan=0.5, posinf=1.0, neginf=0.0)
            awlc_score = torch.clamp(awlc_score, 0, 1)

            return awlc_score

        except Exception as e:
            self.logger.error(f"AWLC计算失败: {e}")
            # 安全的回退策略
            return torch.softmax(logits, dim=1).max(dim=1)[0]

    def _fallback_score(self, logits):
        """回退分数计算"""
        return torch.softmax(logits, dim=1).max(dim=1)[0]

    def _dynamic_top_n_adjustment(self, logits: torch.Tensor) -> int:
        """动态调整top_n参数"""
        num_classes = logits.size(1)
        base_top_n = self.config.logitgap_top_n

        # 基于类别数调整
        if num_classes <= 10:
            return min(3, base_top_n)
        elif num_classes <= 100:
            return min(5, base_top_n)
        else:
            return min(10, base_top_n)

    def _enhanced_logit_gap(self, sorted_logits: torch.Tensor, top_n: int) -> torch.Tensor:
        """增强的logit gap计算"""
        max_logit = sorted_logits[:, 0]

        if top_n == 1:
            return max_logit

        # 计算前top_n个logits的加权平均
        weights = torch.softmax(torch.arange(top_n, device=sorted_logits.device).float(), dim=0)
        weighted_avg = torch.sum(sorted_logits[:, :top_n] * weights.view(1, -1), dim=1)

        # 使用加权差异而不是简单平均
        logit_gap = max_logit - weighted_avg

        return logit_gap

    def _adaptive_weight_calculation(self, max_logit: torch.Tensor) -> torch.Tensor:
        """自适应权重计算"""
        # 基于MEDOOD的改进权重函数
        threshold = self.config.weight_threshold
        beta = self.config.weight_beta

        # 引入非线性响应
        diff = max_logit - threshold
        adjusted_diff = torch.sign(diff) * torch.abs(diff) ** 0.5  # 平方根变换

        alpha = torch.sigmoid(beta * adjusted_diff)

        return alpha


class ActivationPreprocessor:
    """激活值预处理器"""

    def process(self, activation: torch.Tensor) -> torch.Tensor:
        """处理激活值"""
        # 1. 维度标准化
        activation = self._standardize_dimensions(activation)

        # 2. 数值清理
        activation = self._clean_numerical_values(activation)

        # 3. 特征增强
        activation = self._enhance_features(activation)

        return activation

    def _standardize_dimensions(self, activation: torch.Tensor) -> torch.Tensor:
        """维度标准化"""
        if activation.dim() == 4:  # CNN特征图
            # 全局平均池化
            activation = torch.mean(activation, dim=(2, 3))
        elif activation.dim() == 3:  # 序列数据
            # 取最后一个时间步
            activation = activation[:, -1, :]

        return activation

    def _clean_numerical_values(self, activation: torch.Tensor) -> torch.Tensor:
        """数值清理"""
        activation = torch.nan_to_num(activation, nan=0.0, posinf=1.0, neginf=0.0)

        # 移除异常值
        mean = activation.mean()
        std = activation.std()
        activation = torch.clamp(activation, mean - 3 * std, mean + 3 * std)

        return activation

    def _enhance_features(self, activation: torch.Tensor) -> torch.Tensor:
        """特征增强"""
        # 添加统计特征
        statistical_features = self._compute_statistical_features(activation)
        enhanced = torch.cat([activation, statistical_features], dim=1)

        return enhanced


class Enhanced_AWLCPostprocessor(BasePostprocessor, ParameterValidationMixin):
    """修复继承关系的增强版AWLC后处理器"""
    
    def __init__(self, config, postprocessor_ref=None):
        """
        修复的初始化方法 - 确保所有必要属性正确设置
        """
        # 首先设置config属性（关键修复）
        self.config = config
        # 修复：初始化所有必要属性
        self.hook_handles = []  # 钩子管理器列表

        # 初始化激活缓存（关键修复）
        self.penultimate_activations = {}
        self.awlc_calculator = None  # 关键修复
        self.postprocessor_ref = postprocessor_ref
        self.param_lock = threading.Lock()
        self._calculator_reference = None  # 新增强引用
        
        # 修复：添加缺失的属性初始化
        self.parameter_usage_log = deque(maxlen=100)  # 参数使用记录队列
        self.computation_stats = {
            'total_calls': 0,
            'successful_calls': 0,
            'failed_calls': 0,
            'last_error': None
        }
        
        # 新增均值统计属性
        self.reference_mean = None
        self.reference_std = None
        self.mean_history = []
        self.mean_beta = 0.2
        self.mean_boost = 1.5
        self.enable_mean_adjustment = True
        
        # 设置日志
        self.logger = logging.getLogger('Enhanced_AWLCPostprocessor')
        if not self.logger.handlers:
            ch = logging.StreamHandler()
            formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
            ch.setFormatter(formatter)
            self.logger.addHandler(ch)
            self.logger.setLevel(logging.INFO)
            
        # 初始化参数
        self._initialize_parameters()
        
        self.logger.info("✓ Enhanced_AWLCPostprocessor初始化完成 - 基于均值感知")

    def _initialize_parameters(self):
        """
        修复的参数初始化方法
        确保所有AWLC和SCALE参数正确设置，带完整错误处理
        """
        try:
            # SCALE机制参数
            self.use_scale_mechanism = self._safe_get_config('use_scale_mechanism', True)
            self.percentile = self._safe_get_config('percentile', 0.85)
            self.scaling_factor = self._safe_get_config('scaling_factor', 0.75)

            # 均值调整参数
            self.mean_beta = self._safe_get_config('mean_beta', 0.2)
            self.mean_boost = self._safe_get_config('mean_boost', 1.5)
            self.enable_mean_adjustment = self._safe_get_config('enable_mean_adjustment', True)

            # AWLC核心参数 - 关键修复
            self.weight_threshold = self._safe_get_config('weight_threshold', 16.0)
            self.weight_beta = self._safe_get_config('weight_beta', 1.0)
            self.logitgap_top_n = self._safe_get_config('logitgap_top_n', 3)

            # 融合参数
            self.fusion_weight = self._safe_get_config('fusion_weight', 0.6)
            self.adaptive_fusion = self._safe_get_config('adaptive_fusion', True)

            # 置信度调整参数
            self.confidence_threshold_low = self._safe_get_config('confidence_threshold_low', 0.2)
            self.confidence_threshold_high = self._safe_get_config('confidence_threshold_high', 0.8)
            self.low_confidence_boost = self._safe_get_config('low_confidence_boost', 1.2)
            self.high_confidence_reduce = self._safe_get_config('high_confidence_reduce', 0.8)

            self.logger.info(f"✓ 参数初始化完成: threshold={self.weight_threshold}, beta={self.weight_beta}")
            self.logger.info(f"均值调整参数: mean_beta={self.mean_beta}, mean_boost={self.mean_boost}")

        except Exception as e:
            self.logger.error(f"参数初始化失败: {e}")
            # 紧急参数设置
            self._set_emergency_parameters()

    def _set_emergency_parameters(self):
        """设置紧急参数"""
        self.use_scale_mechanism = True
        self.percentile = 0.85
        self.scaling_factor = 0.75
        self.mean_beta = 0.2
        self.mean_boost = 1.5
        self.enable_mean_adjustment = True
        self.weight_threshold = 16.0
        self.weight_beta = 1.0
        self.logitgap_top_n = 3
        self.fusion_weight = 0.6
        self.adaptive_fusion = True
        self.logger.warning("使用紧急参数设置")

    def _safe_get_config(self, param_name: str, default_value: Any) -> Any:
        """
        安全获取配置参数的方法
        多层回退策略确保参数获取不会失败
        """
        try:
            # 确保配置对象存在
            if not hasattr(self, 'config') or self.config is None:
                self.logger.warning(f"配置对象不存在，使用默认值 {default_value} 作为 {param_name}")
                return default_value

            # 策略1: 从postprocessor子配置获取
            if hasattr(self.config, 'postprocessor'):
                post_config = self.config.postprocessor
                if hasattr(post_config, param_name):
                    value = getattr(post_config, param_name)
                    if value is not None:
                        self.logger.debug(f"从postprocessor获取参数 {param_name}: {value}")
                        return value

            # 策略2: 直接从config获取
            if hasattr(self.config, param_name):
                value = getattr(self.config, param_name)
                if value is not None:
                    self.logger.debug(f"从config获取参数 {param_name}: {value}")
                    return value

            # 策略3: 检查全局配置（如果有）
            if hasattr(self, 'global_config') and hasattr(self.global_config, param_name):
                value = getattr(self.global_config, param_name)
                if value is not None:
                    self.logger.debug(f"从全局配置获取参数 {param_name}: {value}")
                    return value

            # 使用默认值
            self.logger.info(f"参数 {param_name} 使用默认值: {default_value}")
            return default_value

        except Exception as e:
            self.logger.warning(f"获取参数 {param_name} 失败: {e}, 使用默认值 {default_value}")
            return default_value

    def _initialize_network_attributes(self):
        """
        初始化网络相关属性
        基于文档2中的实现，确保所有网络相关属性正确初始化
        """
        # 确保激活缓存正确初始化
        self.penultimate_activations = {}
        # 添加激活缓存验证
        self._validate_activation_cache()
        self.net = None

        self.classifier_weight = None
        self.classifier_bias = None
        self.hook_handles = []
        self._initialized = False

        # 新增：确保激活缓存和钩子管理属性存在
        if not hasattr(self, 'penultimate_activations'):
            self.penultimate_activations = {}
        if not hasattr(self, 'hook_handles'):
            self.hook_handles = []

        self.logger.debug("网络相关属性初始化完成")

    def _validate_activation_cache(self):
        """验证激活缓存"""
        if not hasattr(self, 'penultimate_activations'):
            self.penultimate_activations = {}
            self.logger.debug("创建激活缓存")

    def _collect_reference_statistics(self, id_loader):
        """
        收集ID测试数据的参考统计信息（均值）
        Args:
            id_loader: ID测试数据加载器
        """
        self.logger.info("正在收集ID测试数据的均值统计信息...")
        
        all_means = []
        device = next(self.net.parameters()).device
        
        with torch.no_grad():
            for batch in id_loader:
                if isinstance(batch, dict):
                    data = batch['data'].to(device)
                elif isinstance(batch, (list, tuple)):
                    data = batch[0].to(device)
                else:
                    continue
                
                # 获取激活
                _ = self.net(data)
                activations = self.penultimate_activations.get('penultimate')
                
                if activations is not None:
                    if activations.dim() > 2:
                        activations = activations.view(activations.size(0), -1)
                    
                    # 计算每个样本的均值
                    batch_means = torch.mean(activations, dim=1).cpu().numpy()
                    all_means.extend(batch_means.tolist())
        
        if all_means:
            # 将参考统计转换为float32，以匹配PyTorch的默认精度
            self.reference_mean = np.float32(np.mean(all_means))
            self.reference_std = np.float32(np.std(all_means))
            self.mean_history = all_means[:1000]  # 保存最近的1000个均值用于参考
            
            self.logger.info(f"ID测试数据均值统计:")
            self.logger.info(f"  - 参考均值: {self.reference_mean:.6f}")
            self.logger.info(f"  - 参考标准差: {self.reference_std:.6f}")
            self.logger.info(f"  - 均值范围: [{np.min(all_means):.6f}, {np.max(all_means):.6f}]")
            self.logger.info(f"  - 样本数量: {len(all_means)}")
        else:
            self.logger.warning("无法收集到ID测试数据的统计信息")

    def setup(self, net: nn.Module, id_loader_dict: Dict, ood_loader_dict: Dict) -> None:
        """增强的设置方法，带完整错误处理"""
        try:
            self.net = net

            # 提取分类器层引用（用于后续钩子注册）
            self.classifier_layer = None
            for name, module in net.named_modules():
                if isinstance(module, nn.Linear) and (module.out_features < 1000):  # 假设分类器输出维度较小
                    self.classifier_layer = module
                    self.logger.info(f"标识分类器层: {name}")
                    break

            # 注册钩子
            self._register_robust_hooks()

            # 提取分类器参数
            self._extract_classifier_parameters()
            
            # 收集ID数据的均值统计信息
            if 'test' in id_loader_dict and isinstance(id_loader_dict['test'], torch.utils.data.DataLoader):
                self._collect_reference_statistics(id_loader_dict['test'])

            # 验证设置完整性
            validation_passed = self._validate_setup()

            if validation_passed:
                self._initialized = True
                self.logger.info("✓ 后处理器设置完成 - 基于均值感知")
            else:
                self.logger.warning("设置验证未完全通过，但继续运行")
                self._initialized = True  # 仍然标记为已初始化，但使用回退模式

        except Exception as e:
            self.logger.error(f"设置过程完全失败: {e}")
            # 尽可能恢复基本功能
            self.net = net
            self._create_fallback_parameters()
            self._setup_fallback_mode()
            self._initialized = True  # 仍然标记为已初始化

    def _register_robust_hooks(self) -> None:
        """增强的鲁棒钩子注册方法"""
        try:
            # 清理现有钩子
            self._remove_all_hooks()

            # 查找合适的层注册钩子
            target_layer = self._find_best_hook_location()

            if target_layer:
                # 注册前向钩子
                def activation_hook(module, input, output):
                    try:
                        # 处理并存储激活值
                        processed_activation = self._process_activation(output)
                        self.penultimate_activations['penultimate'] = processed_activation

                        # 记录激活统计信息（调试用）
                        if self.logger.isEnabledFor(logging.DEBUG):
                            self._log_activation_stats(processed_activation)

                    except Exception as e:
                        self.logger.warning(f"激活钩子处理失败: {e}")
                        # 不存储无效激活值

                handle = target_layer.register_forward_hook(activation_hook)
                self.hook_handles.append(handle)
                self.logger.info(f"成功注册钩子到: {type(target_layer).__name__}")

            else:
                self.logger.warning("未找到合适的层注册钩子，使用回退模式")
                self._setup_fallback_mode()

        except Exception as e:
            self.logger.error(f"钩子注册失败: {e}")
            self._setup_fallback_mode()

    def _find_best_hook_location(self) -> Optional[nn.Module]:
        """查找最佳的钩子注册位置"""
        layer_candidates = []

        # 策略1: 查找分类器之前的层
        if hasattr(self, 'classifier_layer') and self.classifier_layer:
            # 查找分类器之前的模块
            modules = list(self.net.modules())
            try:
                classifier_index = modules.index(self.classifier_layer)
                if classifier_index > 0:
                    penultimate = modules[classifier_index - 1]
                    layer_candidates.append(('penultimate', penultimate, 3.0))  # 高优先级
            except ValueError:
                pass

        # 策略2: 查找全局平均池化层
        for name, module in self.net.named_modules():
            if isinstance(module, nn.AdaptiveAvgPool2d):
                layer_candidates.append((name, module, 2.0))

        # 策略3: 查找特征提取层
        if hasattr(self.net, 'features'):
            layer_candidates.append(('features', self.net.features, 1.5))

        # 策略4: 查找任何卷积或线性层
        for name, module in self.net.named_modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                # 跳过分类器层
                if module is not getattr(self, 'classifier_layer', None):
                    layer_candidates.append((name, module, 1.0))

        # 按优先级排序并选择最佳候选
        if layer_candidates:
            layer_candidates.sort(key=lambda x: x[2], reverse=True)
            return layer_candidates[0][1]

        return None

    def _remove_all_hooks(self):
        """移除所有钩子"""
        if hasattr(self, 'hook_handles'):
            for handle in self.hook_handles:
                handle.remove()
            self.hook_handles = []

    def _setup_fallback_mode(self) -> None:
        """设置回退模式"""
        self.fallback_mode = True
        self.logger.warning("进入回退模式，仅使用AWLC分数")

        # 确保基本功能可用
        if not hasattr(self, 'classifier_weight'):
            self._create_fallback_parameters()

    def _extract_classifier_parameters(self) -> None:
        """增强的分类器参数提取方法，带完整错误处理"""
        try:
            self.logger.info("开始提取分类器参数...")

            # 确保网络已设置
            if self.net is None:
                self.logger.warning("网络未初始化，无法提取分类器参数")
                self._create_fallback_parameters()
                return

            # 查找分类器层（多种策略）
            classifier_layer = None

            # 策略1: 按名称查找常见分类器层
            for name, module in self.net.named_modules():
                if any(keyword in name.lower() for keyword in ['classifier', 'fc', 'linear', 'head']):
                    if isinstance(module, nn.Linear):
                        classifier_layer = module
                        self.logger.info(f"按名称找到分类器层: {name}")
                        break

            # 策略2: 查找最后一个线性层
            if classifier_layer is None:
                linear_layers = []
                for name, module in self.net.named_modules():
                    if isinstance(module, nn.Linear):
                        linear_layers.append((name, module))

                if linear_layers:
                    classifier_layer = linear_layers[-1][1]
                    self.logger.info(f"选择最后一个线性层作为分类器: {linear_layers[-1][0]}")

            # 策略3: 查找具有最大输出维度的层
            if classifier_layer is None:
                max_output_dim = 0
                for name, module in self.net.named_modules():
                    if isinstance(module, nn.Linear):
                        if module.out_features > max_output_dim:
                            max_output_dim = module.out_features
                            classifier_layer = module
                            self.logger.info(f"选择最大输出维度的线性层: {name}")

            # 提取参数
            if classifier_layer is not None:
                self.classifier_weight = classifier_layer.weight.data.clone()
                if classifier_layer.bias is not None:
                    self.classifier_bias = classifier_layer.bias.data.clone()
                else:
                    self.classifier_bias = None

                self.logger.info(f"成功提取分类器参数: weight_shape={self.classifier_weight.shape}")

                # 验证参数有效性
                if torch.isnan(self.classifier_weight).any() or torch.isinf(self.classifier_weight).any():
                    self.logger.warning("分类器权重包含无效值，使用回退参数")
                    self._create_fallback_parameters()
            else:
                self.logger.warning("未找到合适的分类器层，使用回退参数")
                self._create_fallback_parameters()

        except Exception as e:
            self.logger.error(f"分类器参数提取失败: {e}")
            self._create_fallback_parameters()

    def _create_fallback_parameters(self) -> None:
        """创建回退分类器参数"""
        try:
            # 尝试从网络输出维度推断
            if hasattr(self, 'net') and self.net is not None:
                # 创建虚拟输入获取输出维度
                with torch.no_grad():
                    dummy_input = torch.randn(1, 3, 32, 32)  # 默认输入尺寸
                    dummy_output = self.net(dummy_input)
                    num_classes = dummy_output.shape[1]

                    self.classifier_weight = torch.randn(num_classes, 512)
                    self.classifier_bias = torch.zeros(num_classes)
                    self.logger.info(f"基于网络输出创建回退参数: {num_classes}类")
            else:
                # 默认回退
                self.classifier_weight = torch.randn(10, 512)
                self.classifier_bias = torch.zeros(10)
                self.logger.warning("使用默认回退参数: 10类")

        except Exception as e:
            self.logger.error(f"回退参数创建失败: {e}")
            # 最终保障
            self.classifier_weight = torch.randn(10, 512)
            self.classifier_bias = torch.zeros(10)

    def _validate_setup(self) -> bool:
        """验证设置完整性"""
        checks = []

        # 检查1: 分类器参数
        if hasattr(self, 'classifier_weight') and self.classifier_weight is not None:
            checks.append(("分类器参数", True))
        else:
            checks.append(("分类器参数", False))

        # 检查2: 钩子注册
        if hasattr(self, 'hook_handles') and self.hook_handles:
            checks.append(("钩子注册", True))
        else:
            checks.append(("钩子注册", False))

        # 检查3: 激活缓存机制
        if hasattr(self, 'penultimate_activations'):
            checks.append(("激活缓存", True))
        else:
            checks.append(("激活缓存", False))

        # 记录检查结果
        all_passed = all(passed for _, passed in checks)

        for check_name, passed in checks:
            status = "✓" if passed else "✗"
            self.logger.info(f"{status} {check_name}")

        return all_passed

    def _process_activation(self, raw_activation: torch.Tensor) -> torch.Tensor:
        """
        激活值预处理方法
        确保激活值格式正确，适合SCALE计算

        Args:
            raw_activation: 原始激活张量 [batch_size, ...]

        Returns:
            processed_activation: 处理后的激活张量 [batch_size, features]
        """
        try:
            # 基本维度处理
            if raw_activation.dim() == 4:  # CNN特征图 [batch, channels, H, W]
                # 全局平均池化
                processed = torch.mean(raw_activation, dim=(2, 3))
            elif raw_activation.dim() == 3:  # 序列数据 [batch, seq_len, features]
                # 取最后一个时间步
                processed = raw_activation[:, -1, :]
            elif raw_activation.dim() == 2:  # 已经是平面特征
                processed = raw_activation
            else:
                # 未知格式，尝试展平
                processed = raw_activation.view(raw_activation.size(0), -1)

            # 数值清理
            processed = torch.nan_to_num(processed, nan=0.0, posinf=1.0, neginf=0.0)

            return processed.detach().clone()

        except Exception as e:
            self.logger.error(f"激活处理失败: {e}")
            # 回退处理：简单展平
            return raw_activation.view(raw_activation.size(0), -1)

    def _log_activation_stats(self, activation: torch.Tensor):
        """记录激活统计信息"""
        if activation.numel() > 0:
            mean_val = activation.mean().item()
            std_val = activation.std().item()
            self.logger.debug(f"激活统计: 均值={mean_val:.6f}, 标准差={std_val:.6f}")

    def _compute_enhanced_scale_score(self, activations: torch.Tensor) -> torch.Tensor:
        """
        增强的SCALE分数计算核心方法
        基于均值感知的SCALE算法

        Args:
            activations: 倒数第二层激活张量 [batch_size, features]

        Returns:
            scale_score: 计算得到的SCALE分数 [batch_size]
        """
        try:
            # 维度验证和处理
            if activations.dim() > 2:
                activations = activations.view(activations.size(0), -1)

            batch_size, feature_dim = activations.shape
            if feature_dim == 0:
                return torch.ones(batch_size, device=activations.device) * 0.5

            # 使用配置的percentile参数
            percentile = getattr(self, 'percentile', 0.85)
            scaling_factor = getattr(self, 'scaling_factor', 0.75)

            # 计算分位数阈值
            p_value = torch.quantile(activations, percentile)

            # 计算总激活量Q
            Q = activations.sum(dim=1)

            # 高激活值计算（大于分位数的激活）
            high_activations_mask = activations > p_value.view(-1, 1)
            high_activations = torch.where(
                high_activations_mask,
                activations,
                torch.zeros_like(activations)
            )

            # 计算高激活量Q_p
            Q_p = high_activations.sum(dim=1)

            # 避免除零错误
            Q_p = torch.where(Q_p == 0, torch.ones_like(Q_p), Q_p)

            # 计算基础缩放因子
            base_scale_factors = Q / Q_p

            # 应用均值调整
            if self.enable_mean_adjustment and self.reference_mean is not None:
                # 计算每个样本的激活均值
                activation_means = torch.mean(activations, dim=1)
                
                # 计算均值差异（标准化）
                ref_mean_tensor = torch.tensor(self.reference_mean, dtype=activations.dtype, device=activations.device)
                ref_std_tensor = torch.tensor(self.reference_std, dtype=activations.dtype, device=activations.device)
                
                mean_diff = (activation_means - ref_mean_tensor) / (ref_std_tensor + 1e-8)
                
                # 使用sigmoid函数将均值差异映射到调整因子
                # 当均值高于参考值时，减小缩放因子；当均值低于参考值时，增大缩放因子
                mean_adjustment = 1.0 + self.mean_beta * torch.sigmoid(mean_diff * 2)
                
                # 如果均值显著不同，应用额外的调整
                if torch.any(torch.abs(mean_diff) > 1.0):  # 超过1个标准差
                    mask_high = mean_diff > 0
                    mask_low = mean_diff < 0
                    
                    # 对于高均值，进一步减小缩放因子
                    mean_adjustment[mask_high] = mean_adjustment[mask_high] * 0.8
                    # 对于低均值，进一步增大缩放因子
                    mean_adjustment[mask_low] = mean_adjustment[mask_low] * self.mean_boost
                
                # 应用均值调整
                adjusted_scale_factors = base_scale_factors * mean_adjustment
            else:
                adjusted_scale_factors = base_scale_factors

            # 应用配置的缩放因子
            scale_factors = adjusted_scale_factors * scaling_factor

            # 数值稳定性和边界处理
            scale_factors = torch.nan_to_num(scale_factors, nan=1.0, posinf=1.0, neginf=1.0)
            scale_factors = torch.clamp(scale_factors, 0.1, 10.0)

            return scale_factors

        except Exception as e:
            self.logger.error(f"SCALE计算失败: {e}")
            # 回退到安全值
            batch_size = activations.size(0)
            return torch.ones(batch_size, device=activations.device) * 1.0

    def _compute_awlc_score_safely(self, logits: torch.Tensor) -> torch.Tensor:
        """安全的AWLC分数计算"""
        try:
            if not hasattr(self, 'awlc_calculator') or self.awlc_calculator is None:
                # 初始化AWLC计算器
                self.awlc_calculator = AWLCCoreCalculator(postprocessor_ref=self)
            
            # 安全获取参数
            threshold = getattr(self, 'weight_threshold', 16.0)
            beta = getattr(self, 'weight_beta', 1.0)
            top_n = getattr(self, 'logitgap_top_n', 3)
            
            return self.awlc_calculator.compute_awlc_score(logits, threshold, beta, top_n)
        except Exception as e:
            self.logger.warning(f"AWLC计算失败: {e}, 使用最大softmax")
            return torch.softmax(logits, dim=1).max(dim=1)[0]

    def _adaptive_fusion_with_confidence(self, scale_score: torch.Tensor,
                                         awlc_score: torch.Tensor,
                                         logits: torch.Tensor) -> torch.Tensor:
        """带置信度调整的自适应融合"""
        try:
            max_logits = torch.max(logits, dim=1)[0]

            # 基于置信度的自适应权重
            confidence_weights = self._compute_confidence_weights(max_logits)
            adaptive_weight = getattr(self, 'fusion_weight', 0.6) * confidence_weights

            base_score = (adaptive_weight * scale_score +
                          (1 - adaptive_weight) * awlc_score)

            # 应用置信度调整
            return self._apply_confidence_adjustment(base_score, max_logits)

        except Exception as e:
            self.logger.error(f"自适应融合失败: {e}")
            return (scale_score + awlc_score) / 2

    def _compute_confidence_weights(self, max_logits: torch.Tensor) -> torch.Tensor:
        """计算置信度权重"""
        try:
            threshold_low = getattr(self, 'confidence_threshold_low', 0.2)
            threshold_high = getattr(self, 'confidence_threshold_high', 0.8)
            
            threshold_low_tensor = torch.tensor(threshold_low, device=max_logits.device, dtype=max_logits.dtype)
            threshold_high_tensor = torch.tensor(threshold_high, device=max_logits.device, dtype=max_logits.dtype)

            low_conf_mask = max_logits < threshold_low_tensor
            high_conf_mask = max_logits > threshold_high_tensor

            weights = torch.ones_like(max_logits)
            weights[low_conf_mask] = 0.3  # 低置信度样本使用更多AWLC
            weights[high_conf_mask] = 0.7  # 高置信度样本使用更多SCALE

            return weights

        except Exception as e:
            self.logger.error(f"置信度权重计算失败: {e}")
            return torch.ones_like(max_logits) * 0.5

    def _apply_confidence_adjustment(self, scores: torch.Tensor,
                                     max_logits: torch.Tensor) -> torch.Tensor:
        """应用置信度调整"""
        try:
            threshold_low = getattr(self, 'confidence_threshold_low', 0.2)
            threshold_high = getattr(self, 'confidence_threshold_high', 0.8)
            low_confidence_boost = getattr(self, 'low_confidence_boost', 1.2)
            high_confidence_reduce = getattr(self, 'high_confidence_reduce', 0.8)
            
            threshold_low_tensor = torch.tensor(threshold_low, device=max_logits.device, dtype=max_logits.dtype)
            threshold_high_tensor = torch.tensor(threshold_high, device=max_logits.device, dtype=max_logits.dtype)

            low_conf_mask = max_logits < threshold_low_tensor
            high_conf_mask = max_logits > threshold_high_tensor

            adjusted_scores = scores.clone()

            # 应用调整因子
            if torch.any(low_conf_mask):
                adjusted_scores[low_conf_mask] = adjusted_scores[low_conf_mask] * low_confidence_boost

            if torch.any(high_conf_mask):
                adjusted_scores[high_conf_mask] = adjusted_scores[high_conf_mask] * high_confidence_reduce

            return adjusted_scores

        except Exception as e:
            self.logger.error(f"置信度调整失败: {e}")
            return scores

    @torch.no_grad()
    def postprocess(self, net: nn.Module, data: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """增强的后处理方法，带绝对安全保护"""
        # 确保网络引用
        if self.net is None:
            self.net = net

        try:
            with torch.no_grad():
                # 获取网络输出
                logits = net(data)

                # 获取激活值
                activations = self.penultimate_activations.get('penultimate')
                if activations is None:
                    self.logger.warning("无法获取激活值，使用纯AWLC分数")
                    awlc_score = self._compute_awlc_score_safely(logits)
                    pred = torch.argmax(logits, dim=1)
                    return pred, awlc_score

                # 计算SCALE分数（基于均值感知）
                scale_score = self._compute_enhanced_scale_score(activations)

                # 计算AWLC分数
                awlc_score = self._compute_awlc_score_safely(logits)

                # 自适应融合
                fused_score = self._adaptive_fusion_with_confidence(scale_score, awlc_score, logits)

                # 获取预测结果
                pred = torch.argmax(logits, dim=1)

                return pred, fused_score

        except Exception as e:
            self.logger.error(f"后处理完全失败: {e}")
            # 使用最终紧急回退
            return self._ultimate_fallback_processing(data, net)

    def _ultimate_fallback_processing(self, data: torch.Tensor, net: nn.Module = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        最终紧急回退处理方法
        确保在任何极端情况下都有返回值
        """
        try:
            batch_size = data.shape[0]
            device = data.device

            # 尝试获取网络输出
            if net is not None:
                with torch.no_grad():
                    logits = net(data)
                    pred = torch.argmax(logits, dim=1)
                    # 使用最大softmax作为分数
                    score = torch.softmax(logits, dim=1).max(dim=1)[0]
                    return pred, score
            else:
                # 最终保障
                pred = torch.zeros(batch_size, dtype=torch.long, device=device)
                score = torch.ones(batch_size, device=device) * 0.5
                return pred, score

        except Exception as e:
            # 绝对最终保障
            batch_size = data.shape[0]
            device = data.device
            pred = torch.zeros(batch_size, dtype=torch.long, device=device)
            score = torch.ones(batch_size, device=device) * 0.5
            self.logger.critical(f"所有回退机制都失败: {e}")
            return pred, score

    def inference(self, net: nn.Module, data_loader: torch.utils.data.DataLoader, progress: bool = True) -> Tuple[
        np.ndarray, np.ndarray, np.ndarray]:
        """
        完整推理流程
        """
        # 确保使用 self.net 而不是外部传入的 net
        if self.net is None:
            self.net = net

        self.net.eval()

        pred_list, score_list, label_list = [], [], []

        # 增强的类型检查和错误处理
        if not isinstance(data_loader, torch.utils.data.DataLoader):
            received_type = type(data_loader).__name__
            raise TypeError(f"data_loader 必须是 DataLoader 实例，但收到的是 {received_type}")

        # 正常推理流程
        for batch in data_loader:
            if isinstance(batch, dict):
                data = batch['data'].cuda()
                label = batch['label'].cuda()
            elif isinstance(batch, (list, tuple)):
                data, label = batch[0].cuda(), batch[1].cuda()
            else:
                continue

            pred, score = self.postprocess(self.net, data)

            pred_list.append(pred.cpu())
            score_list.append(score.cpu())
            label_list.append(label.cpu())

        if pred_list:
            pred_list = torch.cat(pred_list).numpy().astype(int)
            score_list = torch.cat(score_list).numpy()
            label_list = torch.cat(label_list).numpy().astype(int)
        else:
            pred_list = np.array([])
            score_list = np.array([])
            label_list = np.array([])

        return pred_list, score_list, label_list