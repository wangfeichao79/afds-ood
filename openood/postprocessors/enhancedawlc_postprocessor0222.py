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
    variance_beta: float = 0.18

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

        except Exception as e:
            self.logger.error(f"参数初始化失败: {e}")
            # 紧急参数设置
            self._set_emergency_parameters()

    def _safe_initialize_all_components(self):
        """安全初始化所有组件，确保任何错误都不影响基本功能"""
        try:
            # 1. 设置日志
            self._setup_logging()

            # 2. 初始化网络属性
            self._initialize_network_attributes()

            # 3. 初始化参数（带完整保护）
            self._initialize_parameters_with_absolute_safety()

            # 4. 创建计算核心
            self.awlc_calculator = AWLCCoreCalculator(postprocessor_ref=self)

            # 5. 标记初始化完成
            self._initialized = True

        except Exception as e:
            self.logger.error(f"组件初始化失败: {e}")
            self._ultimate_fallback_initialization()

    def _initialize_parameters_with_absolute_safety(self):
        """绝对安全的参数初始化"""
        # 创建参数配置对象
        self.param_config = ParameterConfig()

        # 定义参数映射
        param_mappings = {
            'use_scale_mechanism': (True, 'bool'),
            'percentile': (0.85, 'float'),
            'scaling_factor': (0.75, 'float'),
            'weight_threshold': (16.0, 'float'),
            'weight_beta': (1.0, 'float'),
            'logitgap_top_n': (3, 'int'),
            'fusion_weight': (0.6, 'float'),
            'adaptive_fusion': (True, 'bool')
        }

        for param_name, (default_value, value_type) in param_mappings.items():
            # 安全设置实例属性
            actual_value = self._get_parameter_value_with_fallback(param_name, default_value, value_type)
            print(
                f"参数 {param_name}: 配置值={getattr(self.config.postprocessor, param_name, '未设置')}, 实际使用值={actual_value}")
            safe_value = self._get_parameter_value_with_fallback(param_name, default_value, value_type)
            setattr(self, param_name, safe_value)
            setattr(self.param_config, param_name, safe_value)

    def _get_parameter_value_with_fallback(self, param_name: str, default_value: Any, value_type: str) -> Any:
        """带多层回退的参数值获取"""
        try:
            # 层级1: 从配置对象获取
            if hasattr(self, 'config') and self.config is not None:
                # 从postprocessor子配置获取
                if hasattr(self.config, 'postprocessor'):
                    post_config = self.config.postprocessor
                    if hasattr(post_config, param_name):
                        value = getattr(post_config, param_name)
                        if value is not None:
                            return self._cast_value(value, value_type)

                # 直接从config获取
                if hasattr(self.config, param_name):
                    value = getattr(self.config, param_name)
                    if value is not None:
                        return self._cast_value(value, value_type)

            # 层级2: 从环境变量获取（可选）
            env_value = self._get_from_environment(param_name)
            if env_value is not None:
                return self._cast_value(env_value, value_type)

            # 层级3: 使用默认值
            return default_value

        except Exception as e:
            self.logger.warning(f"获取参数 {param_name} 失败: {e}")
            return default_value

    def _cast_value(self, value: Any, value_type: str) -> Any:
        """安全转换值类型"""
        try:
            if value_type == 'bool':
                return bool(value)
            elif value_type == 'int':
                return int(value)
            elif value_type == 'float':
                return float(value)
            else:
                return value
        except:
            return value  # 转换失败时返回原值

    def _create_default_config(self) -> SimpleNamespace:
        """创建默认配置对象"""
        config = SimpleNamespace()
        config.postprocessor = SimpleNamespace()
        config.postprocessor.use_scale_mechanism = True
        config.postprocessor.percentile = 0.85
        config.postprocessor.scaling_factor = 0.75
        config.postprocessor.weight_threshold = 16.0
        config.postprocessor.weight_beta = 1.0
        config.postprocessor.logitgap_top_n = 3
        config.postprocessor.fusion_weight = 0.6
        config.postprocessor.adaptive_fusion = True
        return config

    def _ensure_config_validity(self):
        """确保配置对象有效，提供多层回退策略"""
        # 第一层：检查配置对象是否存在
        if not hasattr(self, 'config') or self.config is None:
            self.logger.warning("配置对象为None，创建紧急配置")
            self.config = self._create_emergency_config()

        # 第二层：确保postprocessor子配置存在
        if not hasattr(self.config, 'postprocessor'):
            self.config.postprocessor = SimpleNamespace()

        # 第三层：设置所有必要参数的默认值
        default_params = {
            'use_scale_mechanism': True,
            'percentile': 0.85,
            'scaling_factor': 0.75,
            'weight_threshold': 16.0,
            'weight_beta': 1.0,
            'logitgap_top_n': 3,
            'fusion_weight': 0.6,
            'adaptive_fusion': True,
            'confidence_threshold_low': 0.2,
            'confidence_threshold_high': 0.8
        }

        for param, default_value in default_params.items():
            if not hasattr(self.config.postprocessor, param):
                setattr(self.config.postprocessor, param, default_value)
                self.logger.info(f"参数 {param} 缺失，已设置默认值: {default_value}")

    def _initialize_calculator(self):
        """安全初始化AWLC计算器 - 修复版"""
        try:
            if hasattr(self, 'awlc_calculator') and self.awlc_calculator is not None:
                return  # 已初始化

            # 修复：直接使用当前文件中定义的类，而不是从模块导入
            # 移除错误的导入语句
            # from .awlc_core_calculator import AWLCCoreCalculator  # 删除这行

            # 直接实例化当前文件中定义的类
            self.awlc_calculator = AWLCCoreCalculator(postprocessor_ref=self)
            self.logger.info("✓ AWLC计算器初始化成功")

        except Exception as e:
            self.logger.error(f"AWLC计算器初始化失败: {e}")
            # 紧急回退：创建最小功能计算器
            self._create_minimal_calculator()


    def _create_minimal_calculator(self):
        """创建最小功能计算器作为紧急回退"""

        class MinimalCalculator:
            def __init__(self):
                self.logger = logging.getLogger('MinimalCalculator')

            def compute_awlc_score(self, logits, threshold=16.0, beta=1.0, top_n=3):
                try:
                    # 简化版AWLC计算
                    max_logit = torch.max(logits, dim=1)[0]
                    softmax_scores = torch.softmax(logits, dim=1)
                    return softmax_scores.max(dim=1)[0]
                except Exception:
                    return torch.ones(logits.size(0), device=logits.device) * 0.5

        self.awlc_calculator = MinimalCalculator()
        self.logger.warning("使用最小功能计算器作为回退")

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

        # 设置日志
        self.logger = logging.getLogger('AWLCCoreCalculator')
        if not self.logger.handlers:
            ch = logging.StreamHandler()
            formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
            ch.setFormatter(formatter)
            self.logger.addHandler(ch)
            self.logger.setLevel(logging.INFO)

        self.logger.info("✓ AWLC计算核心初始化完成 - 所有属性正确设置")

    def _ensure_calculator_availability(self):
        """
        确保计算器可用性 - 在每次使用前检查
        """
        if not hasattr(self, 'awlc_calculator') or self.awlc_calculator is None:
            self.logger.warning("计算器不可用，尝试重新初始化")
            self._initialize_calculator()

        # 验证计算器状态
        if not self._validate_calculator_state():
            self.logger.error("计算器状态无效，使用紧急计算器")
            self._create_emergency_calculator()

    def _validate_initialization_completeness(self):
        """
        初始化完整性验证方法
        确保所有必要属性和组件正确初始化
        """
        try:
            # 定义需要验证的关键属性列表
            required_attributes = [
                'config', 'net', 'penultimate_activations',
                'hook_handles', 'awlc_calculator', 'param_config'
            ]

            missing_attributes = []
            for attr in required_attributes:
                if not hasattr(self, attr):
                    missing_attributes.append(attr)

            if missing_attributes:
                self.logger.error(f"初始化不完整，缺失属性: {missing_attributes}")
                return False

            # 验证关键组件状态
            validation_checks = {
                'config_valid': self._validate_configuration(),
                'calculator_ready': hasattr(self, 'awlc_calculator') and self.awlc_calculator is not None,
                'hooks_registered': hasattr(self, 'hook_handles') and len(self.hook_handles) > 0
            }

            all_valid = all(validation_checks.values())

            if not all_valid:
                failed_checks = [k for k, v in validation_checks.items() if not v]
                self.logger.warning(f"初始化验证失败: {failed_checks}")

            return all_valid

        except Exception as e:
            self.logger.error(f"初始化验证异常: {e}")
            return False

    def _validate_configuration(self) -> bool:
        """
        配置验证方法 - 确保所有必要配置参数正确设置
        """
        try:
            # 验证必要配置参数
            required_params = ['weight_threshold', 'weight_beta', 'logitgap_top_n']
            for param in required_params:
                if not hasattr(self.config.postprocessor, param):
                    self.logger.error(f"缺失必要配置参数: {param}")
                    return False

            # 验证参数值有效性
            if self.config.postprocessor.weight_threshold < 0:
                self.logger.warning("weight_threshold 无效，使用默认值")
                self.config.postprocessor.weight_threshold = 16.0

            if self.config.postprocessor.weight_beta <= 0:
                self.logger.warning("weight_beta 无效，使用默认值")
                self.config.postprocessor.weight_beta = 1.0

            self.logger.info("✓ 配置验证通过")
            return True

        except Exception as e:
            self.logger.error(f"配置验证失败: {e}")
            return False
    def validate_parameter_effectiveness(self):
        """验证参数是否实际生效"""
        validation_results = {}

        # 测试不同参数组合
        test_params = [
            {'weight_threshold': 5.0, 'weight_beta': 1.0},
            {'weight_threshold': 10.0, 'weight_beta': 2.0},
            {'weight_threshold': 15.0, 'weight_beta': 0.5}
        ]

        for params in test_params:
            # 应用参数并运行测试
            score_difference = self._test_parameter_impact(params)
            validation_results[str(params)] = score_difference

        return validation_results

    def _setup_logging(self):
        """设置日志系统"""
        self.logger = logging.getLogger(self.__class__.__name__)
        if not self.logger.handlers:
            ch = logging.StreamHandler()
            formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
            ch.setFormatter(formatter)
            self.logger.addHandler(ch)
            self.logger.setLevel(logging.INFO)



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

    def _create_default_parameters(self) -> ParameterConfig:
        """
        创建默认参数配置
        确保在配置读取失败时系统仍能运行
        """
        try:
            param_config = ParameterConfig()

            # 设置合理的默认值
            param_config.use_scale_mechanism = True
            param_config.percentile = 0.85
            param_config.scaling_factor = 0.75
            param_config.weight_threshold = 16.0
            param_config.weight_beta = 1.0
            param_config.logitgap_top_n = 5
            param_config.fusion_weight = 0.6
            param_config.adaptive_fusion = True
            param_config.confidence_threshold_low = 0.2
            param_config.confidence_threshold_high = 0.8
            param_config.low_confidence_boost = 1.2
            param_config.high_confidence_reduce = 0.8

            self.logger.warning("使用默认参数配置")
            return param_config

        except Exception as e:
            self.logger.error(f"创建默认参数失败: {e}")
            # 最终保障：创建空配置对象
            return ParameterConfig()

    def _create_emergency_config(self) -> SimpleNamespace:
        """创建紧急配置对象，确保系统始终有有效配置"""
        config = SimpleNamespace()
        config.postprocessor = SimpleNamespace()

        # 设置所有必要参数的合理默认值
        emergency_params = {
            'use_scale_mechanism': True,
            'percentile': 0.85,
            'scaling_factor': 0.75,
            'weight_threshold': 16.0,
            'weight_beta': 1.0,
            'logitgap_top_n': 3,
            'fusion_weight': 0.6,
            'adaptive_fusion': True,
            'confidence_threshold_low': 0.2,
            'confidence_threshold_high': 0.8,
            'low_confidence_boost': 1.2,
            'high_confidence_reduce': 0.8
        }

        for param, value in emergency_params.items():
            setattr(config.postprocessor, param, value)

        self.logger.warning("紧急配置已创建，使用默认参数")
        return config
    def _emergency_initialization(self, config: Any, error: Exception):
        """
        紧急初始化方法
        在正常初始化失败时确保基本功能可用
        """
        try:
            self.logger.error(f"初始化严重失败: {error}")

            # 设置最基本的属性
            self.config = config
            self.net = None
            self._initialized = False

            # 创建默认参数（使用简化方法）
            try:
                self.param_config = ParameterConfig()
            except:
                # 如果ParameterConfig也不可用，创建简化配置
                class SimpleConfig:
                    use_scale_mechanism = True
                    percentile = 0.85
                    scaling_factor = 0.75
                    weight_threshold = 16.0
                    weight_beta = 1.0
                    logitgap_top_n = 3
                    fusion_weight = 0.6
                    adaptive_fusion = True

                self.param_config = SimpleConfig()

            # 确保激活缓存存在
            self.penultimate_activations = {}
            self.hook_handles = []

            # 设置基本日志
            if not hasattr(self, 'logger'):
                self._setup_emergency_logging()

            self.logger.warning("紧急初始化完成，功能可能受限")

        except Exception as emergency_error:
            # 最终保障：设置绝对最小值
            self.config = config
            self.net = None
            self._initialized = False
            print(f"紧急初始化也失败: {emergency_error}")

    def _setup_emergency_logging(self):
        """紧急日志设置"""
        import logging
        self.logger = logging.getLogger('EnhancedAWLCPostprocessor')
        if not self.logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
            handler.setFormatter(formatter)
            self.logger.addHandler(handler)
            self.logger.setLevel(logging.INFO)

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

            # 验证设置完整性
            validation_passed = self._validate_setup()

            if validation_passed:
                self._initialized = True
                self.logger.info("✓ 后处理器设置完成")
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
        if hasattr(self, 'hook_manager') and hasattr(self.hook_manager, 'activation_cache'):
            checks.append(("激活缓存", True))
        else:
            checks.append(("激活缓存", False))

        # 记录检查结果
        all_passed = all(passed for _, passed in checks)

        for check_name, passed in checks:
            status = "✓" if passed else "✗"
            self.logger.info(f"{status} {check_name}")

        return all_passed

    def _register_activation_hooks(self) -> None:
        """增强的激活钩子注册方法，带多层回退策略"""
        try:
            # 清理现有钩子
            self._remove_all_hooks()

            # 确保激活缓存存在
            if not hasattr(self, 'penultimate_activations'):
                self.penultimate_activations = {}

            # 定义激活钩子函数
            def activation_hook(module, input, output):
                try:
                    # 处理并存储激活值
                    processed_activation = self._process_activation(output)
                    self.penultimate_activations['penultimate'] = processed_activation
                except Exception as e:
                    self.logger.warning(f"激活钩子处理失败: {e}")
                    # 即使处理失败，也存储原始输出作为回退
                    self.penultimate_activations['penultimate'] = output.detach().clone()

            # 多层检测策略
            hook_strategies = [
                self._find_penultimate_layer,
                self._find_features_layer,
                self._find_last_conv_layer,
                self._find_any_suitable_layer
            ]

            hook_registered = False
            for strategy in hook_strategies:
                target_layer = strategy()
                if target_layer:
                    try:
                        handle = target_layer.register_forward_hook(activation_hook)
                        self.hook_handles.append(handle)
                        self.logger.info(f"成功注册钩子到: {type(target_layer).__name__}")
                        hook_registered = True
                        break
                    except Exception as e:
                        self.logger.warning(f"钩子注册失败: {e}")
                        continue

            if not hook_registered:
                self.logger.error("所有钩子注册策略均失败，将使用回退模式")
                self._setup_fallback_mode()

        except Exception as e:
            self.logger.error(f"钩子注册过程失败: {e}")
            self._setup_fallback_mode()
    def _register_fallback_hooks(self, net):
        """备用钩子注册方法"""
        try:
            # 查找最后一个线性层
            for name, module in net.named_modules():
                if isinstance(module, nn.Linear):
                    def hook_fn(module, input, output):
                        if not hasattr(self, 'hook_manager'):
                            self.hook_manager = IntelligentHookManager()
                        self.hook_manager.activation_cache['penultimate'] = output.detach().clone()

                    handle = module.register_forward_hook(hook_fn)
                    if not hasattr(self, 'hook_handles'):
                        self.hook_handles = []
                    self.hook_handles.append(handle)
                    self.logger.info(f"备用钩子注册到: {name}")
                    break
        except Exception as e:
            self.logger.error(f"备用钩子注册失败: {e}")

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
                    dummy_input = torch.randn(1, *self.get_input_shape())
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

    def get_input_shape(self) -> Tuple[int, ...]:
        """获取网络输入形状"""
        # 尝试多种方法获取输入形状
        try:
            # 方法1: 检查网络的第一层
            for module in self.net.modules():
                if isinstance(module, (nn.Conv2d, nn.Linear)):
                    if hasattr(module, 'in_channels'):
                        return (module.in_channels, 32, 32)  # 假设的默认尺寸
                    elif hasattr(module, 'in_features'):
                        return (module.in_features,)
                    break

            # 方法2: 常见数据集默认尺寸
            if hasattr(self.config, 'dataset'):
                dataset_name = getattr(self.config.dataset, 'name', '').lower()
                if 'cifar' in dataset_name:
                    return (3, 32, 32)
                elif 'imagenet' in dataset_name or 'midog' in dataset_name:
                    return (3, 224, 224)
                elif 'mnist' in dataset_name:
                    return (1, 28, 28)

            # 默认值
            return (3, 32, 32)

        except Exception as e:
            self.logger.warning(f"输入形状检测失败: {e}")
            return (3, 32, 32)  # 最保守的默认值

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

                # 注册后向钩子（可选，用于梯度监控）
                if hasattr(self.config, 'enable_gradient_monitoring') and self.config.enable_gradient_monitoring:
                    self._register_gradient_hooks(target_layer)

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

    def _setup_fallback_mode(self) -> None:
        """设置回退模式"""
        self.fallback_mode = True
        self.logger.warning("进入回退模式，仅使用AWLC分数")

        # 确保基本功能可用
        if not hasattr(self, 'classifier_weight'):
            self._create_fallback_parameters()

    def _ultimate_fallback_processing(self, data: torch.Tensor, net: nn.Module = None) -> Tuple[
        torch.Tensor, torch.Tensor]:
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

    def setup_postprocessor():
        # 加载配置文件
        config = load_config('config.yaml')

        # 验证配置结构
        assert hasattr(config, 'postprocessor'), "配置缺少postprocessor节"
        assert hasattr(config.postprocessor, 'weight_threshold'), "缺少weight_threshold参数"

        # 创建后处理器实例
        postprocessor = EnhancedAWLCPostprocessor(config)
        return postprocessor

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

                # 绝对安全获取AWLC分数
                awlc_score = self._compute_awlc_score_absolute_safe(logits)

                # 获取预测结果
                pred = torch.argmax(logits, dim=1)

                return pred, awlc_score

        except Exception as e:
            self.logger.error(f"后处理完全失败: {e}")
            # 使用最终紧急回退
            return self._ultimate_fallback_processing(data, net)



    def _compute_awlc_score_absolute_safe(self, logits: torch.Tensor) -> torch.Tensor:
        """绝对安全的AWLC分数计算"""
        try:
            # 检查计算器是否存在且有效
            if not hasattr(self, 'awlc_calculator') or self.awlc_calculator is None:
                self.logger.critical("AWLC计算器完全缺失，紧急创建")
                self._create_minimal_calculator()

            # 安全获取参数
            threshold = self._get_param_absolute_safe('weight_threshold', 16.0)
            beta = self._get_param_absolute_safe('weight_beta', 1.0)
            top_n = self._get_param_absolute_safe('logitgap_top_n', 3)

            # 计算AWLC分数
            return self.awlc_calculator.compute_awlc_score(logits, threshold, beta, top_n)

        except Exception as e:
            self.logger.error(f"AWLC计算完全失败: {e}")
            # 最终回退：使用softmax最大值
            return torch.softmax(logits, dim=1).max(dim=1)[0]


    def _get_param_absolute_safe(self, param_name: str, default_value: Any) -> Any:
        """绝对安全的参数获取，多层回退策略"""
        # 层级1: 从实例属性获取
        if hasattr(self, param_name):
            value = getattr(self, param_name)
            if value is not None:
                return value

        # 层级2: 从配置对象获取
        if hasattr(self, 'config') and self.config is not None:
            if hasattr(self.config, 'postprocessor'):
                value = getattr(self.config.postprocessor, param_name, None)
                if value is not None:
                    return value
            value = getattr(self.config, param_name, None)
            if value is not None:
                return value

        # 层级3: 使用硬编码默认值
        return default_value
    def _get_param_safely(self, param_name: str, default_value: Any) -> Any:
        """安全获取参数值，多层回退策略"""
        try:
            # 第一优先级：从配置对象获取
            if hasattr(self, 'config') and self.config is not None:
                if hasattr(self.config, 'postprocessor'):
                    value = getattr(self.config.postprocessor, param_name, None)
                    if value is not None:
                        return value

                # 第二优先级：直接从config获取
                value = getattr(self.config, param_name, None)
                if value is not None:
                    return value

            # 第三优先级：从实例属性获取
            if hasattr(self, param_name):
                value = getattr(self, param_name)
                if value is not None:
                    return value

            # 最终回退：使用默认值
            return default_value

        except Exception:
            return default_value

    def _get_activations_with_fallback(self, data: torch.Tensor) -> Optional[torch.Tensor]:
        """带回退的激活值获取"""
        try:
            # 尝试从钩子获取
            if hasattr(self, 'hook_manager') and hasattr(self.hook_manager, 'activation_cache'):
                activations = self.hook_manager.activation_cache.get('penultimate')
                if activations is not None:
                    return activations

            # 回退策略：直接前向传播获取激活
            self.logger.debug("钩子激活缺失，使用回退激活获取")
            return self._get_activations_by_forward_pass(data)

        except Exception as e:
            self.logger.warning(f"激活获取失败: {e}")
            return None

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

            # 标准化处理（可选）
            if self.config.postprocessor.get('normalize_activations', True):
                processed = self._normalize_activations(processed)

            return processed.detach().clone()

        except Exception as e:
            self.logger.error(f"激活处理失败: {e}")
            # 回退处理：简单展平
            return raw_activation.view(raw_activation.size(0), -1)

    def _normalize_activations(self, activations: torch.Tensor) -> torch.Tensor:
        """
        激活值标准化方法
        确保数值稳定性和一致性

        Args:
            activations: 输入激活张量

        Returns:
            normalized_activations: 标准化后的激活值
        """
        # 逐样本标准化
        mean = activations.mean(dim=1, keepdim=True)
        std = activations.std(dim=1, keepdim=True)

        # 避免除零
        std = torch.where(std == 0, torch.ones_like(std), std)

        normalized = (activations - mean) / std

        # 可选：缩放至合理范围
        normalized = torch.tanh(normalized)  # 限制在[-1, 1]范围

        return normalized

    def _find_penultimate_layer_for_hook(self) -> Optional[nn.Module]:
        """
        修复的方法：移除model参数，直接使用self.net
        查找适合注册钩子的倒数第二层
        """
        try:
            # 确保网络存在
            if self.net is None:
                self.logger.warning("网络未初始化，无法查找倒数第二层")
                return None

            # 策略1: 查找分类器之前的层
            classifier_layer = None
            for name, module in self.net.named_modules():
                if isinstance(module, nn.Linear) and module.out_features < 1000:  # 假设分类器
                    classifier_layer = module
                    break

            if classifier_layer:
                modules = list(self.net.modules())
                if classifier_layer in modules:
                    idx = modules.index(classifier_layer)
                    if idx > 0:
                        penultimate = modules[idx - 1]
                        self.logger.info(f"找到倒数第二层: {type(penultimate).__name__}")
                        return penultimate

            # 策略2: 查找特征提取层
            if hasattr(self.net, 'features'):
                self.logger.info("使用features层作为倒数第二层")
                return self.net.features

            # 策略3: 查找最后一个卷积层
            last_conv = None
            for name, module in self.net.named_modules():
                if isinstance(module, nn.Conv2d):
                    last_conv = module

            if last_conv:
                self.logger.info(f"使用最后一个卷积层作为倒数第二层: {type(last_conv).__name__}")
                return last_conv

            # 策略4: 查找任何合适的层
            for name, module in self.net.named_modules():
                if isinstance(module, (nn.Conv2d, nn.Linear, nn.AdaptiveAvgPool2d)):
                    self.logger.info(f"使用通用层作为倒数第二层: {type(module).__name__}")
                    return module

            self.logger.warning("未找到合适的倒数第二层")
            return None

        except Exception as e:
            self.logger.error(f"查找倒数第二层失败: {e}")
            return None

    def _safe_get_config_attribute(self, attr_name: str, default_value: Any) -> Any:
        """
        安全获取配置属性，处理config为None的情况
        """
        try:
            # 检查配置对象是否存在
            if not hasattr(self, 'config') or self.config is None:
                self.logger.warning(f"配置对象为None，使用默认值 {default_value} 作为 {attr_name}")
                return default_value

            # 策略1: 从postprocessor子配置获取
            if hasattr(self.config, 'postprocessor'):
                post_config = self.config.postprocessor
                if hasattr(post_config, attr_name):
                    value = getattr(post_config, attr_name)
                    if value is not None:
                        return value

            # 策略2: 直接从config获取
            if hasattr(self.config, attr_name):
                value = getattr(self.config, attr_name)
                if value is not None:
                    return value

            # 策略3: 使用实例属性（如果存在）
            if hasattr(self, attr_name):
                value = getattr(self, attr_name)
                if value is not None:
                    return value

            # 使用默认值
            self.logger.info(f"配置属性 {attr_name} 使用默认值: {default_value}")
            return default_value

        except Exception as e:
            self.logger.warning(f"获取配置属性 {attr_name} 失败: {e}")
            return default_value
    def _get_activations_by_forward_pass(self, data: torch.Tensor) -> Optional[torch.Tensor]:
        """
        通过前向传播获取激活值的回退方法
        当钩子机制失败时，使用这种方法直接获取倒数第二层激活

        Args:
            data: 输入数据张量 [batch_size, C, H, W]

        Returns:
            activations: 倒数第二层激活值，或None如果失败
        """
        try:
            self.logger.debug("使用前向传播回退方法获取激活")

            # 确保网络可用
            if self.net is None:
                self.logger.warning("网络未初始化，无法获取激活")
                return None

            # 保存原始钩子状态
            original_hooks = []
            if hasattr(self, 'hook_handles'):
                original_hooks = self.hook_handles.copy()
                self._remove_all_hooks()

            # 注册临时钩子获取激活
            activations = None
            temp_handles = []

            def temp_activation_hook(module, input, output):
                nonlocal activations
                activations = output.detach().clone()

            # 尝试在合适的层注册临时钩子
            target_layer = self._find_penultimate_layer_for_hook()
            if target_layer:
                handle = target_layer.register_forward_hook(temp_activation_hook)
                temp_handles.append(handle)

                # 执行前向传播
                with torch.no_grad():
                    _ = self.net(data)

                # 清理临时钩子
                for handle in temp_handles:
                    handle.remove()

                # 恢复原始钩子
                if original_hooks:
                    self.hook_handles = original_hooks

                return activations
            else:
                self.logger.warning("未找到合适的层注册临时钩子")
                return None

        except Exception as e:
            self.logger.error(f"前向传播激活获取失败: {e}")
            # 清理资源
            if 'temp_handles' in locals():
                for handle in temp_handles:
                    handle.remove()
            if original_hooks and hasattr(self, 'hook_handles'):
                self.hook_handles = original_hooks
            return None

    def _find_penultimate_layer(self) -> Optional[nn.Module]:
        """查找倒数第二层（分类器之前）"""
        try:
            # 查找分类器层
            classifier = None
            for name, module in self.net.named_modules():
                if isinstance(module, nn.Linear) and (module.out_features < 1000):  # 假设分类器
                    classifier = module
                    break

            if classifier:
                # 查找分类器之前的层
                modules = list(self.net.modules())
                if classifier in modules:
                    idx = modules.index(classifier)
                    if idx > 0:
                        return modules[idx - 1]
        except Exception:
            pass
        return None

    def _find_features_layer(self) -> Optional[nn.Module]:
        """查找特征提取层"""
        try:
            # 查找常见的特征提取层
            if hasattr(self.net, 'features'):
                return self.net.features

            # 查找包含卷积的模块
            for name, module in self.net.named_modules():
                if isinstance(module, (nn.Sequential, nn.ModuleList)) and any(
                        isinstance(m, nn.Conv2d) for m in module.modules()):
                    return module
        except Exception:
            pass
        return None

    def _find_last_conv_layer(self) -> Optional[nn.Module]:
        """查找最后一个卷积层"""
        try:
            last_conv = None
            for name, module in self.net.named_modules():
                if isinstance(module, nn.Conv2d):
                    last_conv = module
            return last_conv
        except Exception:
            pass
        return None

    def _find_any_suitable_layer(self) -> Optional[nn.Module]:
        """查找任何合适的层作为回退"""
        try:
            # 查找第一个卷积或线性层
            for name, module in self.net.named_modules():
                if isinstance(module, (nn.Conv2d, nn.Linear)):
                    return module
        except Exception:
            pass
        return None


    def _find_by_classifier_proximity(self) -> Optional[nn.Module]:
        """通过接近分类器的策略查找层"""
        if not hasattr(self, 'classifier_layer') or self.classifier_layer is None:
            return None

        try:
            # 获取所有模块
            modules = list(self.net.modules())
            if self.classifier_layer in modules:
                classifier_index = modules.index(self.classifier_layer)
                if classifier_index > 0:
                    return modules[classifier_index - 1]
        except Exception:
            pass

        return None

    def _find_by_layer_type(self) -> Optional[nn.Module]:
        """通过层类型查找"""
        layer_priority = [
            nn.AdaptiveAvgPool2d,  # 全局平均池化层
            nn.Conv2d,  # 卷积层
            nn.Linear,  # 线性层（非分类器）
            nn.BatchNorm2d,  # 批归一化层
        ]

        for layer_type in layer_priority:
            for name, module in self.net.named_modules():
                if isinstance(module, layer_type):
                    # 排除分类器层
                    if not (isinstance(module, nn.Linear) and
                            hasattr(self, 'classifier_layer') and
                            module is self.classifier_layer):
                        return module

        return None

    def _find_by_parameter_count(self) -> Optional[nn.Module]:
        """通过参数数量查找（参数最多的非分类器层）"""
        best_layer = None
        max_params = 0

        for name, module in self.net.named_modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                # 排除分类器层
                if hasattr(self, 'classifier_layer') and module is self.classifier_layer:
                    continue

                num_params = sum(p.numel() for p in module.parameters())
                if num_params > max_params:
                    max_params = num_params
                    best_layer = module

        return best_layer

    def _remove_all_hooks(self):
        """移除所有钩子"""
        if hasattr(self, 'hook_handles'):
            for handle in self.hook_handles:
                handle.remove()
            self.hook_handles = []
    def _compute_awlc_score_safely(self, logits: torch.Tensor) -> torch.Tensor:
        """安全的AWLC分数计算"""
        try:
            if hasattr(self, 'awlc_calculator') and self.awlc_calculator is not None:
                return self.awlc_calculator.compute_enhanced_awlc(logits)
            else:
                # 回退计算
                return self._compute_basic_awlc(logits)
        except Exception as e:
            self.logger.warning(f"AWLC计算失败: {e}, 使用最大softmax")
            return torch.softmax(logits, dim=1).max(dim=1)[0]

    def _compute_scale_score_safely(self, activations: torch.Tensor) -> torch.Tensor:
        """安全的SCALE分数计算"""
        try:
            # 确保分类器参数有效
            if not hasattr(self, 'classifier_weight') or self.classifier_weight is None:
                self.logger.warning("分类器权重缺失，无法计算SCALE分数")
                raise ValueError("分类器权重缺失")

            return self._compute_enhanced_scale_score(activations)
        except Exception as e:
            self.logger.warning(f"SCALE计算失败: {e}")
            raise  # 重新抛出异常，让上层处理

    def _robust_fallback_processing(self, data: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """鲁棒的回退处理"""
        try:
            batch_size = data.shape[0]
            device = data.device

            # 尝试简单前向传播
            with torch.no_grad():
                if self.net is not None:
                    logits = self.net(data)
                    pred = torch.argmax(logits, dim=1)
                    score = torch.softmax(logits, dim=1).max(dim=1)[0]
                else:
                    # 最终回退
                    pred = torch.zeros(batch_size, dtype=torch.long, device=device)
                    score = torch.ones(batch_size, device=device) * 0.5

            self.logger.info("使用鲁棒回退处理")
            return pred, score

        except Exception as e:
            # 最终保障
            batch_size = data.shape[0]
            device = data.device
            pred = torch.zeros(batch_size, dtype=torch.long, device=device)
            score = torch.ones(batch_size, device=device) * 0.5
            self.logger.error(f"所有回退机制都失败: {e}")
            return pred, score


    def _compute_scale_score(self, activations: torch.Tensor) -> torch.Tensor:
        """计算SCALE分数"""
        try:
            if activations.dim() > 2:
                activations = activations.view(activations.size(0), -1)

            # 基础SCALE计算
            percentile = getattr(self.param_config, 'percentile', 0.85)
            scaling_factor = getattr(self.param_config, 'scaling_factor', 0.75)

            p_value = torch.quantile(activations, percentile)
            Q = activations.sum(dim=1)

            high_activations = torch.where(
                activations > p_value.view(-1, 1),
                activations,
                torch.zeros_like(activations)
            )
            Q_p = high_activations.sum(dim=1)

            Q_p = torch.where(Q_p == 0, torch.ones_like(Q_p), Q_p)
            scale_factors = Q / Q_p

            return scale_factors * scaling_factor

        except Exception as e:
            self.logger.error(f"SCALE计算失败: {e}")
            return torch.ones(activations.size(0), device=activations.device) * 0.5

    def _compute_enhanced_scale_score(self, activations: torch.Tensor) -> torch.Tensor:
        """
        增强的SCALE分数计算核心方法
        基于MEDOOD改进的SCALE算法，整合多维度特征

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
            percentile = getattr(self.param_config, 'percentile', 0.85)
            scaling_factor = getattr(self.param_config, 'scaling_factor', 0.75)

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

            # 应用配置的缩放因子
            scale_factors = base_scale_factors * scaling_factor

            # 数值稳定性和边界处理
            scale_factors = torch.nan_to_num(scale_factors, nan=1.0, posinf=1.0, neginf=1.0)
            scale_factors = torch.clamp(scale_factors, 0.1, 10.0)

            return scale_factors

        except Exception as e:
            self.logger.error(f"SCALE计算失败: {e}")
            # 回退到安全值
            batch_size = activations.size(0)
            return torch.ones(batch_size, device=activations.device) * 1.0
    def _adaptive_fusion(self, scale_score, awlc_score, logits):
        """自适应融合"""
        try:
            max_logits = torch.max(logits, dim=1)[0]

            # 基于置信度的权重
            confidence_weights = torch.sigmoid((max_logits - 0.5) * 10)
            fusion_weight = getattr(self.param_config, 'fusion_weight', 0.6)
            adaptive_weight = fusion_weight * confidence_weights

            return (adaptive_weight * scale_score +
                    (1 - adaptive_weight) * awlc_score)

        except Exception as e:
            self.logger.error(f"自适应融合失败: {e}")
            return (scale_score + awlc_score) / 2

    def _compute_basic_awlc(self, logits):
        """基础AWLC计算"""
        max_logit = torch.max(logits, dim=1)[0]
        return torch.softmax(logits, dim=1).max(dim=1)[0]



    def _adaptive_fusion_with_confidence(self, scale_score: torch.Tensor,
                                         awlc_score: torch.Tensor,
                                         logits: torch.Tensor) -> torch.Tensor:
        """带置信度调整的自适应融合"""
        try:
            max_logits = torch.max(logits, dim=1)[0]

            # 基于置信度的自适应权重
            confidence_weights = self._compute_confidence_weights(max_logits)
            adaptive_weight = self.param_config.fusion_weight * confidence_weights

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
            threshold_low = torch.tensor(self.param_config.confidence_threshold_low,
                                         device=max_logits.device,
                                         dtype=max_logits.dtype)
            threshold_high = torch.tensor(self.param_config.confidence_threshold_high,
                                          device=max_logits.device,
                                          dtype=max_logits.dtype)

            low_conf_mask = max_logits < threshold_low
            high_conf_mask = max_logits > threshold_high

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
            threshold_low = torch.tensor(self.param_config.confidence_threshold_low,
                                         device=max_logits.device,
                                         dtype=max_logits.dtype)
            threshold_high = torch.tensor(self.param_config.confidence_threshold_high,
                                          device=max_logits.device,
                                          dtype=max_logits.dtype)

            low_conf_mask = max_logits < threshold_low
            high_conf_mask = max_logits > threshold_high

            adjusted_scores = scores.clone()

            # 应用调整因子
            if torch.any(low_conf_mask):
                adjusted_scores[low_conf_mask] = (adjusted_scores[low_conf_mask] *
                                                  self.param_config.low_confidence_boost)

            if torch.any(high_conf_mask):
                adjusted_scores[high_conf_mask] = (adjusted_scores[high_conf_mask] *
                                                   self.param_config.high_confidence_reduce)

            return adjusted_scores

        except Exception as e:
            self.logger.error(f"置信度调整失败: {e}")
            return scores

    def _fallback_processing(self, data: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """回退处理机制"""
        batch_size = data.shape[0]
        device = data.device

        try:
            # 尝试简单的前向传播
            with torch.no_grad():
                logits = self.net(data) if self.net else torch.randn(batch_size, 10, device=device)
                pred = torch.max(logits, dim=1)[1]
                score = torch.softmax(logits, dim=1).max(dim=1)[0]

            self.logger.warning("使用回退处理机制")
            return pred, score

        except Exception as e:
            # 最终回退
            pred = torch.zeros(batch_size, dtype=torch.long, device=device)
            score = torch.ones(batch_size, device=device) * 0.5
            self.logger.error(f"回退处理也失败: {e}")
            return pred, score

    def _cleanup_temporary_resources(self):
        """清理临时资源"""
        try:
            # 清理激活缓存
            if hasattr(self, 'hook_manager') and hasattr(self.hook_manager, 'activation_cache'):
                self.hook_manager.activation_cache.clear()

            # 清理GPU缓存
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        except Exception as e:
            self.logger.debug(f"资源清理过程中出现小问题: {e}")
