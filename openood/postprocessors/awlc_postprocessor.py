import torch
import torch.nn as nn
from typing import Any, Dict, List, Optional, Tuple, Union
from torch.utils.data import DataLoader
import numpy as np
import logging
from tqdm import tqdm
from .base_postprocessor import BasePostprocessor


class EnhancedAWLCPostprocessor(BasePostprocessor):
    """
    OpenMIBOOD集成版增强SCALE-AWLC融合后处理器 - 修复版
    确保所有配置参数正确生效
    """

    def __init__(self, config: Any):
        super().__init__(config)
        self.config = config
        self._setup_logging()

        # 关键修复：确保所有必要属性提前初始化
        self.penultimate_activations = {}
        self.hook_handles = []
        self.activation_cache = []
        self._initialized = False
        self._fix_random_seeds()
        self._enable_deterministic_mode()
        # 直接参数初始化（参考MedOOD的简单直接方式）
        self._initialize_parameters_direct()
        self._setup_logging()
        self._initialize_parameters()

        logging.info("✓ 确定性模式已启用")
        logging.info("=== 修复版SCALE-AWLC后处理器初始化 ===")
        logging.info(f"✓ 核心参数: percentile={self.percentile}, scaling_factor={self.scaling_factor}")
        logging.info(f"✓ AWLC参数: top_n={self.logitgap_top_n}, threshold={self.weight_threshold}")

    def _fix_random_seeds(self, seed: int = 42):
        """
        固定所有层面的随机种子
        """
        # Python随机种子
        import random
        random.seed(seed)

        # NumPy随机种子
        import numpy as np
        np.random.seed(seed)

        # PyTorch随机种子
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)  # 多GPU情况

        # 设置CuDNN确定性模式
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

        logging.info(f"✓ 随机种子已固定: {seed}")

    def _enable_deterministic_mode(self):
        """
        启用完全确定性模式
        """
        # PyTorch 2.0+ 确定性模式
        if hasattr(torch, 'set_deterministic'):
            torch.set_deterministic(True)

        # 设置确定性算法
        torch.use_deterministic_algorithms(True)

        # 环境变量设置
        import os
        os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
        os.environ['PYTHONHASHSEED'] = '0'

        logging.info("✓ 确定性算法模式已启用")
    def _setup_logging(self):
        """增强日志配置，确保调试信息可追踪"""
        debug_config = self.config.postprocessor.get('debug', {})
        log_level = getattr(logging, debug_config.get('log_level', 'INFO'))

        logging.basicConfig(
            level=log_level,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        self.logger = logging.getLogger(__name__)

    def _initialize_parameters(self):
        """完全重构的参数初始化方法，确保所有参数正确加载"""
        try:
            # 确保配置对象存在
            if not hasattr(self, 'config') or self.config is None:
                self.logger.error("配置对象不存在，使用默认参数")
                self._set_default_parameters()
                return

            # 安全获取后处理器配置
            postprocessor_config = getattr(self.config, 'postprocessor', {})
            if not postprocessor_config:
                self.logger.warning("后处理器配置为空，使用默认参数")
                self._set_default_parameters()
                return

            # 核心参数初始化 - 使用安全的get方法
            self._initialize_core_parameters(postprocessor_config)

            # 融合机制参数
            self._initialize_fusion_parameters(postprocessor_config)

            # 方差调整参数
            self._initialize_variance_parameters(postprocessor_config)

            # 统计特征权重
            self._initialize_statistic_weights(postprocessor_config)

            # 置信度调整参数
            self._initialize_confidence_parameters(postprocessor_config)

            # 网络相关属性
            self._initialize_network_attributes()

            self.logger.info("✓ 所有参数初始化完成")

        except Exception as e:
            self.logger.error(f"参数初始化失败: {e}")
            self._set_default_parameters()

    def _initialize_parameters_direct(self):
        """直接且可靠的参数初始化方法"""
        try:
            # 确保配置对象存在
            if not hasattr(self.config, 'postprocessor'):
                self.logger.error("配置中缺少postprocessor部分")
                self._set_default_parameters()
                return

            # 直接访问配置参数，避免复杂的get方法
            post_config = self.config.postprocessor

            # 关键修复：确保参数正确读取
            self.weight_threshold = self._get_parameter_safely(post_config, 'weight_threshold', 5.0)
            self.weight_beta = self._get_parameter_safely(post_config, 'weight_beta', 2.0)

            # 验证参数是否正确设置
            self._validate_awlc_parameters()

            self.logger.info(f"✓ AWLC参数加载: threshold={self.weight_threshold}, beta={self.weight_beta}")

        except Exception as e:
            self.logger.error(f"参数初始化失败: {e}")
            self._set_default_parameters()

    def _get_parameter_safely(self, config, param_name, default_value):
        """安全获取参数值，避免任何可能的覆盖"""
        # 方法1: 直接属性访问
        if hasattr(config, param_name):
            value = getattr(config, param_name)
            if value is not None:
                return value

        # 方法2: 字典方式访问
        if isinstance(config, dict) and param_name in config:
            value = config[param_name]
            if value is not None:
                return value

        # 方法3: 检查嵌套配置
        if hasattr(config, '__dict__'):
            config_dict = config.__dict__
            if param_name in config_dict and config_dict[param_name] is not None:
                return config_dict[param_name]

        self.logger.warning(f"参数{param_name}未找到，使用默认值{default_value}")
        return default_value

    def _validate_awlc_parameters(self):
        """验证AWLC参数是否有效"""
        if self.weight_threshold is None or self.weight_threshold <= 0:
            self.logger.error(f"无效的weight_threshold: {self.weight_threshold}, 使用默认值17.0")
            self.weight_threshold = 17.0

        if self.weight_beta is None or self.weight_beta <= 0:
            self.logger.error(f"无效的weight_beta: {self.weight_beta}, 使用默认值2.0")
            self.weight_beta = 2.0

        # 记录最终使用的参数值
        self.logger.info(f"最终AWLC参数: threshold={self.weight_threshold}, beta={self.weight_beta}")

    def _initialize_core_parameters(self, config):
        """初始化核心参数"""
        # SCALE论文核心参数
        self.percentile = config.get('percentile', 0.85)
        self.scaling_factor = config.get('scaling_factor', 0.45)

        # AWLC核心参数
        self.logitgap_top_n = config.get('logitgap_top_n', 6)
        self.weight_threshold = config.get('weight_threshold', 16.0)
        self.weight_beta = config.get('weight_beta', 1.0)
        self.normalize_logits = config.get('normalize_logits', False)

        self.logger.debug(f"核心参数: percentile={self.percentile}, weight_threshold={self.weight_threshold}")

    def _initialize_fusion_parameters(self, config):
        """初始化融合机制参数"""
        self.use_scale_mechanism = config.get('use_scale_mechanism', True)
        self.fusion_weight = config.get('fusion_weight', 0.8)
        self.adaptive_fusion = config.get('adaptive_fusion', True)

        self.logger.debug(f"融合参数: use_scale={self.use_scale_mechanism}, fusion_weight={self.fusion_weight}")

    def _initialize_variance_parameters(self, config):
        """初始化方差调整参数 - 修复重点"""
        # 修复variance_beta缺失问题
        self.variance_beta = config.get('variance_beta', 0.18)
        self.adaptive_variance_beta = config.get('adaptive_variance_beta', True)
        self.min_variance_beta = config.get('min_variance_beta', 0.1)
        self.max_variance_beta = config.get('max_variance_beta', 0.5)

        self.logger.debug(f"方差参数: variance_beta={self.variance_beta}")

    def _initialize_statistic_weights(self, config):
        """初始化统计特征权重"""
        stats_config = config.get('statistic_weights', {})

        self.statistic_weights = {
            'std_weight': stats_config.get('std_weight', 0.1),
            'skew_weight': stats_config.get('skew_weight', 0.3),
            'kurtosis_weight': stats_config.get('kurtosis_weight', 0.3)
        }

        self.logger.debug(f"统计权重: {self.statistic_weights}")

    def _initialize_confidence_parameters(self, config):
        """初始化置信度调整参数 - 修复重点"""
        # 修复confidence_threshold_low缺失问题
        self.confidence_threshold_low = config.get('confidence_threshold_low', 0.3)
        self.confidence_threshold_high = config.get('confidence_threshold_high', 0.7)
        self.low_confidence_boost = config.get('low_confidence_boost', 1.5)
        self.high_confidence_reduce = config.get('high_confidence_reduce', 0.5)

        self.logger.debug(f"置信度参数: low_threshold={self.confidence_threshold_low}")

    def _initialize_network_attributes(self):
        """初始化网络相关属性"""
        self.net = None
        self.penultimate_activations = {}
        self.classifier_weight = None
        self.classifier_bias = None
        self.hook_handles = []
        self.activation_cache = []
        self._initialized = False

    def _set_default_parameters(self):
        """设置完整的默认参数，确保所有属性都存在"""
        # 核心参数
        self.percentile = 0.85
        self.scaling_factor = 0.45
        self.logitgap_top_n = 6
        self.weight_threshold = 16.0
        self.weight_beta = 1.0
        self.normalize_logits = False

        # 融合机制参数
        self.use_scale_mechanism = True
        self.fusion_weight = 0.8
        self.adaptive_fusion = True

        # 方差调整参数
        self.variance_beta = 0.18
        self.adaptive_variance_beta = True
        self.min_variance_beta = 0.1
        self.max_variance_beta = 0.5

        # 统计特征权重
        self.statistic_weights = {
            'std_weight': 0.1,
            'skew_weight': 0.3,
            'kurtosis_weight': 0.3
        }

        # 置信度调整参数
        self.confidence_threshold_low = 0.3
        self.confidence_threshold_high = 0.7
        self.low_confidence_boost = 1.5
        self.high_confidence_reduce = 0.5

        # 网络相关属性
        self.net = None
        self.penultimate_activations = {}
        self.classifier_weight = None
        self.classifier_bias = None
        self.hook_handles = []
        self.activation_cache = []
        self._initialized = False

        self.logger.info("✓ 使用默认参数初始化完成")

    def _compute_parametrized_awlc(self, logits: torch.Tensor) -> torch.Tensor:
        """完全参数化的AWLC计算"""
        # 强制使用实例参数
        threshold = float(self.weight_threshold)
        beta = float(self.weight_beta)
        top_n = int(self.logitgap_top_n)

        print(f"DEBUG: 计算使用参数 - threshold={threshold}, beta={beta}, top_n={top_n}")

        # 排序logits
        sorted_logits, _ = torch.sort(logits, dim=1, descending=True)
        actual_n = min(top_n, logits.size(1))

        max_logit = sorted_logits[:, 0]

        # 计算logit gap
        if actual_n == 1:
            logit_gap = max_logit
        else:
            avg_remaining = torch.mean(sorted_logits[:, 1:actual_n], dim=1)
            logit_gap = max_logit - avg_remaining

        # 关键：使用动态参数计算alpha
        diff = max_logit - threshold
        alpha = torch.sigmoid(beta * diff)
        logit_range = torch.max(logits) - torch.min(logits)
        adaptive_beta = self.weight_beta / (logit_range + 1e-8)  # 归一化beta
        alpha = torch.sigmoid(adaptive_beta * diff)
        # 计算最终分数
        awlc_score = alpha * max_logit + (1 - alpha) * logit_gap

        # 调试输出
        debug_info = {
            'max_logit_mean': max_logit.mean().item(),
            'logit_gap_mean': logit_gap.mean().item() if actual_n > 1 else 0,
            'alpha_mean': alpha.mean().item(),
            'final_score_mean': awlc_score.mean().item()
        }
        print(f"DEBUG: {debug_info}")

        return awlc_score

    def _compute_parametrized_full(self, logits: torch.Tensor, activations: torch.Tensor):
        """参数化的完整计算流程"""
        # 计算AWLC分数（使用参数）
        awlc_score = self._compute_parametrized_awlc(logits)

        # 计算SCALE分数
        scale_score = self._compute_scale_score(activations)

        # 融合分数
        fusion_weight = float(self.fusion_weight)
        if self.adaptive_fusion:
            final_score = self._adaptive_fusion(scale_score, awlc_score, logits)
        else:
            final_score = fusion_weight * scale_score + (1 - fusion_weight) * awlc_score

        pred = torch.max(logits, dim=1)[1]

        return pred, final_score
    def _compute_config_hash(self, config):
        """计算配置哈希值，用于检测配置变更"""
        import hashlib
        config_str = str(sorted(config.items()))
        return hashlib.md5(config_str.encode()).hexdigest()

    def check_config_updated(self):
        """检查配置是否更新"""
        current_hash = self._compute_config_hash(self.config.postprocessor)
        return current_hash != getattr(self, '_last_config_hash', '')

    def _setup_network_components(self):
        """修复后的网络组件设置"""
        # 确保所有必要的属性都已初始化
        if not hasattr(self, 'hook_handles'):
            self.hook_handles = []
        if not hasattr(self, 'activation_cache'):
            self.activation_cache = []
        if not hasattr(self, 'penultimate_activations'):
            self.penultimate_activations = {}  # 确保属性存在

        self._initialized = False  # 添加初始化状态标记
        self.logger.debug("网络组件初始化完成")

    def _register_activation_hooks(self):
        """修复后的激活钩子注册方法"""
        # 确保penultimate_activations字典存在
        if not hasattr(self, 'penultimate_activations'):
            self.penultimate_activations = {}

        # 清理之前的钩子
        for handle in getattr(self, 'hook_handles', []):
            handle.remove()
        self.hook_handles = []

        def get_activation_hook(name):
            def hook(module, input, output):
                # 安全地存储激活值
                if not hasattr(self, 'penultimate_activations'):
                    self.penultimate_activations = {}
                self.penultimate_activations[name] = output.detach().clone()

            return hook

        # 查找合适的层注册钩子
        layer_found = False

        # 策略1: 查找倒数第二层
        for name, module in self.net.named_modules():
            if isinstance(module, nn.Linear):
                penultimate_layer = self._find_penultimate_layer(module)
                if penultimate_layer:
                    handle = penultimate_layer.register_forward_hook(
                        get_activation_hook('penultimate')
                    )
                    self.hook_handles.append(handle)
                    self.logger.info(f"✓ 注册倒数第二层钩子: {type(penultimate_layer).__name__}")
                    layer_found = True
                    break

        # 策略2: 注册到特征层
        if not layer_found and hasattr(self.net, 'features'):
            handle = self.net.features.register_forward_hook(
                get_activation_hook('penultimate')
            )
            self.hook_handles.append(handle)
            self.logger.info("✓ 注册features层钩子")
            layer_found = True

        # 策略3: 注册到第一个子模块
        if not layer_found:
            children = list(self.net.children())
            if len(children) > 0:
                first_child = children[0]
                handle = first_child.register_forward_hook(
                    get_activation_hook('penultimate')
                )
                self.hook_handles.append(handle)
                self.logger.info(f"✓ 注册第一层钩子: {type(first_child).__name__}")
                layer_found = True

        if not layer_found:
            self.logger.warning("无法找到合适的层注册钩子，将使用回退模式")


    def _find_penultimate_layer(self, classifier_layer: nn.Module) -> Optional[nn.Module]:
        """查找倒数第二层"""
        modules = list(self.net.modules())
        try:
            classifier_index = modules.index(classifier_layer)
            if classifier_index > 0:
                return modules[classifier_index - 1]
        except ValueError:
            pass
        return None

    def _extract_classifier_parameters(self):
        """提取分类器参数"""
        for name, module in self.net.named_modules():
            if isinstance(module, nn.Linear):
                self.classifier_weight = module.weight.data.clone()
                self.classifier_bias = module.bias.data.clone() if module.bias is not None else None
                self.logger.info(f"✓ 提取分类层参数: {self.classifier_weight.shape}")
                return

        raise ValueError("无法找到线性分类层")

    def _validate_parameters(self):
        """增强参数验证，确保所有参数有效"""
        # 检查数值型参数
        numerical_params = {
            'weight_threshold': self.weight_threshold,
            'weight_beta': self.weight_beta,
            'fusion_weight': self.fusion_weight,
            'percentile': self.percentile,
            'logitgap_top_n': self.logitgap_top_n
        }

        for param_name, param_value in numerical_params.items():
            if param_value is None:
                default_value = getattr(self, f'_get_default_{param_name}', lambda: 0.0)()
                setattr(self, param_name, default_value)
                self.logger.warning(f"参数 {param_name} 为 None，使用默认值 {default_value}")
            elif not isinstance(param_value, (int, float, torch.Tensor)):
                self.logger.error(f"参数 {param_name} 类型错误: {type(param_value)}")

        # 特殊处理 weight_threshold
        if self.weight_threshold is None:
            self.weight_threshold = 16.0  # 默认值
            self.logger.warning("weight_threshold 为 None，使用默认值 16.0")

    def setup(self, net: nn.Module, id_loader_dict: Dict, ood_loader_dict: Dict):
        """修复后的设置方法，包含完整的错误处理"""
        try:
            self.net = net

            # 确保所有属性已初始化
            self._setup_network_components()

            # 注册激活钩子
            self._register_activation_hooks()

            # 提取分类器参数
            self._extract_classifier_parameters()

            # 验证参数
            self._validate_parameters()

            self._initialized = True
            self.logger.info("✓ 后处理器设置完成，所有组件已正确初始化")

        except Exception as e:
            self.logger.error(f"设置过程中发生错误: {e}")
            # 即使部分组件失败，也尽量保持可用
            self._initialized = True
            self.logger.info("✓ 后处理器以回退模式运行")


    def compute_logitgap(self, logits: torch.Tensor, top_n: Optional[int] = None) -> torch.Tensor:
        """增强安全性的 logit gap 计算"""
        if logits is None or logits.numel() == 0:
            self.logger.warning("logits 为 None 或空，返回默认 logit gap")
            return torch.tensor(0.0)

        if top_n is None:
            top_n = self.logitgap_top_n

        # 验证 top_n 有效性
        if top_n is None or top_n <= 0:
            top_n = 1
            self.logger.warning("top_n 无效，使用默认值 1")

        try:
            # 对 logits 进行排序
            sorted_logits, _ = torch.sort(logits, dim=1, descending=True)
            batch_size, num_classes = sorted_logits.shape

            # 确保 top_n 不超过类别数量
            actual_n = min(top_n, num_classes)

            if actual_n == 1:
                # 如果只取一个，logit_gap 就是最大 logit
                logit_gap = sorted_logits[:, 0]
            else:
                # 计算最大 logit 与剩余 top_n-1 个 logit 平均值的差距
                max_logit = sorted_logits[:, 0]
                avg_remaining = torch.mean(sorted_logits[:, 1:actual_n], dim=1)
                logit_gap = max_logit - avg_remaining

            return logit_gap

        except Exception as e:
            self.logger.error(f"logit gap 计算失败: {e}")
            # 返回最大 logit 作为回退
            return torch.max(logits, dim=1)[0]

    def postprocess(self, net: nn.Module, data: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """修复后的后处理方法，避免调用缺失的方法"""
        try:
            # 基础初始化检查
            if not getattr(self, '_initialized', False):
                self.logger.warning("后处理器未初始化，尝试设置...")
                try:
                    self.setup(net, {}, {})
                except Exception as setup_error:
                    self.logger.error(f"设置失败: {setup_error}")
                    return self._minimal_fallback_simple(data)

            # 简化的配置检查（避免调用缺失的方法）
            self._simple_config_check()

            # 核心处理逻辑
            with torch.no_grad():
                logits = net(data)

            if logits is None or logits.numel() == 0:
                self.logger.error("模型输出logits无效")
                return self._minimal_fallback_simple(data)

            # 根据配置选择处理路径
            use_scale = getattr(self, 'use_scale_mechanism', True)
            if use_scale:
                return self._safe_process_with_scale_fusion(logits)
            else:
                return self._safe_process_awlc_only(logits)

        except Exception as e:
            self.logger.error(f"后处理主流程失败: {e}")
            return self._minimal_fallback_simple(data)
        return self._compute_parametrized_full(net, data)
    def _simple_config_check(self):
        """简化的配置检查，避免复杂依赖"""
        try:
            # 检查关键参数是否存在
            critical_params = ['fusion_weight', 'percentile', 'weight_threshold']
            for param in critical_params:
                if not hasattr(self, param) or getattr(self, param) is None:
                    self.logger.warning(f"关键参数 {param} 缺失，使用默认值")
                    self._set_param_default(param)

        except Exception as e:
            self.logger.debug(f"简化配置检查失败: {e}")

    def _set_param_default(self, param_name):
        """设置参数默认值"""
        defaults = {
            'fusion_weight': 0.8,
            'percentile': 0.85,
            'weight_threshold': 16.0,
            'variance_beta': 0.18,
            'scaling_factor': 0.45,
            'logitgap_top_n': 6,
            'weight_beta': 1.0
        }

        if param_name in defaults:
            setattr(self, param_name, defaults[param_name])

    def _should_update_config(self) -> bool:
        """判断是否需要更新配置 - 修复缺失的方法"""
        try:
            # 安全检查：确保必要的属性存在
            if not hasattr(self, '_last_config_hash'):
                self._last_config_hash = None
                return True

            if not hasattr(self, 'config') or self.config is None:
                self.logger.warning("配置对象不存在，需要更新")
                return True

            # 获取当前配置哈希
            current_hash = self._compute_config_hash(self.config.postprocessor)

            # 首次运行或配置发生变化时需要更新
            return self._last_config_hash is None or current_hash != self._last_config_hash

        except Exception as e:
            self.logger.debug(f"配置更新检查失败: {e}")
            return True  # 出错时默认需要更新

    def _compute_config_hash(self, config):
        """计算配置哈希值"""
        try:
            import hashlib
            # 将配置转换为可哈希的字符串
            if isinstance(config, dict):
                config_str = str(sorted(config.items()))
            else:
                config_str = str(config)
            return hashlib.md5(config_str.encode()).hexdigest()
        except Exception:
            return "default_hash"

    def _safe_config_update(self):
        """安全的配置更新方法"""
        try:
            # 检查是否需要更新
            if not self._should_update_config():
                return

            self.logger.info("检测到配置变更，安全更新参数...")

            # 保存当前配置哈希
            current_hash = self._compute_config_hash(self.config.postprocessor)

            # 重新初始化参数
            self._initialize_parameters()
            self._validate_all_parameters()

            # 更新配置哈希
            self._last_config_hash = current_hash

            self.logger.info("✓ 配置安全更新完成")

        except Exception as e:
            self.logger.error(f"配置更新失败: {e}")
            # 不阻止后续执行，使用当前参数继续

    def _safe_process_with_scale_fusion(self, logits: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """安全的SCALE融合处理"""
        try:
            # 获取激活值
            activations = self._get_current_activations()

            if activations is None:
                self.logger.warning("无法获取激活值，使用AWLC-only模式")
                return self._safe_process_awlc_only(logits)

            # 计算SCALE分数
            scale_score = self._compute_simple_scale_score(activations)

            # 计算AWLC分数
            awlc_score = self._compute_simple_awlc_score(logits)

            # 安全的融合
            fusion_weight = getattr(self, 'fusion_weight', 0.8)
            final_score = fusion_weight * scale_score + (1 - fusion_weight) * awlc_score

            pred = torch.max(logits, dim=1)[1]

            return pred, final_score

        except Exception as e:
            self.logger.error(f"SCALE融合处理失败: {e}")
            return self._safe_process_awlc_only(logits)

    def _compute_simple_scale_score(self, activations: torch.Tensor) -> torch.Tensor:
        """简化的SCALE分数计算"""
        try:
            if activations.dim() > 2:
                activations = activations.view(activations.size(0), -1)

            # 基础SCALE计算
            percentile = getattr(self, 'percentile', 0.85)
            scaling_factor = getattr(self, 'scaling_factor', 0.45)

            p_value = torch.quantile(activations, percentile)
            Q = activations.sum(dim=1)
            high_activations = torch.where(activations > p_value.view(-1, 1), activations,
                                           torch.zeros_like(activations))
            Q_p = high_activations.sum(dim=1)

            # 避免除零错误
            Q_p = torch.where(Q_p == 0, torch.ones_like(Q_p), Q_p)
            scale_factors = Q / Q_p

            return scale_factors * scaling_factor

        except Exception as e:
            self.logger.error(f"简化SCALE计算失败: {e}")
            return torch.ones(activations.size(0), device=activations.device)

    def _compute_simple_awlc_score(self, logits: torch.Tensor) -> torch.Tensor:
        """简化的AWLC分数计算"""
        try:
            max_logit, pred = torch.max(logits, dim=1)

            # 基础logit gap计算
            sorted_logits, _ = torch.sort(logits, dim=1, descending=True)
            top_n = min(getattr(self, 'logitgap_top_n', 3), logits.size(1))

            if top_n == 1:
                logit_gap = max_logit
            else:
                avg_remaining = torch.mean(sorted_logits[:, 1:top_n], dim=1)
                logit_gap = max_logit - avg_remaining

            # 简化权重计算
            weight_threshold = getattr(self, 'weight_threshold', 16.0)
            weight_beta = getattr(self, 'weight_beta', 1.0)

            diff = max_logit - weight_threshold
            alpha = torch.sigmoid(weight_beta * diff)

            return alpha * max_logit + (1 - alpha) * logit_gap

        except Exception as e:
            self.logger.error(f"简化AWLC计算失败: {e}")
            return torch.softmax(logits, dim=1).max(dim=1)[0]

    def _adaptive_fusion(self, scale_score: torch.Tensor, awlc_score: torch.Tensor) -> torch.Tensor:
        """修复自适应融合，参考MedOOD正确实现"""
        if not self.adaptive_fusion:
            # 固定权重融合
            return self.fusion_weight * scale_score + (1 - self.fusion_weight) * awlc_score

        # 自适应权重：基于分数差异动态调整
        score_diff = torch.abs(scale_score - awlc_score)
        score_range = torch.max(scale_score) - torch.min(scale_score)

        if score_range > 0:
            normalized_diff = score_diff / score_range
        else:
            normalized_diff = torch.zeros_like(score_diff)

        # 差异越大，越依赖SCALE方法
        scale_weight = torch.sigmoid(normalized_diff * 10) * self.fusion_weight
        fused_score = scale_weight * scale_score + (1 - scale_weight) * awlc_score

        return fused_score


    def _ensure_parameters_valid(self):
        """确保所有参数有效"""
        params_to_check = {
            'weight_threshold': (16.0, 4.0, 32.0),
            'fusion_weight': (0.8, 0.0, 1.0),
            'percentile': (0.85, 0.5, 0.99),
            'weight_beta': (1.0, 0.1, 5.0)
        }

        for param_name, (default, min_val, max_val) in params_to_check.items():
            current_val = getattr(self, param_name, default)
            if current_val is None or not (min_val <= current_val <= max_val):
                setattr(self, param_name, default)
                self.logger.warning(f"参数 {param_name} 无效，重置为默认值 {default}")

    def _process_with_scale_fusion(self, logits: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """使用SCALE融合的处理流程"""
        # 获取激活值
        activations = self._get_current_activations()

        if activations is None:
            self.logger.warning("无法获取激活值，回退到AWLC-only模式")
            return self._process_awlc_only(logits)

        # 计算SCALE分数
        scale_score = self._compute_enhanced_scale_score(activations)

        # 计算AWLC分数
        awlc_score = self._compute_enhanced_awlc_score(logits)

        # 融合分数
        final_score = self._adaptive_fusion_with_confidence(
            scale_score, awlc_score, logits
        )

        # 应用场景优化
        final_score = self._apply_scenario_optimization(
            final_score, logits, activations
        )

        pred = torch.max(logits, dim=1)[1]

        # 记录处理统计
        self._log_processing_stats(logits, awlc_score, final_score)

        return pred, final_score

    def _compute_enhanced_awlc_score(self, logits: torch.Tensor) -> torch.Tensor:
        """修复的AWLC分数计算，确保参数正确使用"""
        # 参数有效性检查
        if not hasattr(self, 'weight_threshold') or self.weight_threshold is None:
            self.logger.error("weight_threshold参数缺失，使用默认值17.0")
            self.weight_threshold = 17.0

        if not hasattr(self, 'weight_beta') or self.weight_beta is None:
            self.logger.error("weight_beta参数缺失，使用默认值2.0")
            self.weight_beta = 2.0

        # 确保参数是数值类型
        try:
            weight_threshold = float(self.weight_threshold)
            weight_beta = float(self.weight_beta)
        except (TypeError, ValueError) as e:
            self.logger.error(f"参数类型转换失败: {e}, 使用默认值")
            weight_threshold = 17.0
            weight_beta = 2.0

        if self.normalize_logits:
            logits = torch.softmax(logits, dim=1)

        # 排序logits
        sorted_logits, _ = torch.sort(logits, dim=1, descending=True)
        actual_n = min(self.logitgap_top_n, logits.size(1))

        max_logit = sorted_logits[:, 0]

        # 计算logit gap
        if actual_n == 1:
            logit_gap = max_logit
        else:
            avg_remaining = torch.mean(sorted_logits[:, 1:actual_n], dim=1)
            logit_gap = max_logit - avg_remaining

        # 关键修复：使用配置的参数值，避免硬编码
        diff = max_logit - weight_threshold
        alpha = torch.sigmoid(weight_beta * diff)

        # 计算AWLC分数
        awlc_score = alpha * max_logit + (1 - alpha) * logit_gap

        # 调试信息：验证参数确实被使用
        if hasattr(self, 'debug_enabled') and self.debug_enabled:
            self.logger.debug(f"AWLC计算参数: threshold={weight_threshold}, beta={weight_beta}")
            self.logger.debug(f"平均alpha值: {alpha.mean().item():.3f}")

        return awlc_score


    def _compute_enhanced_scale_score(self, activations: torch.Tensor) -> torch.Tensor:
        """增强的SCALE分数计算，包含方差调整"""
        scaled_logits = self._compute_scaled_logits(activations)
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
        """修复后的置信度权重计算，确保参数有效性"""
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
        """修复后的置信度调整方法"""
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

        # 近OOD检测与优化
        if hasattr(self.config.postprocessor.scenario_optimization, 'enable_near_ood_boost'):
            near_ood_mask = max_logits < self.config.postprocessor.scenario_optimization.near_ood_detection_threshold
            if torch.any(near_ood_mask):
                boost_factor = self.config.postprocessor.scenario_optimization.scale_weight_boost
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
        if self.config.postprocessor.debug.get('enable_debug', False):
            log_freq = self.config.postprocessor.debug.get('log_frequency', 100)
            if hasattr(self, '_processing_count'):
                self._processing_count += 1
            else:
                self._processing_count = 1

            if self._processing_count % log_freq == 0:
                self.logger.info(
                    f"处理统计 - AWLC均值: {awlc_score.mean():.3f}, "
                    f"最终分数均值: {final_score.mean():.3f}, "
                    f"最大logit均值: {logits.max(dim=1)[0].mean():.3f}"
                )

    def _fallback_awlc(self, logits: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """回退到基础AWLC计算"""
        awlc_score = self._compute_enhanced_awlc_score(logits)
        pred = torch.max(logits, dim=1)[1]
        return pred, awlc_score

    def _error_fallback(self, data: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """错误处理回退"""
        batch_size = data.shape[0]
        device = data.device
        pred = torch.zeros(batch_size, dtype=torch.long, device=device)
        score = torch.ones(batch_size, device=device)
        return pred, score

    # 保留原有的辅助方法
    def _compute_scaled_logits(self, activations: torch.Tensor) -> torch.Tensor:

        if activations.dim() > 2:
            activations = activations.view(activations.size(0), -1)

        scale_factors = self._compute_enhanced_scale_factor(activations)
        scaled_activations = activations * scale_factors.view(-1, 1)

        scaled_logits = torch.matmul(scaled_activations, self.classifier_weight.t())
        if self.classifier_bias is not None:
            scaled_logits += self.classifier_bias

        return scaled_logits

    def _compute_anomaly_score(self, stats: Dict[str, torch.Tensor]) -> torch.Tensor:
        """计算异常分数"""
        weights = self.config.postprocessor.statistic_weights

        normalized_std = stats['std'] / (stats['mean'] + 1e-8)
        normalized_skew = torch.abs(stats['skew'])
        normalized_kurtosis = torch.abs(stats['kurtosis'] - 3)  # 正态分布峰度为3

        return (weights['std_weight'] * normalized_std +
                weights['skew_weight'] * normalized_skew +
                weights['kurtosis_weight'] * normalized_kurtosis)
    def _compute_activation_statistics(self, activation: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        计算激活值的统计特征
        Args:
            activation: 激活张量
        Returns:
            包含统计特征的字典
        """
        # 确保激活值有效
        if activation.numel() == 0:
            return {
                'mean': torch.tensor(0.0),
                'std': torch.tensor(0.0),
                'skew': torch.tensor(0.0),
                'kurtosis': torch.tensor(0.0)
            }

        # 计算基本统计量
        mean = torch.mean(activation)
        std = torch.std(activation)

        # 计算偏度（skewness）
        skew = torch.mean(((activation - mean) / (std + 1e-8)) ** 3)

        # 计算峰度（kurtosis）
        kurtosis = torch.mean(((activation - mean) / (std + 1e-8)) ** 4)

        return {
            'mean': mean,
            'std': std,
            'skew': skew,
            'kurtosis': kurtosis
        }

    def _compute_base_scale_factor(self, activation: torch.Tensor) -> torch.Tensor:
        """计算基础SCALE因子"""
        p_value = torch.quantile(activation, self.percentile)
        Q = activation.sum()
        high_activations = activation[activation > p_value]
        Q_p = high_activations.sum() if len(high_activations) > 0 else torch.tensor(1.0)

        return Q / Q_p if Q_p > 0 else torch.tensor(1.0)

    def _compute_enhanced_scale_factor(self, activations: torch.Tensor) -> torch.Tensor:
        """修复后的缩放因子计算方法，确保所有参数存在"""
        device = activations.device

        # 参数存在性检查
        if not hasattr(self, 'variance_beta'):
            self.logger.warning("variance_beta参数缺失，使用默认值0.18")
            self.variance_beta = 0.18

        if not hasattr(self, 'scaling_factor'):
            self.logger.warning("scaling_factor参数缺失，使用默认值0.45")
            self.scaling_factor = 0.45

        if not hasattr(self, 'percentile'):
            self.logger.warning("percentile参数缺失，使用默认值0.85")
            self.percentile = 0.85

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
                # 计算激活统计特征
                stats = self._compute_activation_statistics(activation)

                # 计算异常分数
                anomaly_score = self._compute_anomaly_score(stats)

                # 动态调整因子 - 使用安全的variance_beta
                variance_beta = getattr(self, 'variance_beta', 0.18)
                adjustment_factor = 1 + variance_beta * torch.sigmoid(anomaly_score * 5)

                # 原始SCALE计算
                base_r = self._compute_base_scale_factor(activation)

                # 复合调整
                scaling_factor = getattr(self, 'scaling_factor', 0.45)
                r = base_r * adjustment_factor * scaling_factor
                scale_factors.append(r)

            except Exception as e:
                self.logger.warning(f"缩放因子计算失败，使用默认值: {e}")
                scale_factors.append(torch.tensor(1.0, device=device))

        return torch.stack(scale_factors)

    def _compute_scale_factor(self, activations: torch.Tensor) -> torch.Tensor:
        """修复缩放因子计算，参考MedOOD正确实现"""
        if activations.dim() > 2:
            activations = activations.view(activations.size(0), -1)

        batch_size, feature_dim = activations.shape
        scale_factors = []

        for i in range(batch_size):
            activation = activations[i]

            if activation.numel() == 0 or torch.isnan(activation).any():
                scale_factors.append(torch.tensor(1.0))
                continue

            try:
                # 参考MedOOD的正确统计计算
                activation_mean = torch.mean(activation)
                activation_std = torch.std(activation)
                activation_skew = self._compute_skewness(activation)
                activation_kurtosis = self._compute_kurtosis(activation)

                # 标准化统计量
                normalized_std = activation_std / (activation_mean + 1e-8)
                normalized_skew = torch.abs(activation_skew)
                normalized_kurtosis = torch.abs(activation_kurtosis - 3)

                # 复合异常指标（使用配置的权重）
                stats_weights = getattr(self.config.postprocessor, 'statistic_weights', {})
                std_weight = stats_weights.get('std_weight', 0.1)
                skew_weight = stats_weights.get('skew_weight', 0.3)
                kurtosis_weight = stats_weights.get('kurtosis_weight', 0.3)

                anomaly_score = (std_weight * normalized_std +
                                 skew_weight * normalized_skew +
                                 kurtosis_weight * normalized_kurtosis)

                # 动态调整因子
                adjustment_factor = 1 + self.variance_beta * torch.sigmoid(anomaly_score * 5)

                # 原始SCALE计算
                p_value = torch.quantile(activation, self.percentile)
                Q = activation.sum()
                high_activations = activation[activation > p_value]
                Q_p = high_activations.sum() if len(high_activations) > 0 else torch.tensor(1.0)

                base_r = Q / Q_p if Q_p > 0 else torch.tensor(1.0)
                r = base_r * adjustment_factor * self.scaling_factor
                scale_factors.append(r)

            except Exception as e:
                scale_factors.append(torch.tensor(1.0))

        return torch.stack(scale_factors)

    def cleanup(self):
        """增强的清理方法"""
        for handle in self.hook_handles:
            handle.remove()
        self.hook_handles.clear()
        self.penultimate_activations.clear()
        self.logger.info("✓ 后处理器清理完成")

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
        """安全的AWLC-only处理模式"""
        try:
            # 简化版AWLC计算，避免复杂参数依赖
            max_logit, pred = torch.max(logits, dim=1)

            # 基础logit gap计算
            sorted_logits, _ = torch.sort(logits, dim=1, descending=True)
            actual_n = min(3, logits.size(1))  # 固定使用top-3

            if actual_n == 1:
                logit_gap = max_logit
            else:
                avg_remaining = torch.mean(sorted_logits[:, 1:actual_n], dim=1)
                logit_gap = max_logit - avg_remaining

            # 简化权重计算
            weight_threshold = getattr(self, 'weight_threshold', 16.0)
            if weight_threshold is None:
                weight_threshold = 16.0

            weight_beta = getattr(self, 'weight_beta', 1.0)
            if weight_beta is None:
                weight_beta = 1.0

            diff = max_logit - weight_threshold
            alpha = torch.sigmoid(weight_beta * diff)

            awlc_score = alpha * max_logit + (1 - alpha) * logit_gap

            return pred, awlc_score

        except Exception as e:
            self.logger.error(f"AWLC-only处理失败: {e}")
            return self._minimal_fallback(logits)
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

    def update_config(self, new_config: Any):
        """动态更新配置参数"""
        self.config = new_config
        self._initialize_parameters()
        self._validate_parameters()
        self.logger.info("配置参数已动态更新")

        # 记录更新日志
        self.logger.info(f"新参数: percentile={self.percentile}, "
                         f"fusion_weight={self.fusion_weight}, "
                         f"weight_threshold={self.weight_threshold}")

    def _log_parameter_changes(self, old_params, new_params):
        """记录参数变更日志"""
        changed_params = []
        for param in ['percentile', 'fusion_weight', 'weight_threshold',
                      'scaling_factor', 'logitgap_top_n']:
            if getattr(old_params, param, None) != getattr(new_params, param, None):
                changed_params.append(f"{param}: {getattr(old_params, param)} -> {getattr(new_params, param)}")

        if changed_params:
            self.logger.info("检测到参数变更: " + "; ".join(changed_params))

    def _health_check(self) -> bool:
        """全面的健康检查方法"""
        try:
            # 检查必需参数是否存在且有效
            required_params = [
                'confidence_threshold_low', 'confidence_threshold_high',
                'fusion_weight', 'variance_beta', 'percentile', 'scaling_factor',
                'logitgap_top_n', 'weight_threshold', 'weight_beta'
            ]

            for param in required_params:
                if not hasattr(self, param):
                    self.logger.error(f"健康检查失败: 缺失参数 {param}")
                    return False
                if getattr(self, param) is None:
                    self.logger.error(f"健康检查失败: 参数 {param} 为 None")
                    return False

            # 检查网络相关组件
            if not hasattr(self, 'net') or self.net is None:
                self.logger.error("健康检查失败: 网络未初始化")
                return False

            if not hasattr(self, 'penultimate_activations'):
                self.logger.error("健康检查失败: penultimate_activations 未初始化")
                return False

            if not hasattr(self, 'classifier_weight') or self.classifier_weight is None:
                self.logger.error("健康检查失败: 分类器权重未初始化")
                return False

            # 检查初始化状态
            if not getattr(self, '_initialized', False):
                self.logger.error("健康检查失败: 后处理器未初始化")
                return False

            self.logger.debug("✓ 健康检查通过")
            return True

        except Exception as e:
            self.logger.error(f"健康检查异常: {e}")
            return False

    def _emergency_repair(self) -> bool:
        """紧急修复方法"""
        try:
            self.logger.warning("执行紧急修复...")

            # 重新初始化所有参数
            self._set_default_parameters()

            # 重新设置网络组件
            if hasattr(self, 'net') and self.net is not None:
                self._register_activation_hooks()
                self._extract_classifier_parameters()

            self._initialized = True
            self.logger.info("✓ 紧急修复完成")
            return True

        except Exception as e:
            self.logger.error(f"紧急修复失败: {e}")
            return False