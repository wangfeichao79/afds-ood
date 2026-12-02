import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple, Optional, Any, List
import logging
from tqdm import tqdm
import numpy as np
from scipy import stats
from openood.postprocessors import BasePostprocessor

class EnhancedAWLCPostprocessor(BasePostprocessor):
    """增强的均值方差感知AWLC后处理器，同时实现均值和方差的感知"""
    
    def __init__(self, config):
        super().__init__(config)
        
        # 设置日志
        self.logger = logging.getLogger(__name__)
        self.logger.setLevel(logging.INFO)
        
        if not self.logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            )
            handler.setFormatter(formatter)
            self.logger.addHandler(handler)
        
        self.logger.info("=== 增强版均值方差感知AWLC后处理器初始化 ===")
        
        # 从配置中获取参数
        if hasattr(config, 'postprocessor'):
            postprocessor_config = config.postprocessor
        else:
            postprocessor_config = config
        
        # ==================== 核心参数 ====================
        # SCALE机制参数
        self.percentile = getattr(postprocessor_config, 'percentile', 0.85)
        self.scaling_factor = getattr(postprocessor_config, 'scaling_factor', 0.45)
        
        # AWLC机制参数
        self.weight_threshold = getattr(postprocessor_config, 'weight_threshold', 16.0)
        self.weight_beta = getattr(postprocessor_config, 'weight_beta', 1.0)
        self.logitgap_top_n = getattr(postprocessor_config, 'logitgap_top_n', 6)
        self.normalize_logits = getattr(postprocessor_config, 'normalize_logits', False)
        
        # ==================== 均值感知参数 ====================
        self.mean_beta = getattr(postprocessor_config, 'mean_beta', 2.0)
        self.mean_boost = getattr(postprocessor_config, 'mean_boost', 1.5)
        self.mean_reduce = getattr(postprocessor_config, 'mean_reduce', 0.7)
        self.mean_sensitivity = getattr(postprocessor_config, 'mean_sensitivity', 3.0)
        self.enable_mean_adjustment = getattr(postprocessor_config, 'enable_mean_adjustment', True)
        
        # ==================== 方差感知参数 ====================
        self.variance_beta = getattr(postprocessor_config, 'variance_beta', 1.0)
        self.variance_boost = getattr(postprocessor_config, 'variance_boost', 1.3)
        self.variance_reduce = getattr(postprocessor_config, 'variance_reduce', 0.8)
        self.variance_sensitivity = getattr(postprocessor_config, 'variance_sensitivity', 2.0)
        self.enable_variance_adjustment = getattr(postprocessor_config, 'enable_variance_adjustment', True)
        
        # ==================== 高阶统计特征参数 ====================
        self.skew_weight = getattr(postprocessor_config, 'skew_weight', 0.2)
        self.kurtosis_weight = getattr(postprocessor_config, 'kurtosis_weight', 0.2)
        self.enable_high_order_stats = getattr(postprocessor_config, 'enable_high_order_stats', True)
        
        # ==================== 联合感知参数 ====================
        self.mean_variance_fusion_weight = getattr(postprocessor_config, 'mean_variance_fusion_weight', 0.6)
        self.enable_joint_adjustment = getattr(postprocessor_config, 'enable_joint_adjustment', True)
        self.joint_threshold = getattr(postprocessor_config, 'joint_threshold', 0.5)
        
        # ==================== 融合机制参数 ====================
        self.fusion_weight = getattr(postprocessor_config, 'fusion_weight', 0.7)
        self.adaptive_fusion = getattr(postprocessor_config, 'adaptive_fusion', True)
        self.confidence_threshold_low = getattr(postprocessor_config, 'confidence_threshold_low', 0.3)
        self.confidence_threshold_high = getattr(postprocessor_config, 'confidence_threshold_high', 0.7)
        
        # ==================== 场景优化参数 ====================
        self.enable_near_ood_boost = getattr(postprocessor_config, 'enable_near_ood_boost', True)
        self.near_ood_threshold = getattr(postprocessor_config, 'near_ood_threshold', 0.4)
        self.near_ood_boost_factor = getattr(postprocessor_config, 'near_ood_boost_factor', 1.3)
        
        # ==================== 调试和日志参数 ====================
        self.debug_enabled = getattr(postprocessor_config, 'debug_enabled', True)
        self.log_interval = getattr(postprocessor_config, 'log_interval', 100)
        
        # 打印参数摘要
        self.logger.info(f"=== 参数配置 ===")
        self.logger.info(f"SCALE: percentile={self.percentile}, scaling_factor={self.scaling_factor}")
        self.logger.info(f"AWLC: threshold={self.weight_threshold}, beta={self.weight_beta}, top_n={self.logitgap_top_n}")
        self.logger.info(f"均值感知: beta={self.mean_beta}, boost={self.mean_boost}, reduce={self.mean_reduce}")
        self.logger.info(f"方差感知: beta={self.variance_beta}, boost={self.variance_boost}, reduce={self.variance_reduce}")
        self.logger.info(f"融合机制: weight={self.fusion_weight}, adaptive={self.adaptive_fusion}")
        self.logger.info(f"联合感知权重: {self.mean_variance_fusion_weight}")
        
        # ==================== 内部状态 ====================
        self._initialized = False
        self.hook_handles = []
        self.penultimate_activations = {}
        self.classifier_weight = None
        self.classifier_bias = None
        
        # 参考统计信息
        self.reference_mean = None
        self.reference_std = None
        self.reference_variance = None
        self.reference_skewness = None
        self.reference_kurtosis = None
        
        # 统计历史
        self.mean_history = []
        self.variance_history = []
        self.stats_percentiles = {}
        
        # 处理计数器
        self._processing_count = 0
        self._debug_counter = 0
        
        # 性能统计
        self.performance_stats = {
            'mean_adjustment_applied': 0,
            'variance_adjustment_applied': 0,
            'joint_adjustment_applied': 0,
            'high_order_adjustment_applied': 0,
            'near_ood_detected': 0,
            'adaptive_fusion_used': 0
        }
        
        self.logger.info("✓ 所有参数初始化完成")

    def setup(self, net: nn.Module, id_loader_dict, ood_loader_dict):
        """增强的设置方法，收集均值和方差统计信息"""
        super().setup(net, id_loader_dict, ood_loader_dict)
        
        self.net = net
        
        # 鲁棒性检查
        if self.net is None:
            self.logger.error("网络未提供")
            return
        
        # 提取分类器参数
        self._extract_classifier_parameters_safe()
        
        # 注册激活钩子
        self._register_activation_hooks_safe()
        
        # 收集增强的参考统计信息（均值和方差）
        if 'test' in id_loader_dict:
            self._collect_mean_variance_statistics(id_loader_dict['test'])
        elif 'val' in id_loader_dict:
            self._collect_mean_variance_statistics(id_loader_dict['val'])
        else:
            self.logger.warning("未找到ID测试数据，将使用回退模式")
        
        # 标记为已初始化
        self._initialized = True
        self.logger.info("✓ 后处理器设置完成，启用均值和方差联合感知机制")

    def _extract_classifier_parameters_safe(self):
        """安全地提取分类器参数"""
        try:
            # 检查是否有分类器
            if hasattr(self.net, 'classifier'):
                classifier = self.net.classifier
            elif hasattr(self.net, 'fc'):
                classifier = self.net.fc
            elif hasattr(self.net, 'linear'):
                classifier = self.net.linear
            else:
                # 尝试找到最后一个线性层
                classifier = None
                for module in reversed(list(self.net.modules())):
                    if isinstance(module, nn.Linear):
                        classifier = module
                        break
            
            if classifier is not None and isinstance(classifier, nn.Linear):
                self.classifier_weight = classifier.weight.detach().clone()
                if classifier.bias is not None:
                    self.classifier_bias = classifier.bias.detach().clone()
                self.logger.info(f"✓ 从分类器提取参数: 权重形状={self.classifier_weight.shape}, "
                               f"偏置形状={self.classifier_bias.shape if self.classifier_bias is not None else 'None'}")
            else:
                self.logger.warning("⚠ 无法提取分类器参数，将使用备用方法")
                
        except Exception as e:
            self.logger.error(f"提取分类器参数失败: {e}")
            self.classifier_weight = None
            self.classifier_bias = None

    def _register_activation_hooks_safe(self):
        """安全地注册激活钩子"""
        # 清理旧的钩子
        for handle in self.hook_handles:
            handle.remove()
        self.hook_handles.clear()
        
        # 查找倒数第二层
        penultimate_layer = self._find_penultimate_layer(self.net)
        
        if penultimate_layer is None:
            self.logger.warning("未找到倒数第二层，将使用回退模式")
            return
        
        # 注册钩子
        def hook_fn(module, input, output):
            if isinstance(output, tuple):
                output = output[0]
            # 在存储前展平
            if output.dim() > 2:
                output = output.view(output.size(0), -1)
            self.penultimate_activations['penultimate'] = output.detach().clone()
        
        try:
            hook = penultimate_layer.register_forward_hook(hook_fn)
            self.hook_handles.append(hook)
            self.logger.info(f"✓ 注册激活钩子到: {type(penultimate_layer).__name__}")
            
        except Exception as e:
            self.logger.error(f"注册钩子失败: {e}")

    def _find_penultimate_layer(self, net: nn.Module) -> Optional[nn.Module]:
        """自动找到倒数第二层"""
        self.logger.info("正在查找倒数第二层...")
        
        layers = []
        for name, module in net.named_modules():
            if isinstance(module, (nn.Conv2d, nn.Linear, nn.AdaptiveAvgPool2d, nn.AvgPool2d, 
                                 nn.BatchNorm2d, nn.ReLU, nn.LeakyReLU)):
                layers.append((name, module))
                if self.debug_enabled and len(layers) <= 5:  # 只打印前几个
                    self.logger.info(f"找到层: {name} - {type(module).__name__}")
        
        if len(layers) < 2:
            self.logger.warning(f"网络层数不足: {len(layers)}")
            return None
        
        # 返回倒数第二层
        penultimate_name, penultimate_layer = layers[-2]
        self.logger.info(f"选择倒数第二层: {penultimate_name} - {type(penultimate_layer).__name__}")
        
        return penultimate_layer

    def _collect_mean_variance_statistics(self, id_loader):
        """收集均值和方差统计信息"""
        self.logger.info("正在收集均值和方差统计信息...")
        
        all_means = []
        all_variances = []
        all_skews = []
        all_kurtoses = []
        device = next(self.net.parameters()).device
        
        with torch.no_grad():
            self.net.eval()
            for batch in tqdm(id_loader, desc="收集统计信息", leave=False):
                try:
                    if isinstance(batch, dict):
                        data = batch['data'].to(device)
                        labels = batch['label'].to(device) if 'label' in batch else None
                    elif isinstance(batch, (list, tuple)) and len(batch) >= 2:
                        data = batch[0].to(device)
                        labels = batch[1].to(device) if len(batch) > 1 else None
                    else:
                        data = batch.to(device)
                        labels = None
                    
                    # 获取激活
                    _ = self.net(data)
                    activations = self._get_current_activations()
                    
                    if activations is not None:
                        if activations.dim() > 2:
                            activations = activations.view(activations.size(0), -1)
                        
                        # 计算统计信息
                        batch_means = torch.mean(activations, dim=1).cpu().numpy()
                        batch_variances = torch.var(activations, dim=1).cpu().numpy()
                        
                        all_means.extend(batch_means.tolist())
                        all_variances.extend(batch_variances.tolist())
                        
                        # 计算高阶统计（偏度和峰度）
                        if self.enable_high_order_stats:
                            for i in range(activations.shape[0]):
                                act_i = activations[i].cpu().numpy()
                                if len(act_i) > 3:  # 需要足够的数据点
                                    skew = stats.skew(act_i) if len(np.unique(act_i)) > 1 else 0.0
                                    kurt = stats.kurtosis(act_i) if len(np.unique(act_i)) > 1 else 0.0
                                    all_skews.append(skew)
                                    all_kurtoses.append(kurt)
                        
                except Exception as e:
                    self.logger.debug(f"处理批次时出错: {e}")
                    continue
        
        if all_means and all_variances:
            # 计算参考统计
            self.reference_mean = np.float32(np.mean(all_means))
            self.reference_std = np.float32(np.std(all_means))
            self.reference_variance = np.float32(np.mean(all_variances))
            
            # 计算高阶统计参考
            if all_skews and all_kurtoses:
                self.reference_skewness = np.float32(np.mean(all_skews))
                self.reference_kurtosis = np.float32(np.mean(all_kurtoses))
            else:
                self.reference_skewness = 0.0
                self.reference_kurtosis = 0.0
            
            # 计算百分位数用于更精确的调整
            self.stats_percentiles = {
                'mean_p10': np.percentile(all_means, 10),
                'mean_p50': np.percentile(all_means, 50),
                'mean_p90': np.percentile(all_means, 90),
                'var_p10': np.percentile(all_variances, 10),
                'var_p50': np.percentile(all_variances, 50),
                'var_p90': np.percentile(all_variances, 90)
            }
            
            # 保存历史
            self.mean_history = all_means[:1000]
            self.variance_history = all_variances[:1000]
            
            self.logger.info("✓ 均值方差统计收集完成:")
            self.logger.info(f"  - 均值: {self.reference_mean:.6f} ± {self.reference_std:.6f}")
            self.logger.info(f"  - 方差: {self.reference_variance:.6f}")
            self.logger.info(f"  - 偏度: {self.reference_skewness:.6f}")
            self.logger.info(f"  - 峰度: {self.reference_kurtosis:.6f}")
            self.logger.info(f"  - 均值范围: [{np.min(all_means):.6f}, {np.max(all_means):.6f}]")
            self.logger.info(f"  - 方差范围: [{np.min(all_variances):.6f}, {np.max(all_variances):.6f}]")
            self.logger.info(f"  - 样本数量: {len(all_means)}")
        else:
            self.logger.warning("⚠ 警告: 无法收集到统计信息，将使用默认值")
            self.reference_mean = 0.0
            self.reference_std = 1.0
            self.reference_variance = 1.0
            self.reference_skewness = 0.0
            self.reference_kurtosis = 0.0

    def _get_current_activations(self) -> Optional[torch.Tensor]:
        """安全获取当前激活值"""
        if 'penultimate' in self.penultimate_activations:
            return self.penultimate_activations['penultimate']
        return None

    def postprocess(self, net: nn.Module, data: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """后处理方法"""
        try:
            # 初始化检查
            if not getattr(self, '_initialized', False):
                self.logger.warning("后处理器未初始化，尝试设置...")
                # 创建临时ID加载器字典
                self.setup(net, {}, {})
            
            with torch.no_grad():
                # 使用传入的网络
                if self.net is None or self.net is not net:
                    self.net = net
                    # 重新提取参数
                    self._extract_classifier_parameters_safe()
                
                # 获取logits
                logits = self.net(data)
                
                # 获取激活值
                activations = self._get_current_activations()
                
                # 形状验证
                if activations is not None and self.debug_enabled and self._processing_count % 100 == 0:
                    self.logger.info(f"激活值形状: {activations.shape}")
                    if self.classifier_weight is not None:
                        self.logger.info(f"分类器权重形状: {self.classifier_weight.shape}")
                
                # 计算预测
                pred = torch.max(logits, dim=1)[1]
                
                # 计算增强的OOD分数
                ood_score = self._compute_enhanced_ood_score(logits, activations)
                
                # 清理激活缓存
                self.penultimate_activations.clear()
                
                return pred, ood_score
                
        except Exception as e:
            self.logger.error(f"后处理失败: {e}")
            return self._safe_fallback(net, data)

    def _compute_enhanced_ood_score(self, logits: torch.Tensor, activations: Optional[torch.Tensor]) -> torch.Tensor:
        """计算增强的OOD分数，结合均值和方差感知"""
        try:
            # 1. 计算AWLC分数
            awlc_score = self._compute_robust_awlc_score(logits)
            
            # 2. 计算SCALE分数（如果激活值可用）
            scale_score = None
            if activations is not None and activations.numel() > 0:
                scale_score = self._compute_enhanced_scale_score(activations, logits)
            
            # 3. 动态融合
            if scale_score is not None:
                # 使用增强的自适应融合
                final_score = self._enhanced_adaptive_fusion(scale_score, awlc_score, logits, activations)
                
                if self.debug_enabled and self._processing_count % self.log_interval == 0:
                    self.logger.info(f"[融合统计] SCALE均值: {scale_score.mean().item():.4f}, "
                                   f"AWLC均值: {awlc_score.mean().item():.4f}, "
                                   f"最终均值: {final_score.mean().item():.4f}")
            else:
                # 仅使用AWLC
                final_score = awlc_score
                if self.debug_enabled and self._processing_count % self.log_interval == 0:
                    self.logger.info(f"[AWLC统计] 分数均值: {awlc_score.mean().item():.4f}")
            
            # 4. 应用场景优化
            if self.enable_near_ood_boost:
                final_score = self._apply_near_ood_optimization(final_score, logits)
            
            # 5. 记录统计
            self._processing_count += 1
            if self._processing_count % 100 == 0:
                self._log_performance_stats()
            
            return final_score
            
        except Exception as e:
            self.logger.error(f"计算OOD分数失败: {e}")
            # 回退到最大logit概率
            return torch.softmax(logits, dim=1).max(dim=1)[0]

    def _compute_robust_awlc_score(self, logits: torch.Tensor) -> torch.Tensor:
        """鲁棒的AWLC分数计算"""
        try:
            if logits is None or logits.numel() == 0:
                return torch.ones(1, device=logits.device) if logits is not None else torch.tensor([1.0])
            
            # 计算最大logit
            max_logit, _ = torch.max(logits, dim=1)
            
            # 计算logit gap
            sorted_logits, _ = torch.sort(logits, dim=1, descending=True)
            actual_n = min(self.logitgap_top_n, logits.size(1))
            
            if actual_n == 1:
                logit_gap = sorted_logits[:, 0]
            else:
                max_logit_value = sorted_logits[:, 0]
                avg_remaining = torch.mean(sorted_logits[:, 1:actual_n], dim=1)
                logit_gap = max_logit_value - avg_remaining
            
            # 自适应权重计算
            weight_threshold = getattr(self, 'weight_threshold', 16.0)
            weight_beta = getattr(self, 'weight_beta', 1.0)
            
            diff = max_logit - weight_threshold
            alpha = torch.sigmoid(weight_beta * diff)
            
            # 组合分数
            awlc_score = alpha * max_logit + (1 - alpha) * logit_gap
            
            return awlc_score
            
        except Exception as e:
            self.logger.error(f"AWLC计算失败: {e}")
            # 回退到最大logit
            return torch.max(logits, dim=1)[0] if logits is not None else torch.tensor([0.0])

    def _compute_enhanced_scale_score(self, activations: torch.Tensor, logits: torch.Tensor) -> Optional[torch.Tensor]:
        """增强的SCALE分数计算，包含均值和方差感知"""
        try:
            if activations is None or activations.numel() == 0:
                return None
            
            # 计算缩放后的logits
            scaled_logits = self._compute_mean_variance_aware_scaled_logits(activations, logits)
            if scaled_logits is None:
                return None
            
            # 返回最大logit值作为分数
            scale_scores = torch.max(scaled_logits, dim=1)[0]
            
            return scale_scores
            
        except Exception as e:
            self.logger.error(f"SCALE计算失败: {e}")
            return None

    def _compute_mean_variance_aware_scaled_logits(self, activations: torch.Tensor, logits: torch.Tensor) -> Optional[torch.Tensor]:
        """计算均值方差感知的缩放logits"""
        if activations is None or activations.numel() == 0:
            return None
        
        # 确保激活值是2D
        if activations.dim() > 2:
            activations = activations.view(activations.size(0), -1)
        
        # 计算均值和方差感知的scale因子
        scale_factors = self._compute_mean_variance_aware_scale_factor(activations)
        if scale_factors is None:
            if self.debug_enabled:
                self.logger.warning("scale_factors为None，使用原始logits")
            return logits
        
        # 缩放激活
        scaled_activations = activations * scale_factors.view(-1, 1)
        
        # 计算分类器输出
        if self.classifier_weight is None:
            if self.debug_enabled:
                self.logger.warning("分类器权重未找到，使用原始logits")
            return logits
        
        # 确保分类器权重在同一个设备上
        classifier_weight = self.classifier_weight.to(scaled_activations.device)
        classifier_bias = None
        if self.classifier_bias is not None:
            classifier_bias = self.classifier_bias.to(scaled_activations.device)
        
        # 验证形状
        batch_size, activation_dim = scaled_activations.shape
        weight_dim = classifier_weight.shape[1]
        
        if activation_dim != weight_dim:
            self.logger.warning(f"维度不匹配! 激活值维度: {activation_dim}, 分类器权重特征维度: {weight_dim}")
            
            # 尝试修复形状不匹配
            if activation_dim < weight_dim:
                padding = torch.zeros(batch_size, weight_dim - activation_dim, 
                                    device=scaled_activations.device, dtype=scaled_activations.dtype)
                scaled_activations = torch.cat([scaled_activations, padding], dim=1)
                self.logger.info(f"已填充激活值维度: {activation_dim} -> {weight_dim}")
            else:
                scaled_activations = scaled_activations[:, :weight_dim]
                self.logger.info(f"已截断激活值维度: {activation_dim} -> {weight_dim}")
        
        # 计算缩放后的logits
        try:
            scaled_logits = torch.matmul(scaled_activations, classifier_weight.t())
            if classifier_bias is not None:
                scaled_logits += classifier_bias
            
            if self.debug_enabled and self._processing_count % 200 == 0:
                self.logger.info(f"矩阵乘法成功: {scaled_activations.shape} x {classifier_weight.t().shape} = {scaled_logits.shape}")
            
            return scaled_logits
            
        except Exception as e:
            self.logger.error(f"矩阵乘法失败: {e}")
            return logits

    def _compute_mean_variance_aware_scale_factor(self, activations: torch.Tensor) -> Optional[torch.Tensor]:
        """计算均值和方差感知的缩放因子"""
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
                    # =============== 1. 计算激活统计特征 ===============
                    activation_mean = torch.mean(activation)
                    activation_var = torch.var(activation)
                    
                    # =============== 2. 计算原始SCALE因子 ===============
                    p_value = torch.quantile(activation, self.percentile)
                    Q = activation.sum()
                    high_activations = activation[activation > p_value]
                    Q_p = high_activations.sum() if len(high_activations) > 0 else torch.tensor(1.0, dtype=activation.dtype, device=device)
                    
                    if Q_p <= 0:
                        base_r = torch.tensor(1.0, dtype=activation.dtype, device=device)
                    else:
                        base_r = Q / Q_p
                    
                    # =============== 3. 计算均值调整因子 ===============
                    mean_adjustment = torch.tensor(1.0, dtype=activation.dtype, device=device)
                    variance_adjustment = torch.tensor(1.0, dtype=activation.dtype, device=device)
                    
                    if self.enable_mean_adjustment and self.reference_mean is not None and self.reference_std is not None:
                        # 计算均值差异
                        ref_mean_tensor = torch.tensor(self.reference_mean, dtype=activation.dtype, device=device)
                        ref_std_tensor = torch.tensor(self.reference_std, dtype=activation.dtype, device=device)
                        
                        mean_diff = (activation_mean - ref_mean_tensor) / (ref_std_tensor + 1e-8)
                        mean_adjustment = self._compute_mean_adjustment_factor(mean_diff, activation)
                        self.performance_stats['mean_adjustment_applied'] += 1
                    
                    # =============== 4. 计算方差调整因子 ===============
                    if self.enable_variance_adjustment and self.reference_variance is not None:
                        # 计算方差差异
                        ref_var_tensor = torch.tensor(self.reference_variance, dtype=activation.dtype, device=device)
                        var_diff = (activation_var - ref_var_tensor) / (ref_var_tensor + 1e-8)
                        variance_adjustment = self._compute_variance_adjustment_factor(var_diff, activation)
                        self.performance_stats['variance_adjustment_applied'] += 1
                    
                    # =============== 5. 计算联合调整因子 ===============
                    joint_adjustment = torch.tensor(1.0, dtype=activation.dtype, device=device)
                    
                    if self.enable_joint_adjustment:
                        joint_adjustment = self._compute_joint_adjustment_factor(
                            activation_mean, activation_var, activation
                        )
                        self.performance_stats['joint_adjustment_applied'] += 1
                    
                    # =============== 6. 计算最终缩放因子 ===============
                    # 组合所有调整因子
                    r = base_r * mean_adjustment * variance_adjustment * joint_adjustment * self.scaling_factor
                    
                    # 确保缩放因子在合理范围内
                    r = torch.clamp(r, 0.1, 10.0)
                    
                    # 调试信息
                    if i == 0 and batch_size > 1 and self.debug_enabled and self._debug_counter < 3:
                        self.logger.info(f"[均值方差感知] 样本{i} - "
                                       f"均值: {activation_mean.item():.6f}, "
                                       f"方差: {activation_var.item():.6f}, "
                                       f"基础r: {base_r.item():.3f}, "
                                       f"均值调整: {mean_adjustment.item():.3f}, "
                                       f"方差调整: {variance_adjustment.item():.3f}, "
                                       f"联合调整: {joint_adjustment.item():.3f}, "
                                       f"最终r: {r.item():.3f}")
                        self._debug_counter += 1
                    
                    scale_factors.append(r)
                    
                except Exception as e:
                    if self.debug_enabled:
                        self.logger.debug(f"样本{i}缩放因子计算失败: {e}")
                    scale_factors.append(torch.tensor(1.0, dtype=activation.dtype, device=device))
            
            return torch.stack(scale_factors)
            
        except Exception as e:
            self.logger.error(f"计算均值方差感知缩放因子失败: {e}")
            return None

    def _compute_mean_adjustment_factor(self, mean_diff: torch.Tensor, activation: torch.Tensor) -> torch.Tensor:
        """计算均值调整因子"""
        # 使用sigmoid函数平滑过渡
        base_adjustment = 1.0 + self.mean_beta * torch.sigmoid(mean_diff * 2)
        
        # 多级均值感知调整
        if mean_diff < -self.mean_sensitivity:  # 均值显著低于参考值
            # 强烈提升
            adjustment = base_adjustment * self.mean_boost
        elif mean_diff > self.mean_sensitivity:  # 均值显著高于参考值
            # 适度降低
            adjustment = base_adjustment * self.mean_reduce
        else:  # 均值在正常范围内
            # 轻微调整
            if mean_diff < 0:
                adjustment = base_adjustment * 1.2  # 略低于参考值，适度提升
            else:
                adjustment = base_adjustment * 0.9  # 略高于参考值，适度降低
        
        return adjustment

    def _compute_variance_adjustment_factor(self, var_diff: torch.Tensor, activation: torch.Tensor) -> torch.Tensor:
        """计算方差调整因子"""
        # 基础调整
        base_adjustment = 1.0 + self.variance_beta * torch.sigmoid(var_diff * 2)
        
        # 多级方差感知调整
        if var_diff < -self.variance_sensitivity:  # 方差显著低于参考值
            # 强烈提升（低方差可能表示激活过于集中）
            adjustment = base_adjustment * self.variance_boost
        elif var_diff > self.variance_sensitivity:  # 方差显著高于参考值
            # 适度降低（高方差可能表示激活过于分散）
            adjustment = base_adjustment * self.variance_reduce
        else:  # 方差在正常范围内
            # 轻微调整
            if var_diff < 0:
                adjustment = base_adjustment * 1.1  # 略低于参考值，适度提升
            else:
                adjustment = base_adjustment * 0.95  # 略高于参考值，适度降低
        
        return adjustment

    def _compute_joint_adjustment_factor(self, mean: torch.Tensor, variance: torch.Tensor, activation: torch.Tensor) -> torch.Tensor:
        """计算均值和方差的联合调整因子"""
        joint_adjustment = torch.tensor(1.0, dtype=mean.dtype, device=mean.device)
        
        # 计算均值和方差的联合异常度
        if self.reference_mean is not None and self.reference_variance is not None:
            ref_mean = torch.tensor(self.reference_mean, dtype=mean.dtype, device=mean.device)
            ref_var = torch.tensor(self.reference_variance, dtype=variance.dtype, device=variance.device)
            
            # 标准化差异
            mean_norm_diff = torch.abs(mean - ref_mean) / (torch.abs(ref_mean) + 1e-8)
            var_norm_diff = torch.abs(variance - ref_var) / (ref_var + 1e-8)
            
            # 计算联合异常分数
            joint_anomaly = (mean_norm_diff + var_norm_diff) / 2.0
            
            # 基于联合异常分数调整
            if joint_anomaly > self.joint_threshold:
                # 高度异常，降低置信度
                joint_adjustment = 0.7
            elif joint_anomaly > 0.3:
                # 中度异常，轻微调整
                joint_adjustment = 0.9
            else:
                # 正常范围
                joint_adjustment = 1.1
            
            # 考虑高阶统计特征
            if self.enable_high_order_stats and self.reference_skewness is not None and self.reference_kurtosis is not None:
                # 计算偏度和峰度
                activation_np = activation.cpu().numpy()
                if len(activation_np) > 3 and len(np.unique(activation_np)) > 1:
                    skew = torch.tensor(stats.skew(activation_np), dtype=mean.dtype, device=mean.device)
                    kurt = torch.tensor(stats.kurtosis(activation_np), dtype=mean.dtype, device=mean.device)
                    
                    ref_skew = torch.tensor(self.reference_skewness, dtype=mean.dtype, device=mean.device)
                    ref_kurt = torch.tensor(self.reference_kurtosis, dtype=mean.dtype, device=mean.device)
                    
                    # 计算高阶统计差异
                    skew_diff = torch.abs(skew - ref_skew) / (torch.abs(ref_skew) + 1e-8)
                    kurt_diff = torch.abs(kurt - ref_kurt) / (torch.abs(ref_kurt) + 1e-8)
                    
                    high_order_diff = (self.skew_weight * skew_diff + self.kurtosis_weight * kurt_diff) / 2.0
                    
                    # 应用高阶统计调整
                    if high_order_diff > 0.5:
                        joint_adjustment = joint_adjustment * 0.8
                        self.performance_stats['high_order_adjustment_applied'] += 1
        
        return joint_adjustment

    def _enhanced_adaptive_fusion(self, scale_score: torch.Tensor, awlc_score: torch.Tensor, 
                                  logits: torch.Tensor, activations: Optional[torch.Tensor]) -> torch.Tensor:
        """增强的自适应融合，结合均值和方差感知"""
        try:
            if scale_score is None:
                return awlc_score
            
            if not self.adaptive_fusion:
                # 固定权重融合
                return self.fusion_weight * scale_score + (1 - self.fusion_weight) * awlc_score
            
            # 获取置信度信息
            max_logits, _ = torch.max(logits, dim=1)
            probs = F.softmax(logits, dim=1)
            max_probs, _ = torch.max(probs, dim=1)
            
            # 计算置信度权重
            confidence_weights = self._compute_confidence_weights(max_probs)
            
            # 计算统计感知权重
            stat_weights = self._compute_mean_variance_aware_weights(activations, logits)
            
            # 动态权重：结合置信度和统计感知
            dynamic_weight = self.fusion_weight * confidence_weights * stat_weights
            dynamic_weight = torch.clamp(dynamic_weight, 0.0, 1.0)
            
            # 应用动态融合
            fused_score = dynamic_weight * scale_score + (1 - dynamic_weight) * awlc_score
            
            self.performance_stats['adaptive_fusion_used'] += 1
            
            if self.debug_enabled and self._processing_count % 200 == 0:
                self.logger.info(f"[融合统计] SCALE均值: {scale_score.mean().item():.4f}, "
                               f"AWLC均值: {awlc_score.mean().item():.4f}, "
                               f"动态权重均值: {dynamic_weight.mean().item():.3f}, "
                               f"最终均值: {fused_score.mean().item():.4f}")
            
            return fused_score
            
        except Exception as e:
            self.logger.error(f"自适应融合失败: {e}")
            # 回退到简单平均
            return (scale_score + awlc_score) / 2

    def _compute_mean_variance_aware_weights(self, activations: Optional[torch.Tensor], logits: torch.Tensor) -> torch.Tensor:
        """基于均值和方差感知计算融合权重"""
        batch_size = logits.shape[0]
        device = logits.device
        
        # 默认权重
        weights = torch.ones(batch_size, device=device) * 0.5
        
        if activations is None or activations.numel() == 0:
            return weights
        
        # 获取置信度
        probs = F.softmax(logits, dim=1)
        max_probs, _ = torch.max(probs, dim=1)
        
        # 计算激活统计
        for i in range(batch_size):
            try:
                activation = activations[i]
                if activation.numel() == 0:
                    continue
                
                activation_mean = torch.mean(activation)
                activation_var = torch.var(activation)
                
                # 计算统计偏差
                mean_dev = 0.0
                var_dev = 0.0
                
                if self.reference_mean is not None and self.reference_variance is not None:
                    ref_mean = torch.tensor(self.reference_mean, dtype=activation_mean.dtype, device=device)
                    ref_var = torch.tensor(self.reference_variance, dtype=activation_var.dtype, device=device)
                    
                    mean_dev = torch.abs(activation_mean - ref_mean) / (torch.abs(ref_mean) + 1e-8)
                    var_dev = torch.abs(activation_var - ref_var) / (ref_var + 1e-8)
                
                # 基于统计偏差调整权重
                stat_dev = (mean_dev + var_dev) / 2.0
                
                if stat_dev > 1.0:  # 统计特征显著异常
                    # 更依赖SCALE（均值方差感知）
                    weights[i] = 0.8
                elif stat_dev > 0.5:  # 统计特征中度异常
                    # 均衡使用
                    weights[i] = 0.5
                else:  # 统计特征正常
                    # 更依赖AWLC
                    weights[i] = 0.3
                
                # 结合置信度
                if max_probs[i] < self.confidence_threshold_low:
                    weights[i] = max(weights[i], 0.7)  # 低置信度，更依赖SCALE
                elif max_probs[i] > self.confidence_threshold_high:
                    weights[i] = min(weights[i], 0.3)  # 高置信度，更依赖AWLC
                    
            except Exception as e:
                if self.debug_enabled:
                    self.logger.debug(f"样本{i}权重计算失败: {e}")
        
        return weights

    def _compute_confidence_weights(self, max_probs: torch.Tensor) -> torch.Tensor:
        """计算置信度权重"""
        # 低置信度样本：更依赖SCALE
        # 高置信度样本：更依赖AWLC
        low_conf = max_probs < self.confidence_threshold_low
        high_conf = max_probs > self.confidence_threshold_high
        
        weights = torch.ones_like(max_probs) * 0.5
        weights[low_conf] = 0.7  # 低置信度，更依赖SCALE
        weights[high_conf] = 0.3  # 高置信度，更依赖AWLC
        
        return weights

    def _apply_near_ood_optimization(self, scores: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
        """应用近OOD优化"""
        try:
            max_probs, _ = torch.max(F.softmax(logits, dim=1), dim=1)
            
            # 检测近OOD样本
            near_ood_mask = max_probs < self.near_ood_threshold
            
            if torch.any(near_ood_mask):
                # 对近OOD样本应用增强
                scores[near_ood_mask] = scores[near_ood_mask] * self.near_ood_boost_factor
                self.performance_stats['near_ood_detected'] += torch.sum(near_ood_mask).item()
                
                if self.debug_enabled and self._processing_count % 200 == 0:
                    self.logger.info(f"[近OOD优化] 检测到{torch.sum(near_ood_mask).item()}个近OOD样本，应用增强因子{self.near_ood_boost_factor}")
            
            return scores
            
        except Exception as e:
            self.logger.error(f"近OOD优化失败: {e}")
            return scores

    def _safe_fallback(self, net: nn.Module, data: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """安全回退机制"""
        try:
            batch_size = data.shape[0]
            device = data.device
            
            with torch.no_grad():
                logits = net(data)
                pred = torch.max(logits, dim=1)[1]
                probs = F.softmax(logits, dim=1)
                scores = probs.max(dim=1)[0]
            
            self.logger.warning(f"使用安全回退，返回最大概率作为OOD分数")
            return pred, scores
            
        except Exception as e:
            self.logger.error(f"安全回退也失败: {e}")
            batch_size = data.shape[0]
            device = data.device
            return (torch.zeros(batch_size, dtype=torch.long, device=device),
                    torch.ones(batch_size, device=device) * 0.5)

    def cleanup(self):
        """清理资源"""
        for handle in self.hook_handles:
            handle.remove()
        self.hook_handles.clear()
        self.penultimate_activations.clear()
        self.logger.info("✓ 后处理器清理完成")

    def _log_performance_stats(self):
        """记录性能统计"""
        if not self.debug_enabled:
            return
        
        self.logger.info(f"[性能统计] 处理数量: {self._processing_count}")
        self.logger.info(f"          均值调整应用: {self.performance_stats['mean_adjustment_applied']}")
        self.logger.info(f"          方差调整应用: {self.performance_stats['variance_adjustment_applied']}")
        self.logger.info(f"          联合调整应用: {self.performance_stats['joint_adjustment_applied']}")
        self.logger.info(f"          高阶统计调整: {self.performance_stats['high_order_adjustment_applied']}")
        self.logger.info(f"          近OOD检测: {self.performance_stats['near_ood_detected']}")
        self.logger.info(f"          自适应融合: {self.performance_stats['adaptive_fusion_used']}")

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
                'mean_reduce': self.mean_reduce,
                'mean_sensitivity': self.mean_sensitivity,
                'enable_mean_adjustment': self.enable_mean_adjustment,
                'reference_mean': float(self.reference_mean) if self.reference_mean is not None else None,
                'reference_std': float(self.reference_std) if self.reference_std is not None else None
            },
            'variance_aware_parameters': {
                'variance_beta': self.variance_beta,
                'variance_boost': self.variance_boost,
                'variance_reduce': self.variance_reduce,
                'variance_sensitivity': self.variance_sensitivity,
                'enable_variance_adjustment': self.enable_variance_adjustment,
                'reference_variance': float(self.reference_variance) if self.reference_variance is not None else None
            },
            'joint_parameters': {
                'mean_variance_fusion_weight': self.mean_variance_fusion_weight,
                'enable_joint_adjustment': self.enable_joint_adjustment,
                'joint_threshold': self.joint_threshold
            },
            'high_order_parameters': {
                'skew_weight': self.skew_weight,
                'kurtosis_weight': self.kurtosis_weight,
                'enable_high_order_stats': self.enable_high_order_stats,
                'reference_skewness': float(self.reference_skewness) if self.reference_skewness is not None else None,
                'reference_kurtosis': float(self.reference_kurtosis) if self.reference_kurtosis is not None else None
            },
            'advanced_parameters': {
                'adaptive_fusion': self.adaptive_fusion,
                'enable_near_ood_boost': self.enable_near_ood_boost
            }
        }

    def print_config_summary(self):
        """打印配置摘要"""
        summary = self.get_config_summary()
        
        self.logger.info("=== 均值方差感知AWLC配置摘要 ===")
        for category, params in summary.items():
            self.logger.info(f"\n{category.upper()}:")
            for key, value in params.items():
                self.logger.info(f"  - {key}: {value}")

# 创建后处理器的工厂函数
def create_mean_variance_aware_awlc_postprocessor(config):
    """创建增强的均值方差感知AWLC后处理器"""
    return EnhancedAWLCPostprocessor(config)