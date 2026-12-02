from typing import Any, Dict, List, Optional, Tuple
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
from tqdm import tqdm

from .base_postprocessor import BasePostprocessor


class AFDSPostprocessor(BasePostprocessor):
    """AFDS (Activation Fluctuation-Driven Scaling) postprocessor.

    Production formulation (identical to the MedMNIST implementation):
      r     = (Q/Qp) * sqrt(m_mean * m_var) * s
      m_mean= 1 + b_m * sigmoid(2 * (a_bar - mu_ref)/sigma_ref)   (+/- boost)
      m_var = 1 + b_v * sigmoid(2 * (Var(a) - Var_ref)/Var_ref_std)
      z'    = W (r * a) + b
      S_scale = max(z')
      lam   = sigmoid(beta_w * (z_(1) - tau))            # sample-dependent scorer weight (lambda in the paper)
      G     = z_(1) - mean(z_(2..N))                      # top-N logit gap
      S_AWLS= lam * z_(1) + (1 - lam) * G
      omega = sigmoid(10 * |S_scale - S_AWLS| / R) * omega_max
      R     = range(S_scale) fixed on the ID validation split
      S_AFDS= omega * S_scale + (1 - omega) * S_AWLS      (high = ID)
    """

    def __init__(self, config: Any):
        super().__init__(config)
        pp = getattr(config, 'postprocessor', None)
        if pp is None or not hasattr(pp, 'percentile'):
            from types import SimpleNamespace
            if pp is None:
                pp = SimpleNamespace()
                if hasattr(config, 'postprocessor'):
                    pp = config.postprocessor
            config.postprocessor = pp

        def g(name, default):
            v = getattr(pp, name, default)
            return default if v is None else v

        self.percentile = g('percentile', 0.85)
        self.scaling_factor = g('scaling_factor', 0.3)
        self.logitgap_top_n = int(g('logitgap_top_n', 5))
        self.weight_threshold = float(g('weight_threshold', 17.0))
        self.weight_beta = float(g('weight_beta', 2.0))
        self.fusion_weight = float(g('fusion_weight', 0.85))
        self.adaptive_fusion = bool(g('adaptive_fusion', True))
        self.mean_beta = float(g('mean_beta', 0.5))
        self.mean_boost = float(g('mean_boost', 1.5))
        self.variance_beta = float(g('variance_beta', 0.1))
        self.variance_boost = float(g('variance_boost', 1.4))
        self.enable_mean_adjustment = bool(g('enable_mean_adjustment', True))
        self.enable_variance_adjustment = bool(g('enable_variance_adjustment', True))

        self.APS_mode = False
        self.hyperparam_search_done = True
        self.setup_flag = True

        self.net = None
        self.penultimate_activations = {}
        self.hook_handles = []
        self.classifier_weight = None
        self.classifier_bias = None
        self.reference_mean = None
        self.reference_std = None
        self.reference_variance = None
        self.reference_variance_std = None
        self.fusion_score_range = None

    # ---------------- setup ----------------
    def setup(self, net: nn.Module, id_loader_dict: Dict, ood_loader_dict: Dict):
        self.net = net
        self._register_activation_hooks()
        self._extract_classifier_parameters()
        if 'val' not in id_loader_dict or not isinstance(id_loader_dict['val'], DataLoader):
            raise RuntimeError('AFDS requires the ID validation loader for reference statistics')
        self._collect_reference_statistics(id_loader_dict['val'])
        self._collect_fusion_score_range(id_loader_dict['val'])
        # do NOT keep a net reference: hooks live on the modules themselves,
        # and a net reference would make this object unpicklable
        self.net = None

    def __getstate__(self):
        state = self.__dict__.copy()
        state['net'] = None
        state.pop('hook_handles', None)
        state.pop('penultimate_activations', None)
        state.pop('logger', None)
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self.penultimate_activations = {}
        self.hook_handles = []

    def _register_activation_hooks(self):
        for h in self.hook_handles:
            h.remove()
        self.hook_handles = []
        self.penultimate_activations = {}

        def hook(module, inp, out):
            self.penultimate_activations['penultimate'] = out.detach()

        modules = list(self.net.named_modules())
        last_linear_name, last_linear = None, None
        for name, m in modules:
            if isinstance(m, nn.Linear):
                last_linear_name, last_linear = name, m
        if last_linear is None:
            raise RuntimeError('No Linear layer found for AFDS hook')
        # register on the module right before the last Linear
        names = [n for n, _ in modules]
        idx = names.index(last_linear_name)
        pen_name = names[idx - 1]
        pen_module = dict(modules)[pen_name]
        pen_module.register_forward_hook(hook)

    def _extract_classifier_parameters(self):
        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                pass
        # find the LAST Linear = classifier
        last_linear = None
        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                last_linear = m
        if last_linear is None:
            raise RuntimeError('No classifier Linear layer found')
        self.classifier_weight = last_linear.weight.detach()
        self.classifier_bias = last_linear.bias.detach() if last_linear.bias is not None else None

    @torch.no_grad()
    def _collect_reference_statistics(self, id_loader: DataLoader):
        means, variances = [], []
        for batch in id_loader:
            data = batch['data'].cuda()
            self.net(data)
            a = self.penultimate_activations['penultimate']
            if a.dim() > 2:
                a = a.view(a.size(0), -1)
            means.append(a.mean(dim=1).cpu())
            variances.append(a.var(dim=1, unbiased=True).cpu())
        means = torch.cat(means)
        variances = torch.cat(variances)
        self.reference_mean = float(means.mean())
        self.reference_std = float(means.std(unbiased=False))
        self.reference_variance = float(variances.mean())
        self.reference_variance_std = float(variances.std(unbiased=False))

    @torch.no_grad()
    def _collect_fusion_score_range(self, id_loader: DataLoader):
        scores = []
        for batch in id_loader:
            data = batch['data'].cuda()
            self.net(data)
            activations = self.penultimate_activations['penultimate']
            scaled_logits = self._compute_scaled_logits(activations)
            scores.append(scaled_logits.max(dim=1).values.detach().cpu())
        all_scores = torch.cat(scores)
        self.fusion_score_range = float(all_scores.max() - all_scores.min())

    # ---------------- scoring ----------------
    def _make_hook(self):
        def hook(module, inp, out):
            self.penultimate_activations['penultimate'] = out.detach()
        return hook

    def _compute_scale_factor(self, activations: torch.Tensor) -> torch.Tensor:
        """Vectorized AFDS scaling factor.

        Mathematically identical to the original per-sample loop (revision
        2026-12-02): the mean/variance deviations, sigmoid modulation and the
        large-deviation boosts are now evaluated for the whole batch at once,
        which removes one Python loop and one host synchronization per sample.
        """
        if activations.dim() > 2:
            activations = activations.view(activations.size(0), -1)
        a = activations
        device = a.device
        ref_mean = torch.tensor(self.reference_mean, device=device)
        ref_std = torch.tensor(self.reference_std, device=device)
        ref_var = torch.tensor(self.reference_variance, device=device)
        ref_var_std = torch.tensor(self.reference_variance_std, device=device)

        am = a.mean(dim=1)
        av = a.var(dim=1, unbiased=True)
        p_value = torch.quantile(a, self.percentile, dim=1)
        Q = a.sum(dim=1)
        Q_p = (a * (a > p_value[:, None])).sum(dim=1)
        base_r = torch.where(Q_p > 0, Q / torch.clamp(Q_p, min=1e-12),
                             torch.ones_like(Q))

        ones = torch.ones_like(base_r)
        if self.enable_mean_adjustment:
            md = (am - ref_mean) / (ref_std + 1e-8)
            mean_adjustment = 1.0 + self.mean_beta * torch.sigmoid(md * 2)
            mean_adjustment = torch.where(md > 1.0, mean_adjustment * 0.8,
                                          mean_adjustment)
            mean_adjustment = torch.where(md < -1.0,
                                          mean_adjustment * self.mean_boost,
                                          mean_adjustment)
        else:
            mean_adjustment = ones

        if self.enable_variance_adjustment:
            vd = (av - ref_var) / (ref_var_std + 1e-8)
            variance_adjustment = (1.0 + self.variance_beta *
                                   torch.sigmoid(vd * 2))
            variance_adjustment = torch.where(
                vd > 1.0, variance_adjustment * 0.8, variance_adjustment)
            variance_adjustment = torch.where(
                vd < -1.0, variance_adjustment * self.variance_boost,
                variance_adjustment)
        else:
            variance_adjustment = ones

        r = base_r * torch.sqrt(mean_adjustment * variance_adjustment) \
            * self.scaling_factor
        # Matches the original guard that returned 1.0 for a degenerate sample.
        return torch.where(torch.isfinite(r), r, torch.ones_like(r))

    def _compute_scaled_logits(self, activations: torch.Tensor) -> torch.Tensor:
        if activations.dim() > 2:
            activations = activations.view(activations.size(0), -1)
        scale_factors = self._compute_scale_factor(activations)
        scaled = activations * scale_factors.view(-1, 1)
        z = torch.matmul(scaled.to(self.classifier_weight.dtype),
                         self.classifier_weight.t())
        if self.classifier_bias is not None:
            z = z + self.classifier_bias
        return z

    def _compute_awlc_score(self, logits: torch.Tensor) -> torch.Tensor:
        sorted_logits, _ = torch.sort(logits, dim=1, descending=True)
        n = min(self.logitgap_top_n, logits.size(1))
        max_logit = sorted_logits[:, 0]
        if n == 1:
            gap = max_logit
        else:
            gap = max_logit - sorted_logits[:, 1:n].mean(dim=1)
        alpha = torch.sigmoid(self.weight_beta * (max_logit - self.weight_threshold))
        return alpha * max_logit + (1 - alpha) * gap

    def _adaptive_fusion(self, scale_score, awlc_score):
        if not self.adaptive_fusion:
            return self.fusion_weight * scale_score + (1 - self.fusion_weight) * awlc_score
        if self.fusion_score_range is None:
            raise RuntimeError('ID-validation fusion range has not been initialized')
        score_diff = torch.abs(scale_score - awlc_score)
        normalized = score_diff / (self.fusion_score_range + 1e-8)
        w = torch.sigmoid(normalized * 10) * self.fusion_weight
        return w * scale_score + (1 - w) * awlc_score

    @torch.no_grad()
    def postprocess(self, net: nn.Module, data: torch.Tensor):
        logits = net(data)
        activations = self.penultimate_activations.get('penultimate')
        if activations is None:
            self._register_activation_hooks()
            logits = net(data)
            activations = self.penultimate_activations.get('penultimate')
            if activations is None:
                raise RuntimeError('penultimate activation unavailable')
        scaled_logits = self._compute_scaled_logits(activations)
        scale_score = scaled_logits.max(dim=1).values
        awlc_score = self._compute_awlc_score(logits)
        fused = self._adaptive_fusion(scale_score, awlc_score)
        _, pred = torch.max(logits, dim=1)
        return pred, fused
