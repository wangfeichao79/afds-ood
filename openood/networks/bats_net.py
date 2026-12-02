import torch.nn as nn
import torch
from torchvision import models

class FeatureExtractor(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )


class BatsNet(nn.Module):
    def __init__(self, feature_extractor, config):  # 新增 config 参数:ml-citation{ref="5" data="citationList"}
        super().__init__()
        self.feature_extractor = feature_extractor
        self.config = config  # 存储配置对象
        self.args = config.postprocessor.postprocessor_args
        self.lam = self.args.get('lam', 3.0)
        # 根据 config 定义网络结构
        self.classifier = nn.Linear(config.input_dim, config.num_classes, device="cuda:0")


    def extract_bn_params(model_path):
        # 创建匹配检查点结构的模型（3类输出）
        model = models.resnet50(num_classes=3)  # 关键修改

        checkpoint = torch.load(model_path)
        # 允许部分加载（忽略不匹配层）
        model.load_state_dict(checkpoint, strict=False)
        #print(model)
        bn_params = {}
        # 加载预训练模型

        # 遍历所有参数
        for name, param in model.named_parameters():
            # 筛选BN层参数（包含权重gamma和偏置beta）
            if 'bn' in name and ('weight' in name or 'bias' in name):
                bn_params[name] = param.data.clone()

        # 获取BN层的running stats
        for name, buffer in model.named_buffers():
            if 'bn' in name and ('running_mean' in name or 'running_var' in name):
                bn_params[name] = buffer.clone()

        return bn_params



    def forward(self, x):

        model_path = "/results/midog/midog_classifier0222.pth"
        bn_params = BatsNet.extract_bn_params(model_path)
        layer_name = "layer4.2.bn3"
        running_mean = bn_params[f"{layer_name}.running_mean"]  # 均值
        running_var = bn_params[f"{layer_name}.running_var"]  # 方差


        feature_mean =  running_mean
        feature_std = running_var
        feature_mean = feature_mean.to(torch.device('cuda'))
        feature_std = feature_std.to(torch.device('cuda'))

        x = self.feature_extractor(x)
        x = torch.clamp(x, min=feature_mean - feature_std * self.lam, max=feature_mean + feature_std * self.lam)
        return self.classifier(x)


    def forward_threshold(self, x, threshold):
        _, feature = self.backbone(x, return_feature=True)
        feature = feature.clip(max=threshold)
        feature = feature.view(feature.size(0), -1)
        logits_cls = self.backbone.get_fc_layer()(feature)
        return logits_cls

    def get_fc(self):
        fc = self.backbone.fc
        return fc.weight.cuda().detach().numpy(), fc.bias.cuda().detach().numpy()
