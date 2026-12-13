import torch
import torch.nn as nn
import torch.nn.functional as F


# ===== Spectrogram 图像特征提取模块 =====
# ====== 封装每层卷积块 ======
class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super(ConvBlock, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(0.01),
            # nn.MaxPool2d(kernel_size=2, stride=2)
        )

    def forward(self, x):
        return self.conv(x)


# ====== Spectrogram CNN with 9 Residual Connections ======
class SpectroCNN(nn.Module):
    def __init__(self, in_channels=1):
        super(SpectroCNN, self).__init__()

        channels = [
            8, 8, 8, 8, 16, 8,
            16, 32, 16, 16, 32, 16, 32,
            32, 32, 32, 32, 16, 32, 16,
            32, 16
        ]
        self.layers = nn.ModuleList()
        current_in = in_channels
        for out_c in channels:
            self.layers.append(ConvBlock(current_in, out_c))
            current_in = out_c

        self.flatten = nn.Flatten()
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        # 定义9个跳跃连接对（以索引为准）
        # self.residual_pairs = {
        #     3: 5,     # CNN-IV → CNN-VI
        #     6: 8,     # CNN-VIII → CNN-IX (论文图片有错误)
        #     9: 11,    # CNN-X → CNN-XII
        #     13: 15,   # CNN-XIV → CNN-XVI
        #     16: 18,   # CNN-XVII → CNN-XIX
        #     19: 21,   # CNN-XX → CNN-XXII
        #     22: 24,   # CNN-XXIII → CNN-XXV
        #     26: 28,   # CNN-XXVII → CNN-XXIX
        #     29: 31    # CNN-XXX → CNN-XXXII
        # }

        self.residual_pairs = {
            3: 5,  # CNN-IV → CNN-VI
            6: 8,  # CNN-VIII → CNN-IX (论文图片有错误)
            9: 11,  # CNN-X → CNN-XII
            13: 15,  # CNN-XIV → CNN-XVI
            16: 18,  # CNN-XVII → CNN-XIX
            19: 21,  # CNN-XX → CNN-XXII
        }

    def forward(self, x):
        features = {}
        for idx, layer in enumerate(self.layers):
            x = layer(x)
            if idx in self.residual_pairs:
                features[idx] = x
            if idx in self.residual_pairs.values():
                src_idx = [k for k, v in self.residual_pairs.items() if v == idx][0]
                x = x + features[src_idx]
            if idx in [1,2,12]:
                x =self.maxpool(x)
        x = self.flatten(x)
        return x


# ====== DAIC-WOZ 版 Spectro_CNN（8 FC 层 + 1 Dropout） ======
class Spectro_CNN_DAIC(nn.Module):
    def __init__(self, input_dim, dropout_rate=0.3):
        super(Spectro_CNN_DAIC, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 1024),
            nn.ReLU(),
            nn.Linear(1024, 1024),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 2)  # Binary output
        )

    def forward(self, x):
        return self.net(x)


# ====== MODMA 版 Spectro_CNN（12 FC 层 + 3 Dropout + 4 Thick Layers） ======
class Spectro_CNN_MODMA(nn.Module):
    def __init__(self, input_dim, dropout_main=0.3, dropout_extra=0.2):
        super(Spectro_CNN_MODMA, self).__init__()
        self.net = nn.Sequential(
            # === Thick Layer 1 ===
            nn.Linear(input_dim, 4096),
            nn.ReLU(),
            # === Thick Layer 2 ===
            nn.Linear(4096, 2048),
            nn.ReLU(),
            nn.Dropout(dropout_main),

            # === Thick Layer 3 ===
            nn.Linear(2048, 1024),
            nn.ReLU(),
            # === Thick Layer 4 ===
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Dropout(dropout_main),

            # === Regular Layers ===
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(dropout_extra),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 2)
        )

    def forward(self, x):
        return self.net(x)


# ===== 融合模型：SpectroCNN + MFCC → Spectro_CNN_DAIC =====
# 8 个全连接层
# 1 个 Dropout
class Spectro_CNN_Fusion(nn.Module):
    def __init__(self, mfcc_dim, spectro_feat_dim):
        super(Spectro_CNN_Fusion, self).__init__()
        self.Spectro_CNN = Spectro_CNN_DAIC(mfcc_dim + spectro_feat_dim)

    def forward(self, mfcc_feat, spectro_feat):
        x = torch.cat((mfcc_feat, spectro_feat), dim=1)
        return self.Spectro_CNN(x)

