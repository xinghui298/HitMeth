#!/usr/bin/env python3
"""
CpG甲基化预测模型 - 简化架构
改动：GlobalAvgPool → AttentionPooling
单输入版本：输入 (B, L, input_dim)，输出 sigmoid 概率
当前特征维度: 15 特征 + 1 偏移 = 16
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class TCNBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=3, dilation=1, dropout=0.1):
        super().__init__()
        padding = dilation * (kernel_size - 1) // 2
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size,
                              padding=padding, dilation=dilation)
        self.bn = nn.BatchNorm1d(out_ch)
        self.gelu = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.res = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x):
        out = self.conv(x)
        out = self.bn(out)
        out = self.gelu(out)
        out = self.drop(out)
        return out + self.res(x)


class DenseBlock(nn.Module):
    def __init__(self, in_channels, growth_rate, num_layers, dropout=0.1):
        super().__init__()
        self.layers = nn.ModuleList()
        for i in range(num_layers):
            self.layers.append(
                nn.Sequential(
                    nn.BatchNorm1d(in_channels + i * growth_rate),
                    nn.Conv1d(in_channels + i * growth_rate, growth_rate,
                              kernel_size=3, padding=1),
                    nn.GELU(),
                    nn.Dropout(dropout)
                )
            )
        self.out_channels = in_channels + num_layers * growth_rate

    def forward(self, x):
        for layer in self.layers:
            out = layer(x)
            x = torch.cat([x, out], dim=1)
        return x


class ChannelAttention(nn.Module):
    def __init__(self, channels, reduction=4):
        super().__init__()
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(channels, channels // reduction),
            nn.GELU(),
            nn.Linear(channels // reduction, channels),
            nn.Sigmoid()
        )

    def forward(self, x):
        scale = self.fc(x).unsqueeze(-1)
        return x * scale


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, dim, num_heads=4, dropout=0.1):
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3)
        self.attn_drop = nn.Dropout(dropout)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(dropout)

    def forward(self, x):
        B, L, C = x.shape
        qkv = self.qkv(x).reshape(B, L, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        out = (attn @ v).transpose(1, 2).reshape(B, L, C)
        out = self.proj(out)
        out = self.proj_drop(out)
        return out


class AttentionPooling(nn.Module):
    """
    注意力池化：对序列维度做加权平均
    输入: (B, C, L)
    输出: (B, C)
    """
    def __init__(self, dim, hidden=None):
        super().__init__()
        if hidden is None:
            hidden = max(dim // 2, 16)
        self.score = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1)
        )

    def forward(self, x):
        # x: (B, C, L)
        x_t = x.transpose(1, 2)                # (B, L, C)
        w = self.score(x_t)                    # (B, L, 1)
        w = torch.softmax(w, dim=1)            # (B, L, 1)
        pooled = (x_t * w).sum(dim=1)          # (B, C)
        return pooled


class CpGMethylationModel_Simplified(nn.Module):
    """
    简化架构：
    输入投影 → 3层TCN → 密集块 → 通道注意力 → 自注意力 → 注意力池化 → 分类头
    """
    def __init__(self, config=None):
        default_config = {
            'input_dim': 16,
            'seq_len': 11,
            'hidden_dim': 64,
            'tcn_dilations': [1, 2, 4],
            'tcn_kernel': 3,
            'dense_growth': 12,
            'dense_layers': 3,
            'attention_heads': 4,
            'fc_dims': [32, 16],
            'dropout': 0.1,
        }
        if config is None:
            config = {}
        self.config = {**default_config, **config}
        super().__init__()

        # 1. 输入投影
        self.proj = nn.Sequential(
            nn.Linear(self.config['input_dim'], self.config['hidden_dim']),
            nn.LayerNorm(self.config['hidden_dim']),
            nn.GELU(),
            nn.Dropout(self.config['dropout'])
        )

        # 2. 三层 TCN
        self.tcn_layers = nn.ModuleList()
        for dilation in self.config['tcn_dilations']:
            self.tcn_layers.append(
                TCNBlock(
                    self.config['hidden_dim'],
                    self.config['hidden_dim'],
                    kernel_size=self.config['tcn_kernel'],
                    dilation=dilation,
                    dropout=self.config['dropout']
                )
            )

        # 3. 密集连接块
        self.dense = DenseBlock(
            in_channels=self.config['hidden_dim'],
            growth_rate=self.config['dense_growth'],
            num_layers=self.config['dense_layers'],
            dropout=self.config['dropout']
        )
        dense_out = self.dense.out_channels

        # 4. 通道注意力
        self.channel_attn = ChannelAttention(dense_out, reduction=4)

        # 5. 自注意力
        self.attn = MultiHeadSelfAttention(
            dim=dense_out,
            num_heads=self.config['attention_heads'],
            dropout=self.config['dropout']
        )

        # 6. 注意力池化（替换 GlobalAvgPool）
        self.attn_pool = AttentionPooling(dense_out)

        # 7. 分类头（输入维度不变，仍为 dense_out）
        fc_in = dense_out
        fc_layers = []
        for dim in self.config['fc_dims']:
            fc_layers.append(nn.Linear(fc_in, dim))
            fc_layers.append(nn.GELU())
            fc_layers.append(nn.Dropout(self.config['dropout']))
            fc_in = dim
        fc_layers.append(nn.Linear(fc_in, 1))
        self.classifier = nn.Sequential(*fc_layers)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Conv1d)):
                nn.init.kaiming_normal_(m.weight, mode='fan_out')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.BatchNorm1d, nn.LayerNorm)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        # x: (B, L, input_dim)
        x = self.proj(x)                     # (B, L, H)
        x = x.transpose(1, 2)                # (B, H, L)

        for tcn in self.tcn_layers:
            x = tcn(x)

        x = self.dense(x)                    # (B, dense_out, L)
        x = self.channel_attn(x)

        x = x.transpose(1, 2)                # (B, L, dense_out)
        x = x + self.attn(x)

        x = x.transpose(1, 2)                # (B, dense_out, L)
        x = self.attn_pool(x)                # (B, dense_out) ← 注意力池化
        return self.classifier(x).squeeze(-1)


def create_model(config=None):
    return CpGMethylationModel_Simplified(config)