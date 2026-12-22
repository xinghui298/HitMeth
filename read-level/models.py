import torch
import torch.nn as nn
import torch.nn.functional as F
import math

# ============ TCN块（带门控） ============
class TCNBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, dilation=1, dropout=0.1):
        super(TCNBlock, self).__init__()
        self.conv1 = nn.Conv1d(
            in_channels, out_channels, kernel_size,
            padding=dilation * (kernel_size - 1) // 2, dilation=dilation
        )
        self.norm1 = nn.BatchNorm1d(out_channels)
        self.conv2 = nn.Conv1d(
            out_channels, out_channels, kernel_size,
            padding=dilation * (kernel_size - 1) // 2, dilation=dilation
        )
        self.norm2 = nn.BatchNorm1d(out_channels)
        self.gate_conv = nn.Conv1d(in_channels, out_channels, 1)
        self.gate_norm = nn.BatchNorm1d(out_channels)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.residual = nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()

    def forward(self, x):
        # x: [B, L, C] -> 转换为 [B, C, L]
        residual = self.residual(x.transpose(1, 2)).transpose(1, 2)
        x = x.transpose(1, 2)

        out = self.conv1(x)
        out = self.norm1(out)
        out = self.activation(out)
        out = self.dropout(out)

        out = self.conv2(out)
        out = self.norm2(out)

        gate = torch.sigmoid(self.gate_conv(x))
        gate = self.gate_norm(gate)
        out = out * gate

        out = out.transpose(1, 2)  # 回到 [B, L, C]
        return out + residual


class TCNStack(nn.Module):
    def __init__(self, dim, num_layers=4, kernel_size=5, dropout=0.1):
        super(TCNStack, self).__init__()
        self.layers = nn.ModuleList()
        for i in range(num_layers):
            dilation = 2 ** i
            self.layers.append(
                TCNBlock(dim, dim, kernel_size=kernel_size, dilation=dilation, dropout=dropout)
            )
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return self.norm(x)


# ============ Transformer编码器层 ============
class TransformerBlock(nn.Module):
    def __init__(self, dim, num_heads, hidden, dropout):
        super(TransformerBlock, self).__init__()
        self.attention = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.att_norm = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
            nn.Dropout(dropout)
        )
        self.ffn_norm = nn.LayerNorm(dim)

    def forward(self, x):
        attn_out, _ = self.attention(x, x, x)
        x = self.att_norm(x + attn_out)
        ffn_out = self.ffn(x)
        x = self.ffn_norm(x + ffn_out)
        return x


# ============ 共享编码器 ============
class SharedEncoder(nn.Module):
    def __init__(self, dim, tcn_layers, atten_depth, atten_heads, hidden, dropout):
        super(SharedEncoder, self).__init__()
        self.tcn = TCNStack(dim, num_layers=tcn_layers, kernel_size=5, dropout=dropout)
        self.transformer_layers = nn.ModuleList([
            TransformerBlock(dim, atten_heads, hidden, dropout) for _ in range(atten_depth)
        ])
        self.out_norm = nn.LayerNorm(dim)

    def forward(self, x):
        x = self.tcn(x)
        for layer in self.transformer_layers:
            x = layer(x)
        return self.out_norm(x)


# ============ 单向交叉注意力 ============
class CrossAttention(nn.Module):
    def __init__(self, dim, num_heads, dropout=0.1):
        super(CrossAttention, self).__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        assert self.head_dim * num_heads == dim, "dim must be divisible by num_heads"

        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(dim)

    def forward(self, q_seq, kv_seq):
        B, L, D = q_seq.shape
        q = self.q_proj(q_seq).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(kv_seq).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(kv_seq).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)

        attn_scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attn_probs = F.softmax(attn_scores, dim=-1)
        attn_probs = self.dropout(attn_probs)

        attended = torch.matmul(attn_probs, v)
        attended = attended.transpose(1, 2).contiguous().view(B, L, D)
        attended = self.out_proj(attended)

        enhanced = self.norm(q_seq + self.dropout(attended))
        return enhanced


# ============ 可学习查询注意力池化 ============
class AttentionPooling(nn.Module):
    def __init__(self, dim, num_heads, num_queries=4, dropout=0.1):
        super(AttentionPooling, self).__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.num_queries = num_queries
        assert dim % num_heads == 0

        self.query = nn.Parameter(torch.randn(1, num_queries, dim))
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim)
        )

    def forward(self, seq):
        B, L, D = seq.shape
        q = self.query.expand(B, -1, -1)
        q = q.view(B, self.num_queries, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(seq).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(seq).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)

        attn_scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attn_probs = F.softmax(attn_scores, dim=-1)
        attn_probs = self.dropout(attn_probs)

        pooled = torch.matmul(attn_probs, v)
        pooled = pooled.transpose(1, 2).contiguous().view(B, self.num_queries, D)
        pooled = self.out_proj(pooled)

        pooled = pooled.mean(dim=1)  # [B, dim]
        pooled = self.norm(pooled + self.dropout(self.mlp(pooled)))
        return pooled


# ============ 主模型 HitMeth（支持新增特征，并添加输入 LayerNorm） ============
class HitMeth(nn.Module):
    def __init__(self,
                 vocab_size=5,
                 seq_len=21,               # 保留，未使用
                 dim=128,
                 atten_heads=8,
                 tcn_layers=4,
                 atten_depth=4,            # Transformer 层数
                 hidden=512,
                 dropout=0.3,
                 share_encoder=True,
                 num_queries=4):
        super(HitMeth, self).__init__()
        self.share_encoder = share_encoder

        # 序列嵌入
        self.seq_emb = nn.Embedding(vocab_size, 4)
        nn.init.normal_(self.seq_emb.weight, std=0.02)

        # 输入归一化（新增）
        self.input_norm = nn.LayerNorm(10)  # 4(seq) + 6(signal)

        # 输入投影：序列嵌入(4) + 6个信号通道(IPD, PW, IPD_diff, PW_diff, cross_IPD, cross_PW)
        self.input_proj = nn.Linear(10, dim)

        # 编码器
        encoder_kwargs = {
            'dim': dim,
            'tcn_layers': tcn_layers,
            'atten_depth': atten_depth,
            'atten_heads': atten_heads,
            'hidden': hidden,
            'dropout': dropout
        }
        if share_encoder:
            self.encoder = SharedEncoder(**encoder_kwargs)
        else:
            self.f_encoder = SharedEncoder(**encoder_kwargs)
            self.r_encoder = SharedEncoder(**encoder_kwargs)

        # 双向交叉注意力（各一层）
        self.cross_attn_f = CrossAttention(dim, atten_heads, dropout)
        self.cross_attn_r = CrossAttention(dim, atten_heads, dropout)

        # 注意力池化
        self.attn_pool = AttentionPooling(dim, atten_heads, num_queries, dropout)

        # 门控与残差权重
        self.gate_linear = nn.Sequential(
            nn.Linear(dim * 4, dim),
            nn.Sigmoid()
        )

        self.residual_weight_linear = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.Sigmoid()
        )

        # 分类头
        self.classifier = nn.Sequential(
            nn.Linear(dim, hidden // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, 2)
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self,
                f_seq, f_pass, f_ipd, f_pw, f_ipd_diff, f_pw_diff, cross_ipd_f, cross_pw_f,
                r_seq, r_pass, r_ipd, r_pw, r_ipd_diff, r_pw_diff, cross_ipd_r, cross_pw_r,
                label=None, valid=False):
        """
        新增参数：
            f_ipd_diff, f_pw_diff, cross_ipd_f, cross_pw_f : 正向差分和链间差异（标准化后）
            r_ipd_diff, r_pw_diff, cross_ipd_r, cross_pw_r : 反向差分和链间差异（标准化后）
        其余同前。
        """
        f_ipd = f_ipd.float()
        f_pw = f_pw.float()
        f_ipd_diff = f_ipd_diff.float()
        f_pw_diff = f_pw_diff.float()
        cross_ipd_f = cross_ipd_f.float()
        cross_pw_f = cross_pw_f.float()

        r_ipd = r_ipd.float()
        r_pw = r_pw.float()
        r_ipd_diff = r_ipd_diff.float()
        r_pw_diff = r_pw_diff.float()
        cross_ipd_r = cross_ipd_r.float()
        cross_pw_r = cross_pw_r.float()

        # 构建输入特征：序列嵌入 + 6个信号通道
        f_seq_emb = self.seq_emb(f_seq)                     # [B, L, 4]
        f_signal = torch.stack([f_ipd, f_pw, f_ipd_diff, f_pw_diff, cross_ipd_f, cross_pw_f], dim=-1)  # [B, L, 6]
        f_input = torch.cat([f_seq_emb, f_signal], dim=-1)  # [B, L, 10]
        f_input = self.input_norm(f_input)                  # 🆕 输入归一化
        f_input = self.input_proj(f_input)                  # [B, L, dim]

        r_seq_emb = self.seq_emb(r_seq)
        r_signal = torch.stack([r_ipd, r_pw, r_ipd_diff, r_pw_diff, cross_ipd_r, cross_pw_r], dim=-1)
        r_input = torch.cat([r_seq_emb, r_signal], dim=-1)  # [B, L, 10]
        r_input = self.input_norm(r_input)                  # 🆕 输入归一化
        r_input = self.input_proj(r_input)

        # 编码
        if self.share_encoder:
            f_out = self.encoder(f_input)                    # [B, L, dim]
            r_out = self.encoder(r_input)
        else:
            f_out = self.f_encoder(f_input)
            r_out = self.r_encoder(r_input)

        # 双向交叉注意力增强
        f_enhanced = self.cross_attn_f(f_out, r_out)
        r_enhanced = self.cross_attn_r(r_out, f_out)

        # 融合
        f_avg = f_out.mean(dim=1)
        r_avg = r_out.mean(dim=1)

        f_pooled = self.attn_pool(f_enhanced)
        r_pooled = self.attn_pool(r_enhanced)

        gate_input = torch.cat([f_avg, r_avg, f_pooled, r_pooled], dim=-1)
        gate = self.gate_linear(gate_input)
        fused = gate * f_pooled + (1 - gate) * r_pooled

        residual_weight_input = torch.cat([f_avg, r_avg], dim=-1)
        residual_weight = self.residual_weight_linear(residual_weight_input)
        fused = fused + residual_weight * (f_avg + r_avg)

        fused = self.dropout(fused)

        # 分类
        logits = self.classifier(fused)

        if valid or label is None:
            return logits

        loss = F.cross_entropy(logits, label)
        return loss, logits