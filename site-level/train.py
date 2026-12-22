#!/usr/bin/env python3
"""
训练脚本 - 简化架构模型，单输入
损失：混合损失 bce_weight * BCE + mse_weight * MSE（默认 1.0 / 0.0）
新增（默认关闭）：标签平滑、输入噪声、余弦退火
checkpoint 里保存: model_state_dict + scaler + config
"""

import os
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import _LRScheduler, CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
import time
import sys
import logging
import pickle
from scipy.stats import pearsonr

from model import create_model


def setup_logging(output_dir):
    log_file = Path(output_dir) / 'training.log'
    log_file.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger('CpG_Training')
    logger.setLevel(logging.INFO)
    if logger.hasHandlers():
        logger.handlers.clear()
    fh = logging.FileHandler(log_file, mode='w')
    fh.setLevel(logging.INFO)
    fh.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
    logger.addHandler(fh)
    logger.addHandler(ch)
    return logger


class MmapCpGDataset(Dataset):
    """只返回 X, y"""
    def __init__(self, pt_path):
        data = torch.load(pt_path, map_location='cpu')
        self.X = data['X']
        self.y = data['y']

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx].float()


def calculate_regression_metrics(pred, true):
    pred = pred.flatten()
    true = true.flatten()
    mse = np.mean((pred - true) ** 2)
    mae = np.mean(np.abs(pred - true))
    ss_res = np.sum((true - pred) ** 2)
    ss_tot = np.sum((true - np.mean(true)) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
    if len(pred) > 1:
        corr, _ = pearsonr(pred, true)
    else:
        corr = 0.0
    return {'mse': mse, 'mae': mae, 'r2': r2, 'pearson': corr}


class ExponentialDecayLR(_LRScheduler):
    def __init__(self, optimizer, gamma, min_lr, last_epoch=-1):
        self.gamma = gamma
        self.min_lr = min_lr
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        return [max(base_lr * (self.gamma ** self.last_epoch), self.min_lr)
                for base_lr in self.base_lrs]


def compute_loss(out, y, bce_weight=1.0, mse_weight=0.0, label_smoothing=0.0):
    """
    混合损失：bce_weight * BCEWithLogits(out, y') + mse_weight * MSE(sigmoid(out), y')
    label_smoothing > 0 时把 y 软化为 y' = y * (1 - eps) + 0.5 * eps
    """
    if label_smoothing > 0:
        y_target = y * (1.0 - label_smoothing) + 0.5 * label_smoothing
    else:
        y_target = y

    loss = 0.0
    if bce_weight > 0:
        loss = loss + bce_weight * torch.nn.functional.binary_cross_entropy_with_logits(
            out, y_target
        )
    if mse_weight > 0:
        loss = loss + mse_weight * torch.nn.functional.mse_loss(
            torch.sigmoid(out), y_target
        )
    return loss


def add_input_noise(X, noise_std, dense_dim):
    """
    只对前 dense_dim 维（稠密特征）加高斯噪声；
    k-mer / one-hot 部分保持不动，避免破坏稀疏结构。
    """
    if noise_std <= 0:
        return X
    d = min(dense_dim, X.shape[-1])
    noise = torch.zeros_like(X)
    noise[..., :d] = torch.randn_like(X[..., :d]) * noise_std
    return X + noise


def main():
    parser = argparse.ArgumentParser(description='CpG甲基化预测训练 - 简化架构单输入')
    parser.add_argument('--train', '-t', required=True)
    parser.add_argument('--val', '-v', required=True)
    parser.add_argument('--output', '-o', default='./output')
    parser.add_argument('--scaler', '-s', type=str, required=True,
                        help='preprocess 阶段生成的 scaler.pkl，会一起保存进 checkpoint')
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch-size', '-b', type=int, default=512)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--weight-decay', type=float, default=1e-4)
    parser.add_argument('--grad-clip', type=float, default=1.0)
    parser.add_argument('--early-stop', type=int, default=10)
    parser.add_argument('--lr-decay-gamma', type=float, default=0.9,
                        help='指数衰减系数（--use-cosine 关闭时生效）')
    parser.add_argument('--min-lr', type=float, default=1e-5)
    parser.add_argument('--log-interval', type=int, default=2000)
    parser.add_argument('--num-workers', type=int, default=2)
    parser.add_argument('--seed', type=int, default=3047)

    # 模型超参
    parser.add_argument('--input-dim', type=int, default=76)
    parser.add_argument('--hidden-dim', type=int, default=96)
    parser.add_argument('--tcn-dilations', type=str, default='1,2,4')
    parser.add_argument('--tcn-kernel', type=int, default=3)
    parser.add_argument('--dense-growth', type=int, default=24)
    parser.add_argument('--dense-layers', type=int, default=4)
    parser.add_argument('--attention-heads', type=int, default=4)
    parser.add_argument('--fc-dims', type=str, default='32,16')
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--seq-len', type=int, default=11)

    # ---- 损失函数 ----
    parser.add_argument('--bce-weight', type=float, default=1.0,
                        help='BCE 权重，默认 1.0（纯 BCE）')
    parser.add_argument('--mse-weight', type=float, default=0.0,
                        help='MSE 权重，默认 0.0（纯 BCE）')

    # ---- 正则化（默认全部关闭）----
    parser.add_argument('--label-smoothing', type=float, default=0.0,
                        help='标签平滑 eps，默认 0.0（不启用）；建议 0.01~0.05')
    parser.add_argument('--input-noise', type=float, default=0.0,
                        help='输入高斯噪声 std，默认 0.0（不启用）；建议 0.005~0.02')
    parser.add_argument('--dense-dim', type=int, default=15,
                        help='前多少维视为稠密特征（噪声只加到这里），默认 15')
    parser.add_argument('--use-cosine', action='store_true', default=False,
                        help='启用余弦退火（替代指数衰减），默认关闭')

    args = parser.parse_args()

    # 至少一个损失权重要大于 0
    if args.bce_weight <= 0 and args.mse_weight <= 0:
        raise ValueError("--bce-weight 和 --mse-weight 至少一个要 > 0")

    def parse_int_list(s):
        return [int(x.strip()) for x in s.split(',') if x.strip()]

    config = {
        'input_dim': args.input_dim,
        'seq_len': args.seq_len,
        'hidden_dim': args.hidden_dim,
        'tcn_dilations': parse_int_list(args.tcn_dilations),
        'tcn_kernel': args.tcn_kernel,
        'dense_growth': args.dense_growth,
        'dense_layers': args.dense_layers,
        'attention_heads': args.attention_heads,
        'fc_dims': parse_int_list(args.fc_dims),
        'dropout': args.dropout,
    }

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logging(out_dir)

    if not os.path.exists(args.scaler):
        raise FileNotFoundError(f"scaler 不存在: {args.scaler}")
    with open(args.scaler, 'rb') as f:
        scaler = pickle.load(f)
    logger.info(f"加载 scaler: {args.scaler}")

    logger.info("=" * 60)
    logger.info("训练配置:")
    for k, v in vars(args).items():
        logger.info(f"  {k}: {v}")
    logger.info(f"  device: {device}")
    logger.info(f"  混合损失: {args.bce_weight} * BCE + {args.mse_weight} * MSE")
    logger.info(f"  标签平滑: {args.label_smoothing if args.label_smoothing > 0 else '关闭'}")
    logger.info(f"  输入噪声: {args.input_noise if args.input_noise > 0 else '关闭'}")
    logger.info(f"  学习率调度: {'余弦退火' if args.use_cosine else '指数衰减(gamma=%.3f)' % args.lr_decay_gamma}")
    logger.info("模型 config:")
    for k, v in config.items():
        logger.info(f"  {k}: {v}")
    logger.info("=" * 60)

    train_dataset = MmapCpGDataset(args.train)
    val_dataset = MmapCpGDataset(args.val)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=True, drop_last=False)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size * 2, shuffle=False,
                            num_workers=args.num_workers, pin_memory=True)

    model = create_model(config).to(device)
    logger.info(f"参数量: {sum(p.numel() for p in model.parameters()):,}")
    logger.info(f"训练样本: {len(train_dataset):,}, 验证样本: {len(val_dataset):,}")

    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    if args.use_cosine:
        scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.min_lr)
    else:
        scheduler = ExponentialDecayLR(optimizer, gamma=args.lr_decay_gamma, min_lr=args.min_lr)

    def save_checkpoint(path, epoch, best_mse):
        torch.save({
            'model_state_dict': model.state_dict(),
            'scaler': scaler,
            'config': config,
            'feature_cols': list(scaler.get('cols', [])),
            'epoch': epoch,
            'best_mse': best_mse,
            'train_args': {
                'bce_weight': args.bce_weight,
                'mse_weight': args.mse_weight,
                'label_smoothing': args.label_smoothing,
                'input_noise': args.input_noise,
                'dense_dim': args.dense_dim,
            },
        }, path)

    def train_epoch(epoch):
        model.train()
        total_loss = 0.0
        total_samples = 0
        all_pred, all_true = [], []
        num_batches = len(train_loader)

        for batch_idx, (X, y) in enumerate(train_loader):
            X, y = X.to(device), y.to(device)

            # 输入噪声（只加在稠密特征上）
            if args.input_noise > 0:
                X = add_input_noise(X, args.input_noise, args.dense_dim)

            optimizer.zero_grad()
            out = model(X)

            # 混合损失 + 标签平滑
            loss = compute_loss(
                out, y,
                bce_weight=args.bce_weight,
                mse_weight=args.mse_weight,
                label_smoothing=args.label_smoothing,
            )

            loss.backward()
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()

            total_loss += loss.item() * X.size(0)
            total_samples += X.size(0)
            # 指标始终用原始 y 和 sigmoid(out) 计算
            all_pred.extend(torch.sigmoid(out.detach()).cpu().numpy())
            all_true.extend(y.cpu().numpy())

            if (batch_idx + 1) % args.log_interval == 0 or batch_idx == 0:
                avg_loss = total_loss / total_samples
                m = calculate_regression_metrics(np.array(all_pred), np.array(all_true))
                lr = optimizer.param_groups[0]['lr']
                logger.info(
                    f"Epoch {epoch:03d} [{batch_idx+1:04d}/{num_batches}] "
                    f"Loss: {avg_loss:.6f} MSE: {m['mse']:.6f} MAE: {m['mae']:.4f} "
                    f"R²: {m['r2']:.4f} Pearson: {m['pearson']:.4f} LR: {lr:.6f}"
                )
        avg_loss = total_loss / total_samples
        m = calculate_regression_metrics(np.array(all_pred), np.array(all_true))
        logger.info(f"Epoch {epoch} 训练 - Loss: {avg_loss:.6f}, MSE: {m['mse']:.6f}, "
                    f"MAE: {m['mae']:.4f}, R²: {m['r2']:.4f}, Pearson: {m['pearson']:.4f}")
        return avg_loss, m

    @torch.no_grad()
    def validate(epoch):
        model.eval()
        total_loss = 0.0
        total_samples = 0
        all_pred, all_true = [], []
        for X, y in val_loader:
            X, y = X.to(device), y.to(device)
            out = model(X)
            # 验证时不用标签平滑、不用输入噪声
            loss = compute_loss(
                out, y,
                bce_weight=args.bce_weight,
                mse_weight=args.mse_weight,
                label_smoothing=0.0,
            )
            total_loss += loss.item() * X.size(0)
            total_samples += X.size(0)
            all_pred.extend(torch.sigmoid(out).cpu().numpy())
            all_true.extend(y.cpu().numpy())
        avg_loss = total_loss / total_samples
        m = calculate_regression_metrics(np.array(all_pred), np.array(all_true))
        logger.info(f"Epoch {epoch} 验证 - Loss: {avg_loss:.6f}, MSE: {m['mse']:.6f}, "
                    f"MAE: {m['mae']:.4f}, R²: {m['r2']:.4f}, Pearson: {m['pearson']:.4f}")
        return avg_loss, m

    history = {'epoch': [], 'train_loss': [], 'val_loss': [],
               'train_mse': [], 'val_mse': [],
               'train_mae': [], 'val_mae': [], 'train_r2': [], 'val_r2': [],
               'train_pearson': [], 'val_pearson': []}
    best_val_mse = float('inf')
    no_improve = 0
    best_valid_dir = out_dir / 'best_valid'
    best_valid_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        logger.info(f"\n{'='*60}\nEpoch {epoch}/{args.epochs}\n{'='*60}")
        train_loss, train_m = train_epoch(epoch)
        val_loss, val_m = validate(epoch)
        scheduler.step()
        logger.info(f"当前学习率: {optimizer.param_groups[0]['lr']:.6f}")

        history['epoch'].append(epoch)
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_mse'].append(train_m['mse'])
        history['val_mse'].append(val_m['mse'])
        history['train_mae'].append(train_m['mae'])
        history['val_mae'].append(val_m['mae'])
        history['train_r2'].append(train_m['r2'])
        history['val_r2'].append(val_m['r2'])
        history['train_pearson'].append(train_m['pearson'])
        history['val_pearson'].append(val_m['pearson'])

        if val_m['mse'] < best_val_mse:
            best_val_mse = val_m['mse']
            no_improve = 0
            fname = f"best_val_epoch{epoch}_mse{best_val_mse:.6f}.pt"
            save_checkpoint(best_valid_dir / fname, epoch, best_val_mse)
            logger.info(f"=> 保存最佳模型: {fname}")
        else:
            no_improve += 1
            if no_improve >= args.early_stop:
                logger.info(f"早停于 epoch {epoch}")
                break

    final_path = out_dir / 'final_model.pt'
    save_checkpoint(final_path, epoch, best_val_mse)
    logger.info(f"最终模型: {final_path}")

    pd.DataFrame(history).to_csv(out_dir / 'history.csv', index=False)

    plt.figure(figsize=(15, 10))
    plt.subplot(2, 2, 1); plt.plot(history['epoch'], history['train_loss'], label='train'); plt.plot(history['epoch'], history['val_loss'], label='val'); plt.xlabel('Epoch'); plt.ylabel('Loss'); plt.legend(); plt.grid(True)
    plt.subplot(2, 2, 2); plt.plot(history['epoch'], history['train_mse'], label='train'); plt.plot(history['epoch'], history['val_mse'], label='val'); plt.xlabel('Epoch'); plt.ylabel('MSE'); plt.legend(); plt.grid(True)
    plt.subplot(2, 2, 3); plt.plot(history['epoch'], history['train_r2'], label='train'); plt.plot(history['epoch'], history['val_r2'], label='val'); plt.xlabel('Epoch'); plt.ylabel('R²'); plt.legend(); plt.grid(True)
    plt.subplot(2, 2, 4); plt.plot(history['epoch'], history['train_pearson'], label='train'); plt.plot(history['epoch'], history['val_pearson'], label='val'); plt.xlabel('Epoch'); plt.ylabel('Pearson'); plt.legend(); plt.grid(True)
    plt.tight_layout()
    plt.savefig(out_dir / 'curves.png', dpi=150)
    logger.info(f"曲线: {out_dir / 'curves.png'}")
    logger.info(f"完成！最佳 MSE = {best_val_mse:.6f}")


if __name__ == '__main__':
    main()