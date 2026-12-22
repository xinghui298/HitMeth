import os
import sys
import math
import json
import logging
import argparse
import warnings
import datetime
import random
import bisect

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.utils.data import DataLoader, IterableDataset
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau, CosineAnnealingLR, LambdaLR

from models import HitMeth

warnings.filterwarnings("ignore", category=UserWarning, message="The verbose parameter is deprecated")
warnings.filterwarnings("ignore", message="Plan failed with a cudnnException")


class ShardedOrderedDataset(IterableDataset):
    def __init__(self, manifest_path, is_train=True, seed=3407):
        with open(manifest_path, 'r') as f:
            self.shards = json.load(f)
        self.is_train = is_train
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __iter__(self):
        rank = dist.get_rank() if dist.is_initialized() else 0
        world_size = dist.get_world_size() if dist.is_initialized() else 1

        worker_info = torch.utils.data.get_worker_info()
        if worker_info is None:
            worker_id, num_workers = 0, 1
        else:
            worker_id, num_workers = worker_info.id, worker_info.num_workers

        # 分片打乱
        shard_list = self.shards.copy()
        if self.is_train:
            rng = random.Random(self.epoch + self.seed)
            rng.shuffle(shard_list)

        total_samples = sum(s['length'] for s in shard_list)
        samples_per_rank = total_samples // world_size
        start_idx = rank * samples_per_rank
        end_idx = start_idx + samples_per_rank

        # Worker 级分配
        worker_samples = samples_per_rank // num_workers
        worker_start = start_idx + worker_id * worker_samples
        worker_end = worker_start + worker_samples
        # 若有余数，由最后一个 worker 多拿（这里简单取整，余数丢弃）
        # 实际上，如果 samples_per_rank % num_workers != 0，则最后一个 worker 会少一些样本，但步数可能差1，可忽略

        cumsum = [0]
        for shard in shard_list:
            cumsum.append(cumsum[-1] + shard['length'])

        for shard_idx, shard in enumerate(shard_list):
            shard_start = cumsum[shard_idx]
            shard_end = cumsum[shard_idx+1]

            local_start = max(0, worker_start - shard_start)
            local_end = min(shard['length'], worker_end - shard_start)
            if local_end <= local_start:
                continue

            data = torch.load(shard['path'], map_location='cpu')
            indices = list(range(local_start, local_end))
            if self.is_train:
                idx_rng = random.Random(self.epoch + hash(shard['path']) + self.seed)
                idx_rng.shuffle(indices)

            for local_idx in indices:
                yield (
                    data['f_seq'][local_idx].clone(),
                    data['f_pass'][local_idx].clone(),
                    data['f_ipd'][local_idx].clone(),
                    data['f_pw'][local_idx].clone(),
                    data['f_ipd_diff'][local_idx].clone(),
                    data['f_pw_diff'][local_idx].clone(),
                    data['cross_ipd_f'][local_idx].clone(),
                    data['cross_pw_f'][local_idx].clone(),
                    data['r_seq'][local_idx].clone(),
                    data['r_pass'][local_idx].clone(),
                    data['r_ipd'][local_idx].clone(),
                    data['r_pw'][local_idx].clone(),
                    data['r_ipd_diff'][local_idx].clone(),
                    data['r_pw_diff'][local_idx].clone(),
                    data['cross_ipd_r'][local_idx].clone(),
                    data['cross_pw_r'][local_idx].clone(),
                    data['labels'][local_idx].clone(),
                )
            del data


def reduce_tensor(tensor):
    rt = tensor.clone()
    dist.all_reduce(rt, op=dist.ReduceOp.SUM)
    return rt


def validate(epoch, loader, device, model):
    model.eval()
    losses = []
    tp = fp = fn = tn = 0
    with torch.no_grad():
        for batch in loader:
            (f_seq, f_pass, f_ipd, f_pw, f_ipd_diff, f_pw_diff, cross_ipd_f, cross_pw_f,
             r_seq, r_pass, r_ipd, r_pw, r_ipd_diff, r_pw_diff, cross_ipd_r, cross_pw_r,
             labels) = [t.to(device, non_blocking=True) for t in batch]

            logits = model(f_seq, f_pass, f_ipd, f_pw, f_ipd_diff, f_pw_diff,
                           cross_ipd_f, cross_pw_f,
                           r_seq, r_pass, r_ipd, r_pw, r_ipd_diff, r_pw_diff,
                           cross_ipd_r, cross_pw_r,
                           valid=True)
            loss = torch.nn.functional.cross_entropy(logits, labels)
            losses.append(loss.item())

            pred = logits.argmax(dim=1)
            tp += ((pred == 1) & (labels == 1)).sum().item()
            fp += ((pred == 1) & (labels == 0)).sum().item()
            fn += ((pred == 0) & (labels == 1)).sum().item()
            tn += ((pred == 0) & (labels == 0)).sum().item()

    tp_tensor = torch.tensor(tp, device=device)
    fp_tensor = torch.tensor(fp, device=device)
    fn_tensor = torch.tensor(fn, device=device)
    tn_tensor = torch.tensor(tn, device=device)
    dist.all_reduce(tp_tensor, op=dist.ReduceOp.SUM)
    dist.all_reduce(fp_tensor, op=dist.ReduceOp.SUM)
    dist.all_reduce(fn_tensor, op=dist.ReduceOp.SUM)
    dist.all_reduce(tn_tensor, op=dist.ReduceOp.SUM)

    total = tp_tensor + fp_tensor + fn_tensor + tn_tensor
    acc = (tp_tensor + tn_tensor) / total.clamp(min=1e-8)
    prec = tp_tensor / (tp_tensor + fp_tensor + 1e-8)
    rec = tp_tensor / (tp_tensor + fn_tensor + 1e-8)
    f1 = 2 * prec * rec / (prec + rec + 1e-8)
    loss_avg = np.mean(losses) if losses else 0

    if dist.get_rank() == 0:
        logging.info(f"验证 Epoch {epoch}: 准确率={acc.item():.4f}, 精确率={prec.item():.4f}, "
                     f"召回率={rec.item():.4f}, F1={f1.item():.4f}, 损失={loss_avg:.4f}")
    return acc.item(), prec.item(), rec.item(), f1.item(), loss_avg


def train(local_rank, args):
    rank = local_rank
    world_size = args.ngpus_per_node

    dist.init_process_group(
        backend="nccl",
        init_method=args.dist_url,
        world_size=world_size,
        rank=rank,
        timeout=datetime.timedelta(seconds=600)
    )

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(local_rank)

    if rank == 0:
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(os.path.join(args.save_path, 'train.log')),
                logging.StreamHandler()
            ]
        )
    else:
        logging.basicConfig(level=logging.WARNING)

    model = HitMeth(
        vocab_size=5,
        seq_len=args.seq_len,
        dim=args.dim,
        atten_heads=args.atten_heads,
        tcn_layers=args.tcn_layers,
        atten_depth=args.atten_depth,
        hidden=args.hidden,
        dropout=args.dropout,
        share_encoder=args.share_encoder,
        num_queries=args.num_queries
    )
    model = model.to(device)
    model = torch.nn.parallel.DistributedDataParallel(
        model,
        device_ids=[local_rank],
        output_device=local_rank,
        find_unused_parameters=False
    )

    if rank == 0:
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        logging.info(f"模型总参数量: {total_params:,} (可训练: {trainable_params:,})")
        logging.info(f"使用 {world_size} 张 GPU 进行分布式训练")

    train_dataset = ShardedOrderedDataset(args.train_manifest, is_train=True, seed=args.seed)
    val_dataset   = ShardedOrderedDataset(args.valid_manifest, is_train=False, seed=args.seed)

    # 估算总步数（每卡样本数 / batch_size）
    total_train_samples = sum(s['length'] for s in train_dataset.shards)
    samples_per_rank = total_train_samples // world_size
    estimated_total_steps = samples_per_rank // args.batch_size
    if rank == 0:
        logging.info(f"估算每卡样本数: {samples_per_rank:,}, 估算总步数: {estimated_total_steps:,}")

    loader_kwargs = {
        'batch_size': args.batch_size,
        'num_workers': args.num_workers,
        'pin_memory': True,
        'shuffle': False,
        'drop_last': True,
        'persistent_workers': args.num_workers > 0,
        'prefetch_factor': args.prefetch_factor if args.num_workers > 0 else None,
    }
    train_loader = DataLoader(train_dataset, **loader_kwargs)

    val_loader_kwargs = loader_kwargs.copy()
    val_loader_kwargs['drop_last'] = False
    val_loader = DataLoader(val_dataset, **val_loader_kwargs)

    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    if args.scheduler == 'plateau':
        scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.3,
                                      patience=args.patience, min_lr=1e-6)
    elif args.scheduler == 'cosine':
        scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    elif args.scheduler == 'cosine_warmup':
        warmup_epochs = int(args.epochs * 0.1)
        def warmup_cosine(epoch):
            if epoch < warmup_epochs:
                return (epoch + 1) / warmup_epochs
            else:
                progress = (epoch - warmup_epochs) / (args.epochs - warmup_epochs)
                return 0.5 * (1 + math.cos(math.pi * progress))
        scheduler = LambdaLR(optimizer, lr_lambda=warmup_cosine)
    else:
        scheduler = None

    best_val_acc = 0
    results = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_dataset.set_epoch(epoch)

        total_loss = []
        tp = fp = fn = tn = 0
        step = 0

        for idx, batch in enumerate(train_loader):
            step = idx + 1
            (f_seq, f_pass, f_ipd, f_pw, f_ipd_diff, f_pw_diff,
             cross_ipd_f, cross_pw_f,
             r_seq, r_pass, r_ipd, r_pw, r_ipd_diff, r_pw_diff,
             cross_ipd_r, cross_pw_r,
             labels) = [t.to(device, non_blocking=True) for t in batch]

            loss, logits = model(f_seq, f_pass, f_ipd, f_pw, f_ipd_diff, f_pw_diff,
                                 cross_ipd_f, cross_pw_f,
                                 r_seq, r_pass, r_ipd, r_pw, r_ipd_diff, r_pw_diff,
                                 cross_ipd_r, cross_pw_r,
                                 labels)
            if isinstance(loss, torch.Tensor) and loss.dim() > 0:
                loss = loss.mean()
            loss.backward()
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            optimizer.zero_grad()

            total_loss.append(loss.item())
            pred = logits.argmax(dim=1)
            tp += ((pred == 1) & (labels == 1)).sum().item()
            fp += ((pred == 1) & (labels == 0)).sum().item()
            fn += ((pred == 0) & (labels == 1)).sum().item()
            tn += ((pred == 0) & (labels == 0)).sum().item()

            if rank == 0 and step % args.log_interval == 0:
                avg_loss = np.mean(total_loss[-args.log_interval:])
                acc = (tp + tn) / (tp + fp + fn + tn + 1e-8)
                prec = tp / (tp + fp + 1e-8)
                rec = tp / (tp + fn + 1e-8)
                f1 = 2 * prec * rec / (prec + rec + 1e-8)
                current_lr = optimizer.param_groups[0]['lr']
                logging.info(f"Epoch {epoch} [{step}/{estimated_total_steps}] "
                             f"损失: {avg_loss:.4f} 准确率: {acc:.4f} "
                             f"精确率: {prec:.4f} 召回率: {rec:.4f} F1: {f1:.4f}  lr: {current_lr:.2e}")

        if rank == 0 and step % args.log_interval != 0:
            avg_loss = np.mean(total_loss[-args.log_interval:]) if total_loss else 0
            acc = (tp + tn) / (tp + fp + fn + tn + 1e-8)
            prec = tp / (tp + fp + 1e-8)
            rec = tp / (tp + fn + 1e-8)
            f1 = 2 * prec * rec / (prec + rec + 1e-8)
            current_lr = optimizer.param_groups[0]['lr']
            logging.info(f"Epoch {epoch} [{step}/{estimated_total_steps}] (final) "
                         f"损失: {avg_loss:.4f} 准确率: {acc:.4f} "
                         f"精确率: {prec:.4f} 召回率: {rec:.4f} F1: {f1:.4f}  lr: {current_lr:.2e}")

        if rank == 0:
            train_acc = (tp + tn) / (tp + fp + fn + tn + 1e-8)
            train_prec = tp / (tp + fp + 1e-8)
            train_rec = tp / (tp + fn + 1e-8)
            train_f1 = 2 * train_prec * train_rec / (prec + rec + 1e-8)
            logging.info(f"Epoch {epoch} 训练完成: 准确率={train_acc:.4f}, "
                         f"精确率={train_prec:.4f}, 召回率={train_rec:.4f}, F1={train_f1:.4f}")

        val_acc, val_prec, val_rec, val_f1, val_loss = validate(epoch, val_loader, device, model)

        if rank == 0 and val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.module.state_dict(),
                       os.path.join(args.save_path, f"best_val_epoch{epoch}_acc{val_acc:.4f}.pt"))
            logging.info(f"保存最佳验证模型 (acc={val_acc:.4f})")

        if rank == 0 and epoch % args.save_freq == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.module.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
            }, os.path.join(args.save_path, f"checkpoint_epoch{epoch}.pt"))

        if rank == 0:
            epoch_res = {
                'epoch': epoch,
                'train_acc': train_acc,
                'train_prec': train_prec,
                'train_rec': train_rec,
                'train_f1': train_f1,
                'val_acc': val_acc,
                'val_prec': val_prec,
                'val_rec': val_rec,
                'val_f1': val_f1,
                'val_loss': val_loss,
            }
            results.append(epoch_res)
            with open(os.path.join(args.save_path, 'results.json'), 'w') as f:
                json.dump(results, f, indent=4)

        if scheduler is not None:
            if args.scheduler == 'plateau':
                scheduler.step(val_acc)
            else:
                scheduler.step()

    if rank == 0:
        logging.info("训练完成！")
        logging.info(f"最佳验证准确率: {best_val_acc:.4f}")

    dist.destroy_process_group()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="HitMeth 模型分布式训练（分片顺序+均匀分配）")
    parser.add_argument('--train_manifest', type=str, required=True)
    parser.add_argument('--valid_manifest', type=str, required=True)
    parser.add_argument('--save_path', type=str, required=True)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--batch_size', type=int, default=2048)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--weight_decay', type=float, default=0.01)
    parser.add_argument('--grad_clip', type=float, default=1.0)
    parser.add_argument('--log_interval', type=int, default=100)
    parser.add_argument('--save_freq', type=int, default=5)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--prefetch_factor', type=int, default=4)
    parser.add_argument('--scheduler', type=str, default='plateau',
                        choices=['plateau', 'cosine', 'cosine_warmup', 'none'])
    parser.add_argument('--patience', type=int, default=3)
    parser.add_argument('--seq_len', type=int, default=21)
    parser.add_argument('--dim', type=int, default=128)
    parser.add_argument('--atten_heads', type=int, default=8)
    parser.add_argument('--tcn_layers', type=int, default=4)
    parser.add_argument('--atten_depth', type=int, default=4)
    parser.add_argument('--hidden', type=int, default=512)
    parser.add_argument('--dropout', type=float, default=0.3)
    parser.add_argument('--share_encoder', action='store_true', default=True)
    parser.add_argument('--num_queries', type=int, default=4)
    parser.add_argument('--ngpus_per_node', type=int, default=1)
    parser.add_argument('--dist_url', type=str, default='tcp://127.0.0.1:12345')
    args = parser.parse_args()

    os.makedirs(args.save_path, exist_ok=True)
    mp.set_start_method('fork', force=True)
    processes = []
    for local_rank in range(args.ngpus_per_node):
        p = mp.Process(target=train, args=(local_rank, args))
        p.start()
        processes.append(p)
    for p in processes:
        p.join()