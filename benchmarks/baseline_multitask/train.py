import os
import sys
import json
import logging
import argparse
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import DeepLOB
from data_vision import build_loaders

def _train_epoch(model, loader, optimizer, criteria, device, epoch, total_epochs):
    model.train()
    total_loss = total_n = 0
    pbar = tqdm(loader, desc=f"Epoch {epoch:3d}/{total_epochs} [train]",
                leave=False, unit="batch", dynamic_ncols=True)
    for x, y in pbar:
        x = x.to(device, dtype=torch.float32)   # (B, 1, T, D)
        y = y.to(device, dtype=torch.long)       # (B, K)
        optimizer.zero_grad()
        heads = model(x)                         # tuple K × (B, C)
        loss  = sum(c(heads[k], y[:, k]) for k, c in enumerate(criteria))
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total_loss += loss.item() * len(x)
        total_n += len(x)
        pbar.set_postfix(loss=f"{total_loss / total_n:.4f}")
    return total_loss / max(total_n, 1)


@torch.no_grad()
def _evaluate(model, loader, criteria, device, label_cols):
    model.eval()
    total_loss = total_n = 0
    correct = [0] * len(criteria)
    pbar = tqdm(loader, desc="[val]",
                leave=False, unit="batch", dynamic_ncols=True)
    for x, y in pbar:
        x = x.to(device, dtype=torch.float32)
        y = y.to(device, dtype=torch.long)
        heads = model(x)
        loss  = sum(c(heads[k], y[:, k]) for k, c in enumerate(criteria))
        total_loss += loss.item() * len(x) #等权
        total_n += len(x)
        for k, h in enumerate(heads):
            correct[k] += (h.argmax(1) == y[:, k]).sum().item() #h.argmax(1)是预测结果，y[:, k]是真实标签
        pbar.set_postfix(loss=f"{total_loss / total_n:.4f}")
    avg_loss = total_loss / max(total_n, 1)
    accs = {lc: correct[k] / max(total_n, 1) for k, lc in enumerate(label_cols)}
    return avg_loss, accs


# 对外训练接口

def train(params):
    """
    训练 DeepLOB，接受 params 字典。

    必需 params 键:
        config_path, ckpt_dir, ckpt_path  — 路径
        sym_ids, train_dates, test_dates   — 数据划分
        data_dir, seq_len                  — 数据
        num_classes, epochs, batch_size    — 模型与训练超参
        lr, weight_decay, num_workers      — 优化器参数
    """
    os.makedirs(params["ckpt_dir"], exist_ok=True)

    with open(params["config_path"], encoding="utf-8") as f:
        config = json.load(f)
    feature_cols = config["feature"]
    label_cols   = config["label"]
    num_heads    = [params["num_classes"]] * len(label_cols)

    device = torch.device(params["device"])
    print(f"[train] device={device}  epochs={params['epochs']}  "
          f"batch_size={params['batch_size']}  lr={params['lr']}")

    train_loader, test_loader = build_loaders(params, feature_cols, label_cols)

    model     = DeepLOB(num_heads).to(device)
    weights  = torch.tensor([1.343, 0.229, 1.428], device=device)  # 逆频率权重 (跌12.8%/平75.1%/涨12.1%)
    criteria  = [nn.CrossEntropyLoss(weight=weights) for _ in label_cols]
    optimizer = Adam(model.parameters(),
                     lr=params["lr"],
                     weight_decay=params.get("weight_decay", 1e-4))
    scheduler = CosineAnnealingLR(optimizer,
                                  T_max=params["epochs"], eta_min=1e-6)

    log_path = os.path.join(params["ckpt_dir"], "train.log")
    logger   = logging.getLogger("deeplob.train")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.addHandler(logging.FileHandler(log_path, encoding="utf-8"))
    logger.addHandler(logging.StreamHandler(sys.stdout))
    logger.propagate = False
    fmt = logging.Formatter("%(asctime)s  %(message)s", datefmt="%H:%M:%S")
    for h in logger.handlers:
        h.setFormatter(fmt)

    logger.info(f"[train] device={device}  epochs={params['epochs']}  "
                f"batch={params['batch_size']}  lr={params['lr']}")

    best_val_loss = float("inf")
    patience      = params["early_stop"]
    no_improve    = 0

    for epoch in range(1, params["epochs"] + 1):
        tr_loss = _train_epoch(model, train_loader, optimizer, criteria, device, epoch, params["epochs"])
        val_loss, accs = _evaluate(model, test_loader, criteria, device, label_cols)
        scheduler.step()

        acc_str = "  ".join(f"{lc}={v:.3f}" for lc, v in accs.items())
        logger.info(f"Epoch {epoch:3d}/{params['epochs']}  "
                    f"train={tr_loss:.4f}  val={val_loss:.4f}  [{acc_str}]")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            no_improve    = 0
            ckpt = {
                "model_state": model.state_dict(),
                "meta": {
                    "num_classes_per_head": num_heads,
                    "feature_cols":feature_cols,
                    "label_cols":label_cols,
                    "seq_len":params["seq_len"],
                    "epoch":epoch,
                    "val_loss":round(val_loss, 6),
                },
            }
            torch.save(ckpt, params["ckpt_path"])
            logger.info(f"  -> best model saved (val_loss={val_loss:.4f})")
        else:
            no_improve += 1
            logger.info(f"  no improve {no_improve}/{patience}")
            if no_improve >= patience:
                logger.info(f"Early stopping at epoch {epoch}")
                break

    logger.info(f"\n[train] done. best_val_loss={best_val_loss:.4f}")
    logger.info(f"checkpoint : {params['ckpt_path']}")
    logger.info(f"log: {log_path}")
