import json
import os
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import TickDataset
from model import TCNClassification
from xgb_fusion import train_xgb_fusion


def compute_class_weights(y: np.ndarray, num_classes: int = 3) -> torch.Tensor:
    """类别权重：基于标签分布的逆频率权重"""
    counts = np.bincount(y, minlength=num_classes).astype(np.float64)
    counts[counts == 0] = 1.0
    weights = counts.sum() / (num_classes * counts)
    return torch.tensor(weights, dtype=torch.float32)


def make_return_weights(meta: pd.DataFrame, scale: float = 50.0) -> np.ndarray:
    """
    收益加权 CE 的样本权重。
    变化幅度越大，样本权重越高。
    """
    y_t = 1.0 + meta["mid_t"].to_numpy(np.float64)
    y_tn = 1.0 + meta["mid_tn"].to_numpy(np.float64)
    ret_abs = np.abs((y_tn - y_t) / y_t)
    w = 1.0 + scale * ret_abs
    return w.astype(np.float32)


def train_one_epoch(model, loader, criterion, optimizer, device, epoch_tag, use_sample_weights=False):
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    pbar = tqdm(loader, desc=f"Epoch {epoch_tag} [train]")
    for batch in pbar:
        features = batch['features'].to(device=device, dtype=torch.float32)
        labels = batch['label'].to(device)

        optimizer.zero_grad()
        logits = model(features)
        loss_vec = criterion(logits, labels)

        # 收益加权
        if use_sample_weights:
            sample_weights = batch['sample_weight'].to(device)
            loss = (loss_vec * sample_weights).mean()
        else:
            loss = loss_vec.mean()

        loss.backward()
        optimizer.step()

        preds = logits.argmax(dim=1)
        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_correct += (preds == labels).sum().item()
        total_samples += batch_size

        pbar.set_postfix(loss=f"{loss.item():.6f}")

    return total_loss / max(total_samples, 1), total_correct / max(total_samples, 1), total_samples


def validate(model, loader, criterion, device, epoch, use_sample_weights=False):
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    with torch.no_grad():
        pbar = tqdm(loader, desc=f"Epoch {epoch} [val]")
        for batch in pbar:
            features = batch['features'].to(device=device, dtype=torch.float32)
            labels = batch['label'].to(device)
            logits = model(features)
            loss_vec = criterion(logits, labels)

            if use_sample_weights:
                sample_weights = batch['sample_weight'].to(device)
                loss = (loss_vec * sample_weights).mean()
            else:
                loss = loss_vec.mean()

            preds = logits.argmax(dim=1)

            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            total_correct += (preds == labels).sum().item()
            total_samples += batch_size

            pbar.set_postfix(loss=f"{loss.item():.6f}")

    return total_loss / max(total_samples, 1), total_correct / max(total_samples, 1), total_samples


def save_training_metrics(metrics_history, params):
    os.makedirs(params['metric_dir'], exist_ok=True)
    os.makedirs(params['metric_classification_dir'], exist_ok=True)
    pd.DataFrame(metrics_history).to_csv(params['train_csv_path'], index=False)
    with open(params['train_json_path'], 'w', encoding='utf-8') as f:
        json.dump(metrics_history, f, ensure_ascii=False, indent=2)


def plot_training_curves(metrics_history, params):
    os.makedirs(params['metric_dir'], exist_ok=True)
    os.makedirs(params['metric_classification_dir'], exist_ok=True)
    epochs = metrics_history['epoch']
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

    ax1.plot(epochs, metrics_history['train_loss'], 'b-', label='Train Loss', linewidth=2)
    ax1.plot(epochs, metrics_history['val_loss'], 'r-', label='Validation Loss', linewidth=2)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training and Validation Loss')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(epochs, metrics_history['train_accuracy'], 'b-', label='Train Accuracy', linewidth=2)
    ax2.plot(epochs, metrics_history['val_accuracy'], 'r-', label='Validation Accuracy', linewidth=2)
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy')
    ax2.set_title('Training and Validation Accuracy')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(params['curves_path'], dpi=300, bbox_inches='tight')
    plt.close()


def train(params, train_dataset=None, val_dataset=None):
    if torch.cuda.is_available():
        device = torch.device(f"cuda:{params.get('gpu_id', 0)}")
        torch.cuda.set_device(params.get('gpu_id', 0))
    else:
        device = torch.device('cpu')

    print('\n配置信息:')
    print('  模型类型: TCN Classification')
    print(f"  Batch Size: {params['batch_size']}")
    print(f"  Epochs: {params['num_epochs']}")
    print(f"  Learning Rate: {params['learning_rate']}")
    print(f"  Weight Decay: {params['weight_decay']}")
    print(f"  Train Data Path: {params['train_data_path']}")
    print(f"  Val Data Path: {params['val_data_path']}")
    print('\n正在加载训练集...')

    start_time = time.time()
    train_dataset = TickDataset(
        data_path=params['train_data_path'],
        features=params['features'],
        seq_len=params['seq_len'],
        label_col=params['label_col'],
        use_return_weights=params['use_return_weights'],
        return_weight_scale=params['return_weight_scale'],
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=params['batch_size'],
        shuffle=True,
        num_workers=params['num_workers'],
        pin_memory=True,
    )
    print(f"训练集加载完成，耗时: {time.time() - start_time:.2f}秒")
    print(f"  训练集样本数: {len(train_dataset)}")

    print('\n正在加载验证集...')
    start_time = time.time()
    val_dataset = TickDataset(
        data_path=params['val_data_path'],
        features=params['features'],
        seq_len=params['seq_len'],
        label_col=params['label_col'],
        use_return_weights=params['use_return_weights'],
        return_weight_scale=params['return_weight_scale'],
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=params['batch_size'],
        shuffle=False,
        num_workers=params['num_workers'],
        pin_memory=True,
    )
    print(f"验证集加载完成，耗时: {time.time() - start_time:.2f}秒")
    print(f"  验证集样本数: {len(val_dataset)}")

    model = TCNClassification(
        input_dim=params['input_dim'],
        num_channels=params['num_channels'],
        kernel_size=params['kernel_size'],
        dropout=params['dropout'],
        num_classes=params['num_classes'],
        pooling=params['pooling'],
    ).to(device)

    # 类别权重门控
    if params['use_class_weights']:
        class_weights = compute_class_weights(val_dataset.labels, num_classes=params['num_classes']).to(device)
        print(f"类别权重: {class_weights.detach().cpu().numpy()}")
    else:
        class_weights = None

    criterion = nn.CrossEntropyLoss(weight=class_weights, reduction='none')
    optimizer = optim.AdamW(model.parameters(), lr=params['learning_rate'], weight_decay=params['weight_decay'])
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=params['num_epochs'])

    os.makedirs(params['checkpoint_dir'], exist_ok=True)
    os.makedirs(params['checkpoint_classification_dir'], exist_ok=True)

    metrics_history = {
        'epoch': [],
        'train_loss': [],
        'train_accuracy': [],
        'val_loss': [],
        'val_accuracy': [],
    }
    best_accuracy = 0.0
    best_loss = float('inf')
    patience = params['patience']
    no_improve_count = 0

    print('开始训练')
    use_sample_weights = params['use_return_weights']
    for epoch in range(1, params['num_epochs'] + 1):
        print(f"\n{'=' * 80}")
        print(f"Epoch {epoch}/{params['num_epochs']}")
        print(f"{'=' * 80}")

        train_loss, train_acc, _ = train_one_epoch(model, train_loader, criterion, optimizer, device, str(epoch), use_sample_weights)
        val_loss, val_acc, _ = validate(model, val_loader, criterion, device, epoch, use_sample_weights)
        scheduler.step()

        print('\n训练结果:')
        print(f'  Loss: {train_loss:.6f}')
        print(f'  Accuracy: {train_acc:.4f}')
        print('\n验证结果:')
        print(f'  Loss: {val_loss:.6f}')
        print(f'  Accuracy: {val_acc:.4f}')

        metrics_history['epoch'].append(epoch)
        metrics_history['train_loss'].append(float(train_loss))
        metrics_history['train_accuracy'].append(float(train_acc))
        metrics_history['val_loss'].append(float(val_loss))
        metrics_history['val_accuracy'].append(float(val_acc))

        if val_loss < best_loss:
            best_loss = val_loss
            best_accuracy = val_acc
            no_improve_count = 0
            ckpt = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_accuracy': val_acc,
                'val_loss': val_loss,
                'params': params,
                'model_params': {
                    'input_dim': params['input_dim'],
                    'num_channels': params['num_channels'],
                    'kernel_size': params['kernel_size'],
                    'dropout': params['dropout'],
                    'num_classes': params['num_classes'],
                    'pooling': params['pooling'],
                },
                'features': params['features'],
                'seq_len': params['seq_len'],
            }
            torch.save(ckpt, params['checkpoint_path'])
            torch.save(ckpt, params['best_model_path'])
            print(f"\n 保存最佳模型 (Accuracy: {best_accuracy:.4f}), Loss: {best_loss:.6f} -> {params['checkpoint_path']}")
        else:
            no_improve_count += 1
            print(f"\n 验证损失未降低，当前无改善次数: {no_improve_count}/{patience}")
            if no_improve_count >= patience:
                print(f"\n早停触发: 验证损失连续{patience}次未降低，停止训练")
                break

    print('训练结束')
    print(f'最佳验证损失: {best_loss:.6f}')
    print(f'最佳验证准确率: {best_accuracy:.4f}')
    print(f"实际训练轮数: {epoch}/{params['num_epochs']}")

    if params.get('enable_xgb_fusion', False):
        best_ckpt = torch.load(params['best_model_path'], map_location=device, weights_only=False)
        model.load_state_dict(best_ckpt['model_state_dict'], strict=True)
        model.eval()
        xgb_result = train_xgb_fusion(model, train_dataset, val_dataset, params, device)
        ckpt_path = params['best_model_path']
        ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
        ckpt['fusion'] = {
            'enabled': True,
            'type': 'tcn_xgb_prob_fusion',
            'xgb_model_path': params['xgb_model_path'],
            'tcn_weight': float(params.get('fusion_tcn_weight', 0.7)),
            'xgb_val_accuracy': float(xgb_result['val_accuracy']),
        }
        torch.save(ckpt, ckpt_path)

    save_training_metrics(metrics_history, params)
    plot_training_curves(metrics_history, params)
