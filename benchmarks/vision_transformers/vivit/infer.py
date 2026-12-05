import numpy as np
import torch
from torch.utils.data import DataLoader
from collections import Counter

from dataset import TickDataset
from model import VivitClassification


def infer(params):
    """输出验证集的预测分布和真实分布"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 加载验证集（train=False）
    val_dataset = TickDataset(
        h5_path=params['h5_path'],
        label_col=params['label_col'],
        train=False,
        train_val_split=params['train_val_split'],
        random_seed=params['random_seed'],
        num_cache_blocks=params['num_cache_blocks']
    )

    ckpt = torch.load(params['best_model_path'], map_location=device, weights_only=False)

    mp = ckpt['model_params']
    model = VivitClassification(**mp).to(device)
    model.load_state_dict(ckpt['model_state_dict'], strict=True)
    model.eval()

    loader = DataLoader(val_dataset, batch_size=params['batch_size'],
                        shuffle=False, num_workers=params['num_workers'])

    all_preds = []
    all_labels = []
    with torch.no_grad():
        for batch in loader:
            x = batch['features'].to(device)
            y = batch['label'].numpy()
            logits = model(x)
            preds = logits.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds.tolist())
            all_labels.extend(y.tolist())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    acc = (all_preds == all_labels).mean()
    pred_dist = Counter(all_preds.tolist())
    label_dist = Counter(all_labels.tolist())

    total_preds = len(all_preds)
    print("\n" + "="*60)
    print("VALIDATION SET EVALUATION")
    print(f"  样本数: {total_preds}")
    print(f"  Accuracy: {acc:.4f}")
    print(f"\n  预测分布:")
    print(f"    类别 0 (跌): {pred_dist.get(0,0):>8} ({pred_dist.get(0,0)/total_preds*100:>5.2f}%)")
    print(f"    类别 1 (平): {pred_dist.get(1,0):>8} ({pred_dist.get(1,0)/total_preds*100:>5.2f}%)")
    print(f"    类别 2 (涨): {pred_dist.get(2,0):>8} ({pred_dist.get(2,0)/total_preds*100:>5.2f}%)")
    print(f"\n  真实分布:")
    print(f"    类别 0 (跌): {label_dist.get(0,0):>8} ({label_dist.get(0,0)/total_preds*100:>5.2f}%)")
    print(f"    类别 1 (平): {label_dist.get(1,0):>8} ({label_dist.get(1,0)/total_preds*100:>5.2f}%)")
    print(f"    类别 2 (涨): {label_dist.get(2,0):>8} ({label_dist.get(2,0)/total_preds*100:>5.2f}%)")
    print("="*60)

    return {
        'accuracy': acc,
        'pred_dist': dict(pred_dist),
        'label_dist': dict(label_dist)
    }
