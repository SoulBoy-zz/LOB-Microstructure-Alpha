import os
import numpy as np
import torch
from torch.utils.data import DataLoader
from collections import Counter
import pandas as pd

from dataset import TickDataset
from model import ViTClassification

def infer(params):
    """在验证集上执行推理，并保存预测结果 CSV。"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 加载验证集（train=False）
    val_dataset = TickDataset(
        data_path=params['data_path'],
        features=params['features'],
        seq_len=params['seq_len'],
        stride=params['stride'],
        label_col=params['label_col'],
        train=False,
        train_val_split=params['train_val_split'],
        random_seed=params['random_seed']
    )

    ckpt = torch.load(params['best_model_path'], map_location=device, weights_only=False)

    mp = ckpt['model_params']
    model = ViTClassification(**mp).to(device)
    model.load_state_dict(ckpt['model_state_dict'], strict=True)
    model.eval()

    loader = DataLoader(val_dataset, batch_size=params['batch_size'],
                        shuffle=False, num_workers=params['num_workers'])

    label_col = params['label_col']
     
    all_preds = []
    all_labels = []
    all_indices = []
    all_entry_prices = []
    all_future_prices = []
    all_prob_0 = []
    all_prob_1 = []
    all_prob_2 = []
     
    with torch.no_grad():
        for batch in loader:
            x = batch['features'].to(device=device, dtype=torch.float32)
            y = batch['label'].numpy()
            indices = batch['index'].numpy()
            logits = model(x)
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            preds = logits.argmax(dim=1).cpu().numpy()
             
            entry_prices = batch['entry_midprice'].numpy()
            future_prices = batch['future_midprice'].numpy()
             
            all_preds.extend(preds.tolist())
            all_labels.extend(y.tolist())
            all_indices.extend(indices.tolist())
            all_entry_prices.extend(entry_prices.tolist())
            all_future_prices.extend(future_prices.tolist())
            all_prob_0.extend(probs[:, 0].tolist())
            all_prob_1.extend(probs[:, 1].tolist())
            all_prob_2.extend(probs[:, 2].tolist())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_indices = np.array(all_indices)
    all_entry_prices = np.array(all_entry_prices)
    all_future_prices = np.array(all_future_prices)
    all_prob_0 = np.array(all_prob_0)
    all_prob_1 = np.array(all_prob_1)
    all_prob_2 = np.array(all_prob_2)
     
    # 打印统计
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

    output_dir = params.get('output_dir', 'results')
    os.makedirs(output_dir, exist_ok=True)

    csv_path = os.path.join(output_dir, f'infer_{label_col}.csv')
    infer_df = pd.DataFrame({
        'index': all_indices,
        'true_label': all_labels,
        'pred_label': all_preds,
        'p_down': all_prob_0,
        'p_hold': all_prob_1,
        'p_up': all_prob_2,
        'mid_t': all_entry_prices,
        'mid_tn': all_future_prices,
    })
    infer_df.to_csv(csv_path, index=False)
    print(f"推理结果 CSV 已保存: {csv_path}")

    return {
        'accuracy': acc,
        'pred_dist': dict(pred_dist),
        'label_dist': dict(label_dist),
        'csv_path': csv_path,
    }
