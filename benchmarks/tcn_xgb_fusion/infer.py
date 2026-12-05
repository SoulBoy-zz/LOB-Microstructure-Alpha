import os
from collections import Counter

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from dataset import TickDataset
from model import TCNClassification
from xgb_fusion import build_xgb_window_features, fuse_probabilities, load_xgb_fusion_model


def infer(params):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    val_dataset = TickDataset(
        data_path=params['val_data_path'],
        features=params['features'],
        seq_len=params['seq_len'],
        label_col=params['label_col'],
    )

    ckpt = torch.load(params['best_model_path'], map_location=device, weights_only=False)
    model = TCNClassification(**ckpt['model_params']).to(device)
    model.load_state_dict(ckpt['model_state_dict'], strict=True)
    model.eval()
    fusion_cfg = ckpt.get('fusion', {})
    use_fusion = bool(fusion_cfg.get('enabled', False))
    xgb_model = load_xgb_fusion_model(fusion_cfg.get('xgb_model_path', '')) if use_fusion else None
    tcn_weight = float(fusion_cfg.get('tcn_weight', params.get('fusion_tcn_weight', 0.7)))

    loader = DataLoader(
        val_dataset,
        batch_size=params['batch_size'],
        shuffle=False,
        num_workers=params['num_workers'],
    )

    label_col = params['label_col']
    all_preds = []
    all_labels = []
    all_indices = []
    all_entry_prices = []
    all_future_prices = []
    all_prob_0 = []
    all_prob_1 = []
    all_prob_2 = []
    all_tcn_prob_0 = []
    all_tcn_prob_1 = []
    all_tcn_prob_2 = []

    with torch.no_grad():
        for batch in loader:
            x = batch['features'].to(device=device, dtype=torch.float32)
            y = batch['label'].numpy()
            indices = batch['index'].numpy()
            logits = model(x)
            tcn_probs = torch.softmax(logits, dim=1).cpu().numpy()
            probs = tcn_probs
            if xgb_model is not None:
                xgb_features = build_xgb_window_features(model, batch['features'].numpy(), device=device, batch_size=len(batch['features']))
                xgb_probs = xgb_model.predict_proba(xgb_features)
                probs = fuse_probabilities(tcn_probs, xgb_probs, tcn_weight)
            preds = logits.argmax(dim=1).cpu().numpy()
            if xgb_model is not None:
                preds = probs.argmax(axis=1)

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
            all_tcn_prob_0.extend(tcn_probs[:, 0].tolist())
            all_tcn_prob_1.extend(tcn_probs[:, 1].tolist())
            all_tcn_prob_2.extend(tcn_probs[:, 2].tolist())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_indices = np.array(all_indices)
    all_entry_prices = np.array(all_entry_prices)
    all_future_prices = np.array(all_future_prices)
    all_prob_0 = np.array(all_prob_0)
    all_prob_1 = np.array(all_prob_1)
    all_prob_2 = np.array(all_prob_2)

    acc = (all_preds == all_labels).mean() if len(all_preds) > 0 else 0.0
    pred_dist = Counter(all_preds.tolist())
    label_dist = Counter(all_labels.tolist())
    total_preds = len(all_preds)

    print('\n' + '=' * 60)
    print('VALIDATION SET EVALUATION')
    print(f'  样本数: {total_preds}')
    print(f'  Accuracy: {acc:.4f}')
    print('\n  预测分布:')
    print(f"    类别 0 (跌): {pred_dist.get(0,0):>8} ({(pred_dist.get(0,0)/total_preds*100 if total_preds else 0):>5.2f}%)")
    print(f"    类别 1 (平): {pred_dist.get(1,0):>8} ({(pred_dist.get(1,0)/total_preds*100 if total_preds else 0):>5.2f}%)")
    print(f"    类别 2 (涨): {pred_dist.get(2,0):>8} ({(pred_dist.get(2,0)/total_preds*100 if total_preds else 0):>5.2f}%)")
    print('\n  真实分布:')
    print(f"    类别 0 (跌): {label_dist.get(0,0):>8} ({(label_dist.get(0,0)/total_preds*100 if total_preds else 0):>5.2f}%)")
    print(f"    类别 1 (平): {label_dist.get(1,0):>8} ({(label_dist.get(1,0)/total_preds*100 if total_preds else 0):>5.2f}%)")
    print(f"    类别 2 (涨): {label_dist.get(2,0):>8} ({(label_dist.get(2,0)/total_preds*100 if total_preds else 0):>5.2f}%)")
    print('=' * 60)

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
        'tcn_p_down': all_tcn_prob_0,
        'tcn_p_hold': all_tcn_prob_1,
        'tcn_p_up': all_tcn_prob_2,
        'mid_t': all_entry_prices,
        'mid_tn': all_future_prices,
    })
    infer_df.to_csv(csv_path, index=False)
    print(f'推理结果 CSV 已保存: {csv_path}')

    return {
        'accuracy': acc,
        'pred_dist': dict(pred_dist),
        'label_dist': dict(label_dist),
        'csv_path': csv_path,
    }
