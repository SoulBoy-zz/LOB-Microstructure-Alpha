import os
from train import train
from infer import infer

features = [
    "ask_diff1", "ask_diff10", "bid_diff1", "bid_diff10", "cumspread", "imbalance", "spread1", "midprice",
    "ask1", "ask2", "ask3", "ask4", "ask5",
    "bid1", "bid2", "bid3", "bid4", "bid5",
    "asize1", "asize2", "asize3", "asize4", "asize5",
    "bsize1", "bsize2", "bsize3", "bsize4", "bsize5",
    "ca_intst", "cb_intst", "la_intst", "lb_intst", "ma_intst", "mb_intst",
    "ca_acc", "cb_acc", "la_acc", "lb_acc", "ma_acc", "mb_acc",
    "ca_ind", "cb_ind", "la_ind", "lb_ind", "ma_ind", "mb_ind",
    "asize_rate1", "bsize_rate1", "close", "totalasize", "totalbsize",
    "net_acc", "net_order_flow", "wap_diff",
]

params = {
    'gpu_id': 0,
    'data_dir': './data/2026train_set',
    'train_data_path': '../Data_vision/train_dataset_label20.h5',
    'val_data_path': '../Data_vision/val_dataset_label20.h5',
    'features': features,
    'seq_len': 100,
    'label_col': 'label_20',
    'fee_rate': 0.0001,
    'sym_ids': list(range(5)),
    'input_dim': len(features),
    'num_channels': [256, 256, 256],
    'kernel_size': 3,
    'dropout': 0.3,
    'pooling': 'last',
    'num_classes': 3,
    'batch_size': 1024,
    'num_epochs': 50,
    'learning_rate': 0.001,
    'weight_decay': 1e-4,
    'patience': 5,
    'num_workers': 0,
    'random_seed': 42,
    'use_class_weights': True,
    'use_return_weights': False,
    'return_weight_scale': 50.0,
    'checkpoint_dir': './checkpoints',
    'checkpoint_classification_dir': './checkpoints',
    'checkpoint_path': './checkpoints/tcn_classification_checkpoint.pth',
    'best_model_path': './best_model.pt',
    'enable_xgb_fusion': True,
    'fusion_tcn_weight': 0.7,
    'xgb_model_path': './checkpoints/tcn_xgb_fusion.pkl',
    'xgb_params': {
        'n_estimators': 300,
        'max_depth': 5,
        'learning_rate': 0.05,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
    },
    'output_dir': 'results',
    'metric_dir': './metrics',
    'metric_classification_dir': './metrics_classification',
    'curves_path': './metrics_classification/training_curves.png',
    'train_csv_path': './metrics_classification/train_history.csv',
    'train_json_path': './metrics_classification/train_history.json',
}


def main():
    os.makedirs(params['checkpoint_classification_dir'], exist_ok=True)
    os.makedirs(params['metric_classification_dir'], exist_ok=True)
    train(params)
    infer(params)


if __name__ == '__main__':
    main()
