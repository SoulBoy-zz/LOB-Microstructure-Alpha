import os
from train import train
from infer import infer

features = [
    "ask_diff1", "ask_diff10", "bid_diff1", "bid_diff10", "cumspread", "imbalance", "spread1","midprice",
    # === 买卖价格（前五档）===
    "ask1", "ask2", "ask3", "ask4", "ask5",
    "bid1", "bid2", "bid3", "bid4", "bid5",
    # === 买卖量（前五档）===
    "asize1", "asize2", "asize3", "asize4", "asize5",
    "bsize1", "bsize2", "bsize3", "bsize4", "bsize5",
    # === 订单流强度 ===
    "ca_intst", "cb_intst", "la_intst", "lb_intst", "ma_intst", "mb_intst",
    # === 订单流加速度 ===
    "ca_acc", "cb_acc", "la_acc", "lb_acc", "ma_acc", "mb_acc",
    # === 订单流相对指标 ===
    "ca_ind", "cb_ind", "la_ind", "lb_ind", "ma_ind", "mb_ind",
    # === 总量与变化率 ===
    "asize_rate1", "bsize_rate1", "close", "totalasize", "totalbsize",
    # === 自研高阶特征（由 build_custom_features 生成）===
    "net_acc",  "net_order_flow",  "wap_diff"
]

params = {
    # 设备
    'gpu_id': 0,
    # 数据 (HDF5 格式)
    'data_path': '../Data_vision/matrices_label_20.h5',
    'features': features,
    'seq_len': 100,
    'stride': 1,          # 滑窗步长（<seq_len 时重叠，=seq_len 时非重叠）
    'label_col': 'label_20',   # label_5 / label_10 / label_20 / label_40 / label_60
    'train_val_split': 0.9,
    'fee_rate': 0.0001,
    'train_num_blocks': 4,
    # 模型
    'image_size': (100, len(features)),
    'patch_size': (5, len(features)),
    'channels': 1,
    'dim': 64,
    'depth': 2,
    'heads': 3,
    'mlp_dim': 256,
    'dropout': 0.1,
    'emb_dropout': 0.0,
    'pool': 'cls',
    'num_classes': 3,
    # 训练
    'batch_size': 1024,
    'num_epochs': 50,
    'learning_rate': 1e-4,
    'weight_decay': 1e-5,
    'loss_weights': [1.0, 1.0, 1.0], 
    'num_workers': 0,
    'random_seed': 42,
    'patience': 5,
    # 保存路径
    'checkpoint_dir': 'checkpoints',
    'checkpoint_classification_dir': 'checkpoints/vit',
    'checkpoint_path': 'checkpoints/vit/best_checkpoint.pt',
    'best_model_path': 'best_model_20.pt',
    'output_dir': 'results',
    'metric_dir': 'metrics',
    'metric_classification_dir': 'metrics/vit',
    'curves_path': 'metrics/vit/training_curves.png',
    'train_csv_path': 'metrics/vit/training_metrics.csv',
    'train_json_path': 'metrics/vit/training_metrics.json',
}


def main():
    os.makedirs(params['checkpoint_classification_dir'], exist_ok=True)
    os.makedirs(params['metric_classification_dir'],     exist_ok=True)

    #train(params)
    infer(params)
  


if __name__ == '__main__':
    main()