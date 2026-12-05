import os
from infer import infer
from train import train

features = [
    "ask_diff10",
    "ma_intst",
    "ca_intst",
    "asize_rate1",
    "bsize5",
    "cb_intst",
    "bsize_rate1",
    "wap_diff",
    "ma_ind",
    "asize2",
    "la_intst",
    "cb_ind",
    "net_acc",
    "bsize4",
    "bid_diff10",
    "mb_ind",
    "totalbsize",
    "bsize3",
    "bsize2",
    "bsize7",
    "la_acc",
    "mb_intst",
    "bid_diff1",
    "imbalance",
    "lb_acc",
    "asize4",
    "asize1",
    "lb_ind",
    "lb_intst",
    "bsize1",
    "ask_diff1",
    "net_order_flow",
    "asize3",
    "ca_ind",
    "totalasize",
    "la_ind",
    "asize5"
]
params = {
    # 设备
    'gpu_id': 0,
    # 数据
    'h5_path': '../Data_vision/videos_label_20.h5',  # 预处理的视频 HDF5 文件
    'sym_ids': list(range(5)),
    'train_date_range': (0, 120),    # date 0-95: random split into train/val
    # 'test_date_range':  (96, 120),  # date 96-119: held-out test set
    'features': features,
    'price_col': 'midprice',
    'seq_len': 100,
    'stride': 1,              # 滑窗步长（<seq_len 时重叠，=seq_len 时非重叠）
    'frame_len': 25,           # ticks per frame (window size)
    'frame_stride': 5,        # sliding step between frames: 帧数=1+(100-25)//5=16
    'n_bins': 8,
    'label_col': 'label_20',   # label_5 / label_10 / label_20 / label_40 / label_60
    'train_val_split': 0.8,
    'patience': 5,
    # 模型类型
    'image_size': 8,
    'patch_size': 2,
    'frame_patch_size': 2,     # 必须整除 frames
    'channels': len(features),            # 自动设置: len(features)
    'dim': 64,
    'spatial_depth': 2,
    'temporal_depth': 2,
    'heads': 3,
    'mlp_dim': 256,
    'dropout': 0.3,
    'emb_dropout': 0.0,
    'pool': 'cls',
    'num_classes': 3,
    # Loss 权重(0,1,2)分布权重
    'loss_weights': [1.0, 1.0, 1.0], 
    # 训练
    'batch_size': 256,
    'num_epochs': 50,
    'learning_rate': 1e-4,
    'weight_decay': 1e-4,
    'num_workers': 0,  # 临时改为 0 排查多进程问题
    'random_seed': 42,
    'num_cache_blocks': 4,
    # 保存路径
    'checkpoint_dir': 'checkpoints',
    'checkpoint_classification_dir': 'checkpoints/vivit',
    'checkpoint_path': 'checkpoints/vivit/best_checkpoint_20.pt',
    'best_model_path': 'best_model_20.pt',
    'output_dir': 'results',
    'metric_dir': 'metrics',
    'metric_classification_dir': 'metrics/vivit',
    'curves_path': 'metrics/vivit/training_curves_20_max.png',
    'train_csv_path': 'metrics/vivit/training_metrics_20_max.csv',
    'train_json_path': 'metrics/vivit/training_metrics_20_max.json',
}
params['channels'] = len(params['features'])  # 自动与 features 保持一致
params['frames'] = (params['seq_len'] - params['frame_len']) // params['frame_stride'] + 1  # 帧数


def main():
    os.makedirs(params['checkpoint_classification_dir'], exist_ok=True)
    os.makedirs(params['metric_classification_dir'],     exist_ok=True)

    train(params)
    infer(params)
  


if __name__ == '__main__':
    main()