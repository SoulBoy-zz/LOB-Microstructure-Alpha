import torch
from torch.utils.data import Dataset
import h5py
import numpy as np

class TickDataset(Dataset):
    """ViViT 用：从 HDF5 直接加载预处理好的视频数据
    
    HDF5 中存储的是 100-tick 窗口生成的视频
    
    Args:
        h5_path: HDF5 文件路径（每个样本 = 100 ticks 对应的视频）
        label_col: 选择使用哪个 label ('label_5'/'label_10'/'label_20'/'label_40'/'label_60')
        train: True=训练集，False=验证集
        train_val_split: 训练/验证集划分比例
        num_cache_blocks: 将当前数据集切成多少个缓存块
    """
    
    def __init__(self,h5_path,label_col,train,train_val_split, random_seed,num_cache_blocks): 
        self.h5_path = h5_path
        print(f"正在读取 HDF5 元数据: {h5_path}")
        with h5py.File(h5_path, 'r') as f:
            total_samples = f.attrs['n_samples']
            self.n_channels = f.attrs['n_channels']
            self.n_bins = f.attrs['n_bins']
            self.seq_len = f.attrs['seq_len']  # 100
            self.frame_len = f.attrs['frame_len']
            self.frame_stride = f.attrs['frame_stride']
            self.frames = f.attrs['frames']
            self.label_col = f.attrs['label_col']  # 单个 label
            storage_dtype = f.attrs.get('storage_dtype', 'float32')
            self.storage_scale = float(f.attrs.get('storage_scale', 1.0))
            self.storage_dtype = str(storage_dtype)
        
        # 划分训练/验证集
        train_size = int(total_samples * train_val_split)
        if train:
            self.indices = list(range(train_size))
        else:
            self.indices = list(range(train_size, total_samples))
        
        self.num_cache_blocks = num_cache_blocks
        self.cache_size = (len(self.indices) + self.num_cache_blocks - 1) // self.num_cache_blocks
        self.cache_videos = None
        self.cache_labels = None
        self.cache_start = -1
        
        print(f"  TickDataset: {len(self.indices)} videos")
        print(f"  使用 label: {self.label_col}")
        print(f"  缓存块数: {self.num_cache_blocks}")
        print(f"  每个视频: {self.frames} 帧 × ({self.n_channels}, {self.n_bins}, {self.n_bins})")
    
    def _load_cache(self, real_idx):
        block_idx = real_idx // self.cache_size
        self.cache_start = block_idx * self.cache_size
        cache_end = min(self.cache_start + self.cache_size,
                       self.indices[-1] + 1 if self.indices else 0)
        with h5py.File(self.h5_path, 'r') as f:
            self.cache_videos = f['videos'][self.cache_start:cache_end]
            self.cache_labels = f['labels'][self.cache_start:cache_end]
            if self.storage_dtype == 'uint8':
                self.cache_videos = self.cache_videos.astype(np.float32) / self.storage_scale
            else:
                self.cache_videos = self.cache_videos.astype(np.float32)
     
    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        real_idx = self.indices[idx]
        if not (self.cache_start <= real_idx < self.cache_start + len(self.cache_videos) if self.cache_videos is not None else False):
            self._load_cache(real_idx)
        cache_idx = real_idx - self.cache_start
        video = self.cache_videos[cache_idx]
        label = int(self.cache_labels[cache_idx])
         
        return {
            'features': torch.from_numpy(video),
            'label': torch.tensor(label, dtype=torch.long),
        }