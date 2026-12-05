import os
import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

class TickDataset(Dataset):
    """ViT 用：从矩阵版 HDF5 读取样本。"""

    def __init__(self, data_path, features, seq_len, stride, label_col, train, train_val_split, random_seed, sym_ids=None, date_ids=None, block_id=None, num_blocks=1):
        self.data_path = data_path
        self.seq_len = seq_len
        self.stride = stride
        self.label_col = label_col
        self.random_seed = random_seed
        self.h5_path = data_path

        print('正在从 HDF5 构建 ViT 数据集...')
        with h5py.File(self.h5_path, 'r') as f:
            matrix_ds = f['matrix']
            label_ds = f['labels']
            entry_midprice_ds = f['entry_midprice']
            future_midprice_ds = f['future_midprice']
            # raw_features = list(f.attrs.get('features', []))
            # file_features = [x.decode('utf-8') if isinstance(x, bytes) else str(x) for x in raw_features]
            # self.entry_midprice_col = f.attrs.get('entry_midprice_col', 'midprice')
            # self.future_midprice_col = f.attrs.get('future_midprice_col', 'future_midprice')
            # stored_seq_len = int(f.attrs.get('seq_len', matrix_ds.shape[1]))
            total_samples = int(label_ds.shape[0])

            train_size = int(total_samples * train_val_split)
            if train:
                split_start = 0
                split_end = train_size
            else:
                split_start = train_size
                split_end = total_samples

            split_length = split_end - split_start
            if train and num_blocks > 1:
                block_edges = np.linspace(0, split_length, num_blocks + 1, dtype=np.int64)
                load_start = split_start + int(block_edges[block_id])
                load_end = split_start + int(block_edges[block_id + 1])
            else:
                load_start = split_start
                load_end = split_end

            self.base_index = load_start
            self.matrices = matrix_ds[load_start:load_end].astype(np.float32)
            self.labels = label_ds[load_start:load_end].astype(np.int64)
            self.entry_midprices = entry_midprice_ds[load_start:load_end].astype(np.float32)
            self.future_midprices = future_midprice_ds[load_start:load_end].astype(np.float32)

        # if stored_seq_len != self.seq_len:
        #     raise ValueError(f'seq_len mismatch: h5={stored_seq_len}, params={self.seq_len}')
        # if file_features and list(features) != file_features:
        #     raise ValueError('features mismatch between params and HDF5 file.')

        total_loaded = len(self.labels)
        self.indices = list(range(total_loaded))

        print(f"TickDataset (HDF5版): {len(self.indices)} samples")
        print(f"  数据文件: {self.h5_path}")
        print(f"  使用 label: {self.label_col}")
        print(f"  当前块起止: [{self.base_index}, {self.base_index + total_loaded})")

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        real_idx = self.indices[idx]
        matrix = self.matrices[real_idx]
        label = int(self.labels[real_idx])

        return {
            'features': torch.from_numpy(matrix).unsqueeze(0).to(torch.float32),
            'label': torch.tensor(label, dtype=torch.long),
            'entry_midprice': torch.tensor(self.entry_midprices[real_idx], dtype=torch.float32),
            'future_midprice': torch.tensor(self.future_midprices[real_idx], dtype=torch.float32),
            'index': self.base_index + real_idx,
        }