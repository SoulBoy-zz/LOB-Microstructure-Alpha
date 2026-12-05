import h5py
import numpy as np
import torch
from torch.utils.data import Dataset


class TickDataset(Dataset):
    def __init__(
        self,
        data_path,
        features,
        seq_len,
        label_col,
        use_return_weights=False,
        return_weight_scale=50.0,
    ):
        self.data_path = data_path
        self.features = list(features)
        self.seq_len = seq_len
        self.label_col = label_col
        self.h5_path = data_path
        self.use_return_weights = use_return_weights

        print('正在从 HDF5 构建 LSTM 数据集...')
        with h5py.File(self.h5_path, 'r') as f:
            matrix_ds = f['matrix']
            label_ds = f['labels']
            entry_midprice_ds = f['entry_midprice']
            future_midprice_ds = f['future_midprice']
            self.base_index = 0
            self.matrices = matrix_ds[:].astype('float32')
            self.labels = label_ds[:].astype('int64')
            self.entry_midprices = entry_midprice_ds[:].astype('float32')
            self.future_midprices = future_midprice_ds[:].astype('float32')

            stored_seq_len = int(f.attrs.get('seq_len', matrix_ds.shape[1]))
            raw_features = list(f.attrs.get('features', []))
            file_features = [x.decode('utf-8') if isinstance(x, bytes) else str(x) for x in raw_features]

        if stored_seq_len != self.seq_len:
            raise ValueError(f'seq_len mismatch: h5={stored_seq_len}, params={self.seq_len}')
        if file_features and list(features) != file_features:
            raise ValueError('features mismatch between params and HDF5 file.')

        total_loaded = len(self.labels)
        self.indices = list(range(total_loaded))

        if self.use_return_weights:
            y_t = 1.0 + self.entry_midprices
            y_tn = 1.0 + self.future_midprices
            ret_abs = np.abs((y_tn - y_t) / y_t)
            self.sample_weights = (1.0 + return_weight_scale * ret_abs).astype('float32')
            print(f'  收益权重范围: [{self.sample_weights.min():.3f}, {self.sample_weights.max():.3f}]')
        else:
            self.sample_weights = np.ones(total_loaded, dtype='float32')

        print(f'TickDataset (HDF5版): {len(self.indices)} samples')
        print(f'  数据文件: {self.h5_path}')
        print(f'  使用 label: {self.label_col}')
        print(f'  当前块起止: [{self.base_index}, {self.base_index + total_loaded})')

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        real_idx = self.indices[idx]
        matrix = self.matrices[real_idx]
        label = int(self.labels[real_idx])
        return {
            'features': torch.from_numpy(matrix).to(torch.float32),
            'label': torch.tensor(label, dtype=torch.long),
            'entry_midprice': torch.tensor(self.entry_midprices[real_idx], dtype=torch.float32),
            'future_midprice': torch.tensor(self.future_midprices[real_idx], dtype=torch.float32),
            'sample_weight': torch.tensor(self.sample_weights[real_idx], dtype=torch.float32),
            'index': self.base_index + real_idx,
        }
