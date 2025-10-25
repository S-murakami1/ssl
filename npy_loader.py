import numpy as np
from pathlib import Path
from typing import Callable, Optional, List, Tuple
import torch
from torch.utils.data import Dataset
from PIL import Image
import matplotlib.pyplot as plt


class VolumeSliceFolder(Dataset):
    """
    3Dボリューム(.npy)のスライスを2D画像として扱うデータセット
    ImageFolderと等価なAPIを提供
    
    各.npyファイル(H, W, D)の各スライスを1枚の(H, W)画像として扱う
    """
    
    def __init__(self, root: str, transform: Optional[Callable] = None, 
                 slice_axis: int = 2):
        self.root = Path(root)
        self.transform = transform
        self.slice_axis = slice_axis
        
        # ボリューム情報とスライスインデックスを作成
        self.volume_info = self._scan_volumes()
        self.slice_indices = self._create_slice_indices()
        
    def _scan_volumes(self) -> List[Tuple[Path, int]]:
        """(ファイルパス, スライス数)のリストを作成"""
        volumes = []
        for npy_path in sorted(self.root.glob('**/*.npy')):
            volume = np.load(npy_path, mmap_mode='r')
            volumes.append((npy_path, volume.shape[self.slice_axis]))
        return volumes
    
    def _create_slice_indices(self) -> List[Tuple[int, int]]:
        """(ボリュームID, スライスID)のリストを作成"""
        indices = []
        for vol_idx, (_, num_slices) in enumerate(self.volume_info):
            for slice_idx in range(num_slices):
                indices.append((vol_idx, slice_idx))
        return indices
    
    def __len__(self) -> int:
        return len(self.slice_indices)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        vol_idx, slice_idx = self.slice_indices[idx]
        npy_path, _ = self.volume_info[vol_idx]
        
        # ボリュームを読み込んでスライスを取得
        volume = np.load(npy_path)
        if self.slice_axis == 0:
            slice_2d = volume[slice_idx, :, :]
        elif self.slice_axis == 1:
            slice_2d = volume[:, slice_idx, :]
        else:
            slice_2d = volume[:, :, slice_idx]
        
        # グレースケールをRGBに変換
        slice_2d = np.stack([slice_2d] * 3, axis=-1)
        
        # [0, 255]に正規化
        if slice_2d.max() <= 1.0:
            slice_2d = slice_2d * 255.0
        
        # PIL Imageに変換してtransformを適用
        image = Image.fromarray(slice_2d.astype(np.uint8))
        if self.transform is not None:
            image = self.transform(image)
        
        return image, 0
    
    def get_info(self):
        """データセット情報を表示"""
        print(f"Volumes: {len(self.volume_info)}, Slices: {len(self)}")