from torch.utils.data import Dataset
import ast
import numpy as np
import torch



class sparse_dataset(Dataset):
    def __init__(self, data_path:str) -> None:
        super().__init__()
        self.data = np.load(data_path)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        # 获取序列
        sequence = self.data[index]
        # 转化为tensor并转换为float类型
        sequence = torch.tensor(sequence, dtype=torch.float).to(self.device)
        # 返回
        return sequence



# 加载本地数据

