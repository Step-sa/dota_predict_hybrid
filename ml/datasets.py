# ml/datasets.py
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset


class TabularDataset:

    def __init__(self, data: pd.DataFrame, name: str, description: str = ""):
        self.name = name
        self.description = description

        self.match_ids = data['match_id'].values
        self.target = data['radiant_win'].astype(int).values

        features_df = data.drop(columns=['match_id', 'radiant_win'])
        features_df = features_df.reindex(sorted(features_df.columns), axis=1)

        self.data = features_df.values
        self.feature_names = features_df.columns.tolist()

    @property
    def shape(self):
        return self.data.shape


class MultiInputDataset(Dataset):
    def __init__(self, X_ts: np.ndarray, X_tab: np.ndarray, y: np.ndarray):
        self.X_ts = torch.FloatTensor(X_ts)
        self.X_tab = torch.FloatTensor(X_tab)
        self.y = torch.FloatTensor(y).view(-1, 1)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X_ts[idx], self.X_tab[idx], self.y[idx]