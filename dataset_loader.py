import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset 
from sklearn.preprocessing import StandardScaler

class KeplerDataset(Dataset):
    def __init__(self, csv_file:str):
        self.data = pd.read_csv(csv_file)

        raw_labels = self.data.iloc[:,0].values
        self.labels = np.where((raw_labels == 1) | (raw_labels == 2), 1, 0)
        # New generated data uses 1=exoplanet and 0=non-exoplanet.
        # Older Kaggle-style data used 2=exoplanet, so keep that compatible.

        self.features = self.data.iloc[:, 1:].values

        # scale features
        scaler = StandardScaler()
        self.features = scaler.fit_transform(self.features)

        #1d data expanded on 1 axis
        self.features = np.expand_dims(self.features, 1)

        # Number of Samples
    def __len__(self) -> int:
        return len(self.labels)
        
        # Fetch Sample
    def __getitem__(self, idx:int):
            #input
        x = torch.tensor(self.features[idx], dtype=torch.float32)
            #output
        y = torch.tensor(self.labels[idx], dtype=torch.float32)

            # y must be a vector for torch to learn
        return x, y.unsqueeze(0)

if __name__ == "__main__":
    dataset = KeplerDataset("Data/exoTrain.csv")   
    print(f"Total samples loaded: {len(dataset)}")
    # First Sample
    x, y = dataset[0]                              
    print(f"Shape of one light‑curve tensor : {x.shape}")   
    print(f"Corresponding label (0=none, 1=planet): {y.item()}")   
