import pandas as pd
import torch
from torch.utils.data import Dataset
from sklearn.model_selection import train_test_split

class CSVDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]
    

def CSV_loader(Dataset_path, categorical_cols=[]):
    
    df = pd.read_csv(Dataset_path)

    # one-hot encoding
    df_encoded = pd.get_dummies(df, columns=categorical_cols)

    print(df_encoded.dtypes)

    X = df_encoded.iloc[:, :-1].astype('float32').values  # features
    y = df_encoded.iloc[:, -1].astype('int64').values   # label
    print(X.dtype, X.shape)
    print(y.dtype, y.shape)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, shuffle=True
    )

    train_dataset = CSVDataset(X_train, y_train)
    test_dataset = CSVDataset(X_test, y_test)

    return train_dataset, test_dataset