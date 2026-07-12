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
    

def CSV_loader(Dataset_path, logger, categorical_cols=[], feature_cols=[], label_cols=[]):

    df = pd.read_csv(Dataset_path)

    # one-hot encoding
    df_encoded = pd.get_dummies(df, columns=categorical_cols)
    logger.debug("Dataset columns type: \n%s", df_encoded.dtypes)

    if feature_cols == [] and label_cols == []:
        # features
        X = df_encoded.iloc[:, :-1].astype('float32').values  
        # label
        y = df_encoded.iloc[:, -1].astype('float32').values 
    else:
        # features
        X = df_encoded[feature_cols].astype("float32").values
        # label
        y = df_encoded[label_cols].astype("float32").values
       
    logger.debug("Dataset  input type: %s, shape: %s", X.dtype, X.shape)
    logger.debug("Dataset output type: %s, shape: %s", y.dtype, y.shape)

    X, X_test, y, y_test = train_test_split(
        X, y, test_size=0.1, random_state=42, shuffle=True
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.1, random_state=42, shuffle=True
    )

    train_dataset = CSVDataset(X_train, y_train)
    vaild_dataset = CSVDataset(X_val, y_val)
    test_dataset = CSVDataset(X_test, y_test)

    return train_dataset, vaild_dataset, test_dataset