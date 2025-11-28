import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import os
from py.network import NetWork
import torch.nn as nn

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)


class WeightPredictionDataset(Dataset):
    def __init__(self, features: np.ndarray, labels: np.ndarray):

        # 立即將 NumPy 陣列轉換為 PyTorch 張量
        self.X_data = torch.tensor(features, dtype=torch.float32)
        self.y_data = torch.tensor(labels, dtype=torch.float32)

        # 確保標籤是 [N, 1] 形狀
        if self.y_data.ndim == 1:
            self.y_data = self.y_data.unsqueeze(1)

        self._length = len(self.X_data)

    def __len__(self):
        # 回傳資料集中的總樣本數
        return self._length

    def __getitem__(self, index):
        # 回傳資料集中的總樣本數
        return self.X_data[index], self.y_data[index]


def encode_gender(df):
    df["Gender"] = df["Gender"].map({"Male": 1, "Female": 0})
    return df.dropna()


def inverse_transform_weight(
    scaler: StandardScaler, scaled_weight: np.ndarray
) -> np.ndarray:
    # 用儲存的 scaler 將標準化後的 Weight 數值還原
    # 創建一個全零的 Height 欄位作為佔位符
    dummy_height = np.zeros_like(scaled_weight)
    # 合併
    combined_data = np.hstack((dummy_height, scaled_weight))
    # 執行還原，只取第二欄 (Weight)
    original_data = scaler.inverse_transform(combined_data)
    return original_data[:, 1]


def task1():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    CSV_FILE_PATH = os.path.join(base_dir, "..", "source", "gender-height-weight.csv")
    full_df = pd.read_csv(CSV_FILE_PATH)

    # 1.劃分資料集
    train_df, test_df = train_test_split(
        full_df,
        test_size=0.2,
        random_state=RANDOM_SEED,
        shuffle=True,
    )

    # 2.編碼性別
    train_df = encode_gender(train_df)
    test_df = encode_gender(test_df)

    # 3.標準化
    scaler = StandardScaler()

    # 對訓練集進行 fit_transform (取得均值和標準差)
    train_df_scaled = train_df.copy()  # 使用 copy 確保操作安全
    train_df_scaled[["Height", "Weight"]] = scaler.fit_transform(
        train_df[["Height", "Weight"]]
    )

    # 對測試集進行 transform (使用訓練集的均值和標準差)
    test_df_scaled = test_df.copy()  # 使用 copy 確保操作安全
    test_df_scaled[["Height", "Weight"]] = scaler.transform(
        test_df[["Height", "Weight"]]
    )

    # 4.建立 Dataset 和 DataLoader
    # 提取 NumPy 陣列
    train_features = train_df_scaled[["Height", "Gender"]].to_numpy()
    train_labels = train_df_scaled["Weight"].to_numpy().reshape(-1, 1)

    test_features = test_df_scaled[["Height", "Gender"]].to_numpy()
    test_labels = test_df_scaled["Weight"].to_numpy().reshape(-1, 1)

    # 建立 Dataset 實例 (傳入 NumPy 陣列)
    train_dataset = WeightPredictionDataset(train_features, train_labels)
    test_dataset = WeightPredictionDataset(test_features, test_labels)

    # 訓練集 DataLoader (需要打亂)
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

    # 測試集 DataLoader (不需要打亂)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

    model = NetWork(
        input_size=2,
        hidden_sizes=[16],
        output_size=1,
        activations=[nn.ReLU],
        output_activation=None,
    )

    loss_fn = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    epochs = 5

    for _ in range(epochs):
        for X, y in train_loader:
            optimizer.zero_grad()
            pred = model(X)
            loss = loss_fn(pred, y)
            loss.backward()
            optimizer.step()

    model.eval()
    errors = []

    with torch.no_grad():
        for X, y in test_loader:
            pred = model(X)

            # 反標準化
            pred_orig = inverse_transform_weight(scaler, pred.cpu().numpy())
            y_orig = inverse_transform_weight(scaler, y.cpu().numpy())

            errors.extend(np.abs(pred_orig - y_orig).flatten())

    avg_error = np.mean(errors)
    print(f"Average prediction error: {avg_error:.2f} pounds")
