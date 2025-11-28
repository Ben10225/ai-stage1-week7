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


class TitanicDataset(Dataset):

    def __init__(self, features: np.ndarray, labels: np.ndarray):
        # 將 NumPy 陣列轉換為 PyTorch 張量，並確保資料型別正確

        # 特徵 (X) 應為 float32
        self.X_data = torch.tensor(features, dtype=torch.float32)

        # 標籤 (y) 應為 float32，且為 [N, 1] 形狀
        self.y_data = torch.tensor(labels, dtype=torch.float32).unsqueeze(1)

        self._length = len(self.X_data)

    def __len__(self):
        # 回傳資料集中的總樣本數
        return self._length

    def __getitem__(self, index):
        # 回傳指定索引的特徵和標籤
        return self.X_data[index], self.y_data[index]


def data_preprocess(df):
    # 處理缺失值
    df["Age"] = df.groupby(["Pclass", "Sex"])["Age"].transform(
        lambda x: x.fillna(x.median())
    )

    # 編碼類別欄位
    # Sex: male=0, female=1
    df["Sex"] = df["Sex"].map({"male": 0, "female": 1})

    # Embarked: 用 one-hot encoding
    df = pd.get_dummies(df, columns=["Embarked"], drop_first=True)

    X = df[
        ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked_Q", "Embarked_S"]
    ].values
    y = df["Survived"].values

    # 標準化數值欄位 (Age, SibSp, Parch, Fare)
    scaler = StandardScaler()
    X[:, 2:6] = scaler.fit_transform(X[:, 2:6])

    # 確保 NumPy 陣列的型別正確
    X = X.astype(np.float32)
    y = y.astype(np.int64)

    return X, y


def task2():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    CSV_FILE_PATH = os.path.join(base_dir, "..", "source", "titanic.csv")
    full_df = pd.read_csv(CSV_FILE_PATH)

    # 資料預處理
    X, y = data_preprocess(full_df)

    # 1.劃分資料集
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_SEED, stratify=y
    )

    # 創建 Dataset 和 DataLoader
    train_dataset = TitanicDataset(X_train, y_train)
    test_dataset = TitanicDataset(X_test, y_test)

    BATCH_SIZE = 32
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    # 2.模型、損失函數和優化器初始化
    INPUT_SIZE = X.shape[1]

    model = NetWork(
        input_size=INPUT_SIZE,
        hidden_sizes=[20],
        output_size=1,
        activations=[nn.ReLU],
        output_activation=nn.Sigmoid,
    )

    loss_fn = nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    epochs = 50

    for _ in range(epochs):
        model.train()  # 設置模型為訓練模式
        total_loss = 0

        for X_batch, y_batch in train_loader:
            optimizer.zero_grad()  # 清除舊的梯度

            pred = model(X_batch)
            loss = loss_fn(pred, y_batch)

            loss.backward()
            optimizer.step()  # 更新權重

            total_loss += loss.item()

        # if (epoch + 1) % 10 == 0:
        #     print(
        #         f"Epoch [{epoch+1}/{epochs}], Avg. Loss: {total_loss / len(train_loader):.4f}"
        #     )

    model.eval()  # 設置模型為評估模式
    correct_predictions = 0
    total_samples = 0

    with torch.no_grad():  # 在評估時禁用梯度計算
        for X_batch, y_batch in test_loader:
            pred = model(X_batch)

            # 將機率 (0~1) 轉換為預測類別 (0 或 1)
            predicted_classes = (pred >= 0.5).float()

            # 計算正確的數量
            correct_predictions += (predicted_classes == y_batch).sum().item()
            total_samples += y_batch.size(0)

    accuracy = correct_predictions / total_samples
    print(f"Correct rate: {accuracy*100:.2f} %")
