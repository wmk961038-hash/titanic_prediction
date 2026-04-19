import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix

# -------------------------------
# 1. 读取数据
# -------------------------------
file_path = './data/train.csv'
data = pd.read_csv(file_path)

# -------------------------------
# 2. 特征工程与缺失值处理
# -------------------------------
# 选择特征列
feature_cols = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare']

# 将性别映射为数值
data['Sex'] = data['Sex'].map({'male': 1, 'female': 0})

# 处理缺失值：Age 和 Fare 用中位数填充
data['Age'].fillna(data['Age'].median(), inplace=True)
data['Fare'].fillna(data['Fare'].median(), inplace=True)

# 提取特征和标签
X = data[feature_cols].values.astype(np.float32)
y = data['Survived'].values.astype(np.float32).reshape(-1, 1)

# -------------------------------
# 3. 划分训练集和验证集
# -------------------------------
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

# -------------------------------
# 4. 标准化特征（只使用训练集的统计量）
# -------------------------------
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)

# 转换为 PyTorch 张量
X_train_tensor = torch.tensor(X_train_scaled, dtype=torch.float32)
y_train_tensor = torch.tensor(y_train, dtype=torch.float32)
X_val_tensor = torch.tensor(X_val_scaled, dtype=torch.float32)
y_val_tensor = torch.tensor(y_val, dtype=torch.float32)

# 创建 DataLoader
batch_size = 32
train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
val_dataset = TensorDataset(X_val_tensor, y_val_tensor)
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

# -------------------------------
# 5. 定义神经网络模型
# -------------------------------
class TitanicNN(nn.Module):
    def __init__(self, input_dim):
        super(TitanicNN, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.BatchNorm1d(64),
            nn.Dropout(0.2),

            nn.Linear(64, 32),
            nn.ReLU(),
            nn.BatchNorm1d(32),
            nn.Dropout(0.2),

            nn.Linear(32, 16),
            nn.ReLU(),

            nn.Linear(16, 1),
            nn.Sigmoid()   # 输出 0~1 的概率
        )

    def forward(self, x):
        return self.net(x)

input_dim = len(feature_cols)
model = TitanicNN(input_dim)

# 选择设备
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

# -------------------------------
# 6. 定义损失函数和优化器
# -------------------------------
criterion = nn.BCELoss()   # 二元交叉熵损失
optimizer = optim.Adam(model.parameters(), lr=0.001)

# -------------------------------
# 7. 训练循环
# -------------------------------
num_epochs = 150
train_losses = []
val_losses = []

for epoch in range(num_epochs):
    # 训练阶段
    model.train()
    epoch_train_loss = 0.0
    for X_batch, y_batch in train_loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        optimizer.zero_grad()
        outputs = model(X_batch)
        loss = criterion(outputs, y_batch)
        loss.backward()
        optimizer.step()
        epoch_train_loss += loss.item() * X_batch.size(0)

    epoch_train_loss /= len(train_loader.dataset)
    train_losses.append(epoch_train_loss)

    # 验证阶段
    model.eval()
    epoch_val_loss = 0.0
    with torch.no_grad():
        for X_batch, y_batch in val_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            epoch_val_loss += loss.item() * X_batch.size(0)
    epoch_val_loss /= len(val_loader.dataset)
    val_losses.append(epoch_val_loss)

    if (epoch + 1) % 20 == 0:
        print(f"Epoch {epoch+1}/{num_epochs} - Train Loss: {epoch_train_loss:.4f}, Val Loss: {epoch_val_loss:.4f}")

# -------------------------------
# 8. 评估模型
# -------------------------------
model.eval()
with torch.no_grad():
    val_outputs = model(X_val_tensor.to(device)).cpu().numpy()
    val_preds = (val_outputs >= 0.5).astype(np.float32)

accuracy = accuracy_score(y_val, val_preds)
cm = confusion_matrix(y_val, val_preds)
print(f"\n验证集准确率: {accuracy:.4f}")
print("混淆矩阵:")
print(cm)

# -------------------------------
# 9. 可选：对测试集进行预测（如果有 test.csv）
# -------------------------------
# 如果存在测试集文件，可以类似地读取、预处理、预测并保存结果
# test_data = pd.read_csv('./data/test.csv')
# ... 同样的特征工程 ...
# X_test = test_data[feature_cols].values.astype(np.float32)
# X_test_scaled = scaler.transform(X_test)
# X_test_tensor = torch.tensor(X_test_scaled, dtype=torch.float32).to(device)
# with torch.no_grad():
#     test_outputs = model(X_test_tensor).cpu().numpy()
#     test_preds = (test_outputs >= 0.5).astype(np.int32).flatten()
# submission = pd.DataFrame({'PassengerId': test_data['PassengerId'], 'Survived': test_preds})
# submission.to_csv('submission.csv', index=False)