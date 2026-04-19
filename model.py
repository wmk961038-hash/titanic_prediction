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

#处理缺失值
data['Age']=data['Age'].fillna(data['Age'].median())
# 提取特征和标签
X = data[feature_cols].values.astype(np.float32)
y = data['Survived'].values.astype(np.float32).reshape(-1, 1)

X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)


scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)

#转化为张量
X_train_tensor = torch.tensor(X_train_scaled, dtype=torch.float32)
y_train_tensor = torch.tensor(y_train, dtype=torch.float32)
X_val_tensor = torch.tensor(X_val_scaled, dtype=torch.float32)
y_val_tensor = torch.tensor(y_val, dtype=torch.float32)

#定义dataset
class mydataset():
    def __init__(self,X,y):
        self.X=X
        self.y=y
    def __len__(self):
        return len(self.X)
    def __getitem__(self,idx):
        return self.X[idx],self.y[idx]

#实例化数据集
Titanic_dataset = mydataset(X_train_tensor,y_train_tensor)

#创建train_loader便于操作数据
batch_number=32
dataloader=DataLoader(Titanic_dataset,batch_size=batch_number,shuffle=True)

#定义模型
class TitanicModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1=nn.Linear(6,36)
        self.fc2=nn.Linear(36,1)
        self.sigmoid=nn.Sigmoid()
    def forward(self,x):
        x=self.fc1(x)
        x=self.fc2(x)
        x=self.sigmoid(x)
        return x
model=TitanicModel()

#定义损失函数和优化器
crit=nn.BCELoss()
optimizer = optim.Adam(model.parameters(),lr=0.001)

#训练过程
num_epochs=100
for epoch in range(num_epochs):
    model.train()
    for batch_x, batch_y in dataloader:
        device = torch.device("cpu")
        batch_x=batch_x.to(device)
        batch_y=batch_y.to(device)
        optimizer.zero_grad()
        output=model(batch_x)
        loss=crit(output,batch_y)
        loss.backward()
        optimizer.step()
#保存模型
torch.save(model.state_dict(), 'model.pth')

#评估部分
model.eval()
all_preds = []
all_labels = []
with torch.no_grad():
    for batch_x, batch_y in dataloader:
        device = torch.device("cpu")
        batch_x=batch_x.to(device)
        batch_y=batch_y.to(device)
        output=model(batch_x)
        prediction=(output>0.5).int()
        all_preds.extend(prediction.cpu().numpy())
        all_labels.extend(batch_y.cpu().numpy())
acc = accuracy_score(all_labels, all_preds)
print(acc)