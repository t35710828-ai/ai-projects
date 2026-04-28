import torch
import torch.nn as nn
import pandas as pd
import numpy as np

# 1. 加载数据
ratings = pd.read_csv("data/ratings.csv")

# 2. 编码 user_id 和 book_id
user_ids = ratings["user_id"].unique()
book_ids = ratings["book_id"].unique()

user2idx = {u: i for i, u in enumerate(user_ids)}
book2idx = {b: i for i, b in enumerate(book_ids)}

ratings["user_idx"] = ratings["user_id"].map(user2idx)
ratings["book_idx"] = ratings["book_id"].map(book2idx)

num_users = len(user_ids)
num_books = len(book_ids)

print(f"用户数: {num_users}, 书数: {num_books}")

# 3. 手动划分训练集/测试集（不用sklearn）
np.random.seed(42)
mask = np.random.rand(len(ratings)) < 0.8
train_data = ratings[mask]
test_data = ratings[~mask]

print(f"训练集: {len(train_data)}, 测试集: {len(test_data)}")

# 4. 定义神经网络模型
class NCF(nn.Module):
 def __init__(self, num_users, num_books, embed_dim=64):
  super().__init__()
  self.user_embed = nn.Embedding(num_users, embed_dim)
  self.book_embed = nn.Embedding(num_books, embed_dim)
 
  self.fc = nn.Sequential(
 nn.Linear(embed_dim * 2, 128),
 nn.ReLU(),
 nn.Linear(128, 64),
 nn.ReLU(),
 nn.Linear(64, 1)
 )
 
 def forward(self, user_idx, book_idx):
  user_vec = self.user_embed(user_idx)
  book_vec = self.book_embed(book_idx)
  x = torch.cat([user_vec, book_vec], dim=1)
  return self.fc(x).squeeze()

# 5. 准备训练数据
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"设备: {device}")

model = NCF(num_users, num_books).to(device)

train_user = torch.LongTensor(train_data["user_idx"].values).to(device)
train_book = torch.LongTensor(train_data["book_idx"].values).to(device)
train_rating = torch.FloatTensor(train_data["rating"].values).to(device)

test_user = torch.LongTensor(test_data["user_idx"].values).to(device)
test_book = torch.LongTensor(test_data["book_idx"].values).to(device)
test_rating = torch.FloatTensor(test_data["rating"].values).to(device)

 #6. 训练（优化版）
optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)
criterion = nn.MSELoss()

batch_size = 2048
epochs = 20

for epoch in range(epochs):
 model.train()
 
 perm = torch.randperm(len(train_user))
 train_user_shuffled = train_user[perm]
 train_book_shuffled = train_book[perm]
 train_rating_shuffled = train_rating[perm]
 
 total_loss = 0
 num_batches = 0
 for i in range(0, len(train_user), batch_size):
  batch_user = train_user_shuffled[i:i+batch_size]
  batch_book = train_book_shuffled[i:i+batch_size]
  batch_rating = train_rating_shuffled[i:i+batch_size]
 
 optimizer.zero_grad()
 pred = model(batch_user, batch_book)
 loss = criterion(pred, batch_rating)
 loss.backward()
 optimizer.step()
 
 total_loss += loss.item()
 num_batches += 1
 
 scheduler.step()
 
 model.eval()
 with torch.no_grad():
  test_pred = model(test_user, test_book)
  test_rmse = torch.sqrt(criterion(test_pred, test_rating)).item()
 
 avg_loss = total_loss / num_batches
 print(f"Epoch {epoch+1}: Train Loss={avg_loss:.4f}, Test RMSE={test_rmse:.4f}")

print("训练完成！")
# 7. 保存模型
torch.save(model.state_dict(), "ncf_model.pt")
print("模型已保存到 ncf_model.pt")
