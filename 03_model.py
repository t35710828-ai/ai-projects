import pandas as pd
from surprise import Dataset, Reader, SVD, SVDpp
from surprise.model_selection import train_test_split
from surprise import accuracy
import time
import statistics

print("=" * 50)
print("协同过滤模型训练")
print("=" * 50)

# 1. 加载数据
ratings = pd.read_csv("data/ratings.csv")
print(f"评分数据: {len(ratings)} 条")

# 2. 转换为 Surprise 格式
reader = Reader(rating_scale=(1, 5))
data = Dataset.load_from_df(ratings[["user_id", "book_id", "rating"]], reader)

# 3. 划分训练集/测试集
trainset, testset = train_test_split(data, test_size=0.2, random_state=42)
print(f"训练集: {trainset.n_ratings} 条 | 测试集: {len(testset)} 条")

# 4. 全局均值基准线
global_mean = ratings["rating"].mean()
baseline_errors = [(r - global_mean) ** 2 for r in ratings["rating"]]
baseline_rmse = statistics.mean(baseline_errors) ** 0.5
print(f"\n全局均值基准 RMSE: {baseline_rmse:.4f}")

# 5. 训练 SVD
print("\n--- SVD ---")
svd = SVD(n_factors=100, n_epochs=20, random_state=42)
start = time.time()
svd.fit(trainset)
svd_time = time.time() - start
predictions_svd = svd.test(testset)
rmse_svd = accuracy.rmse(predictions_svd)
print(f"训练耗时: {svd_time:.1f}s | RMSE: {rmse_svd:.4f} | 提升: {(baseline_rmse-rmse_svd)/baseline_rmse*100:.1f}%")

# 6. 训练 SVDpp
print("\n--- SVDpp ---")
svdpp = SVDpp(n_factors=50, n_epochs=10, random_state=42)
start = time.time()
svdpp.fit(trainset)
svdpp_time = time.time() - start
predictions_pp = svdpp.test(testset)
rmse_pp = accuracy.rmse(predictions_pp)
print(f"训练耗时: {svdpp_time:.1f}s | RMSE: {rmse_pp:.4f} | 提升: {(baseline_rmse-rmse_pp)/baseline_rmse*100:.1f}%")

print("\n" + "=" * 50)
print("模型对比")
print("=" * 50)
print(f"{'模型':<12} {'RMSE':<8} {'相对基准提升'}")
print(f"{'全局均值':<12} {baseline_rmse:<8.4f} {'-'}")
print(f"{'SVD':<12} {rmse_svd:<8.4f} {(baseline_rmse-rmse_svd)/baseline_rmse*100:>+.1f}%")
print(f"{'SVDpp':<12} {rmse_pp:<8.4f} {(baseline_rmse-rmse_pp)/baseline_rmse*100:>+.1f}%")
