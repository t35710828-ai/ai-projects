import pandas as pd
import numpy as np

print("=" * 50)
print("GoodBooks-10k 数据概览")
print("=" * 50)

# 加载数据
books = pd.read_csv("data/books.csv")
ratings = pd.read_csv("data/ratings.csv")

print(f"\n📚 书籍数量: {len(books)}")
print(f"⭐ 评分数量: {len(ratings)}")

print("\n--- 评分数据 ---")
print(ratings.head())
print("\n数据类型:")
print(ratings.dtypes)
print("\n缺失值:")
print(ratings.isnull().sum())

print("\n--- 书籍数据 ---")
print(books.columns.tolist())
print("\n前3行:")
print(books.head(3))

print("\n--- 评分分布 ---")
print(f"用户数: {ratings['user_id'].nunique()}")
print(f"书籍数: {ratings['book_id'].nunique()}")
print(f"评分范围: {ratings['rating'].min()} ~ {ratings['rating'].max()}")
print(f"平均评分: {ratings['rating'].mean():.2f}")
print(f"\n评分分布:\n{ratings['rating'].value_counts().sort_index()}")
