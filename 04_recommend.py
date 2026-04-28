import pandas as pd
from surprise import Dataset, Reader, SVD
from surprise.model_selection import train_test_split

# 加载数据
ratings = pd.read_csv("data/ratings.csv")
books = pd.read_csv("data/books.csv")

reader = Reader(rating_scale=(1, 5))
data = Dataset.load_from_df(ratings[["user_id", "book_id", "rating"]], reader)
trainset, testset = train_test_split(data, test_size=0.2, random_state=42)

# 用 SVD 训练
svd = SVD(n_factors=100, n_epochs=20, random_state=42)
svd.fit(trainset)

def recommend_books(user_id, n=10):
 read_books = ratings[ratings["user_id"].values == user_id]["book_id"].tolist()
 all_books = ratings["book_id"].unique()
 unread = [b for b in all_books if b not in read_books]
 preds = [(b, svd.predict(user_id, b).est) for b in unread]
 preds.sort(key=lambda x: x[1], reverse=True)
 top_n = preds[:n]
 result = pd.DataFrame(top_n, columns=["book_id", "predicted_rating"])
 result = result.merge(books[["book_id", "title", "authors", "average_rating"]], on="book_id")
 return result

user_id = 1
print(f"📖 为用户 {user_id} 推荐书籍：\n")
recs = recommend_books(user_id, n=10)
for i, row in recs.iterrows():
 print(f"{i+1}. 《{row['title']}》- {row['authors']}")
 print(f" 预测评分: {row['predicted_rating']:.2f} | 实际均分: {row['average_rating']:.2f}")
