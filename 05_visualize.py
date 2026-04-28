import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.sans-serif'] = ['SimHei']
matplotlib.rcParams['axes.unicode_minus'] = False

ratings = pd.read_csv("data/ratings.csv")

# ========== 图1: 评分分布 ==========
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

rating_counts = ratings["rating"].value_counts().sort_index()
colors = ['#ff6b6b', '#ffa06b', '#ffd93d', '#6bcb77', '#4d96ff']

axes[0].bar(rating_counts.index, rating_counts.values, color=colors, edgecolor='white')
axes[0].set_xlabel("Rating", fontsize=12)
axes[0].set_ylabel("Count", fontsize=12)
axes[0].set_title("Rating Distribution", fontsize=14)
for i, v in enumerate(rating_counts.values):
 axes[0].text(rating_counts.index[i], v + 30000, f"{v/1e6:.1f}M", ha='center', fontsize=9)

# 评分占比饼图
axes[1].pie(rating_counts.values, labels=[f"{i} Star" for i in rating_counts.index],
 colors=colors, autopct='%1.1f%%', startangle=90)
axes[1].set_title("Rating Proportion", fontsize=14)

plt.tight_layout()
plt.savefig("fig1_rating_dist.png", dpi=150, bbox_inches='tight')
plt.close()
print("图1 保存完成: fig1_rating_dist.png")

# ========== 图2: 模型对比 ==========
fig, ax = plt.subplots(figsize=(8, 5))

models = ["Global Mean", "SVD", "SVDpp"]
rmses = [0.9911, 0.8310, 0.8232]
bar_colors = ['#cccccc', '#4d96ff', '#6bcb77']

bars = ax.bar(models, rmses, color=bar_colors, width=0.5, edgecolor='white')
ax.set_ylabel("RMSE", fontsize=12)
ax.set_title("Model Comparison", fontsize=14)
ax.set_ylim(0.7, 1.05)

for bar, rmse in zip(bars, rmses):
 ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
 f"{rmse:.4f}", ha='center', fontsize=11, fontweight='bold')

# 标注提升百分比
ax.annotate('+16.1%', xy=(1, 0.8310), xytext=(1.3, 0.92),
 fontsize=10, color='#4d96ff', fontweight='bold',
 arrowprops=dict(arrowstyle='->', color='#4d96ff'))
ax.annotate('+16.9%', xy=(2, 0.8232), xytext=(2.3, 0.88),
 fontsize=10, color='#6bcb77', fontweight='bold',
 arrowprops=dict(arrowstyle='->', color='#6bcb77'))

plt.tight_layout()
plt.savefig("fig2_model_comparison.png", dpi=150, bbox_inches='tight')
plt.close()
print("图2 保存完成: fig2_model_comparison.png")

# ========== 图3: 推荐结果 ==========
fig, ax = plt.subplots(figsize=(10, 6))

rec_titles = [
 "The Divan",
 "Complete Calvin & Hobbes",
 "Authoritative C&H",
 "When Breath Becomes Air",
 "Homicidal Psycho Jungle Cat",
 "Deranged Mutant Killer...",
 "Saga Vol.3",
 "Preach My Gospel",
 "Words of Radiance",
 "ESV Study Bible"
]
pred_ratings = [4.75, 4.67, 4.65, 4.61, 4.59, 4.58, 4.55, 4.54, 4.53, 4.53]
actual_ratings = [4.63, 4.82, 4.73, 4.32, 4.71, 4.72, 4.56, 4.71, 4.77, 4.76]

y_pos = range(len(rec_titles))
ax.barh(y_pos, pred_ratings, height=0.4, label='Predicted', color='#4d96ff', alpha=0.8)
ax.barh([y + 0.4 for y in y_pos], actual_ratings, height=0.4, label='Actual Avg', color='#6bcb77', alpha=0.8)
ax.set_yticks([y + 0.2 for y in y_pos])
ax.set_yticklabels(rec_titles, fontsize=9)
ax.set_xlabel("Rating", fontsize=12)
ax.set_title("Top-10 Recommendations for User 1", fontsize=14)
ax.legend(loc='lower right')
ax.set_xlim(4.0, 5.0)
ax.invert_yaxis()

plt.tight_layout()
plt.savefig("fig3_recommendations.png", dpi=150, bbox_inches='tight')
plt.close()
print("图3 保存完成: fig3_recommendations.png")

print("\n全部图表生成完毕！")
