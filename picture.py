import matplotlib.pyplot as plt
import numpy as np
# 考试次数（第1次到第10次）
exams = np.arange(1, 11)

# 小陆的成绩
xiao_lu_scores = [80, 70, 68, 79, 68, 98, 46, 87, 99, 67]

# 小小的成绩
xiao_xiao_scores = [55, 66, 77, 88, 99, 67, 78, 89, 90, 70]

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'PingFang SC']
plt.rcParams['axes.unicode_minus'] = False

# 设置条形图位置
bar_width = 0.35
x1 = exams - bar_width/2  # 小陆的条形位置
x2 = exams + bar_width/2  # 小小的条形位置

# 创建图形
fig, ax = plt.subplots(figsize=(14, 7))

# 绘制条形图
bars1 = ax.bar(x1, xiao_lu_scores, width=bar_width, label='小陆', 
               color='#2E86AB', edgecolor='black', linewidth=1, alpha=0.85)
bars2 = ax.bar(x2, xiao_xiao_scores, width=bar_width, label='小小', 
               color='#A23B72', edgecolor='black', linewidth=1, alpha=0.85)

# 在条形上添加数据标签
for bar in bars1:
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height + 1,
            f'{int(height)}', ha='center', va='bottom', fontsize=9, color='#2E86AB', fontweight='bold')

for bar in bars2:
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height + 1,
            f'{int(height)}', ha='center', va='bottom', fontsize=9, color='#A23B72', fontweight='bold')

# 标记最高分和最低分
max_lu = max(xiao_lu_scores)
min_lu = min(xiao_lu_scores)
max_xiao = max(xiao_xiao_scores)
min_xiao = min(xiao_xiao_scores)

max_lu_idx = xiao_lu_scores.index(max_lu) + 1
min_lu_idx = xiao_lu_scores.index(min_lu) + 1
max_xiao_idx = xiao_xiao_scores.index(max_xiao) + 1
min_xiao_idx = xiao_xiao_scores.index(min_xiao) + 1

# 添加标注
ax.annotate(f'🏆 最高 {max_lu}', xy=(max_lu_idx - bar_width/2, max_lu), 
            xytext=(max_lu_idx - bar_width/2, max_lu + 5),
            arrowprops=dict(arrowstyle='->', color='#2E86AB', lw=1.5),
            fontsize=10, color='#2E86AB', fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor='#2E86AB', alpha=0.8))

ax.annotate(f'⚠️ 最低 {min_lu}', xy=(min_lu_idx - bar_width/2, min_lu), 
            xytext=(min_lu_idx - bar_width/2, min_lu - 8),
            arrowprops=dict(arrowstyle='->', color='#2E86AB', lw=1.5),
            fontsize=10, color='#2E86AB', fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor='#2E86AB', alpha=0.8))

ax.annotate(f'🏆 最高 {max_xiao}', xy=(max_xiao_idx + bar_width/2, max_xiao), 
            xytext=(max_xiao_idx + bar_width/2, max_xiao + 5),
            arrowprops=dict(arrowstyle='->', color='#A23B72', lw=1.5),
            fontsize=10, color='#A23B72', fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor='#A23B72', alpha=0.8))

ax.annotate(f'⚠️ 最低 {min_xiao}', xy=(min_xiao_idx + bar_width/2, min_xiao), 
            xytext=(min_xiao_idx + bar_width/2, min_xiao - 8),
            arrowprops=dict(arrowstyle='->', color='#A23B72', lw=1.5),
            fontsize=10, color='#A23B72', fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor='#A23B72', alpha=0.8))

# 设置图表标题和标签
ax.set_title('小陆 vs 小小 考试成绩对比条形图', fontsize=18, fontweight='bold', pad=20)
ax.set_xlabel('考试次数', fontsize=13, fontweight='bold')
ax.set_ylabel('成绩（分）', fontsize=13, fontweight='bold')

# 设置x轴刻度
ax.set_xticks(exams)
ax.set_xticklabels([f'第{i}次' for i in exams], fontsize=10)

# 设置y轴范围
ax.set_ylim(40, 110)

# 添加网格（只显示y轴网格）
ax.yaxis.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
ax.set_axisbelow(True)  # 网格在条形图下方

# 添加图例
ax.legend(loc='upper left', fontsize=12, framealpha=0.9, edgecolor='gray')

# 设置背景色
ax.set_facecolor('#f8f9fa')
fig.patch.set_facecolor('white')

# 添加水平参考线（60分及格线）
ax.axhline(y=60, color='red', linestyle='--', linewidth=1.5, alpha=0.7, label='及格线(60分)')
ax.text(10.5, 61, '及格线', ha='center', va='bottom', fontsize=9, color='red', alpha=0.7)

# 添加统计信息文本框
stats_text = f'小陆 - 平均分: {np.mean(xiao_lu_scores):.1f} | 最高: {max_lu} | 最低: {min_lu}\n小小 - 平均分: {np.mean(xiao_xiao_scores):.1f} | 最高: {max_xiao} | 最低: {min_xiao}'
ax.text(0.98, 0.97, stats_text, transform=ax.transAxes, fontsize=10,
        verticalalignment='top', horizontalalignment='right',
        bbox=dict(boxstyle='round', facecolor='white', edgecolor='gray', alpha=0.8))

# 自动调整布局
plt.tight_layout()

# 显示图表
plt.show()