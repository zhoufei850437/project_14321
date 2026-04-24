import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D


sens_coord=np.array([[54757.8,34308.4,-598.2],
                            [54709.6,34340.6,-603.2],
                            [54676.2,34362.7,-600.1],
                            [54643.4,34384.9,-595.4],
                            [54585.6,34424,-589.5],
                            [54527.8,34463.2,-585.1],
                            [54469.2,34502.4,-576.4],
                            [54411.7,34541.6,-570.4],
                            [54353,34580.9,-564.2],
                            [54295,34620.1,-555.1],
                            [54236.9,34659.2,-551.7],
                            [54178.8,34698.1,-552.5],
                            [54120.8,34737.3,-547.8],
                            [54062.8,34776.5,-544.3],
                            [53988.2,34827,-536.5],
                            [53988.2,34827,-536.5],
                            [54837.2,34500.1,-616.4],
                            [54803.7,34522.4,-609.2],
                            [54771.2,34544.7,-601.6],
                            [54738.1,34566.8,-596.5],
                            [54680.4,34605.7,-587.9],
                            [54621.6,34645.2,-585.4],
                            [54565.2,34683.7,-594.5],
                            [54507.4,34722.6,-603.7],
                            [54449.2,34761.9,-605.8],
                            [54391.4,34800.6,-602.8],
                            [54333.5,34839.8,-600.3],
                            [54276.4,34877.8,-593.7],
                            [54217.9,34917.8,-585.1],
                            [54160.2,34956.3,-581.3],
                            [54102.6,34994.7,-577.1],
                            [54102.6,34994.7,-577.1]
                            ] )

# 加载数据
df = pd.read_csv('./14321/seis.csv')
print(df.head())  # 查看前5行
print(df.describe())  # 统计特征

# plt.hist(df['Z'], bins=30, edgecolor='k')
# plt.xlabel('Depth (m)'); plt.ylabel('Frequency')
# plt.title('震源深度分布')
# plt.show()

# plt.hist(df['MomMag'], bins=20, color='orange', edgecolor='k')
# plt.xlabel('矩震级'); plt.ylabel('Frequency')
# plt.title('震级分布')
# plt.show()


'''
#传感器布局分布
# 提取传感器坐标（假设sens_coord是已知的32个传感器坐标）

fig = plt.figure(figsize=(10,6))
ax = fig.add_subplot(111, projection='3d')
ax.scatter(sens_coord[:,0], sens_coord[:,1], sens_coord[:,2], s=50, c='r', marker='^', label='Sensors')
ax.scatter(df['X'], df['Y'], df['Z'], s=5, alpha=0.5, label='Events')
ax.set_xlabel('X (m)'); ax.set_ylabel('Y (m)'); ax.set_zlabel('Z (m)')
plt.legend()
plt.show()
'''

# from scipy.spatial import distance
#
# # 计算所有传感器间的欧氏距离
# pairwise_dist = distance.pdist(sens_coord)
# print(f"平均间距: {np.mean(pairwise_dist):.1f}m")
# print(f"最大间距: {np.max(pairwise_dist):.1f}m")

# # 计算相对能量残差（示例）
# df['Rel_Residual'] = df['Energy'] / df['Energy'].max()
#
# # 绘制残差分布
# plt.figure()
# plt.hist(df['Rel_Residual'], bins=30, color='green', alpha=0.7)
# plt.xlabel('相对残差'); plt.ylabel('频率')
# plt.title('残差分布')
# plt.show()


from sklearn.neighbors import KernelDensity

# 计算三维密度
xyz = df[['X','Y','Z']].values
kde = KernelDensity(bandwidth=50).fit(xyz)  # 带宽=50m
df['Density'] = np.exp(kde.score_samples(xyz))

# 绘制高密度区域
high_density = df[df['Density'] > df['Density'].quantile(0.9)]
plt.scatter(high_density['X'], high_density['Y'], c='red', s=10)
plt.title('事件高密度区域')
plt.show()