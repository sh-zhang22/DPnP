# 实验指标 
    指标1： MSE: 代码中输出的MSE有一点小问题，可能需要修正。
    指标2： ROC 曲线  
    (指标3： hit rate)


# 对比方法：
    MSE：lasso，稀疏贝叶斯
    roc：lasso，稀疏贝叶斯，匹配滤波
    额外对比 DPS（见condition_method 内 DPS plus， 或者 https://github.com/DPS2022/diffusion-posterior-sampling/blob/main/guided_diffusion/condition_methods.py）

# 实验场景：
    现有的模型：large 8-10; mid 8-10; (large 20)
    不同的稀疏度： 7 - 11 或者 6 - 12
    不同的SNR：最好用dB表示，需要简单的计算记录  y = Ax + n,  E(\|Ax\|^2 / n^2)   在不同稀疏度情况下，不同SNR会对应不同的噪声强度
    需要记录不同模型在上述指标下的表现和效率（不同的diffusionstep 和 不同mala step的结果）

    1 不同的方法：current，lasso， 贝叶斯，dps 在不同稀疏度情况下的性能对比 （固定噪声强度）
    2 不同方法 在不同SNR情况下的性能对比， （固定稀疏度）
    3  diffusion 方法 在不同运行时长下的mse 变化  （同时还需要调整超参）

# Measurement:
 32*64 抽行傅里叶矩阵
 40*64 复高斯矩阵
 64*64 傅里叶矩阵



# 注意点：
DPS的batchsize 对应调整





# 1015
    lasso损失函数调整
    固定稀疏度调整噪声（高信噪比）
    变化稀疏度





