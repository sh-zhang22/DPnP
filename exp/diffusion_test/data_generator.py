import numpy as np

def data_sparse_generator(save_path:str, num_samples:int,length:int,sparse_start:int,sparse_end:int):
    # 生成数据
    data = np.zeros((num_samples, length,2))
    for i in range(num_samples):
        # 生成一个随机排列，长度为sparse_rate,值为0-length-1
        sparse_length = np.random.randint(sparse_start,sparse_end+1)
        # index = np.random.permutation(length-sparse_length)[0]
        index = np.random.permutation(64)[:sparse_length]
        # data[i, index:index+sparse_length, :] = (np.random.rand(sparse_length, 2)*0.7+0.3)*np.random.choice([-1,1],(sparse_length,2))
        data[i-1, index, :] = (np.random.rand(sparse_length, 2) * 0.7 + 0.3) * np.random.choice([-1, 1], (sparse_length, 2))
        
    # 保存数据
    np.save(save_path, data)

if __name__ == "__main__":
    data_sparse_generator("data_sparse_64_16_18.npy", 10000,64,16,18)
