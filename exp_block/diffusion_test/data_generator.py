import numpy as np

def data_sparse_generator(save_path:str, num_samples:int,length:int,sparse_start:int,sparse_end:int):
    # 生成数据
    data = np.zeros((num_samples, length,2))
    for i in range(num_samples):
        # 生成一个随机排列，长度为sparse_rate,值为0-length-1
        sparse_length = np.random.randint(sparse_start,sparse_end+1)
        index = np.random.permutation(length-sparse_length)[0]
        data[i, index:index+sparse_length, :] = (np.random.rand(sparse_length, 2)*0.7+0.3)*np.random.choice([-1,1],(sparse_length,2))
        
    # 保存数据
    np.save(save_path, data)


def data_block_sparse_generator(save_path:str, num_samples:int,length:int,sparse_start:4,sparse_end:5):
    # 生成数据
    data = np.zeros((num_samples, length,2))
    for i in range(num_samples):
        # 生成一个随机排列，长度为sparse_rate,值为0-length-1

        k = np.random.randint(sparse_start, sparse_end + 1)
        indices = []
        while len(indices) < k:
            candidate = np.random.randint(0, length-4)
            if all(abs(candidate - idx) > 4 for idx in indices):
                indices.append(candidate)
        indices.sort()

        indices = np.array(indices)
        
        for index in indices:
            sparse_length = np.random.randint(4,6)
            data[i, index:index+sparse_length, :] = (np.random.rand(sparse_length, 2)*0.7+0.3)*np.random.choice([-1,1],(sparse_length,2))
        
    # 保存数据
    np.save(save_path, data)
    print('ok!')

if __name__ == "__main__":
    data_block_sparse_generator("./data_block_4_5_sparse_64_4.npy", 1000,64,4,4)
