import numpy as np
a = np.load("results/09-25/19:16/complexdot/result.npy",allow_pickle =True)
a = a.item()
index = a["label"].nonzero()
index = index[1][::2]
recon = a["recon"][0,index,:]
label = a["label"][0,index,:]
print("original signal:", label)
print("reconstruct signal:", recon)
print("MSE:", a["loss"]*64)
print("foward loss:", a["recon_loss_noiseless"]*40)

print("all:", a["recon"])
print("all_num:",np.sum(np.abs(a["recon"])> 0.01)//2)

measure = np.load("test_measurement2.npy")
measure = np.squeeze(measure,0)
diff = a["label"] - a["recon"]
diff = np.squeeze(diff,0)
ans = np.matmul((np.complex_(measure[...,0]) + 1j * np.complex_(measure[...,1])),(np.complex_(diff[...,0:1]) + 1j * np.complex_(diff[...,1:])))


