import matplotlib.pyplot
import numpy as np
import matplotlib.pyplot as plt
a = np.load("results/10-17/13:49_0.7/result.npy",allow_pickle =True)
a = a.item()
index = a["label"].nonzero()
index = index[1][::2]
recon = a["recon"][0,index,:]
label = a["label"][0,index,:]
# print("original signal:", label)
# print("reconstruct signal:", recon)

# print("MSE:", a["loss"]*64)
print("MSE:", a["loss"])

print("foward loss:", a["recon_loss_noiseless"]*40)

ex = np.random.randint(0, np.shape(a["recon"]))[0]
print("ex:", a["recon"][ex])
print(a["label"][ex])

print("all_num:",np.sum(np.abs(a["recon"])> 0.01)//2)

measure = np.load("test_measurement2.npy")
measure = np.squeeze(measure,0)
diff = a["label"] - a["recon"]
# diff = np.squeeze(diff,0)
# ans = np.matmul((np.complex_(measure[...,0]) + 1j * np.complex_(measure[...,1])),(np.complex_(diff[...,0:1]) + 1j * np.complex_(diff[...,1:])))

TPR = []
FPR = []
for th in np.linspace(0, 1, 5000):
    TP = np.sum((np.abs(a["recon"])>th)&(a["label"]!=0))
    FN = np.sum((np.abs(a["recon"])<=th)&(a["label"]!=0))
    TN = np.sum((np.abs(a["recon"])<=th)&(a["label"]==0))
    FP = np.sum((np.abs(a["recon"])>th)&(a["label"]==0))
    TPR.append(TP / (TP + FN))
    FPR.append(FP / (TN + FP))
plt.plot(FPR, TPR)
plt.xlabel("FPR")
plt.ylabel("TPR")
plt.title("ROC")
plt.text(0.7, 0.3, 'MSE = '+str(a["loss"]))
plt.savefig('ROC.png')