#%%
from __future__ import print_function, division
import os, random, time, copy
import numpy as np
import pandas as pd
import os.path as path
import scipy.io as sio
from scipy import misc
from scipy import ndimage, signal
import scipy
import pickle
import sys
import math
import matplotlib.pyplot as plt
from io import BytesIO


import torch
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn
import torch.optim as optim
from torch.optim import lr_scheduler 
import torch.nn.functional as F
from torch.autograd import Variable
import torchvision
from torchvision import datasets, models, transforms
import torchvision.utils as vutils


import warnings 
warnings.filterwarnings("ignore")
print(sys.version)
print(torch.__version__)


manualSeed = 999

print("Random Seed: ", manualSeed)
random.seed(manualSeed)
torch.manual_seed(manualSeed)


import faiss
import os
import pandas as pd
import seaborn as sn
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import numpy as np
import faiss
from IPython import display
from torch.optim.lr_scheduler import OneCycleLR

#%%

tarad=torch.load('./savedata1/tarad1.0.pkl')



featesttrain=torch.load('./savedata1/featesttrain1.0.pkl')

featestA=torch.load('./savedata1/featestA1.0.pkl')

featestD=torch.load('./savedata1/featestD1.0.pkl')



featesttrain2=torch.load('./savedata/featesttrain2.0.pkl')

featestA2=torch.load('./savedata/featestA2.0.pkl')


featestD2=torch.load('./savedata/featestD2.0.pkl')



#%%
dd=[]
newtrain=[]
for i in range(len(featesttrain)):
    dd=[]
    dd.append(featesttrain[i].detach().cpu().numpy())
    dd=np.concatenate(dd)
    newtrain.append(dd)


dd=[]
newtestA=[]
for i in range(len(featestA)):
    dd=[]
    dd.append(featestA[i].detach().cpu().numpy())
    dd=np.concatenate(dd)
    newtestA.append(dd)

dd=[]
newtestD=[]
for i in range(len(featestD)):
    dd=[]
    dd.append(featestD[i].detach().cpu().numpy())
    dd=np.concatenate(dd)
    newtestD.append(dd)


train_features = np.array(torch.tensor(newtrain))
test_features = np.array(torch.tensor(newtestA))
ood_features = np.array(torch.tensor(newtestD))
#%%
dd=[]
newtrain2=[]
for i in range(len(featesttrain2)):
    dd=[]
    dd.append(featesttrain2[i].detach().cpu().numpy())
    dd=np.concatenate(dd)
    newtrain2.append(dd)


dd=[]
newtestA2=[]
for i in range(len(featestA2)):
    dd=[]
    dd.append(featestA2[i].detach().cpu().numpy())
    dd=np.concatenate(dd)
    newtestA2.append(dd)

dd=[]
newtestD2=[]
for i in range(len(featestD2)):
    dd=[]
    dd.append(featestD2[i].detach().cpu().numpy())
    dd=np.concatenate(dd)
    newtestD2.append(dd)


train_features2 = np.array(torch.tensor(newtrain2))
test_features2 = np.array(torch.tensor(newtestA2))
ood_features2 = np.array(torch.tensor(newtestD2))
#%%
# 添加调试信息
print("featesttrain[0] shape:", featesttrain[0].shape)
print("featesttrain2[0] shape:", featesttrain2[0].shape)
print("featesttrain type:", type(featesttrain[0]))
print("featesttrain2 type:", type(featesttrain2[0]))

# 查看处理后的维度
print("train_features shape:", train_features.shape)
print("train_features2 shape:", train_features2.shape)


train_features00 = np.concatenate([train_features,train_features2],axis=1)
test_features00 = np.concatenate([test_features,test_features2],axis=1)
ood_features00 = np.concatenate([ood_features,ood_features2],axis=1)
#%%
# 使用sklearn的KNN方法
from sklearn.neighbors import NearestNeighbors

# 初始化并训练KNN模型
k = 1  #
knn = NearestNeighbors(n_neighbors=k, metric='euclidean')
knn.fit(train_features00)


# 获取测试集D（未知攻击）的KNN距离
out_l2_distances, out_k_closest_points = knn.kneighbors(ood_features00)
out_scores = out_l2_distances[:, -1]  #距离
#%%
out_scores.sort()


# 获取测试集A（已知攻击）的KNN距离
in_l2_distances, in_k_closest_points = knn.kneighbors(test_features00)
in_scores = in_l2_distances[:, -1]  # 距离
in_scores.sort()

best_threshold = 0.7014 # 可以通过验证集99.5%分位数作为阈值



tp1 = 0
tn1 = 0
fp1 = 0
fn1 = 0
testAres1 = []
testDres1 = []
for point in in_scores:
    if point <= best_threshold:
        testAres1.append(0)
        tp1 += 1
    else:
        testAres1.append(1)
        fn1 += 1

for point in out_scores:
    if point <= best_threshold:
        testDres1.append(0)
        fp1 += 1
    else:
        testDres1.append(1)
        tn1 += 1

tp_rate = tp1 / (tp1 + fn1)
tn_rate = tn1 / (tn1 + fp1)
fp_rate = fp1 / (fp1 + tn1)
fn_rate = fn1 / (fn1 + tp1)

result = {
    "tp": tp1,
    "tn": tn1,
    "fp": fp1,
    "fn": fn1,
    "tpr": tp_rate,
    "fpr": fp_rate,
}

print(result)
# %%
testres1 = testAres1 + testDres1
# %%
y_test1 = []

for i in range(len(tarad)):
    if tarad[i] < 5:
        y_test1.append(0)
    else:
        y_test1.append(1)
# %%
from sklearn.metrics import accuracy_score

print("Accuracy of D-kNN in localizing unknown attacks: ", accuracy_score(y_test1, testres1))
# %%
torch.save(testres1, './savedata1/testres3.0.pkl')
# %%

#%%


from sklearn.metrics import confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt


from sklearn.metrics import roc_curve, auc, precision_recall_curve, average_precision_score

all_scores = np.concatenate([in_scores, out_scores])
y_true = np.concatenate([np.zeros(len(in_scores)), np.ones(len(out_scores))])
y_scores = all_scores


fpr, tpr, roc_thresholds = roc_curve(y_true, y_scores)
roc_auc = auc(fpr, tpr)

#plt.figure(figsize=(10, 6))
#plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.3f})')
#plt.xlim([-0.1, 1.1])
#plt.ylim([-0.1, 1.1])
#plt.xlabel('Unknown Attack Misclassification Rate')
#plt.ylabel('Unknown Attack Detection Rate')
#plt.legend(loc="lower right")
#plt.savefig('./savedata1/ROC Curve for Unknown Attack Detection.png', dpi=300, bbox_inches='tight')
#plt.grid(True, alpha=0.3)
#plt.show()


import matplotlib.pyplot as plt
import numpy as np

# 绘制已知攻击和未知攻击的距离分布
plt.figure(figsize=(10, 6))
plt.hist(in_scores, bins=50, alpha=0.7, label='Known Attacks (Test A)', color='blue')
plt.hist(out_scores, bins=50, alpha=0.7, label='Unknown Attacks (Test D)', color='red')
plt.xlabel('Distance Scores')
plt.ylabel('Frequency')
plt.legend(fontsize=14)
plt.grid(True, alpha=0.3)
# 保存图像
plt.savefig('./savedata1/Distance Distribution for Known vs Unknown Attacks.png', dpi=300, bbox_inches='tight')


plt.show()


# 计算累积分布
test_cdf = np.arange(1, len(in_scores) + 1) / len(in_scores)
out_cdf = np.arange(1, len(out_scores) + 1) / len(out_scores)

# 绘制累积分布函数
plt.figure(figsize=(10, 6))

# 已知攻击（蓝色点线）
plt.plot(in_scores, test_cdf, 'b:', linewidth=2, markersize=4, marker='o',
         label='Known attack (test set)')

# 未知攻击（红色实线）
plt.plot(out_scores, out_cdf, 'r-', linewidth=2, label='Unknown attack (test set)')

# 设置坐标轴
plt.xlabel('Distance from the known attacks in the training set')
plt.ylabel('Cumulative distribution function')
plt.xscale('log')
plt.grid(True, alpha=0.3)
plt.legend(fontsize=14)
#plt.title('Cumulative Distribution Function of Distances')
plt.tight_layout()
# 保存图像
plt.savefig('./savedata1/Cumulative Distribution Function of Distances.png', dpi=300, bbox_inches='tight')


plt.show()
