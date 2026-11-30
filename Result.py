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
#%%

tarad=torch.load('./savedata1/tarad1.0.pkl', weights_only=False)

pread=torch.load('./savedata1/pread1.0.pkl', weights_only=False)


testres=torch.load('./savedata1/testres3.0.pkl', weights_only=False)

#%%
import copy
from sklearn.metrics import accuracy_score

oripred=copy.deepcopy(torch.tensor(pread))

print("D3QN detection model for ACC in K+1 attack detection:",accuracy_score(torch.tensor(tarad),oripred))


preadfanzhuan=copy.deepcopy(torch.tensor(pread))

num_class=5

for j in range(len(testres)):
    if testres[j]==1:
        preadfanzhuan[j]=int(num_class)
      
print("Final ACC of DGK-IDS-K+1*: ",accuracy_score(torch.tensor(tarad),preadfanzhuan))
accuracy_final=accuracy_score(torch.tensor(tarad),preadfanzhuan)

# 添加以下导入
from sklearn.metrics import f1_score, precision_score, recall_score
f1_macro = f1_score(torch.tensor(tarad), preadfanzhuan, average='macro')
print("F1 Score (Macro): ", f1_macro)

precision_macro = precision_score(torch.tensor(tarad), preadfanzhuan, average='macro')
print("Precision (Macro): ", precision_macro)

recall_macro = recall_score(torch.tensor(tarad), preadfanzhuan, average='macro')
print("Recall (Macro): ", recall_macro)


# 将所有评估指标保存到一个npy文件中
metrics_dict1 = {
    'accuracy_final': accuracy_final,
    'f1_macro': f1_macro,
    'precision_macro': precision_macro,
    'recall_macro': recall_macro
}

np.save('./savedata1/evaluation_metrics.npy', metrics_dict1)


# 添加以下代码开始
from sklearn.metrics import confusion_matrix
import seaborn as sns

# 计算混淆矩阵
cm = confusion_matrix(torch.tensor(tarad), preadfanzhuan)

# 计算归一化混淆矩阵（按行计算小数形式占比）
cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

# 绘制混淆矩阵图（显示小数形式占比）
plt.figure(figsize=(12, 10))

# 使用真实的标签类别名称
real_labels = ['ARP poisoning', 'BeEF HTTP exploits','Mass HTTP requests', 'Metasploit exploits','Normal', 'Unknown']

# 使用归一化矩阵并设置小数格式
sns.heatmap(cm_normalized, annot=True, fmt='.2f', cmap='Blues',
            xticklabels=real_labels,
            yticklabels=real_labels,
            annot_kws={"size": 12})

plt.xlabel('Predicted Label', fontsize=12)
plt.ylabel('True Label', fontsize=12)
plt.title('Confusion Matrix', fontsize=14)
plt.xticks(rotation=45, ha='right')
plt.yticks(rotation=0)
plt.tight_layout()
# 保存图像
plt.savefig('./savedata1/confusion_matrix_normalized.png', dpi=300, bbox_inches='tight')

plt.show()


