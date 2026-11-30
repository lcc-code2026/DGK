# %%
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
from sklearn.metrics import accuracy_score
import copy
import os

# %%
# Data
print('==> Preparing data.............................')

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import os
import torch.utils.data as Data
from torch.utils.data import Dataset, DataLoader


class Safeman(Dataset):
    def __init__(self, data, targets):
        super(Safeman, self).__init__()
        self.data = data
        self.targets = targets

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, idx):
        img, target = self.data[idx], self.targets[idx]
        return img, target


class Safeman_Filter(Safeman):
    def __Filter__(self, known):
        targets = self.targets.data.numpy()
        mask, new_targets = [], []
        for i in range(len(targets)):
            if targets[i] in known:
                mask.append(i)
                new_targets.append(known.index(targets[i]))
        self.targets = np.array(new_targets)
        mask = torch.tensor(mask).long()
        self.data = torch.index_select(self.data, 0, mask)


class Safeman_FilterB(Safeman):
    def __Filter__(self, known):
        targets = self.targets.data.numpy()
        new_targets = []
        for i in range(len(targets)):
            if targets[i] in known:
                new_targets.append(0)
            else:
                new_targets.append(1)
        self.targets = np.array(new_targets)
        self.data = self.data


class Safeman_FilterC(Safeman):
    def __Filter__(self, trainknown):
        train_class_num = len(trainknown)
        for i in range(0, len(self.targets)):
            if self.targets[i] > train_class_num:
                self.targets[i] = train_class_num
        self.data = self.data


class Safeman_FilterD(Safeman):
    def __Filter__(self, known):
        targets = self.targets.data.numpy()
        mask, new_targets = [], []
        train_class_num = len(known)
        for i in range(len(targets)):
            if targets[i] not in known:
                mask.append(i)
                new_targets.append(train_class_num)
        self.targets = np.array(new_targets)
        mask = torch.tensor(mask).long()
        self.data = torch.index_select(self.data, 0, mask)


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True


setup_seed(999)


# 定义已知和未知类别
known = [0, 1, 2, 3, 4]
unknown = [5, 6, 7]
num_class = len(known)  # 包括未知类别

# 加载数据
X_train0 = np.load('./dataset/X_train_ukm.npy')
y_train1 = np.load('./dataset/y_train_ukm.npy')
X_final_test0 = np.load('./dataset/X_final_test_ukm.npy')
y__final_test1 = np.load('./dataset/y__final_test_ukm.npy')


X_train1 = []
X_final_test1 = []

for i in range(len(y_train1)):
    a = np.resize(X_train0[i], (1, 28, 28))
    X_train1 += [a]

for j in range(len(y__final_test1)):
    b = np.resize(X_final_test0[j], (1, 28, 28))
    X_final_test1 += [b]

x_train, x_test, y_train, y_test = torch.Tensor(X_train1), torch.Tensor(X_final_test1), torch.from_numpy(
    y_train1), torch.from_numpy(y__final_test1)

print(x_train.shape, x_test.shape, y_train.shape, y_test.shape)

train_dataset = Data.TensorDataset(x_train, y_train)
train_dataset.data = train_dataset.tensors[0]
train_dataset.targets = train_dataset.tensors[1]

test_dataset = Data.TensorDataset(x_test, y_test)
test_dataset.data = test_dataset.tensors[0]
test_dataset.targets = test_dataset.tensors[1]

labels = ['ARP poisoning', 'BeEF HTTP exploits', 'Mass HTTP requests', 'Metasploit exploits',
          'Normal', 'Port scanning', 'TCP flood', 'UDP data flood']

train_dataset.classes = labels
test_dataset.classes = labels

train_dataset.classes_to_idx = {i: label for i, label in enumerate(labels)}
test_dataset.classes_to_idx = {i: label for i, label in enumerate(labels)}

b_s = 16

# 训练集过滤
trainset = Safeman_Filter(data=train_dataset.data, targets=train_dataset.targets)
print('All down Train Data:', len(trainset))
trainset.__Filter__(known=known)

train_loader = torch.utils.data.DataLoader(
    trainset, batch_size=b_s, shuffle=True,
    num_workers=4, drop_last=True)

print('Real train Data:', len(trainset))

# 测试集A - 已知类别
testsetA = Safeman_Filter(data=test_dataset.data, targets=test_dataset.targets)
print('All testsetA Data:', len(testsetA))
testsetA.__Filter__(known=known)

test_loader_A = torch.utils.data.DataLoader(
    testsetA, batch_size=b_s, shuffle=False,
    num_workers=4, drop_last=True)

print('Real testsetA Data:', len(testsetA))

# 测试集D - 未知类别标记为"未知"
testsetD = Safeman_FilterD(data=test_dataset.data, targets=test_dataset.targets)
print('All testsetD Data:', len(testsetD))
testsetD.__Filter__(known=known)

test_loader_D = torch.utils.data.DataLoader(
    testsetD, batch_size=b_s, shuffle=False,
    num_workers=4, drop_last=True)

print('Real testsetD Data:', len(testsetD))

# 测试集C - 未知类别标记为统一标签
testsetC = Safeman_FilterC(data=test_dataset.data, targets=test_dataset.targets)
print('All testsetC Data:', len(testsetC))
testsetC.__Filter__(trainknown=known)

test_loader_C = torch.utils.data.DataLoader(
    testsetC, batch_size=b_s, shuffle=False,
    num_workers=4, drop_last=True)

print('Real testsetC Data:', len(testsetC))

print("done!")


# %%
# D3QN Network Definition
class D3QN(nn.Module):
    def __init__(self, input_dim=28 * 28, num_actions=6):  # 5 known classes + 1 unknown class
        super(D3QN, self).__init__()

        # Feature extraction layers
        self.feature_layer = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU()
        )

        # 添加注意力机制
        self.attention = nn.Sequential(
            nn.Linear(64, 16),
            nn.ReLU(),
            nn.Linear(16, 64),
            nn.Sigmoid()
        )

        # Value stream
        self.value_stream = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

        # Advantage stream
        self.advantage_stream = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, num_actions)
        )

    def forward(self, x):
        features = self.feature_layer(x)

        # 应用注意力权重
        # 通过注意力网络计算每个特征维度的权重
        attention_weights = self.attention(features)
        features = features * attention_weights

        value = self.value_stream(features)
        advantage = self.advantage_stream(features)
        # Dueling network formula: Q = V + (A - mean(A))
        q_values = value + (advantage - advantage.mean(dim=1, keepdim=True))
        return q_values


class D3QN_Agent:
    def __init__(self, state_dim=28 * 28, action_dim=6, lr=1e-3, gamma=0.99,
                 epsilon=1.0, epsilon_decay=0.995, epsilon_min=0.01):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min

        # Main and target networks
        self.q_network = D3QN(state_dim, action_dim).to(self.device)
        self.target_network = D3QN(state_dim, action_dim).to(self.device)
        self.optimizer = torch.optim.Adam(self.q_network.parameters(), lr=lr)

        # Experience replay
        self.memory = []
        self.memory_capacity = 10000
        self.batch_size = 512
        self.tau = 0.005


        # Sync target network
        self.update_target_network()

    def update_target_network(self):
        """软更新目标网络参数"""
        # 软更新: target_params = tau * main_params + (1 - tau) * target_params
        for target_param, main_param in zip(self.target_network.parameters(),
                                           self.q_network.parameters()):
            target_param.data.copy_(
                self.tau * main_param.data + (1.0 - self.tau) * target_param.data
            )
    def remember(self, state, action, reward, next_state, done):
        """Store experience"""
        self.memory.append((state, action, reward, next_state, done))
        if len(self.memory) > self.memory_capacity:
            self.memory.pop(0)

    def act_batch(self, states_batch):
        """批量选择动作"""
        batch_size = states_batch.shape[0]
        actions = []

        # 对于探索动作，批量随机选择
        random_mask = np.random.rand(batch_size) <= self.epsilon
        for i in range(batch_size):
            if random_mask[i]:
                actions.append(np.random.randint(self.action_dim))
            else:
                actions.append(self._act_single(states_batch[i].numpy()))

        return actions

    def _act_single(self, state):
        """单个状态选择动作"""
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        q_values = self.q_network(state_tensor)
        return np.argmax(q_values.cpu().data.numpy())


    def replay(self):
        """经验回放训练"""
        if len(self.memory) < self.batch_size:
            return

        # 随机采样一批经验
        batch = np.random.choice(len(self.memory), self.batch_size, replace=False)
        experiences = [self.memory[i] for i in batch]


        states, actions, rewards, next_states, dones = zip(*experiences)

        # 转换为张量
        states = torch.FloatTensor(states).to(self.device)
        actions = torch.LongTensor(actions).to(self.device)
        rewards = torch.FloatTensor(rewards).to(self.device)
        next_states = torch.FloatTensor(next_states).to(self.device)
        dones = torch.BoolTensor(dones).to(self.device)

        # 计算当前Q值
        current_q_values = self.q_network(states).gather(1, actions.unsqueeze(1))

        # Double DQN: 使用主网络选择动作，目标网络评估Q值
        with torch.no_grad():
            next_actions = self.q_network(next_states).argmax(dim=1)  # 当前模型选动作
            next_q_values = self.target_network(next_states).gather(1, next_actions.unsqueeze(1)).squeeze(1)  # 目标网络评估

        # 计算目标Q值
        target_q_values = rewards + (1 - dones.float()) * self.gamma * next_q_values
        # 计算损失并更新
        loss = F.mse_loss(current_q_values.squeeze(), target_q_values)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        # 衰减epsilon
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay

def calculate_reward(predicted_class, true_class, known_classes):
    """
    Design reward function
    """
    if predicted_class == true_class:
        return 1.0
    elif predicted_class == len(known_classes) and true_class not in known_classes:
        # Correctly identified unknown class
        return 1.0
    elif predicted_class < len(known_classes) and true_class not in known_classes:
        # Wrongly identified unknown class as known
        return -0.5
    elif predicted_class == len(known_classes) and true_class in known_classes:
        # Wrongly identified known class as unknown
        return -0.5
    else:
        # Other misclassifications
        return -0.1


# %%
# Training function
def train_d3qn_agent():
    # Initialize D3QN agent
    agent = D3QN_Agent(state_dim=28 * 28, action_dim=6)

    # Use existing data loaders
    train_loader2 = train_loader
    test_loader2 = test_loader_A
    test_loader_unknown = test_loader_D

    num_episodes = 10
    target_update_freq = 2  # Target network update frequency

    # Storage for results (to maintain compatibility with original code)
    targetctA = []
    predctA = []
    targetctD = []
    predctD = []
    targettrain = []
    featestA = []
    featestD = []
    featesttrain = []
    KresA = []
    KresD = []

    # 新增奖励记录列表
    episode_rewards = []  # 存储每个episode的平均奖励

    # 训练循环部分
    for episode in range(num_episodes):
        total_reward = 0
        total_steps = 0
        experience_count = 0

        # 遍历训练数据进行强化学习训练
        for idx, (train_x, train_label) in enumerate(train_loader2):
            # 展平数据为状态
            states = train_x.float().view(-1, 28 * 28)
            true_labels = train_label.long()

            batch_size = states.shape[0]

            # 批量选择动作
            actions = agent.act_batch(states)

            # 批量计算奖励
            rewards = []
            for i in range(batch_size):
                reward = calculate_reward(actions[i], true_labels[i].item(), known)
                rewards.append(reward)

            # 批量存储经验
            for i in range(batch_size):
                agent.remember(
                    states[i].cpu().numpy(),
                    actions[i],
                    rewards[i],
                    states[i].cpu().numpy(),  # next_state = current state
                    True  # done = True
                )

            total_reward += sum(rewards)
            experience_count += batch_size

            # 经验回放训练（每积累一定经验后训练）
            if experience_count >= 256:  # 每256个经验训练一次
                agent.replay()
                experience_count = 0

        # 计算当前episode平均奖励
        avg_reward = total_reward / len(train_loader2)
        episode_rewards.append(avg_reward)  # 记录奖励

        # 周期性更新目标网络
        if episode % target_update_freq == 0:
            agent.update_target_network()

        print(
            f"Episode {episode + 1}/{num_episodes}, Average Reward: {total_reward / len(train_loader2):.4f}, Epsilon: {agent.epsilon:.4f}")

        # 周期性评估模型
        #if episode % 2 == 0:
            #evaluate_agent(agent, test_loader2, test_loader_unknown)

    # Final evaluation and data collection
    print("Final evaluation and data collection:")
    # 添加最终评估
    evaluate_agent(agent, test_loader2, test_loader_unknown)

    # Collect training data features (last batch)
    agent.q_network.eval()
    with torch.no_grad():
        for idx, (train_x, train_label) in enumerate(train_loader2):
            states = train_x.float().view(-1, 28 * 28)
            for i in range(states.shape[0]):
                state = states[i].numpy()
                state_tensor = torch.FloatTensor(state).unsqueeze(0).to(agent.device)
                features = agent.q_network.feature_layer(state_tensor)
                featesttrain.append(features.cpu())
                targettrain.append(train_label[i].item())

    # Test on known classes
    with torch.no_grad():
        for idx, (test_x, test_label) in enumerate(test_loader2):
            states = test_x.float().view(-1, 28 * 28)
            true_labels = test_label.long()

            for i in range(states.shape[0]):
                state = states[i].numpy()
                true_label = true_labels[i].item()

                state_tensor = torch.FloatTensor(state).unsqueeze(0).to(agent.device)
                features = agent.q_network.feature_layer(state_tensor)
                q_values = agent.q_network(state_tensor)
                action = np.argmax(q_values.cpu().data.numpy())

                featestA.append(features.cpu())
                KresA.append(torch.softmax(q_values, dim=1).cpu())
                targetctA.append(true_label)
                predctA.append(action)

    # Test on unknown classes
    with torch.no_grad():
        for idx, (test_x, test_label) in enumerate(test_loader_unknown):
            states = test_x.float().view(-1, 28 * 28)
            true_labels = test_label.long()

            for i in range(states.shape[0]):
                state = states[i].numpy()
                true_label = true_labels[i].item()

                state_tensor = torch.FloatTensor(state).unsqueeze(0).to(agent.device)
                features = agent.q_network.feature_layer(state_tensor)
                q_values = agent.q_network(state_tensor)
                action = np.argmax(q_values.cpu().data.numpy())

                featestD.append(features.cpu())
                KresD.append(torch.softmax(q_values, dim=1).cpu())
                targetctD.append(true_label)
                predctD.append(action)

    agent.q_network.train()

    # Return all collected data for compatibility with original code
    return agent, {
        'targetctA': targetctA,
        'predctA': predctA,
        'targetctD': targetctD,
        'predctD': predctD,
        'targettrain': targettrain,
        'featestA': featestA,
        'featestD': featestD,
        'featesttrain': featesttrain,
        'KresA': KresA,
        'KresD': KresD,
        'episode_rewards': episode_rewards
    }


def evaluate_agent(agent, test_loader_known, test_loader_unknown):
    """Evaluate agent performance"""
    agent.q_network.eval()

    correct_known = 0
    total_known = 0
    correct_unknown = 0
    total_unknown = 0

    # Test known classes
    with torch.no_grad():
        for test_x, test_label in test_loader_known:
            states = test_x.float().view(-1, 28 * 28)
            true_labels = test_label.long()

            for i in range(states.shape[0]):
                state = states[i].numpy()
                true_label = true_labels[i].item()

                state_tensor = torch.FloatTensor(state).unsqueeze(0).to(agent.device)
                q_values = agent.q_network(state_tensor)
                action = np.argmax(q_values.cpu().data.numpy())

                if action == true_label:
                    correct_known += 1
                total_known += 1

    # Test unknown classes
    with torch.no_grad():
        for test_x, test_label in test_loader_unknown:
            states = test_x.float().view(-1, 28 * 28)
            true_labels = test_label.long()

            for i in range(states.shape[0]):
                state = states[i].numpy()
                true_label = true_labels[i].item()  # Should all be unknown class (labeled as 5)

                state_tensor = torch.FloatTensor(state).unsqueeze(0).to(agent.device)
                q_values = agent.q_network(state_tensor)
                action = np.argmax(q_values.cpu().data.numpy())

                # If correctly identified as unknown class (action 5)
                if action == len(known):  # Unknown class label
                    correct_unknown += 1
                total_unknown += 1

    known_acc = correct_known / total_known if total_known > 0 else 0
    unknown_acc = correct_unknown / total_unknown if total_unknown > 0 else 0

    print(f"Known classes accuracy: {known_acc:.4f}")
    print(f"Unknown classes accuracy: {unknown_acc:.4f}")

    agent.q_network.train()


# %%
if __name__ == '__main__':
    # Train D3QN agent
    trained_agent, collected_data = train_d3qn_agent()

    # Extract collected data
    targetctA = collected_data['targetctA']
    predctA = collected_data['predctA']
    targetctD = collected_data['targetctD']
    predctD = collected_data['predctD']
    targettrain = collected_data['targettrain']
    featestA = collected_data['featestA']
    featestD = collected_data['featestD']
    featesttrain = collected_data['featesttrain']
    KresA = collected_data['KresA']
    KresD = collected_data['KresD']

    # Combine results
    tarad = targetctA + targetctD
    pread = predctA + predctD

    print("D3QN detection model for ACC in K+1 attack detection:", accuracy_score(tarad, pread))

    # Save all the files as in the original code
    if not os.path.exists('./savedata1'):
        os.makedirs('./savedata1')

    torch.save(tarad, './savedata1/tarad1.0.pkl')
    torch.save(pread, './savedata1/pread1.0.pkl')
    torch.save(targettrain, './savedata1/targettrain1.0.pkl')

    Kres = KresA + KresD
    torch.save(Kres, './savedata1/Kres1.0.pkl')

    featest = featestA + featestD
    Krestp = []
    for i in range(len(Kres)):
        Krestp.append(Kres[i].numpy().flatten())

    # 转换为2D numpy数组
    Krestp_array = np.array(Krestp)

    np.savetxt(r"./savedata1/Kres1.0.txt", Krestp_array)
    # 对应修改其他特征保存
    featestA_2d = [feat.squeeze(0) for feat in featestA]
    featestD_2d = [feat.squeeze(0) for feat in featestD]

    torch.save(featestA_2d, './savedata1/featestA1.0.pkl')
    torch.save(featestD_2d, './savedata1/featestD1.0.pkl')
    torch.save(featest, './savedata1/featest.pkl')
    # 转换为二维张量后再保存
    featesttrain_2d = [feat.squeeze(0) for feat in featesttrain]
    torch.save(featesttrain_2d, './savedata1/featesttrain1.0.pkl')

    # Save the trained model
    torch.save(trained_agent.q_network.state_dict(), './savedata1/Kmodel1.0.pth')

    # Generate confusion matrix
    import matplotlib.pyplot as plt
    import seaborn as sns
    from sklearn.metrics import confusion_matrix

    # Combine true labels and predicted labels
    tarad = targetctA + targetctD
    pread = predctA + predctD

    # Create test labels (6 classes: 0-4 known classes, 5 unknown class)
    test_labels = ['ARP poisoning', 'BeEF HTTP exploits',
                   'Mass HTTP requests', 'Metasploit exploits',
                   'Normal', 'Unknown']

    # Generate confusion matrix
    cm = confusion_matrix(tarad, pread)

    # Compute normalized confusion matrix (row normalization)
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

    # Plot confusion matrix (show decimals)
    # 调整图像尺寸和标签显示
    plt.figure(figsize=(14, 10))  # 增大图像尺寸
    sns.heatmap(cm_normalized, annot=True, fmt='.2f', cmap='Blues',
                xticklabels=test_labels,
                yticklabels=test_labels,
                annot_kws={"size": 12})

    plt.title('Confusion Matrix', fontsize=14)
    plt.xlabel('Predicted Labels', fontsize=12)
    plt.ylabel('True Labels', fontsize=12)
    plt.xticks(rotation=45, ha='right', fontsize=10)  # 调整字体大小
    plt.yticks(rotation=0, fontsize=10)  # 调整字体大小
    plt.tight_layout()
    # Save confusion matrix plot
    plt.savefig('./savedata1/confusion_matrix.png', dpi=300, bbox_inches='tight')

    plt.show()
