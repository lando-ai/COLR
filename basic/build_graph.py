import pickle
import argparse

#配置参数
parser = argparse.ArgumentParser()
parser.add_argument('--dataset', default='diginetica', help='diginetica/tmall/Nowplaying')
parser.add_argument('--sample_num', type=int, default=12) #设置每个物品取12相似的邻居
opt = parser.parse_args()

dataset = opt.dataset
sample_num = opt.sample_num

#加载会话序列数据--加载点击序列
seq = pickle.load(open('datasets/' + dataset + '/all_train_seq.txt', 'rb'))

#设置数据集中物品总数
if dataset == 'diginetica':
    num = 43098
elif dataset == "tmall":
    num = 40728
elif dataset == "Nowplaying":
    num = 60417
elif opt.dataset == 'retailrocket':
    num = 36969
elif opt.dataset == 'lastfm':
    num = 38616
elif opt.dataset == 'yoochoose64':
    num = 37484
else:
    num = 3

relation = []

all_test = set()

adj1 = [dict() for _ in range(num)]
adj = [[] for _ in range(num)]

#构建物品共现关系
for i in range(len(seq)): #遍历每一个用户会话
    data = seq[i]
    for k in range(1, 4):
        for j in range(len(data)-k):
            relation.append([data[j], data[j+k]])
            relation.append([data[j+k], data[j]]) #将短距离内的物品视作邻居物品

#统计两个物品一起出现了多少次
for tup in relation:
    if tup[1] in adj1[tup[0]].keys():
        adj1[tup[0]][tup[1]] += 1
    else:
        adj1[tup[0]][tup[1]] = 1

weight = [[] for _ in range(num)]

#按共现次数排序 取top12最相似邻居
for t in range(num):
    x = [v for v in sorted(adj1[t].items(), reverse=True, key=lambda x: x[1])]
    adj[t] = [v[0] for v in x]
    weight[t] = [v[1] for v in x]

for i in range(num):
    adj[i] = adj[i][:sample_num]
    weight[i] = weight[i][:sample_num]

pickle.dump(adj, open('datasets/' + dataset + '/adj_' + str(sample_num) + '.pkl', 'wb'))
pickle.dump(weight, open('datasets/' + dataset + '/num_' + str(sample_num) + '.pkl', 'wb'))
