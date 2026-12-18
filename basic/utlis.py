import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset


def split_validation(train_set, valid_portion):
    train_set_x, train_set_y = train_set
    n_samples = len(train_set_x)
    sidx = np.arange(n_samples, dtype='int32')
    np.random.shuffle(sidx)
    n_train = int(np.round(n_samples * (1. - valid_portion)))
    valid_set_x = [train_set_x[s] for s in sidx[n_train:]]
    valid_set_y = [train_set_y[s] for s in sidx[n_train:]]
    train_set_x = [train_set_x[s] for s in sidx[:n_train]]
    train_set_y = [train_set_y[s] for s in sidx[:n_train]]

    return (train_set_x, train_set_y), (valid_set_x, valid_set_y)


def handle_data(inputData, train_len=None):
    len_data = [len(nowData) for nowData in inputData]
    if train_len is None:
        max_len = max(len_data)
    else:
        max_len = train_len
    # reverse the sequence
    us_pois = [list(reversed(upois)) + [0] * (max_len - le) if le < max_len else list(reversed(upois[-max_len:]))
               for upois, le in zip(inputData, len_data)]
    us_msks = [[1] * le + [0] * (max_len - le) if le < max_len else [1] * max_len
               for le in len_data]
    return us_pois, us_msks, max_len


def handle_adj(adj_dict, n_entity, sample_num, num_dict=None):
    adj_entity = np.zeros([n_entity, sample_num], dtype=np.int64)
    num_entity = np.zeros([n_entity, sample_num], dtype=np.int64)
    for entity in range(1, n_entity):
        neighbor = list(adj_dict[entity])
        neighbor_weight = list(num_dict[entity])
        n_neighbor = len(neighbor)
        if n_neighbor == 0:
            continue
        if n_neighbor >= sample_num:
            sampled_indices = np.random.choice(list(range(n_neighbor)), size=sample_num, replace=False)
        else:
            sampled_indices = np.random.choice(list(range(n_neighbor)), size=sample_num, replace=True)
        adj_entity[entity] = np.array([neighbor[i] for i in sampled_indices])
        num_entity[entity] = np.array([neighbor_weight[i] for i in sampled_indices])

    return adj_entity, num_entity


class Data(Dataset):
    def __init__(self, data, train_len=None):
        inputs, mask, max_len = handle_data(data[0], train_len)
        self.inputs = np.asarray(inputs)
        self.targets = np.asarray(data[1])
        self.mask = np.asarray(mask)
        self.length = len(data[0])
        self.max_len = max_len

    def __getitem__(self, index):
        u_input, mask, target = self.inputs[index], self.mask[index], self.targets[index]

        max_n_node = self.max_len
        node = np.unique(u_input)
        items = node.tolist() + (max_n_node - len(node)) * [0]
        adj = np.zeros((max_n_node, max_n_node))
        for i in np.arange(len(u_input) - 1):
            u = np.where(node == u_input[i])[0][0]
            adj[u][u] = 1
            if u_input[i + 1] == 0:
                break
            v = np.where(node == u_input[i + 1])[0][0]
            if u == v or adj[u][v] == 4:
                continue
            adj[v][v] = 1
            if adj[v][u] == 2:
                adj[u][v] = 4
                adj[v][u] = 4
            else:
                adj[u][v] = 2
                adj[v][u] = 3

        alias_inputs = [np.where(node == i)[0][0] for i in u_input]

        return [torch.tensor(alias_inputs), torch.tensor(adj), torch.tensor(items),
                torch.tensor(mask), torch.tensor(target), torch.tensor(u_input)]

    def __len__(self):
        return self.length


# =========================
# 偏置传播诊断指标（模型无关，纯函数）
# =========================

def _spearman_rank_correlation(x, y):
    """
    手动计算 Spearman 秩相关系数（不依赖 scipy）。
    返回 rho ∈ [-1, 1]
    """
    n = len(x)
    if n < 3:
        return 0.0
    x_rank = np.argsort(np.argsort(x)).astype(np.float64) + 1.0
    y_rank = np.argsort(np.argsort(y)).astype(np.float64) + 1.0
    x_mean = x_rank.mean()
    y_mean = y_rank.mean()
    cov = ((x_rank - x_mean) * (y_rank - y_mean)).sum()
    std_x = np.sqrt(((x_rank - x_mean) ** 2).sum())
    std_y = np.sqrt(((y_rank - y_mean) ** 2).sum())
    if std_x < 1e-10 or std_y < 1e-10:
        return 0.0
    return cov / (std_x * std_y)


def compute_ECI(embedding_weight, head_items, tail_items, num_node, device):
    """
    ECI (Embedding Collapse Index): 嵌入坍缩指数。
    
    输入:
        embedding_weight: [V, D] 物品嵌入表
        head_items: set, 头部物品 ID 集合
        tail_items: set, 长尾物品 ID 集合
        num_node: int, 物品总数
        device: torch device
    返回:
        ECI 标量, None 表示无法计算
    计算方式:
        numerator = mean(cos(tail_emb, head_center))
        denominator = mean(cos(random_pairs))
        ECI = numerator / denominator
    解读:
        ECI ~ 1.0: 无明显坍缩
        ECI > 1.0: 长尾向头部中心坍缩
    """
    head_mask = torch.zeros(num_node, dtype=torch.bool, device=device)
    for item in head_items:
        head_mask[int(item)] = True
    head_mask[0] = False
    tail_mask = torch.zeros(num_node, dtype=torch.bool, device=device)
    for item in tail_items:
        tail_mask[int(item)] = True
    if head_mask.sum() < 2 or tail_mask.sum() < 2:
        return None
    head_center = F.normalize(embedding_weight[head_mask].mean(dim=0), p=2.0, dim=-1)
    tail_embs_norm = F.normalize(embedding_weight[tail_mask], p=2.0, dim=-1)
    numerator = torch.matmul(tail_embs_norm, head_center).mean().item()
    valid_items = torch.arange(1, num_node, device=device)
    n_valid = valid_items.size(0)
    n_pairs = min(10000, n_valid * n_valid)
    rng = torch.Generator().manual_seed(42)
    idx1 = torch.randint(0, n_valid, (n_pairs,), generator=rng).to(device)
    idx2 = torch.randint(0, n_valid, (n_pairs,), generator=rng).to(device)
    emb1 = F.normalize(embedding_weight[idx1], p=2.0, dim=-1)
    emb2 = F.normalize(embedding_weight[idx2], p=2.0, dim=-1)
    denominator = (emb1 * emb2).sum(dim=-1).mean().item()
    return numerator / (denominator + 1e-8)


def compute_NFL(embedding_weight, item_freq, num_node):
    """
    NFL (Norm-Frequency Lock-in): 范数-频率锁定系数。
    
    输入:
        embedding_weight: [V, D] 物品嵌入表
        item_freq: numpy array, 长度 V 的物品频率
        num_node: int, 物品总数
    返回:
        NFL 标量 (Spearman rho), None 表示无法计算
    计算方式:
        NFL = Spearman(freq, ||v_i||_2)
    解读:
        NFL ~ 0.0: 范数与频率无关(理想)
        NFL > 0.3: 存在显著正相关
        NFL > 0.7: 强相关(点积偏置严重)
    """
    norms = torch.norm(embedding_weight, p=2, dim=-1).detach().cpu().numpy()
    valid_mask = (item_freq > 0) & (np.arange(num_node) > 0)
    freq_valid = item_freq[valid_mask]
    norms_valid = norms[valid_mask]
    if len(freq_valid) < 3:
        return None
    return _spearman_rank_correlation(freq_valid, norms_valid)


def build_head_mask_diag(head_items, num_node, device):
    """
    构建用于 GIR 计算的头部物品掩码。
    返回 boolean tensor [V], padding(item 0) 被设为 False。
    """
    mask = torch.zeros(num_node, dtype=torch.bool, device=device)
    for item in head_items:
        mask[int(item)] = True
    mask[0] = False
    return mask
