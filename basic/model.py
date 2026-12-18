import datetime
import math
import csv
import os
import numpy as np
import torch
from torch import nn
from tqdm import tqdm
from aggregator import LocalAggregator, GlobalAggregator #导入GNN主体 更新会话及物品嵌入向量
from np_model import DeterministicNet, LatentNet, Decoder
from torch.nn import Module, Parameter
import torch.nn.functional as F

# =========================
# Long-tail Metric Tools
# =========================


#会话的特征提取器 → 将会话编码【输入会话输出特征向量】
class CombineGraph(Module):
    #初始化会话内聚合器+全局聚合器+物品嵌入+位置嵌入+注意力层+损失函数
    def __init__(self, opt, num_node, adj_all, num):
        super(CombineGraph, self).__init__()
        self.opt = opt

        self.batch_size = opt.batch_size
        self.num_node = num_node
        self.dim = opt.hiddenSize
        self.dropout_local = opt.dropout_local
        self.dropout_global = opt.dropout_global
        self.hop = opt.n_iter
        self.sample_num = opt.n_sample
        self.adj_all = trans_to_cuda(torch.Tensor(adj_all)).long()
        self.num = trans_to_cuda(torch.Tensor(num)).float()

        # Aggregator
        self.local_agg = LocalAggregator(self.dim, self.opt.alpha, dropout=0.0)
        self.global_agg = []
        for i in range(self.hop):
            if opt.activate == 'relu':
                agg = GlobalAggregator(self.dim, opt.dropout_gcn, act=torch.relu)
            else:
                agg = GlobalAggregator(self.dim, opt.dropout_gcn, act=torch.tanh)
            self.add_module('agg_gcn_{}'.format(i), agg)
            self.global_agg.append(agg)

        # Item representation & Position representation
        self.embedding = nn.Embedding(num_node, self.dim, padding_idx=0)
        self.pos_embedding = nn.Embedding(200, self.dim)

        # Parameters
        self.w_1 = nn.Parameter(torch.Tensor(2 * self.dim, self.dim))
        self.w_2 = nn.Parameter(torch.Tensor(self.dim, 1))
        self.glu1 = nn.Linear(self.dim, self.dim)
        self.glu2 = nn.Linear(self.dim, self.dim, bias=False)
        self.linear_transform = nn.Linear(self.dim, self.dim, bias=False)

        self.leakyrelu = nn.LeakyReLU(opt.alpha)
        self.loss_function = nn.CrossEntropyLoss()
        self.optimizer = torch.optim.Adam(self.parameters(), lr=opt.lr, weight_decay=opt.l2)
        self.scheduler = torch.optim.lr_scheduler.StepLR(self.optimizer, step_size=opt.lr_dc_step, gamma=opt.lr_dc)

        self.reset_parameters()

    def reset_parameters(self): #参数初始化
        stdv = 1.0 / math.sqrt(self.dim)
        for weight in self.parameters():
            weight.data.uniform_(-stdv, stdv)

    def sample(self, target, n_sample): #采样全局邻居物品
        return self.adj_all[target.view(-1)], self.num[target.view(-1)]

    def compute_scores(self, hidden, mask): #生成最终会话向量 → 注意力加权 掩码只能看到之前的序列信息
        mask = mask.float().unsqueeze(-1)

        batch_size = hidden.shape[0]
        len = hidden.shape[1]
        pos_emb = self.pos_embedding.weight[:len]
        pos_emb = pos_emb.unsqueeze(0).repeat(batch_size, 1, 1)

        hs = torch.sum(hidden * mask, -2) / torch.sum(mask, 1)
        hs = hs.unsqueeze(-2).repeat(1, len, 1)
        nh = torch.matmul(torch.cat([pos_emb, hidden], -1), self.w_1)
        nh = torch.tanh(nh)
        nh = torch.sigmoid(self.glu1(nh) + self.glu2(hs))
        beta = torch.matmul(nh, self.w_2)
        beta = beta * mask
        select = torch.sum(beta * hidden, 1)
        #select = F.normalize(select, p=2.0, dim=-1)

        # [b, d]
        return select
    #前向传播：local会话内部 global全局物品图
    def forward(self, inputs, adj, mask_item, item):
        batch_size = inputs.shape[0]
        seqs_len = inputs.shape[1]
        h = self.embedding(inputs)

        # local
        h_local = self.local_agg(h, adj, mask_item)

        # global
        item_neighbors = [inputs]
        weight_neighbors = []
        support_size = seqs_len

        for i in range(1, self.hop + 1):
            item_sample_i, weight_sample_i = self.sample(item_neighbors[-1], self.sample_num)
            support_size *= self.sample_num
            item_neighbors.append(item_sample_i.view(batch_size, support_size))
            weight_neighbors.append(weight_sample_i.view(batch_size, support_size))

        entity_vectors = [self.embedding(i) for i in item_neighbors]
        weight_vectors = weight_neighbors

        session_info = []
        item_emb = self.embedding(item) * mask_item.float().unsqueeze(-1)
        
        # mean 
        sum_item_emb = torch.sum(item_emb, 1) / torch.sum(mask_item.float(), -1).unsqueeze(-1)

        
        sum_item_emb = sum_item_emb.unsqueeze(-2)
        for i in range(self.hop):
            session_info.append(sum_item_emb.repeat(1, entity_vectors[i].shape[1], 1))

        for n_hop in range(self.hop):
            entity_vectors_next_iter = []
            shape = [batch_size, -1, self.sample_num, self.dim]
            for hop in range(self.hop - n_hop):
                aggregator = self.global_agg[n_hop]
                vector = aggregator(self_vectors=entity_vectors[hop],
                                    neighbor_vector=entity_vectors[hop+1].view(shape),
                                    masks=None,
                                    batch_size=batch_size,
                                    neighbor_weight=weight_vectors[hop].view(batch_size, -1, self.sample_num),
                                    extra_vector=session_info[hop])
                entity_vectors_next_iter.append(vector)
            entity_vectors = entity_vectors_next_iter

        h_global = entity_vectors[0].view(batch_size, seqs_len, self.dim)

        # combine 特征融合
        h_local = F.dropout(h_local, self.dropout_local, training=self.training)
        h_global = F.dropout(h_global, self.dropout_global, training=self.training)
        output = h_local + h_global

        return output #输出的是物品嵌入向量叠加位置信息的更新

#深度学习训练用GPU 实现自动判断和自动搬运
def trans_to_cuda(variable):
    if torch.cuda.is_available():
        return variable.cuda()
    else:
        return variable

#把数据送到CPU上计算具体数值
def trans_to_cpu(variable):
    if torch.cuda.is_available():
        return variable.cpu()
    else:
        return variable






#负责找相似会话、先验后验建模、训练、推理、计算损失
class NP_MISR(nn.Module):
    def __init__(self, opt, num_node, gnn, gnn_weights_path='./pretrain/retailrocketweight/gnn_weights11.pth'):
        super(NP_MISR, self).__init__()

        self.opt = opt
        self.num_class = num_node
        self.num_latent = opt.num_latent
        self.batch_size = opt.batch_size
        self.current_epoch = 0

        self.gnn = gnn
        self.gnn.load_state_dict(torch.load(gnn_weights_path))
        # 冻结 GNN：embedding 表作为固定参考系，训练时只更新 decoder。
        # S-CI/HIR-Raw/STA 三个诊断指标算在 decoder 输出的会话表示和 raw logit 上，
        # 即使 GNN 冻结也随 epoch 动态变化，能对比 baseline 和 full 框架的差异。
        self.gnn.eval()
        for param in self.gnn.parameters():
            param.requires_grad = False

        d_model = opt.hiddenSize

        # =========================
        # 1. 相似会话注意力去噪聚合
        # use_context_attn=False 时，DeterministicNet 自动退回 mean pooling
        # =========================
        self.deterministicNet = DeterministicNet(
            d_model,
            d_model,
            d_model,
            use_attention=getattr(opt, "use_context_attn", False)
        )

        self.latent_encoder = LatentNet(d_model, d_model, self.num_latent)
        self.decoder = Decoder(d_model * 3, d_model)

        # =========================
        # TDIE 开关与超参数
        # =========================
        self.use_tdie = getattr(opt, "use_tdie", False)
        self.warmup_epochs = getattr(opt, "warmup_epochs", 2)

        self.tail_weight_max = getattr(opt, "tail_weight_max", 1.30)
        self.tail_weight_min = getattr(opt, "tail_weight_min", 0.90)
        self.tail_weight_beta = getattr(opt, "tail_weight_beta", 5.0)

        self.intent_aug_weight = getattr(opt, "intent_aug_weight", 0.05)
        self.intent_aug_gamma = getattr(opt, "intent_aug_gamma", 0.15)
        self.intent_keep_ratio = getattr(opt, "intent_keep_ratio", 0.50)

        self.cons_loss_weight = getattr(opt, "cons_loss_weight", 0.01)

        self.hard_neg_weight = getattr(opt, "hard_neg_weight", 0.01)
        self.hard_neg_k = getattr(opt, "hard_neg_k", 20)
        self.hard_neg_pool = getattr(opt, "hard_neg_pool", 50)

        # =========================
        # Tail Coverage Rerank
        # 长尾覆盖率增强：只在推理阶段启用，不改变训练主干
        # =========================
        self.use_tail_coverage_rerank = getattr(opt, "use_tail_coverage_rerank", False)
        self.tail_cov_pool = getattr(opt, "tail_cov_pool", 300)
        self.tail_cov_protect_topn = getattr(opt, "tail_cov_protect_topn", 5)
        self.tail_cov_quota20 = getattr(opt, "tail_cov_quota20", 5)
        self.tail_cov_lambda = getattr(opt, "tail_cov_lambda", 0.10)
        self.pop_penalty_lambda = getattr(opt, "pop_penalty_lambda", 0.04)
        self.tail_cov_max_ratio20 = getattr(opt, "tail_cov_max_ratio20", 1.0)


        self.tail_weight_tensor = None
        self.item_freq_tensor = None
        self.tail_mask_tensor = None
        self.head_mask_tensor = None

        # =========================
        # Popularity Debias Score
        # score' = score - lambda * normalized_log_popularity
        # 默认只在 eval 推理阶段启用，避免训练阶段过度扰动 Recall / MRR
        # =========================
        self.use_pop_debias_score = getattr(opt, "use_pop_debias_score", False)
        self.pop_debias_lambda = getattr(opt, "pop_debias_lambda", 0.03)
        self.pop_debias_mode = getattr(opt, "pop_debias_mode", "eval")
        self.popularity_bias_tensor = None

        # =========================
        # CGPD: Confidence-Gated Popularity Debiasing
        # 个人设计点：保留原始 popularity debias 主体，只把固定 lambda 改成置信度门控 lambda。
        # 1. 模型越自信，越少扰动，保护 Recall / MRR；
        # 2. 模型越不自信，越增强去偏，修正热门物品在模糊边界中的优势；
        # 3. gate 默认限制在很窄范围，避免影响原始强指标。
        # =========================
        self.use_cgpd = getattr(opt, "use_cgpd", False)
        self.cgpd_alpha = getattr(opt, "cgpd_alpha", 0.20)
        self.cgpd_tau = getattr(opt, "cgpd_tau", 0.20)
        self.cgpd_topk = getattr(opt, "cgpd_topk", 20)
        self.cgpd_min_gate = getattr(opt, "cgpd_min_gate", 0.95)
        self.cgpd_max_gate = getattr(opt, "cgpd_max_gate", 1.05)
        self.cgpd_protect_topn = getattr(opt, "cgpd_protect_topn", 0)

        # 兼容旧版 micro 参数；本版不再调用 micro 逻辑。
        self.use_micro_personal_pop = False

        # =========================
        # Stage 1: 表示层 - 长尾嵌入几何正则化 (Tail Geometry Regularization)
        # 1. 反坍缩项：防止长尾embedding被热门引力拉向头部中心 → 恢复几何可分离性
        # 2. 利用已有一致性约束 (cons_loss_weight) 实现同一物品跨上下文一致性
        # =========================
        self.tail_geo_reg_enabled = getattr(opt, "tail_geo_reg_enabled", False)
        self.tail_geo_reg_weight = getattr(opt, "tail_geo_reg_weight", 0.01)
        self.tail_anti_collapse_margin = getattr(opt, "tail_anti_collapse_margin", 0.20)
        # 主模型动态表示层正则（作用于意图增强分支）的超参
        # 若 main.py 未新增对应参数，以下默认值保证可直接运行
        self.tail_tgt_consist_margin = getattr(opt, "tail_tgt_consist_margin", 0.30)
        self.tail_tgt_consist_weight = getattr(opt, "tail_tgt_consist_weight", self.tail_geo_reg_weight)

        # =========================
        # Stage 2: 训练层 - 梯度重标定 (Gradient Recalibration)
        # 长尾物品做正样本时，识别头部负样本的梯度干扰率，动态增大幅值
        # 让模型从“排除热门”转向“选中长尾”
        # =========================
        self.grad_recalib_enabled = getattr(opt, "grad_recalib_enabled", False)
        self.grad_recalib_alpha = getattr(opt, "grad_recalib_alpha", 0.30)
        self.grad_recalib_temp = getattr(opt, "grad_recalib_temp", 2.0)
        self.grad_recalib_topk = getattr(opt, "grad_recalib_topk", 50)

        # =========================
        # Stage 3: 预测层 - 置信度校准评分 (Confidence-Calibrated Scoring)
        # 学习物品级温度系数 τ_i：模型有把握的长尾物品 τ_i 小→得分放大
        # 没把握的 τ_i 大→不强行推 → 解耦流行度与得分的虚假相关
        # =========================
        self.conf_calib_enabled = getattr(opt, "conf_calib_enabled", False)
        self.conf_calib_momentum = getattr(opt, "conf_calib_momentum", 0.90)
        self.conf_calib_min_tau = getattr(opt, "conf_calib_min_tau", 0.50)
        self.conf_calib_max_tau = getattr(opt, "conf_calib_max_tau", 2.00)
        self.conf_calib_eps = getattr(opt, "conf_calib_eps", 1e-4)
        self.register_buffer("item_temperature", torch.ones(1))

        # =========================
        # Tail Candidate Injection + Dual-Pool Rerank
        # 在原始 base_pool 之外，额外从 tail-only pool 中补召回长尾候选。
        # 目的：解决真实长尾 item 根本进不了原始 top-pool，导致后续 rerank 无法挽救的问题。
        # =========================
        self.use_tail_candidate_injection = getattr(opt, "use_tail_candidate_injection", False)
        self.tail_inject_pool = getattr(opt, "tail_inject_pool", 300)
        self.tail_inject_lambda = getattr(opt, "tail_inject_lambda", 0.02)
        self.tail_inject_pop_penalty_lambda = getattr(opt, "tail_inject_pop_penalty_lambda", 0.00)
        # V1: 注入候选强制进入 Top-K 的专属名额。之前注入的候选会被 final_order[:pool] 截断丢掉，
        # 这里单独预留名额并优先于 base_pool 自己的 tail 强制塞进 Top-K，让注入真正生效。
        self.tail_inject_quota = getattr(opt, "tail_inject_quota", 1)
        # V2: 注入分数闸门。仅当注入候选 adjusted score >= gate * 自然Top-K边界分数时才允许被强制进Top-K。
        # gate=1.0: 结构性不降基础指标；gate<1.0: 以基础指标换长尾；gate<=0: 关闭闸门=旧行为
        self.tail_inject_score_gate = getattr(opt, "tail_inject_score_gate", 1.0)

        self.optimizer = torch.optim.Adam(
            filter(lambda p: p.requires_grad, self.parameters()),
            lr=0.001,
            weight_decay=1e-5
        )
        self.scheduler = torch.optim.lr_scheduler.StepLR(self.optimizer, step_size=3, gamma=0.1)
        self.batch_kl_losses = []

    def set_longtail_info(self, longtail_info):
        """
        由 train_test 在每个 epoch 开始前调用。
        1. 构建 tail-aware CE 权重；
        2. 构建 tail mask 和 head mask；
        3. 构建 Popularity Debias Score 需要的热门惩罚向量。
        """
        if longtail_info is None:
            return

        device = next(self.parameters()).device

        item_freq = torch.tensor(
            longtail_info["item_freq"],
            dtype=torch.float32,
            device=device
        )

        # =========================
        # 1. Tail-aware CE 权重
        # 频率越低，权重越大；再归一化到均值附近，避免过强破坏 MRR
        # =========================
        weight = 1.0 / torch.log(item_freq + self.tail_weight_beta)

        valid_mask = item_freq > 0
        if valid_mask.sum() > 0:
            weight = weight / (weight[valid_mask].mean() + 1e-8)

        weight = torch.clamp(
            weight,
            min=self.tail_weight_min,
            max=self.tail_weight_max
        )

        if weight.size(0) > 0:
            weight[0] = 1.0

        # =========================
        # 2. tail item mask & head item mask
        # =========================
        tail_mask = torch.zeros(self.num_class, dtype=torch.bool, device=device)
        for item in longtail_info["tail_items"]:
            item = int(item)
            if 0 <= item < self.num_class:
                tail_mask[item] = True

        head_mask = torch.zeros(self.num_class, dtype=torch.bool, device=device)
        for item in longtail_info["head_items"]:
            item = int(item)
            if 0 <= item < self.num_class:
                head_mask[item] = True
        head_mask[0] = False  # padding item 排除

        self.item_freq_tensor = item_freq
        self.tail_weight_tensor = weight
        self.tail_mask_tensor = tail_mask
        self.head_mask_tensor = head_mask

        # =========================
        # 3. Popularity Debias Score 热门惩罚项
        # 使用 log1p(freq) 防止头部物品频次过大导致惩罚爆炸
        # 再归一化到 [0, 1]
        # =========================
        popularity_bias = torch.log1p(torch.clamp(item_freq, min=0.0))

        if popularity_bias.max() > 0:
            popularity_bias = popularity_bias / (popularity_bias.max() + 1e-8)

        if popularity_bias.size(0) > 0:
            popularity_bias[0] = 0.0

        self.popularity_bias_tensor = popularity_bias

        # =========================
        # 4. 初始化物品级温度系数 τ_i
        # 只在 conf_calib 模式且第一次调用时 resize
        # =========================
        if self.conf_calib_enabled:
            if self.item_temperature.numel() != self.num_class:
                self.item_temperature = torch.ones(self.num_class, device=device)

    def _should_apply_pop_debias_score(self):
        """
        判断当前阶段是否启用 Popularity Debias Score。
        """
        if not self.use_pop_debias_score:
            return False

        if self.popularity_bias_tensor is None:
            return False

        if self.pop_debias_lambda <= 0:
            return False

        if self.pop_debias_mode == "train":
            return self.training

        if self.pop_debias_mode == "eval":
            return not self.training

        if self.pop_debias_mode == "train_eval":
            return True

        return False

    def _estimate_cgpd_gate(self, logit):
        """
        根据当前样本输出分布估计 CGPD gate。

        直觉：
        - Top1 和 TopK 均值差距越大，模型越自信，不需要强去偏；
        - Top1 和 TopK 均值差距越小，模型越不自信，热门物品更容易主导排序，适当增强去偏。

        支持 logit 形状：
        1. [1, V]
        2. [B, V]
        3. [T, V]
        4. [1, T, V] / [B, T, V]
        返回的 gate 会自动 broadcast 到 logit。
        """
        if not self.use_cgpd:
            return None

        if self.cgpd_alpha <= 0:
            return None

        num_items = logit.size(-1)
        if num_items <= 1:
            return None

        k = min(int(self.cgpd_topk), num_items)
        if k <= 1:
            return None

        score = logit.detach()
        top_values = torch.topk(score, k=k, dim=-1).values
        top1 = top_values[..., 0]
        top_mean = top_values.mean(dim=-1)
        gap = torch.clamp(top1 - top_mean, min=0.0)

        tau = max(float(self.cgpd_tau), 1e-6)
        uncertainty = torch.exp(-gap / tau)

        gate = 1.0 + float(self.cgpd_alpha) * uncertainty
        gate = torch.clamp(
            gate,
            min=float(self.cgpd_min_gate),
            max=float(self.cgpd_max_gate)
        )

        # 让 gate 可以和 [*, V] 的 popularity penalty 广播。
        gate = gate.unsqueeze(-1)
        return gate

    def _apply_popularity_debias_score(self, logit):
        """
        Popularity Debias Score + CGPD.

        原始 popularity debias:
            score' = score - lambda * normalized_log_popularity

        CGPD 个人设计:
            score' = score - lambda * gate(s) * normalized_log_popularity

        其中 gate(s) 由当前样本的预测置信度决定：
        - 模型越自信，gate 越接近 1 或更小；
        - 模型越不自信，gate 略微增大，让 popularity debias 在模糊边界中更强。

        注意：gate 默认范围很窄，主要目标是“有个人设计但不破坏原始指标”。
        logit 支持 [T,V] / [1,V] / [B,V] / [B,T,V]。
        """
        if not self._should_apply_pop_debias_score():
            return logit

        device = logit.device
        bias = self.popularity_bias_tensor.to(device).detach()

        # 记录原始高置信分数；默认不保护，只有 cgpd_protect_topn > 0 才启用。
        original_logit = logit
        protected_idx = None
        protected_score = None
        if (
            self.use_cgpd
            and (not self.training)
            and int(self.cgpd_protect_topn) > 0
            and logit.dim() == 2
            and logit.size(0) == 1
        ):
            protect_k = min(int(self.cgpd_protect_topn), logit.size(-1))
            if protect_k > 0:
                protected_idx = torch.topk(logit, k=protect_k, dim=-1).indices
                protected_score = logit.gather(-1, protected_idx)

        # popularity penalty broadcast 到 logit 维度。
        while bias.dim() < logit.dim():
            bias = bias.unsqueeze(0)

        gate = self._estimate_cgpd_gate(logit)
        if gate is None:
            gate = 1.0

        penalty = float(self.pop_debias_lambda) * gate * bias
        new_logit = logit - penalty

        # 可选保护：只保护最终 [1,V] 输出，默认不启用，避免改变原有 AvgPop 框架。
        if protected_idx is not None and protected_score is not None:
            new_logit = new_logit.clone()
            new_logit.scatter_(-1, protected_idx, protected_score)

        if new_logit.size(-1) > 0:
            new_logit[..., 0] = -1e9

        return new_logit

    def _apply_micro_personal_pop_debias(self, logit):
        """
        Micro Personal Popularity Debias.

        这是在原始 popularity debias 上的“小改动个人设计”，不是重新做重排。

        原始 popularity debias 已经完成：
            score' = score - lambda * popularity

        本函数只做一个很小的二次校正：
        1. 保护原始 Top-N，保证主指标稳定；
        2. 在候选池中计算相对流行度，而不是继续使用绝对流行度；
        3. 只对边界区域的相对热门 item 做极轻微扣分。

        设计解释：
        长尾物品通常不是被 Top-1/Top-3 这种高置信候选压掉，
        而是在 Top-K 边界附近被一批相对热门但置信度没那么高的 item 挤出去。
        所以这里不动高置信头部，只轻微修正边界区域。

        logit: [1, V]
        return: [1, V]
        """
        if not self.use_micro_personal_pop:
            return logit

        if self.training:
            return logit

        if self.popularity_bias_tensor is None:
            return logit

        if self.micro_pop_lambda_ratio <= 0:
            return logit

        # 为了不影响训练和多兴趣内部 logits，只处理最终 [1, V] 输出。
        if logit.dim() != 2 or logit.size(0) != 1:
            return logit

        device = logit.device
        num_items = logit.size(1)
        if num_items <= 1:
            return logit

        pool = min(int(self.micro_pop_pool), num_items)
        protect_topn = min(int(self.micro_pop_protect_topn), pool)
        boundary_end = min(int(self.micro_pop_boundary_end), pool)

        if boundary_end <= protect_topn:
            return logit

        original_logit = logit
        top_idx = torch.topk(original_logit, k=pool, dim=1).indices.squeeze(0)  # [pool]

        protected_idx = top_idx[:protect_topn]
        boundary_idx = top_idx[protect_topn:boundary_end]

        if boundary_idx.numel() == 0:
            return logit

        pop = self.popularity_bias_tensor.to(device).detach().float()
        pool_pop = pop[top_idx]
        pool_mean_pop = pool_pop.mean()

        # 相对流行度：只惩罚“比当前候选池平均更热门”的 item。
        relative_pop = torch.clamp(pop[boundary_idx] - pool_mean_pop, min=0.0)

        if relative_pop.max() <= 0:
            return logit

        # 排名越靠后，越接近 Top-K 边界，允许的微调越强；整体强度仍然很小。
        pos = torch.arange(
            protect_topn,
            boundary_end,
            device=device,
            dtype=torch.float32
        )
        denom = max(1, boundary_end - protect_topn - 1)
        rank_weight = (pos - protect_topn) / denom
        rank_weight = torch.clamp(rank_weight, min=0.0, max=1.0)

        extra_lambda = float(self.pop_debias_lambda) * float(self.micro_pop_lambda_ratio)
        penalty = extra_lambda * relative_pop * rank_weight

        new_logit = original_logit.clone()
        new_logit[0, boundary_idx] = new_logit[0, boundary_idx] - penalty

        # 双保险：恢复高置信 Top-N 原始分数，避免影响 MRR。
        new_logit[0, protected_idx] = original_logit[0, protected_idx]

        # padding item 不推荐。
        if num_items > 0:
            new_logit[0, 0] = -1e9

        return new_logit

    def _tdie_active(self):
        return self.use_tdie and (self.current_epoch >= self.warmup_epochs)

    def _get_raw_inputs_from_data(self, data):
        """
        尝试从 DataLoader batch 中取出原始 session item 序列。
        data 格式通常是：
        alias_inputs, adj, items, mask, targets, inputs
        """
        try:
            raw_inputs = data[-1]
            raw_inputs = trans_to_cuda(raw_inputs).long()

            if raw_inputs.dim() == 3 and raw_inputs.size(1) == 1:
                raw_inputs = raw_inputs.squeeze(1)

            return raw_inputs
        except Exception:
            return None

    def _build_denoised_session_repr(self, current_session, seq_items):
        """
        目标会话去噪增强：
        用当前 session 的后缀核心 item embedding 构造 anchor，
        再和原始 current_session 做小比例残差融合。

        current_session: [1, D]
        seq_items:       [L]
        return:          [1, D]
        """
        if seq_items is None:
            return current_session

        if seq_items.dim() > 1:
            seq_items = seq_items.reshape(-1)

        valid_items = seq_items[seq_items > 0]

        if valid_items.numel() == 0:
            return current_session

        keep_num = max(1, int(valid_items.numel() * self.intent_keep_ratio))
        core_items = valid_items[-keep_num:].long()

        core_emb = self.gnn.embedding(core_items)  # [K, D]
        anchor = core_emb.mean(dim=0, keepdim=True)  # [1, D]

        clean_session = (1.0 - self.intent_aug_gamma) * current_session + self.intent_aug_gamma * anchor
        return clean_session

    def _tail_aware_ce(self, logit, label_expand):
        """
        长尾感知 CE。
        logit:        [T, V]
        label_expand: [T]
        """
        if (not self._tdie_active()) or (self.tail_weight_tensor is None):
            loss = F.cross_entropy(logit, label_expand, ignore_index=0)
            # Stage 2 关闭或尚未 warmup 时，仍统计原始 CE 的有效梯度。
            self._record_recalibrated_logit_gradient(
                logit, label_expand, torch.ones_like(label_expand, dtype=logit.dtype)
            )
            return loss

        ce = F.cross_entropy(
            logit,
            label_expand,
            ignore_index=0,
            reduction='none'
        )

        weight = self.tail_weight_tensor[label_expand].detach()
        loss = (ce * weight).mean()
        # 未启用动态 recalibration 时，记录实际 tail-aware loss 的梯度。
        self._record_recalibrated_logit_gradient(logit, label_expand, weight)
        return loss

    def _mixed_hard_negative_loss(self, base_score, label):
        """
        混合 Hard Negative 排序监督。
        base_score: [1, V]
        label:      [1]
        """
        if (not self._tdie_active()) or self.hard_neg_weight <= 0:
            return base_score.new_tensor(0.0)

        target = int(label.view(-1)[0].detach().cpu().item())
        if target <= 0 or target >= self.num_class:
            return base_score.new_tensor(0.0)

        scores = base_score.squeeze(0)  # [V]
        device = scores.device
        neg_list = []

        # 1) baseline 高分负样本
        score_for_top = scores.detach().clone()
        score_for_top[0] = -1e9
        score_for_top[target] = -1e9

        k1 = min(self.hard_neg_pool, max(1, self.num_class - 2))
        neg_base = torch.topk(score_for_top, k=k1).indices
        neg_list.append(neg_base)

        # 2) semantic 相似负样本
        with torch.no_grad():
            weight_emb = F.normalize(self.gnn.embedding.weight, p=2.0, dim=-1)
            target_emb = weight_emb[target].unsqueeze(0)  # [1, D]
            sim = torch.matmul(target_emb, weight_emb.transpose(1, 0)).squeeze(0)  # [V]
            sim[0] = -1e9
            sim[target] = -1e9

            k2 = min(self.hard_neg_pool, max(1, self.num_class - 2))
            neg_sem = torch.topk(sim, k=k2).indices
            neg_list.append(neg_sem)

        # 3) popular 负样本
        if self.item_freq_tensor is not None:
            pop = self.item_freq_tensor.detach().clone()
            pop[0] = -1e9
            pop[target] = -1e9

            k3 = min(self.hard_neg_pool, max(1, self.num_class - 2))
            neg_pop = torch.topk(pop, k=k3).indices
            neg_list.append(neg_pop)

        # 4) tail semantic 负样本
        if self.tail_mask_tensor is not None and self.tail_mask_tensor.sum() > 0:
            with torch.no_grad():
                weight_emb = F.normalize(self.gnn.embedding.weight, p=2.0, dim=-1)
                target_emb = weight_emb[target].unsqueeze(0)
                sim_tail = torch.matmul(target_emb, weight_emb.transpose(1, 0)).squeeze(0)

                mask = self.tail_mask_tensor.clone()
                mask[0] = False
                mask[target] = False

                sim_tail = sim_tail.masked_fill(~mask, -1e9)

                k4 = min(self.hard_neg_pool, int(mask.sum().item()))
                if k4 > 0:
                    neg_tail = torch.topk(sim_tail, k=k4).indices
                    neg_list.append(neg_tail)

        if len(neg_list) == 0:
            return base_score.new_tensor(0.0)

        neg_ids = torch.unique(torch.cat(neg_list, dim=0))
        neg_ids = neg_ids[(neg_ids != 0) & (neg_ids != target)]

        if neg_ids.numel() == 0:
            return base_score.new_tensor(0.0)

        if neg_ids.numel() > self.hard_neg_k:
            neg_ids = neg_ids[:self.hard_neg_k]

        pos_score = scores[target].view(1)
        neg_score = scores[neg_ids]

        # BPR loss：让 target 分数高于 hard negative
        loss = -F.logsigmoid(pos_score - neg_score).mean()
        return loss

    def _consistency_loss(self, base_score, aug_score):
        """
        原始视图和去噪视图的一致性约束。
        base_score: [1, V]
        aug_score:  [1, V]
        """
        if (not self._tdie_active()) or self.cons_loss_weight <= 0:
            return base_score.new_tensor(0.0)

        temp = 1.0
        p = F.softmax(base_score.detach() / temp, dim=-1)
        log_q = F.log_softmax(aug_score / temp, dim=-1)

        loss = F.kl_div(log_q, p, reduction='batchmean') * (temp ** 2)
        return loss


    def _unique_preserve_order(self, tensors, num_items, device):
        """
        拼接多个候选列表，并按出现顺序去重。
        这样 base_pool 的原始顺序不会被 torch.unique 排序破坏。
        """
        used = torch.zeros(num_items, dtype=torch.bool, device=device)
        parts = []

        for tensor in tensors:
            if tensor is None or tensor.numel() == 0:
                continue
            tensor = tensor.long().to(device)
            keep = ~used[tensor]
            new_tensor = tensor[keep]
            if new_tensor.numel() > 0:
                parts.append(new_tensor)
                used[new_tensor] = True

        if len(parts) == 0:
            return torch.empty(0, dtype=torch.long, device=device)

        return torch.cat(parts, dim=0)

    def _apply_tail_coverage_rerank(self, logit):
        """
        Tail Candidate Injection + Dual-Pool Tail Coverage Rerank.

        原固定重排的问题：
        - 只在原始 top-pool 内部做重排；
        - 如果相关长尾 item 没有进入原始 top-pool，后续 rerank 无法救回来。

        新逻辑：
        1. base_pool：原始模型分数 top-pool，保证相关性；
        2. tail_pool：只在 tail items 中额外取 topK，补召回被热门 item 压下去的长尾候选；
        3. final_pool = base_pool ∪ tail_pool；
        4. 保护 base_pool 前 TopN；
        5. 在剩余候选里使用 tail bonus + popularity penalty 做重排；
        6. 通过重新分配原 top-pool 分数实现排序替换，避免分数尺度失控。
        7. V1: 注入候选专属名额 tail_inject_quota —— 从注入候选里优先强制塞进 Top-K，
           避免注入候选被 final_order[:pool] 截断丢掉（名额计入总 tail 预算）。

        logit: [1, V] 或 [1, t, V]
        return: 与输入同形状
        """
        if (not self._tdie_active()) or (not self.use_tail_coverage_rerank):
            return logit

        if self.tail_mask_tensor is None or self.tail_weight_tensor is None or self.item_freq_tensor is None:
            return logit

        if logit.dim() == 3 and logit.size(0) == 1:
            # [1, t, V]（num_latent 个潜在样本的 logit）：
            # 对每个 latent sample 分别应用重排，保持 baseline 的 t-ensemble 语义。
            t = logit.size(1)
            reranked_parts = [
                self._apply_tail_coverage_rerank(logit[:, i, :])
                for i in range(t)
            ]
            return torch.stack(reranked_parts, dim=1)

        if logit.dim() != 2 or logit.size(0) != 1:
            return logit

        device = logit.device
        num_items = logit.size(1)

        if num_items <= 1:
            return logit

        pool = min(int(self.tail_cov_pool), num_items)
        protect_topn = min(int(self.tail_cov_protect_topn), pool)
        target_k = min(20, pool)
        quota = max(0, min(int(self.tail_cov_quota20), target_k))
        max_tail_in_top20 = int(target_k * self.tail_cov_max_ratio20)
        max_tail_in_top20 = max(quota, min(max_tail_in_top20, target_k))

        if pool <= protect_topn:
            return logit

        tail_mask = self.tail_mask_tensor.to(device).bool()
        tail_weight = self.tail_weight_tensor.to(device).detach().float()
        item_freq = self.item_freq_tensor.to(device).detach().float()

        # 低频 bonus：tail_weight 越大，加分越大；非 tail 不加 bonus。
        tail_bonus_all = torch.clamp(tail_weight - 1.0, min=0.0)
        tail_bonus_all = tail_bonus_all * tail_mask.float()
        if tail_bonus_all.max() > 0:
            tail_bonus_all = tail_bonus_all / (tail_bonus_all.max() + 1e-8)

        # 热门惩罚：log1p(freq) 归一化；只在候选池后排生效。
        pop_penalty_all = torch.log1p(torch.clamp(item_freq, min=0.0))
        if pop_penalty_all.max() > 0:
            pop_penalty_all = pop_penalty_all / (pop_penalty_all.max() + 1e-8)

        # =========================
        # 1. base_pool：原始模型 top-pool
        # =========================
        base_top_idx = torch.topk(logit, k=pool, dim=1).indices.squeeze(0)  # [pool]

        # =========================
        # 2. tail_pool：tail-only 候选补召回
        # 只从没有进入 base_pool 的 tail item 中额外取 topK。
        # 这样能真正把原本被热门 item 压到 top-pool 外的 tail candidate 拉进候选池。
        # =========================
        tail_inject_idx = None
        if self.use_tail_candidate_injection and int(self.tail_inject_pool) > 0:
            tail_score = logit[0].detach().clone()

            # 只允许 tail item 被注入。
            tail_score = tail_score.masked_fill(~tail_mask, -1e9)

            # padding 不推荐。
            if num_items > 0:
                tail_score[0] = -1e9

            # 已经在 base_pool 里的 item 不再作为“注入候选”。
            # 它们后面仍然会参与 base_pool 重排，不需要重复注入。
            tail_score[base_top_idx] = -1e9

            # 注入池内部也可以轻微使用 tail bonus 和 popularity penalty，
            # 但默认强度较小，避免把明显不相关的冷门 item 强行拉进来。
            tail_score = (
                tail_score
                + self.tail_inject_lambda * tail_bonus_all
                - self.tail_inject_pop_penalty_lambda * pop_penalty_all
            )

            valid_tail_num = int((tail_score > -1e8).sum().item())
            inject_k = min(int(self.tail_inject_pool), valid_tail_num)

            if inject_k > 0:
                tail_inject_idx = torch.topk(tail_score, k=inject_k).indices

        # final_pool = base_pool ∪ injected_tail_pool，保持 base_pool 原始顺序优先。
        if tail_inject_idx is not None and tail_inject_idx.numel() > 0:
            top_idx = self._unique_preserve_order(
                [base_top_idx, tail_inject_idx],
                num_items=num_items,
                device=device
            )
        else:
            top_idx = base_top_idx

        protected_idx = base_top_idx[:protect_topn]

        # 候选区 = final_pool 去掉受保护 TopN。
        used_protect = torch.zeros(num_items, dtype=torch.bool, device=device)
        used_protect[protected_idx] = True
        candidate_idx = top_idx[~used_protect[top_idx]]

        if candidate_idx.numel() == 0:
            return logit

        cand_base = logit[0, candidate_idx]
        cand_adjusted = (
            cand_base
            + self.tail_cov_lambda * tail_bonus_all[candidate_idx]
            - self.pop_penalty_lambda * pop_penalty_all[candidate_idx]
        )

        cand_tail_flag = tail_mask[candidate_idx]

        tail_candidates = candidate_idx[cand_tail_flag]
        tail_scores = cand_adjusted[cand_tail_flag]

        non_tail_candidates = candidate_idx[~cand_tail_flag]
        non_tail_scores = cand_adjusted[~cand_tail_flag]

        if tail_candidates.numel() > 0:
            tail_order = torch.argsort(tail_scores, descending=True)
            tail_candidates = tail_candidates[tail_order]
            tail_scores = tail_scores[tail_order]

        if non_tail_candidates.numel() > 0:
            non_tail_order = torch.argsort(non_tail_scores, descending=True)
            non_tail_candidates = non_tail_candidates[non_tail_order]
            non_tail_scores = non_tail_scores[non_tail_order]

# 当前受保护区里已有多少 tail。
        protected_tail_count = int(tail_mask[protected_idx[:target_k]].sum().item())

        # =========================
        # 1) 先算 base_pool 的 tail 名额（与旧版逻辑一致）
        # =========================
        need_tail = max(0, quota - protected_tail_count)
        need_tail = min(need_tail, max_tail_in_top20 - protected_tail_count)
        need_tail = max(0, need_tail)
        need_tail = min(need_tail, int(tail_candidates.numel()))

        # =========================
        # 2) 再算注入候选专属名额（ADDITIVE，不占用 base tail 配额）
        #    在 base tail 名额之上，额外注入 tail_inject_quota 个候选进入 Top-K。
        #    这样注入的候选真正增加 Top-K 中 tail 的占比，而非顶替已有 tail。
        # =========================
        inject_idx_mask = torch.zeros(num_items, dtype=torch.bool, device=device)
        if tail_inject_idx is not None and tail_inject_idx.numel() > 0:
            inject_idx_mask[tail_inject_idx] = True

        inject_candidates = candidate_idx[inject_idx_mask[candidate_idx]]
        if inject_candidates.numel() > 0:
            inject_scores = cand_adjusted[inject_idx_mask[candidate_idx]]
            inject_order = torch.argsort(inject_scores, descending=True)
            inject_candidates = inject_candidates[inject_order]

        inject_quota = max(0, int(self.tail_inject_quota))
        # 可用席位：Top-K 中减去受保护席位和 base tail 席位后的剩余位置
        inject_quota = min(inject_quota, max(0, target_k - protect_topn - need_tail))
        # tail 总预算：不超过 max_tail_in_top20（protected + need_tail + inject 合计）
        inject_quota = min(inject_quota, max(0, max_tail_in_top20 - protected_tail_count - need_tail))
        # 注入候选自身数量
        inject_quota = min(inject_quota, int(inject_candidates.numel()))

        # =========================
        # V2: 注入分数闸门（Score Gate）
        # 仅当注入候选 adjusted score >= gate * 自然Top-K边界分数 时才允许被强制进Top-K。
        # 边界分数 = 未强制时，最后一名能自然进入 Top-K 空位的候选的 adjusted score。
        # gate=1.0: 注入候选不比被顶掉的最弱候选差 → 基础指标结构性不降
        # gate<1.0: 放宽兑换汇率（以基础指标换长尾）；gate<=0: 关闭闸门 = 旧行为
        # =========================
        gate = float(self.tail_inject_score_gate)
        if inject_quota > 0 and gate > 0.0:
            free_slots = target_k - protect_topn
            if free_slots > 0 and cand_adjusted.numel() >= free_slots:
                boundary_score = torch.sort(cand_adjusted, descending=True).values[free_slots - 1].item()
            else:
                boundary_score = float('-inf')
            threshold = gate * boundary_score
            keep = inject_scores >= threshold
            if keep.sum().item() < inject_quota:
                inject_candidates = inject_candidates[keep]
                inject_scores = inject_scores[keep]
                inject_quota = int(keep.sum().item())

        selected_parts = []
        used = torch.zeros(num_items, dtype=torch.bool, device=device)
        used[protected_idx] = True

        # 1) 优先强制注入候选（真正被"救回来"的长尾 item）。
        if inject_quota > 0:
            forced_inject = inject_candidates[:inject_quota]
            selected_parts.append(forced_inject)
            used[forced_inject] = True

        # 2) 再补 base_pool 的 tail 名额（与旧版一致，不减 inject_quota）。
        #    注意：这里 need_tail 已在上方算好，与旧版逻辑完全一致。
        tail_candidates_left = tail_candidates[~used[tail_candidates]]
        need_tail = min(need_tail, int(tail_candidates_left.numel()))

        if need_tail > 0:
            forced_tail = tail_candidates_left[:need_tail]
            selected_parts.append(forced_tail)
            used[forced_tail] = True

        # 3) 剩余候选按 adjusted score 混排。
        remaining_candidates = candidate_idx[~used[candidate_idx]]
        if remaining_candidates.numel() > 0:
            remaining_adjusted = (
                logit[0, remaining_candidates]
                + self.tail_cov_lambda * tail_bonus_all[remaining_candidates]
                - self.pop_penalty_lambda * pop_penalty_all[remaining_candidates]
            )
            remaining_order = torch.argsort(remaining_adjusted, descending=True)
            selected_parts.append(remaining_candidates[remaining_order])

        if len(selected_parts) > 0:
            reranked_candidate = torch.cat(selected_parts, dim=0)
            final_order = torch.cat([protected_idx, reranked_candidate], dim=0)
        else:
            final_order = top_idx

        # 防止遗漏 final_pool 中的候选。
        if final_order.numel() < top_idx.numel():
            used2 = torch.zeros(num_items, dtype=torch.bool, device=device)
            used2[final_order] = True
            rest = top_idx[~used2[top_idx]]
            final_order = torch.cat([final_order, rest], dim=0)

        # 只保留 pool 个最终候选。
        # injected tail 如果足够有用，会替换掉 base_pool 末尾的低价值候选。
        final_order = final_order[:pool]

        # 用原始 base_pool 的 top-pool 分数重新分配，避免直接改变分数尺度。
        # 这一步会把 final_order 的排序转化为真正的 top-k 输出。
        sorted_pool_scores = torch.sort(logit[0, base_top_idx], descending=True).values
        new_logit = logit.clone()
        new_logit[0, final_order] = sorted_pool_scores[:final_order.numel()]

        # padding item 不推荐。
        if num_items > 0:
            new_logit[0, 0] = -1e9

        return new_logit

    # ========================================================================
    # Stage 1: 长尾嵌入几何正则化 (Tail Embedding Geometry Regularization)
    # ========================================================================
    def _compute_tail_geometry_loss(self, aug_repr, target_item):
        """
        主模型训练阶段的长尾几何正则化，作用于意图增强分支产生的会话级表示。

        与预训练阶段全局反坍缩的分工：
        - 预训练（pretrain/model.py）：直接约束物品 embedding 表（静态物品级），
          矫正效果固化到保存的权重中，主模型冻结加载后继承；
        - 主模型（本函数）：约束意图增强分支 decoder 输出的会话级表示（动态表示级），
          因为意图增强为主模型创造了额外的训练样本，这些新样本的表示同样可能
          被头部方向污染，需要在表示层同步施加几何约束。

        两个子项：
        1. Anti-Collapse（对头部中心）：增强会话表示不应过度靠近头部物品的几何中心，
           防止增强分支把表示带偏到热门方向、系统性压低长尾候选得分；
        2. Target Consistency（长尾目标一致性）：当当前会话的目标是长尾物品时，
           增强表示应与其方向保持一致，确保增强样本保留长尾目标的语义信息，
           而不是退化为头部样本。

        Args:
            aug_repr:   意图增强分支 decoder 输出的会话表示，[1, T, D] 或 [T, D]
            target_item: 当前样本的目标物品 id（int）

        返回标量 loss（已含权重）。
        """
        if not self.tail_geo_reg_enabled:
            return torch.tensor(0.0, device=aug_repr.device)

        if not self._tdie_active():
            return torch.tensor(0.0, device=aug_repr.device)

        if self.tail_mask_tensor is None or self.tail_mask_tensor.sum() == 0:
            return torch.tensor(0.0, device=aug_repr.device)

        device = aug_repr.device
        # 兼容 [1, T, D]（decoder 输出）与 [T, D] 两种形状
        if aug_repr.dim() == 3:
            aug_repr = aug_repr.squeeze(0)
        if aug_repr.dim() == 1:
            aug_repr = aug_repr.unsqueeze(0)
        T = aug_repr.shape[0]

        tail_mask = self.tail_mask_tensor.to(device).bool()
        head_mask = ~tail_mask
        head_mask[0] = False  # 排除 padding item

        n_head = head_mask.sum().item()
        if n_head < 2:
            return torch.tensor(0.0, device=device)

        # 冻结的全局 embedding 表仅作为只读的几何参考
        weight_emb = self.gnn.embedding.weight  # [V, D]
        head_center = weight_emb[head_mask].mean(dim=0)  # [D]
        head_center = F.normalize(head_center, p=2.0, dim=-1)

        aug_repr_norm = F.normalize(aug_repr, p=2.0, dim=-1)  # [T, D]

        # ---------- 子项 1: Anti-Collapse（增强表示 对 头部中心） ----------
        sim_to_head = torch.matmul(aug_repr_norm, head_center)  # [T]
        margin = self.tail_anti_collapse_margin
        anti_collapse_loss = torch.clamp(sim_to_head - margin, min=0.0).mean()

        # ---------- 子项 2: Target Consistency（长尾目标一致性） ----------
        # 仅当目标为长尾物品时启用：增强表示应与目标物品方向保持一致
        target_item = int(target_item)
        is_tail_tgt = 0 < target_item < self.num_class and bool(tail_mask[target_item])
        if is_tail_tgt:
            target_emb = weight_emb[target_item]  # [D] 冻结参考
            target_emb_norm = F.normalize(target_emb, p=2.0, dim=-1)
            sim_to_target = torch.matmul(aug_repr_norm, target_emb_norm)  # [T]
            # hinge：与长尾目标相似度过低则拉回（默认阈值 0.30）
            tgt_margin = self.tail_tgt_consist_margin
            consist_penalty = torch.clamp(tgt_margin - sim_to_target, min=0.0)
            target_consist_loss = consist_penalty.mean()
        else:
            target_consist_loss = torch.tensor(0.0, device=device)

        # ---------- 组合 ----------
        total = (
            self.tail_geo_reg_weight * anti_collapse_loss
            + self.tail_tgt_consist_weight * target_consist_loss
        )

        # 诊断统计（供调试，不影响主流程）
        self.last_geo_stats = {
            "n_aug": int(T),
            "anti": float(anti_collapse_loss.detach().item()),
            "tgt_consist": float(target_consist_loss.detach().item()),
            "is_tail_tgt": is_tail_tgt,
        }
        return total

    # ========================================================================
    # Stage 2: 梯度重标定 (Gradient Recalibration)
    # ========================================================================
    @torch.no_grad()
    def _record_recalibrated_logit_gradient(self, logit, labels, sample_weight):
        """Read-only gradient-allocation statistic after recalibration."""
        if self.tail_mask_tensor is None or self.head_mask_tensor is None:
            return
        labels = labels.view(-1).long()
        valid = labels != 0
        if not valid.any():
            return

        # Exact CE logit gradient: p - one_hot, followed by the effective
        # tail-aware/recalibration weight used by the loss.
        grad = F.softmax(logit.detach(), dim=-1)
        rows = torch.where(valid)[0]
        grad[rows, labels[rows]] -= 1.0
        grad = grad * sample_weight.detach().view(-1, 1)
        grad[~valid] = 0.0
        # 与 baseline 的原始 CE 统计统一：只按有效 target 数归一化。
        grad = grad / max(1, int(valid.sum().item()))

        item_grad_norm = torch.linalg.vector_norm(grad, dim=0)
        head = self.head_mask_tensor.to(logit.device)
        tail = self.tail_mask_tensor.to(logit.device)
        self._diag_recalib_tail_grad += float(item_grad_norm[tail].sum().item())
        self._diag_recalib_head_grad += float(item_grad_norm[head].sum().item())
        self._diag_recalib_all_grad += float(item_grad_norm[1:].sum().item())
        self._diag_recalib_item_grad += item_grad_norm.detach()
        self._diag_recalib_batches += 1

    def _gradient_recalibrated_ce(self, logit, label_expand):
        """
        梯度重标定增强版交叉熵：
        1. 保持基础 tail-aware CE（放大长尾正样本损失权重）
        2. 对长尾正样本，额外计算头部负样本的梯度干扰率，动态增大幅值

        logit:        [T, V]
        label_expand: [T]
        """
        if not self._tdie_active():
            loss = F.cross_entropy(logit, label_expand, ignore_index=0)
            self._record_recalibrated_logit_gradient(
                logit, label_expand, torch.ones_like(label_expand, dtype=logit.dtype)
            )
            return loss

        # 使用 per-sample reduction
        ce = F.cross_entropy(
            logit,
            label_expand,
            ignore_index=0,
            reduction='none'
        )

        # 基础 tail-aware 权重
        diagnostic_weight = torch.ones_like(ce)
        if self.tail_weight_tensor is not None:
            base_weight = self.tail_weight_tensor[label_expand].detach()
            ce = ce * base_weight
            diagnostic_weight = base_weight.clone()

        # 梯度重标定：额外处理长尾正样本
        if self.grad_recalib_enabled and self.tail_mask_tensor is not None:
            label_flat = label_expand.view(-1)
            tail_mask_flat = self.tail_mask_tensor[label_flat]

            n_tail_targets = tail_mask_flat.sum().item()

            if n_tail_targets > 0:
                with torch.no_grad():
                    # 计算 softmax 概率分布
                    probs = F.softmax(
                        logit.detach() / self.grad_recalib_temp,
                        dim=-1
                    )  # [T, V]

                    # 头部物品的 mask（排除 padding）
                    head_mask = (~self.tail_mask_tensor).to(logit.device)
                    head_mask[0] = False
                    head_indices = torch.where(head_mask)[0]  # 头部物品索引列表

                    tail_probs = probs[tail_mask_flat]  # [n_tail, V]

                    # 只取最干扰的前 grad_recalib_topk 个头部物品，
                    # 避免头部物品过多导致干扰率膨胀（当前 topk=5）
                    head_probs = tail_probs[:, head_indices]  # [n_tail, n_head]
                    k = min(self.grad_recalib_topk, head_probs.size(1))
                    if k > 0:
                        topk_head_probs = torch.topk(
                            head_probs, k=k, dim=1
                        ).values  # [n_tail, k]
                        head_interference = topk_head_probs.sum(dim=-1)  # [n_tail]
                    else:
                        head_interference = torch.zeros(
                            n_tail_targets, device=logit.device
                        )

                    # 诊断：存储平均 head_interference（用于 HIR 指标）
                    self._diag_hir = float(head_interference.mean().item())

                    # 干扰率越高 → 模型越倾向"排除热门"而非"选中长尾"
                    # → 需要更大幅度的梯度矫正
                    recalib_scale = 1.0 + self.grad_recalib_alpha * head_interference
                    recalib_scale = recalib_scale.clamp(1.0, 2.0)
                    recalib_scale = recalib_scale.detach()

                tail_indices = torch.where(tail_mask_flat)[0]
                ce[tail_indices] = ce[tail_indices] * recalib_scale
                diagnostic_weight[tail_indices] = (
                    diagnostic_weight[tail_indices] * recalib_scale
                )

        # Only observe the effective gradient after all recalibration factors
        # have been applied. The loss returned below is unchanged.
        self._record_recalibrated_logit_gradient(
            logit, label_expand, diagnostic_weight
        )

        return ce.mean()

    # ========================================================================
    # Stage 3: 置信度校准评分 (Confidence-Calibrated Scoring)
    # ========================================================================
    def _update_item_temperature(self, logit, label):
        """
        在推理阶段更新物品级温度系数 τ_i。

        机制：
        - 每次推理时，用当前样本的预测置信度更新对应物品的 τ_i（EMA）
        - τ_i 小 → 模型对该物品预测有把握 → 得分放大 → 推荐更多
        - τ_i 大 → 模型对该物品没把握 → 得分相对缩小 → 不强行推荐

        这实现了"置信度感知的分数校准"，而不是粗暴给所有长尾统一加分。
        """
        if not self.conf_calib_enabled or self.training:
            return

        if logit.dim() != 2:
            return

        with torch.no_grad():
            probs = F.softmax(logit, dim=-1)  # [B, V]

            for b in range(probs.size(0)):
                target = int(label[b].item())
                if target <= 0 or target >= self.num_class:
                    continue

                # 模型对正样本的预测概率 → 即置信度
                confidence = probs[b, target].item()

                # 置信度越高 → τ 越小（放大已有把握的得分）
                # 置信度越低 → τ 越大（不确定的不强行推）
                delta = 1.0 / max(confidence, self.conf_calib_eps)
                delta = min(max(delta, self.conf_calib_min_tau), self.conf_calib_max_tau)

                old_tau = self.item_temperature[target].item()
                new_tau = (
                    self.conf_calib_momentum * old_tau
                    + (1.0 - self.conf_calib_momentum) * delta
                )
                self.item_temperature[target] = new_tau

    def _apply_confidence_calibrated_score(self, logit):
        """
        置信度校准评分推理变换：
        score_i' = score_i / τ_i

        - 已在 set_longtail_info 中初始化为全 1，等价于不生效
        - 推理过程中通过 _update_item_temperature 逐步学习
        - τ_i < 1 → 长尾且模型有把握 → 得分放大
        - τ_i > 1 → 长尾但模型没把握 → 得分相对缩小
        """
        if not self.conf_calib_enabled or self.training:
            return logit

        if self.item_temperature is None or self.item_temperature.numel() <= 1:
            return logit

        device = logit.device
        tau = self.item_temperature.to(device).detach()

        # broadcast 到 logit 的维度
        while tau.dim() < logit.dim():
            tau = tau.unsqueeze(0)

        calibrated = logit / tau.clamp(min=self.conf_calib_min_tau)

        # padding item 不推荐
        if calibrated.size(-1) > 0:
            calibrated[..., 0] = -1e9

        return calibrated

    def train_model(self, data):
        targets, sessionEmb = forward(self.gnn, data)

        raw_inputs = self._get_raw_inputs_from_data(data)

        Loss = 0
        KL = 0
        batch_size = len(targets)

        for i in range(batch_size):
            label = trans_to_cuda(targets[i].unsqueeze(0).long())

            current_session = sessionEmb[i].squeeze(0)  # [D]
            remaining_sessions = torch.cat(
                [sessionEmb[:i], sessionEmb[i + 1:]],
                dim=0
            ).squeeze(1)

            remaining_labels = torch.cat([targets[:i], targets[i + 1:]], dim=0)
            current_label = targets[i]

            similarities = F.cosine_similarity(
                current_session.unsqueeze(0),
                remaining_sessions,
                dim=1
            )

            num_similar = max(1, int(0.05 * (batch_size - 1)))
            top_indices = torch.topk(similarities, num_similar).indices
            context = remaining_sessions[top_indices]

            remaining_labels = trans_to_cuda(remaining_labels)
            current_label = trans_to_cuda(current_label)

            contextlabel = self.gnn.embedding(remaining_labels[top_indices])
            current_label_emb = self.gnn.embedding(current_label).unsqueeze(0)

            current_session = current_session.unsqueeze(0)  # [1, D]

            # =========================
            # 2. 相似会话注意力去噪聚合
            # use_context_attn=False 时自动等价于 mean pooling
            # =========================
            determ_repr = self.deterministicNet(
                context,
                contextlabel,
                query=current_session
            )

            prior_mu, prior_log_var, prior = self.latent_encoder(context, contextlabel)
            posterior_mu, posterior_log_var, posterior = self.latent_encoder(
                current_session,
                current_label_emb
            )

            _, t, _ = posterior.size()

            determ_expand = determ_repr.unsqueeze(1).expand(-1, t, -1)
            x = current_session.unsqueeze(1).expand(-1, t, -1)

            decoder_input = torch.cat([determ_expand, posterior, x], dim=-1)
            decoder_output = self.decoder(decoder_input)

            weight_emb = self.gnn.embedding.weight
            weight_emb = F.normalize(weight_emb, p=2.0, dim=-1)

            logit = torch.matmul(decoder_output, weight_emb.transpose(1, 0))
            logit = logit.view(t, self.num_class)

            # Popularity Debias Score
            # 默认 pop_debias_mode='eval' 时，这里不会生效；
            # 只有设置 train 或 train_eval 时才会影响训练 CE。
            logit = self._apply_popularity_debias_score(logit)

            label_expand = label.unsqueeze(-1).expand(-1, t).contiguous().view(-1)

            # =========================
            # 3. 长尾感知 CE（可选启用梯度重标定）
            # use_tdie=False 或 warmup 前自动退回原始 CE
            # =========================
            if self.grad_recalib_enabled:
                loss = self._gradient_recalibrated_ce(logit, label_expand)
            else:
                loss = self._tail_aware_ce(logit, label_expand)

            # KL
            kl = self.kl_divergence(
                prior_mu,
                prior_log_var,
                posterior_mu,
                posterior_log_var
            )

            base_score = logit.mean(dim=0, keepdim=True)  # [1, V]

            # =========================
            # 1. 目标会话去噪增强
            # 构造 clean_session 表示，只作为辅助训练分支
            # =========================
            if self._tdie_active() and self.intent_aug_weight > 0:
                if raw_inputs is not None:
                    if raw_inputs.dim() >= 2:
                        seq_items = raw_inputs[i]
                    else:
                        seq_items = raw_inputs.view(-1)
                else:
                    seq_items = None

                clean_session = self._build_denoised_session_repr(
                    current_session,
                    seq_items
                )

                x_aug = clean_session.unsqueeze(1).expand(-1, t, -1)
                decoder_input_aug = torch.cat([determ_expand, posterior, x_aug], dim=-1)
                decoder_output_aug = self.decoder(decoder_input_aug)

                aug_logit = torch.matmul(decoder_output_aug, weight_emb.transpose(1, 0))
                aug_logit = aug_logit.view(t, self.num_class)

                # Popularity Debias Score for augmented branch
                aug_logit = self._apply_popularity_debias_score(aug_logit)

                aug_score = aug_logit.mean(dim=0, keepdim=True)

                aug_ce = self._gradient_recalibrated_ce(aug_logit, label_expand) if self.grad_recalib_enabled else self._tail_aware_ce(aug_logit, label_expand)
                cons_loss = self._consistency_loss(base_score, aug_score)

                # =========================
                # 1. 长尾几何正则化（主模型动态表示层）
                #    作用于意图增强分支产生的会话表示：
                #    反坍缩（对头部中心）+ 长尾目标一致性
                # =========================
                if self.tail_geo_reg_enabled:
                    geo_loss = self._compute_tail_geometry_loss(
                        decoder_output_aug, int(label[0].item())
                    )
                    loss = loss + geo_loss

                loss = loss + self.intent_aug_weight * aug_ce
                loss = loss + self.cons_loss_weight * cons_loss

            # =========================
            # 4. 混合 Hard Negative 排序监督
            # =========================
            if self._tdie_active() and self.hard_neg_weight > 0:
                pair_loss = self._mixed_hard_negative_loss(base_score, label)
                loss = loss + self.hard_neg_weight * pair_loss

            Loss = Loss + loss
            KL = KL + kl

        total_kl = KL.item()
        self.batch_kl_losses.append(total_kl)

        return (Loss + KL) / batch_size

    def inference(self, data):
        """
        推理阶段保留 baseline 主流程。
        只在 use_context_attn=True 时，rc 聚合从 mean pooling 变成 query-aware attention。
        不做 rerank，不做 popularity correction，避免推理端大幅扰动排序。
        """
        _, _, _, _, _, inputs = data
        inputs = inputs[:, 0]

        targets, sessionEmb = forward(self.gnn, data)
        batch_size = len(targets)
        probs = []
        self._last_session_repr = None
        self._diag_raw_logits = []
        self._diag_session_reprs = []
        self._diag_final_logits = []

        for i in range(batch_size):
            current_session = sessionEmb[i].squeeze(0)

            remaining_sessions = torch.cat(
                [sessionEmb[:i], sessionEmb[i + 1:]],
                dim=0
            ).squeeze(1)

            remaining_labels = torch.cat([inputs[:i], inputs[i + 1:]], dim=0)
            current_label = targets[i]

            similarities = F.cosine_similarity(
                current_session.unsqueeze(0),
                remaining_sessions,
                dim=1
            )

            num_similar = max(1, int(0.05 * (batch_size - 1)))
            top_indices = torch.topk(similarities, num_similar).indices
            context = remaining_sessions[top_indices]

            remaining_labels = trans_to_cuda(remaining_labels)
            current_label = trans_to_cuda(current_label)

            contextlabel = self.gnn.embedding(remaining_labels[top_indices])
            current_label = current_label.long().unsqueeze(0)
            current_session = current_session.unsqueeze(0)

            determ_repr = self.deterministicNet(
                context,
                contextlabel,
                query=current_session
            )

            prior_mu, prior_log_var, prior = self.latent_encoder(context, contextlabel)

            _, t, _ = prior.size()

            determ_expand = determ_repr.unsqueeze(1).expand(-1, t, -1)
            x = current_session.unsqueeze(1).expand(-1, t, -1)

            decoder_input = torch.cat([determ_expand, prior, x], dim=-1)
            decoder_output = self.decoder(decoder_input)

            weight_emb = self.gnn.embedding.weight
            weight_emb = F.normalize(weight_emb, p=2.0, dim=-1)

            logit = torch.matmul(decoder_output, weight_emb.transpose(1, 0))

            # 保持 baseline 原始口径：只平均掉 batch 维，保留 latent 维用于集成预测
            logit = logit.mean(dim=0, keepdim=True)  # [1, t, V]
            # 存储会话表示供 S-CI/STA 诊断使用（与 baseline 一致）
            self._last_session_repr = decoder_output.mean(dim=1).detach()  # [1, D]
            self._diag_session_reprs.append(self._last_session_repr)
            # 仅供诊断：保存推理层 score correction 之前的 logits。
            self._diag_raw_logits.append(logit.detach())

            # Popularity Debias Score
            # 先做整体热门惩罚，再做可选 tail coverage rerank
            logit = self._apply_popularity_debias_score(logit)

            # CGPD 已经集成在 _apply_popularity_debias_score 内部。

            # 长尾覆盖率增强：TopN保护 + 长尾名额 + 热门惩罚
            logit = self._apply_tail_coverage_rerank(logit)

            # =========================
            # Stage 3: 置信度校准评分 (Confidence-Calibrated Scoring)
            # 评估/推理阶段禁止用当前 target 更新状态，避免 label leakage。
            # 这里只应用已有的温度系数：score_i' = score_i / tau_i。
            # =========================
            if self.conf_calib_enabled:
                logit = self._apply_confidence_calibrated_score(logit)

            # 最终分数校正完成后、softmax/topK 前的 score，仅供诊断读取。
            self._diag_final_logits.append(logit.detach())
            prob = F.softmax(logit, dim=-1)
            probs.append(prob)

        probs = torch.cat(probs, dim=0)
        self._diag_session_reprs = (
            torch.cat(self._diag_session_reprs, dim=0)
            if self._diag_session_reprs else None
        )
        self._diag_raw_logits = (
            torch.cat(self._diag_raw_logits, dim=0)
            if self._diag_raw_logits else None
        )
        self._diag_final_logits = (
            torch.cat(self._diag_final_logits, dim=0)
            if self._diag_final_logits else None
        )
        return targets, probs

    def save(self, path):
        torch.save(self.state_dict(), path)

    def load(self, path):
        self.load_state_dict(torch.load(path))

    def kl_divergence(self, prior_mu, prior_var, posterior_mu, posterior_var):
        kl_div = (
            torch.exp(posterior_var) + (posterior_mu - prior_mu) ** 2
        ) / torch.exp(prior_var) - 1. + (prior_var - posterior_var)

        kl_div = 0.5 * kl_div.sum()
        return kl_div
        
#GNN前向传播，生成会话向量表示
def forward(model, data ):
    alias_inputs, adj, items, mask, targets, inputs = data
    alias_inputs = trans_to_cuda(alias_inputs).long() #序列索引（会话所在位置）
    items = trans_to_cuda(items).long() #物品集合
    adj = trans_to_cuda(adj).float() #会话图
    mask = trans_to_cuda(mask).long() #有效位置掩码
    inputs = trans_to_cuda(inputs).long() #原始会话序列

    hidden = model(items, adj, mask, inputs)
    get = lambda index: hidden[index][alias_inputs[index]]
    seq_hidden = torch.stack([get(i) for i in torch.arange(len(alias_inputs)).long()])
    return targets, model.compute_scores(seq_hidden, mask) #下一个物品的标签、最终会话嵌入向量

# =========================
# Long-tail Diagnostic Tools
# =========================



def _to_numpy(x):
    """
    Tensor / list / numpy 统一转 numpy。
    """
    if torch.is_tensor(x):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def extract_items_from_raw_data(raw_data):
    """
    从原始 pickle.load 出来的 train.txt 中统计物品频次。
    兼容常见格式：
    1. (sessions, targets)
    2. [sessions, targets]
    3. dict: {'inputs': ..., 'targets': ...}
    """
    all_items = []

    if isinstance(raw_data, (tuple, list)) and len(raw_data) >= 2:
        sessions = raw_data[0]
        targets = raw_data[1]

        for seq in sessions:
            for item in seq:
                item = int(item)
                if item != 0:
                    all_items.append(item)

        for target in targets:
            target = int(target)
            if target != 0:
                all_items.append(target)

    elif isinstance(raw_data, dict):
        sessions = raw_data.get("inputs", raw_data.get("sessions", []))
        targets = raw_data.get("targets", raw_data.get("labels", []))

        for seq in sessions:
            for item in seq:
                item = int(item)
                if item != 0:
                    all_items.append(item)

        for target in targets:
            target = int(target)
            if target != 0:
                all_items.append(target)

    else:
        raise ValueError(
            "无法识别 raw_train_data 格式。请检查 train.txt 是否为 (sessions, targets)。"
        )

    return all_items


def build_longtail_info(raw_train_data, num_node, head_ratio=0.80, medium_ratio=0.95,
                        head_item_fraction=None, tail_interaction_fraction=None):
    """
    根据训练集物品频率划分 head / medium / tail。

    划分逻辑：
    - 按频次从高到低排序
    - 累计交互量前 80% 的 item 为 head
    - 80% ~ 95% 为 medium
    - 最后 5% 为 tail
    """
    from collections import Counter

    train_items = extract_items_from_raw_data(raw_train_data)
    freq_counter = Counter(train_items)

    item_freq = np.zeros(num_node, dtype=np.float32)

    for item, cnt in freq_counter.items():
        item = int(item)
        if 0 <= item < num_node:
            item_freq[item] = cnt

    pairs = sorted(freq_counter.items(), key=lambda x: x[1], reverse=True)
    total_freq = sum(cnt for _, cnt in pairs)

    if head_item_fraction is not None and not 0 < head_item_fraction < 1:
        raise ValueError('head_item_fraction must be between 0 and 1')
    if tail_interaction_fraction is not None and not 0 < tail_interaction_fraction < 1:
        raise ValueError('tail_interaction_fraction must be between 0 and 1')
    if head_item_fraction is not None and tail_interaction_fraction is not None:
        raise ValueError('choose either head_item_fraction or tail_interaction_fraction')
    ranked_head = (set(int(item) for item, _ in pairs[:max(1, int(np.ceil(len(pairs) * head_item_fraction)))])
                   if head_item_fraction is not None else None)

    head_items = set()
    medium_items = set()
    tail_items = set()

    cumulative = 0

    for item, cnt in pairs:
        item = int(item)
        cumulative += cnt
        ratio = cumulative / max(1, total_freq)

        if tail_interaction_fraction is not None:
            if ratio <= 1.0 - tail_interaction_fraction:
                head_items.add(item)
            else:
                tail_items.add(item)
        elif ((ranked_head is not None and item in ranked_head)
              or (ranked_head is None and ratio <= head_ratio)):
            head_items.add(item)
        elif ratio <= medium_ratio:
            medium_items.add(item)
        else:
            tail_items.add(item)

    # 防止极端情况下 tail 为空
    if len(tail_items) == 0 and len(pairs) > 0 and tail_interaction_fraction is None:
        sorted_items = [int(item) for item, _ in pairs]
        n = len(sorted_items)

        head_items = set(sorted_items[:int(n * 0.6)])
        medium_items = set(sorted_items[int(n * 0.6):int(n * 0.8)])
        tail_items = set(sorted_items[int(n * 0.8):])

    longtail_info = {
        "item_freq": item_freq,
        "head_items": head_items,
        "medium_items": medium_items,
        "tail_items": tail_items,
        "num_node": num_node,
    }

    print("\n================ Long-tail Split ================")
    print("Total interacted items:", len(freq_counter))
    print("Head items:", len(head_items))
    print("Medium items:", len(medium_items))
    print("Tail items:", len(tail_items))
    print("=================================================\n")

    return longtail_info

def calc_ndcg(rank):
    """
    rank 从 1 开始。
    """
    return 1.0 / math.log2(rank + 1)

def print_extra_metric_summary(extra_results, k_values):
    """
    每个 epoch 结束后打印完整长尾诊断指标。
    """
    print("\n================ Extra Long-tail Metrics ================")

    for k in k_values:
        print(f"\n---------------- @ {k} ----------------")

        print(f"NDCG@{k}:              {extra_results[k]['ndcg']:.4f}")

        print(f"HeadRecall@{k}:        {extra_results[k]['head_recall']:.4f}")
        print(f"MediumRecall@{k}:      {extra_results[k]['medium_recall']:.4f}")
        print(f"TailRecall@{k}:        {extra_results[k]['tail_recall']:.4f}")

        print(f"HeadMRR@{k}:           {extra_results[k]['head_mrr']:.4f}")
        print(f"MediumMRR@{k}:         {extra_results[k]['medium_mrr']:.4f}")
        print(f"TailMRR@{k}:           {extra_results[k]['tail_mrr']:.4f}")

        print(f"HeadNDCG@{k}:          {extra_results[k]['head_ndcg']:.4f}")
        print(f"MediumNDCG@{k}:        {extra_results[k]['medium_ndcg']:.4f}")
        print(f"TailNDCG@{k}:          {extra_results[k]['tail_ndcg']:.4f}")

        print(f"TailCoverage@{k}:      {extra_results[k]['tail_coverage']:.4f}")
        print(f"TailItemRatio@{k}:     {extra_results[k]['tail_item_ratio']:.4f}")
        print(f"AvgPopularity@{k}:     {extra_results[k]['avg_popularity']:.4f}")

    print("\n说明：")
    print("TailRecall / TailMRR / TailNDCG：只统计 target 属于长尾物品的测试样本。")
    print("TailCoverage：推荐列表覆盖到的长尾物品数 / 训练集中长尾物品总数。")
    print("TailItemRatio：Top-K 推荐列表中长尾物品的平均占比。")
    print("AvgPopularity：Top-K 推荐物品在训练集中的平均出现频次，越高说明越偏热门。")
    print("==========================================================\n")

def mean_or_zero(values):
    if values is None:
        return 0.0
    if len(values) == 0:
        return 0.0
    return float(np.mean(values))


def final_topk_indices(scores, k):
    """
    Return one final Top-K list per test session.

    CBR inference can return [B, T, V], where T is the latent-sample ensemble
    dimension. Metrics must be computed on a single final recommendation list,
    so T is averaged before ranking.
    """
    if scores.dim() == 3:
        final_scores = scores.mean(dim=1)
    elif scores.dim() == 2:
        final_scores = scores
    else:
        raise ValueError(f"Unsupported score shape for ranking: {tuple(scores.size())}")

    k = min(int(k), final_scores.size(-1))
    return final_scores.topk(k, dim=-1)[1]


def get_rank_from_topk(score, target):
    """
    Rank is 1-based. Return None when target is absent from the final Top-K.
    """
    score_arr = np.asarray(score).reshape(-1)
    hit_positions = np.where(score_arr == int(target))[0]
    if len(hit_positions) == 0:
        return None
    return int(hit_positions[0]) + 1


def init_rank_distribution():
    return {"rank1": 0, "rank2_5": 0, "rank6_10": 0, "rank11_20": 0, "miss20": 0, "total": 0}


def update_rank_distribution(stats, rank):
    stats["total"] += 1
    if rank is None:
        stats["miss20"] += 1
    elif rank == 1:
        stats["rank1"] += 1
    elif 2 <= rank <= 5:
        stats["rank2_5"] += 1
    elif 6 <= rank <= 10:
        stats["rank6_10"] += 1
    elif 11 <= rank <= 20:
        stats["rank11_20"] += 1
    else:
        stats["miss20"] += 1


def format_rank_distribution(stats):
    total = max(1, int(stats.get("total", 0)))
    return (
        f"Rank 1: {stats['rank1'] * 100 / total:.4f}, "
        f"Rank 2-5: {stats['rank2_5'] * 100 / total:.4f}, "
        f"Rank 6-10: {stats['rank6_10'] * 100 / total:.4f}, "
        f"Rank 11-20: {stats['rank11_20'] * 100 / total:.4f}, "
        f"Miss@20: {stats['miss20'] * 100 / total:.4f}, "
        f"N: {stats.get('total', 0)}"
    )


def safe_metric_ratio(numerator, denominator):
    if denominator is None or abs(float(denominator)) < 1e-12:
        return None
    return float(numerator) / float(denominator)


def flatten_recommend_items(score):
    """
    保持原始 baseline 口径：
    原始 score 可能是：
    1. [k]
    2. [num_latent, k]

    这里只用于 Coverage / TailCoverage / TailRatio / AvgPop。
    不改变原始 Recall / MRR 的计算方式。
    """
    score_arr = np.asarray(score)
    return [int(x) for x in score_arr.reshape(-1) if int(x) != 0]


def get_item_group_for_tail_metric(item, longtail_info):
    item = int(item)
    if longtail_info is None:
        return "unknown"
    if item in longtail_info["head_items"]:
        return "head"
    if item in longtail_info["medium_items"]:
        return "medium"
    if item in longtail_info["tail_items"]:
        return "tail"
    return "unknown"


@torch.no_grad()
def collect_tail_target_top5_score_diagnostics(model, targets, raw_logits,
                                               session_reprs, longtail_info):
    """Read-only factor diagnostics for tail-target sessions."""
    result = {
        "TailNorm": 0.0, "HeadNorm": 0.0, "NormGap": 0.0,
        "TailScore": 0.0, "HeadScore": 0.0, "ScoreGap": 0.0,
        "TailCos": 0.0, "HeadCos": 0.0, "CosGap": 0.0,
        "count": 0,
    }
    if raw_logits is None or session_reprs is None or longtail_info is None:
        return result

    score_matrix = raw_logits.mean(dim=1) if raw_logits.dim() == 3 else raw_logits
    weight = model.gnn.embedding.weight.detach()
    device = score_matrix.device
    head = torch.as_tensor(sorted(longtail_info["head_items"]), dtype=torch.long, device=device)
    tail = torch.as_tensor(sorted(longtail_info["tail_items"]), dtype=torch.long, device=device)
    head = head[(head > 0) & (head < weight.size(0))]
    tail = tail[(tail > 0) & (tail < weight.size(0))]
    if head.numel() == 0 or tail.numel() == 0:
        return result

    labels = targets.view(-1).to(device=device, dtype=torch.long)
    raw_norm = torch.linalg.vector_norm(weight, dim=-1)
    norm_weight = F.normalize(weight, p=2.0, dim=-1)
    norm_sessions = F.normalize(session_reprs.to(device), p=2.0, dim=-1)

    for row, target in enumerate(labels.tolist()):
        if target not in longtail_info["tail_items"]:
            continue
        tail_k = min(5, int(tail.numel()))
        head_k = min(5, int(head.numel()))
        tail_top = tail[torch.topk(score_matrix[row, tail], k=tail_k).indices]
        head_top = head[torch.topk(score_matrix[row, head], k=head_k).indices]

        tail_score = score_matrix[row, tail_top].mean()
        head_score = score_matrix[row, head_top].mean()
        tail_norm = raw_norm[tail_top].mean()
        head_norm = raw_norm[head_top].mean()
        tail_cos = torch.matmul(norm_sessions[row], norm_weight[tail_top].t()).mean()
        head_cos = torch.matmul(norm_sessions[row], norm_weight[head_top].t()).mean()

        result["TailNorm"] += float(tail_norm.item())
        result["HeadNorm"] += float(head_norm.item())
        result["NormGap"] += float((head_norm - tail_norm).item())
        result["TailScore"] += float(tail_score.item())
        result["HeadScore"] += float(head_score.item())
        result["ScoreGap"] += float((head_score - tail_score).item())
        result["TailCos"] += float(tail_cos.item())
        result["HeadCos"] += float(head_cos.item())
        result["CosGap"] += float((tail_cos - head_cos).item())
        result["count"] += 1

    if result["count"] > 0:
        count = float(result["count"])
        for key in ("TailNorm", "HeadNorm", "NormGap", "TailScore", "HeadScore",
                    "ScoreGap", "TailCos", "HeadCos", "CosGap"):
            result[key] /= count
    return result


@torch.no_grad()
def collect_full_score_diagnostics(model, targets, final_scores,
                                   session_reprs, longtail_info):
    """与 baseline 完全同口径：所有 session、完整 head/tail 集合。"""
    if final_scores is None or session_reprs is None or longtail_info is None:
        return {}
    scores = final_scores.mean(dim=1) if final_scores.dim() == 3 else final_scores
    device = scores.device
    head = torch.as_tensor(sorted(longtail_info["head_items"]), dtype=torch.long, device=device)
    tail = torch.as_tensor(sorted(longtail_info["tail_items"]), dtype=torch.long, device=device)
    head = head[(head > 0) & (head < scores.size(-1))]
    tail = tail[(tail > 0) & (tail < scores.size(-1))]
    if head.numel() == 0 or tail.numel() == 0:
        return {}

    emb = model.gnn.embedding.weight.detach()
    emb_norm = torch.linalg.vector_norm(emb, dim=-1)
    emb_unit = F.normalize(emb, p=2.0, dim=-1)
    hs_unit = F.normalize(session_reprs.to(device), p=2.0, dim=-1)
    fsg, csg, nsg, hatt = [], [], [], []
    for b in range(scores.size(0)):
        head_scores = scores[b].index_select(0, head)
        tail_scores = scores[b].index_select(0, tail)
        fsg.append((head_scores.mean() - tail_scores.mean()).item())
        csg.append((torch.matmul(emb_unit.index_select(0, head), hs_unit[b]).mean()
                    - torch.matmul(emb_unit.index_select(0, tail), hs_unit[b]).mean()).item())
        nsg.append((emb_norm.index_select(0, head).mean()
                    - emb_norm.index_select(0, tail).mean()).item())
        target = int(targets[b].item())
        if target in longtail_info["tail_items"] and 0 < target < scores.size(-1):
            hatt.append((head_scores > scores[b, target]).float().mean().item())
    return {
        "FSG": float(np.mean(fsg)),
        "CSG": float(np.mean(csg)),
        "NSG": float(np.mean(nsg)),
        "HATT": float(np.mean(hatt)) if hatt else None,
    }


def append_diagnostic_row(row):
    """写入 epoch 诊断结果；不参与模型计算。"""
    path = "diagnostic_metrics.csv"
    exists = os.path.exists(path) and os.path.getsize(path) > 0
    with open(path, "a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
        if not exists:
            writer.writeheader()
        writer.writerow(row)

def train_test(model, train_data, test_data, longtail_info=None, epoch=None, total_epoch=None):
    # =========================
    # TDIE 状态传入模型
    # =========================
    model.current_epoch = 0 if epoch is None else epoch

    if hasattr(model, "set_longtail_info"):
        model.set_longtail_info(longtail_info)

    # =========================
    # 训练过程
    # =========================
    print('start training: ', datetime.datetime.now())
    model.train()
    total_loss = 0.0
    model._diag_recalib_tail_grad = 0.0
    model._diag_recalib_head_grad = 0.0
    model._diag_recalib_all_grad = 0.0
    model._diag_recalib_item_grad = torch.zeros(
        model.num_class, device=next(model.parameters()).device
    )
    model._diag_recalib_batches = 0

    train_loader = torch.utils.data.DataLoader(
        train_data,
        num_workers=4,
        batch_size=model.batch_size,
        shuffle=True,
        pin_memory=True
    )

    for data in train_loader:
        model.optimizer.zero_grad()
        loss = model.train_model(data)
        loss.backward()
        model.optimizer.step()
        total_loss += loss.item()

    print('\tLoss:\t%.3f' % total_loss)
    if model._diag_recalib_batches > 0:
        tail_grad = model._diag_recalib_tail_grad
        head_grad = model._diag_recalib_head_grad
        all_grad = model._diag_recalib_all_grad
        gir = head_grad / (tail_grad + 1e-12)
        tgs = tail_grad / (all_grad + 1e-12)
        gpc = None
        if longtail_info is not None:
            item_grad = model._diag_recalib_item_grad.detach().cpu().numpy()
            freq = np.asarray(longtail_info.get("item_freq", []), dtype=np.float64)
            ids = np.arange(1, model.num_class)
            ids = ids[(ids < len(freq)) & (freq[ids] > 0)]
            if len(ids) >= 2 and np.std(item_grad[ids]) > 0:
                value = np.corrcoef(np.log1p(freq[ids]), item_grad[ids])[0, 1]
                gpc = float(value) if np.isfinite(value) else None
        print(
            '\t[RecalibGrad] TailGrad={:.8f} HeadGrad={:.8f} '
            'GradGap(Tail-Head)={:.8f} GIR={:.8f} TGS={:.8f} GPC={} '
            'batches={} source=post_recalibrated_CE_logits'.format(
                tail_grad, head_grad, tail_grad - head_grad, gir, tgs,
                'N/A' if gpc is None else f'{gpc:.8f}',
                model._diag_recalib_batches
            )
        )
        model._last_gradient_diagnostics = {
            "GIR": float(gir), "TGS": float(tgs), "GPC": gpc,
            "HeadGrad": float(head_grad), "TailGrad": float(tail_grad),
            "AllGrad": float(all_grad),
        }
    else:
        print(
            '\t[RecalibGrad] inactive: enable --use_tdie and '
            '--grad_recalib_enabled after warmup'
        )
        model._last_gradient_diagnostics = {
            "GIR": None, "TGS": None, "GPC": None,
            "HeadGrad": None, "TailGrad": None, "AllGrad": None,
        }
    model.scheduler.step()

    # =========================
    # 测试过程：原始 baseline 口径 + 长尾指标
    # =========================
    k_values = [3, 5, 10, 20]

    print('start predicting: ', datetime.datetime.now())
    model.eval()

    test_loader = torch.utils.data.DataLoader(
        test_data,
        num_workers=4,
        batch_size=model.batch_size,
        shuffle=False,
        pin_memory=True
    )

    # 原始 baseline 指标
    results = {k: [] for k in k_values}
    hits = {k: [] for k in k_values}
    mrrs = {k: [] for k in k_values}
    covs = {k: set() for k in k_values}

    # 新增长尾指标
    tail_hits = {k: [] for k in k_values}
    tail_mrrs = {k: [] for k in k_values}
    tail_covs = {k: set() for k in k_values}
    tail_item_ratios = {k: [] for k in k_values}
    avg_popularities = {k: [] for k in k_values}

    head_hits = {k: [] for k in k_values}
    medium_hits = {k: [] for k in k_values}

    head_mrrs = {k: [] for k in k_values}
    medium_mrrs = {k: [] for k in k_values}

    group_total = {
        "head": 0,
        "medium": 0,
        "tail": 0,
        "unknown": 0
    }
    rank20_dist = init_rank_distribution()
    tail_rank20_dist = init_rank_distribution()

    if longtail_info is not None:
        tail_items = longtail_info["tail_items"]
        item_freq = longtail_info["item_freq"]
        tail_item_count = max(1, len(tail_items))
        head_mask_diag = torch.zeros(model.num_class, dtype=torch.bool, device=next(model.parameters()).device)
        for item in longtail_info["head_items"]:
            item = int(item)
            if 0 <= item < model.num_class:
                head_mask_diag[item] = True
        head_mask_diag[0] = False
    else:
        tail_items = set()
        item_freq = None
        tail_item_count = 1
        head_mask_diag = None

    # =========================
    # 诊断收集：S-CI / HIR-Raw / STA（长尾会话级指标，与 baseline 完全一致）
    # =========================
    diag_sci_values = []
    diag_hir_values = []
    diag_sta_values = []
    full_score_diag_sum = {"FSG": 0.0, "CSG": 0.0, "NSG": 0.0, "HATT": 0.0}
    full_score_diag_count = 0
    head_mask_diag_full = None
    if longtail_info is not None:
        head_mask_diag_full = torch.zeros(model.num_class, dtype=torch.bool, device=next(model.parameters()).device)
        for item in longtail_info["head_items"]:
            item = int(item)
            if 0 <= item < model.num_class:
                head_mask_diag_full[item] = True
        head_mask_diag_full[0] = False

    with torch.no_grad():
        for data in test_loader:
            targets, scores = model.inference(data)

            full_diag = collect_full_score_diagnostics(
                model, targets, scores, getattr(model, "_diag_session_reprs", None),
                longtail_info
            )
            if full_diag:
                for key in ("FSG", "CSG", "NSG"):
                    full_score_diag_sum[key] += full_diag[key]
                if full_diag["HATT"] is not None:
                    full_score_diag_sum["HATT"] += full_diag["HATT"]
                full_score_diag_count += 1

            # =========================
            # 诊断收集：S-CI / HIR-Raw / STA（在每 batch 推理后收集，与 baseline 完全一致）
            # 使用 scores[b]（最终 softmax 输出）计算 HIR-Raw，与 baseline 口径一致
            # =========================
            if longtail_info is not None and model._last_session_repr is not None:
                session_repr = model._last_session_repr  # [1, D]
                emb_weight = model.gnn.embedding.weight.detach()  # [V, D]
                for b in range(scores.size(0)):
                    t = int(targets[b].item())
                    if t in tail_items and 0 < t < model.num_class:
                        sess_norm = F.normalize(session_repr, p=2.0, dim=-1)  # [1, D]
                        # S-CI: 会话表示与头部中心的余弦，钳制到非负
                        if head_mask_diag_full is not None and head_mask_diag_full.sum() >= 2:
                            head_center = F.normalize(emb_weight[head_mask_diag_full].mean(dim=0), p=2.0, dim=-1)
                            sci_val = torch.matmul(sess_norm, head_center.unsqueeze(0).t())[0, 0].item()
                            sci_val = max(0.0, sci_val)
                            diag_sci_values.append(sci_val)
                        # HIR-Raw: 在 softmax 概率上计算头部概率质量（越低越好）
                        if head_mask_diag is not None:
                            # scores[b] 形状 [t, V]，平均 latent 维后与 baseline 一致
                            score_vec = scores[b].mean(dim=0)  # [V]
                            head_prob = (score_vec * head_mask_diag.float()).sum().item()
                            head_prob = min(1.0, head_prob)
                            diag_hir_values.append(head_prob)
                        # STA: 会话表示与正确长尾目标物品的余弦
                        target_emb = F.normalize(emb_weight[t:t+1], p=2.0, dim=-1)  # [1, D]
                        sta_val = torch.matmul(sess_norm, target_emb.t())[0, 0].item()
                        diag_sta_values.append(sta_val)

            targets = trans_to_cpu(targets).detach().numpy()

            for k in k_values:
                # =========================
                # 标准评估口径：
                # 先将 latent-sample ensemble 聚合成一个最终分数向量，
                # 再取每个测试会话唯一的最终 Top-K 推荐列表。
                # =========================
                sub_scores = final_topk_indices(scores, k)
                sub_scores = trans_to_cpu(sub_scores).detach().numpy()

                for score, target in zip(sub_scores, targets):
                    target = int(target)

                    # =========================
                    # 标准 Hit / MRR：
                    # hit 与 MRR 使用同一个最终 Top-K；rank 从 1 开始；
                    # miss 样本追加 RR=0，分母为全部测试样本。
                    # =========================
                    rank = get_rank_from_topk(score, target)
                    hit_value = rank is not None
                    hits[k].append(hit_value)

                    if rank is None:
                        mrr_value = 0.0
                    else:
                        mrr_value = 1.0 / rank
                    mrrs[k].append(mrr_value)

                    # =========================
                    # Coverage 同样基于最终 Top-K 推荐列表。
                    # =========================
                    score_arr = np.asarray(score).reshape(-1)
                    for item in score_arr:
                        item = int(item)
                        if item != 0:
                            covs[k].add(item)

                    # 下面这个 rec_items 只给长尾指标使用，不影响原始 Cov
                    rec_items = flatten_recommend_items(score)

                    # =========================
                    # 新增长尾指标
                    # 只基于当前 score 统计，不反过来影响原始指标
                    # =========================
                    if longtail_info is not None:
                        group = get_item_group_for_tail_metric(target, longtail_info)
                        if k == k_values[0]:
                            group_total[group] += 1
                    else:
                        group = "unknown"

                    if k == 20:
                        update_rank_distribution(rank20_dist, rank)

                    if longtail_info is not None:
                        if group == "tail":
                            tail_hits[k].append(float(hit_value))
                            tail_mrrs[k].append(float(mrr_value))
                            if k == 20:
                                update_rank_distribution(tail_rank20_dist, rank)
                        elif group == "head":
                            head_hits[k].append(float(hit_value))
                            head_mrrs[k].append(float(mrr_value))
                        elif group == "medium":
                            medium_hits[k].append(float(hit_value))
                            medium_mrrs[k].append(float(mrr_value))

                        tail_rec_items = [item for item in rec_items if item in tail_items]

                        for item in tail_rec_items:
                            tail_covs[k].add(item)

                        if len(rec_items) > 0:
                            tail_item_ratios[k].append(len(tail_rec_items) / len(rec_items))
                        else:
                            tail_item_ratios[k].append(0.0)

                        pop_values = []
                        for item in rec_items:
                            if 0 <= item < len(item_freq):
                                pop_values.append(float(item_freq[item]))
                            else:
                                pop_values.append(0.0)

                        if len(pop_values) > 0:
                            avg_popularities[k].append(float(np.mean(pop_values)))
                        else:
                            avg_popularities[k].append(0.0)

    # =========================
    # 汇总结果
    # =========================
    extra_results = {}

    for k in k_values:
        results[k].append(np.mean(hits[k]) * 100)
        results[k].append(np.mean(mrrs[k]) * 100)
        results[k].append(len(covs[k]))

        extra_results[k] = {}

        extra_results[k]["tail_recall"] = mean_or_zero(tail_hits[k]) * 100
        extra_results[k]["tail_mrr"] = mean_or_zero(tail_mrrs[k]) * 100
        extra_results[k]["tail_coverage"] = len(tail_covs[k]) * 100 / tail_item_count
        extra_results[k]["tail_item_ratio"] = mean_or_zero(tail_item_ratios[k]) * 100
        extra_results[k]["avg_popularity"] = mean_or_zero(avg_popularities[k])

        extra_results[k]["head_recall"] = mean_or_zero(head_hits[k]) * 100
        extra_results[k]["medium_recall"] = mean_or_zero(medium_hits[k]) * 100

        extra_results[k]["head_mrr"] = mean_or_zero(head_mrrs[k]) * 100
        extra_results[k]["medium_mrr"] = mean_or_zero(medium_mrrs[k]) * 100

        print(
            f"k = {k}: "
            f"Recall@{k} = {results[k][0]:.4f}, "
            f"MRR@{k} = {results[k][1]:.4f}, "
            f"Cov@{k} = {results[k][2]}, "
            f"TailRecall@{k} = {extra_results[k]['tail_recall']:.4f}, "
            f"TailMRR@{k} = {extra_results[k]['tail_mrr']:.4f}, "
            f"TailCoverage@{k} = {extra_results[k]['tail_coverage']:.4f}, "
            f"TailRatio@{k} = {extra_results[k]['tail_item_ratio']:.4f}, "
            f"AvgPop@{k} = {extra_results[k]['avg_popularity']:.4f}"
        )

    if results[20][1] > results[20][0] + 1e-8:
        raise RuntimeError(
            f"Invalid MRR@20/Recall@20: MRR@20={results[20][1]:.6f} "
            f"> Recall@20={results[20][0]:.6f}. Check ranking and averaging."
        )

    if extra_results[20]["tail_mrr"] > extra_results[20]["tail_recall"] + 1e-8:
        raise RuntimeError(
            f"Invalid TailMRR@20/TailRecall@20: TailMRR@20={extra_results[20]['tail_mrr']:.6f} "
            f"> TailRecall@20={extra_results[20]['tail_recall']:.6f}. Check tail ranking and averaging."
        )

    mrr_recall_ratio20 = safe_metric_ratio(results[20][1], results[20][0])
    tail_mrr_recall_ratio20 = safe_metric_ratio(
        extra_results[20]["tail_mrr"],
        extra_results[20]["tail_recall"]
    )

    extra_results["rank_distribution@20"] = {
        "all": rank20_dist,
        "tail": tail_rank20_dist,
    }
    extra_results["mrr_recall_ratio@20"] = mrr_recall_ratio20
    extra_results["tail_mrr_recall_ratio@20"] = tail_mrr_recall_ratio20

    print("\n================ Rank Distribution @20 ================")
    print("All target sessions:  " + format_rank_distribution(rank20_dist))
    print("Tail target sessions: " + format_rank_distribution(tail_rank20_dist))
    if mrr_recall_ratio20 is None:
        print("MRR@20 / Recall@20: N/A")
    else:
        print(f"MRR@20 / Recall@20: {mrr_recall_ratio20:.6f}")
    if tail_mrr_recall_ratio20 is None:
        print("TailMRR@20 / TailRecall@20: N/A")
    else:
        print(f"TailMRR@20 / TailRecall@20: {tail_mrr_recall_ratio20:.6f}")
    print("=======================================================\n")

    print("\n================ Target Group Count ================")
    print("Head target samples:", group_total["head"])
    print("Medium target samples:", group_total["medium"])
    print("Tail target samples:", group_total["tail"])
    print("Unknown target samples:", group_total["unknown"])
    print("====================================================\n")

    print("\n================ Long-tail Diagnostic Summary ================")
    for k in k_values:
        print(f"\n@{k}")
        print(f"HeadRecall@{k}:      {extra_results[k]['head_recall']:.4f}")
        print(f"MediumRecall@{k}:    {extra_results[k]['medium_recall']:.4f}")
        print(f"TailRecall@{k}:      {extra_results[k]['tail_recall']:.4f}")
        print(f"HeadMRR@{k}:         {extra_results[k]['head_mrr']:.4f}")
        print(f"MediumMRR@{k}:       {extra_results[k]['medium_mrr']:.4f}")
        print(f"TailMRR@{k}:         {extra_results[k]['tail_mrr']:.4f}")
        print(f"TailCoverage@{k}:    {extra_results[k]['tail_coverage']:.4f}")
        print(f"TailRatio@{k}:       {extra_results[k]['tail_item_ratio']:.4f}")
        print(f"AvgPopularity@{k}:   {extra_results[k]['avg_popularity']:.4f}")
    print("==============================================================\n")

    # =========================
    # 三阶段诊断指标: S-CI / HIR-Raw / STA（与 baseline 完全一致）
    # =========================
    sci_mean = np.mean(diag_sci_values) if len(diag_sci_values) > 0 else None
    hir_mean = np.mean(diag_hir_values) if len(diag_hir_values) > 0 else None
    sta_mean = np.mean(diag_sta_values) if len(diag_sta_values) > 0 else None

    extra_results["bias_diagnosis"] = {
        "S-CI": sci_mean, "HIR-Raw": hir_mean, "STA": sta_mean,
    }

    print("\n================ Three-Stage Diagnostic Metrics ================")
    print(f"S-CI (Session-Collapse Index):        {sci_mean:.4f}" if sci_mean is not None else "S-CI: N/A")
    print(f"HIR-Raw (Head Interference Raw):      {hir_mean:.4f}" if hir_mean is not None else "HIR-Raw: N/A")
    print(f"STA (Session-Tail Alignment):         {sta_mean:.4f}" if sta_mean is not None else "STA: N/A")
    print()
    print("解读:")
    print("  S-CI ↓ = 长尾会话表示远离头部中心      | 阶段1(几何正则)生效")
    print("  HIR-Raw ↓ = 头部干扰被抑制             | 阶段2(梯度重标定)生效")
    print("  STA   ↑ = 会话与正确长尾对齐度提高     | 阶段3综合效果")
    print("==================================================================")

    full_metrics = {}
    if full_score_diag_count > 0:
        full_metrics = {
            key: value / full_score_diag_count
            for key, value in full_score_diag_sum.items()
        }
        extra_results["score_diagnostics"] = full_metrics
        print("\n================ Final Score Diagnostics ================")
        print("Basis: all sessions; final corrected scores after calibration, before topK")
        print("FSG={FSG:.6f} CSG={CSG:.6f} NSG={NSG:.6f} HATT={HATT:.6f}".format(**full_metrics))
        print("=========================================================")

    gradient_metrics = getattr(model, "_last_gradient_diagnostics", {
        "GIR": None, "TGS": None, "GPC": None,
        "HeadGrad": None, "TailGrad": None, "AllGrad": None,
    })
    epoch_label = epoch + 1 if epoch is not None else "N/A"
    fmt = lambda value: f"{value:.6f}" if value is not None else "N/A"
    print(
        f"[Diagnostic][Epoch {epoch_label}] "
        f"GIR: {fmt(gradient_metrics['GIR'])} "
        f"TGS: {fmt(gradient_metrics['TGS'])} "
        f"GPC: {fmt(gradient_metrics['GPC'])}"
    )
    diagnostic_row = {
        "epoch": epoch_label,
        "stage": "CBR-basic",
        "S-CI": sci_mean,
        "HIR-Raw": hir_mean,
        "STA": sta_mean,
        **gradient_metrics,
    }
    if full_metrics:
        diagnostic_row.update(full_metrics)
    append_diagnostic_row(diagnostic_row)

    # 方便 main.py 读取长尾指标
    model.last_extra_results = extra_results

    return results
