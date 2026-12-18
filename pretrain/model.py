import datetime
import math
import numpy as np
import torch
from torch import nn
from tqdm import tqdm
from aggregator import LocalAggregator, GlobalAggregator
from torch.nn import Module, Parameter
import torch.nn.functional as F


class CombineGraph(Module):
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

        # =========================
        # Long-tail Geometry Regularization
        # 在 pretrain 阶段对长尾物品嵌入做几何正则化，包含四个子项：
        # 1. Cross-context Consistency: 同一长尾物品在不同会话上下文中的 embedding 应保持一致
        # 2. Anti-Collapse (context): 上下文 embedding 不应坍缩到热门物品的几何中心
        # 3. Anti-Collapse (global):  全局 embedding 表直接反坍缩（固化到保存的权重）
        # 4. Tail Dispersion:        不同长尾物品之间互相推离，避免长尾挤成小聚类
        # =========================
        self.tail_geo_reg_enabled = getattr(opt, "tail_geo_reg_enabled", False)
        self.tail_geo_reg_weight = getattr(opt, "tail_geo_reg_weight", 0.01)
        self.tail_anti_collapse_margin = getattr(opt, "tail_anti_collapse_margin", 0.20)

        # 独立子项权重：默认跟随主权重，激进调参时可单独放大某项
        _consist_w = getattr(opt, "tail_consist_weight", None)
        self.tail_consist_weight = self.tail_geo_reg_weight if _consist_w is None else _consist_w
        # 默认 0.70：允许合理的上下文漂移，只在漂移严重（sim<0.7）时才拉回
        self.tail_consist_margin = getattr(opt, "tail_consist_margin", 0.70)

        _anti_w = getattr(opt, "tail_anti_collapse_weight", None)
        self.tail_anti_collapse_weight = self.tail_geo_reg_weight if _anti_w is None else _anti_w

        _global_w = getattr(opt, "tail_global_anti_collapse_weight", None)
        if _global_w is None:
            self.tail_global_anti_collapse_weight = self.tail_geo_reg_weight * 0.5
        else:
            self.tail_global_anti_collapse_weight = _global_w

        self.tail_dispersion_weight = getattr(opt, "tail_dispersion_weight", 0.0)
        self.tail_dispersion_margin = getattr(opt, "tail_dispersion_margin", 0.10)
        self.tail_dispersion_pairs = getattr(opt, "tail_dispersion_pairs", 512)

        # 量级缩放因子：geo_loss 各子项原始量级 ~0.1，乘以此因子后提升到 ~1.0
        # 这样 tail_geo_reg_weight=0.01 表示"贡献约 1% 的 CE loss"
        self.tail_geo_loss_scale = getattr(opt, "tail_geo_loss_scale", 100.0)

        self.tail_mask = None
        self.item_freq = None

        # =========================
        # PCGrad: Gradient Surgery for Multi-Task Learning
        # 当存在多个 loss（主推荐 + 几何正则化）时，自动化解梯度冲突
        # =========================
        self.pcgrad_enabled = getattr(opt, "pcgrad_enabled", False)
        self.pcgrad_reduction = getattr(opt, "pcgrad_reduction", "mean")
        self.pcgrad = None

        if self.pcgrad_enabled:
            self.pcgrad = PCGrad(self.optimizer, reduction=self.pcgrad_reduction)

        self.reset_parameters()

    def reset_parameters(self):
        stdv = 1.0 / math.sqrt(self.dim)
        for weight in self.parameters():
            weight.data.uniform_(-stdv, stdv)

    def sample(self, target, n_sample):
        # neighbor = self.adj_all[target.view(-1)]
        # index = np.arange(neighbor.shape[1])
        # np.random.shuffle(index)
        # index = index[:n_sample]
        # return self.adj_all[target.view(-1)][:, index], self.num[target.view(-1)][:, index]
        return self.adj_all[target.view(-1)], self.num[target.view(-1)]

    def set_longtail_info(self, longtail_info):
        """
        设置长尾物品信息，用于几何正则化。
        由 train_test 在训练前调用。
        """
        if longtail_info is None:
            return

        # 仅供 epoch 末诊断读取，不参与 forward 或 loss。
        self._diagnostic_longtail_info = longtail_info

        device = next(self.parameters()).device

        tail_mask = torch.zeros(self.num_node, dtype=torch.bool, device=device)
        for item in longtail_info["tail_items"]:
            item = int(item)
            if 0 <= item < self.num_node:
                tail_mask[item] = True

        self.tail_mask = tail_mask
        self.item_freq = torch.tensor(
            longtail_info["item_freq"], dtype=torch.float32, device=device
        )

    @torch.no_grad()
    def compute_tail_center_distance(self):
        """Epoch-end geometry diagnostic on the updated embedding table."""
        info = getattr(self, "_diagnostic_longtail_info", None)
        if info is None:
            return {}
        # 只读诊断旁路：复制 embedding 快照，不修改预训练主线张量。
        diag_weight = self.embedding.weight.detach().clone()
        weight = diag_weight
        device = weight.device
        head = torch.as_tensor(sorted(info.get("head_items", set())), dtype=torch.long, device=device)
        tail = torch.as_tensor(sorted(info.get("tail_items", set())), dtype=torch.long, device=device)
        head = head[(head > 0) & (head < weight.size(0))]
        tail = tail[(tail > 0) & (tail < weight.size(0))]
        if head.numel() == 0 or tail.numel() == 0:
            return {}
        center = weight[head].mean(dim=0, keepdim=True)
        distance = torch.linalg.vector_norm(weight[tail] - center, dim=-1).mean()
        cosine = F.cosine_similarity(weight[tail], center.expand_as(weight[tail]), dim=-1).mean()
        return {
            "TailHeadCenterDistance": float(distance.item()),
            "TailHeadCenterCosine": float(cosine.item()),
            "num_head_items": int(head.numel()),
            "num_tail_items": int(tail.numel()),
        }

    @torch.no_grad()
    def compute_tnhr(self, k_values=(3, 5, 10, 20)):
        """TNHR@K and THNS@K on the updated item embedding table."""
        info = getattr(self, "_diagnostic_longtail_info", None)
        if info is None:
            return {}
        weight = F.normalize(self.embedding.weight.detach(), p=2, dim=-1)
        device = weight.device
        head = torch.as_tensor(sorted(info.get("head_items", set())), dtype=torch.long, device=device)
        tail = torch.as_tensor(sorted(info.get("tail_items", set())), dtype=torch.long, device=device)
        head = head[(head > 0) & (head < weight.size(0))]
        tail = tail[(tail > 0) & (tail < weight.size(0))]
        if head.numel() == 0 or tail.numel() == 0:
            return {
                name: None
                for k in k_values
                for name in (f"TNHR@{k}", f"THNS@{k}")
            }
        head_mask = torch.zeros(weight.size(0), dtype=torch.bool, device=device)
        head_mask[head] = True
        result = {}
        thns_values = {k: [] for k in k_values}
        for k in k_values:
            k_eff = min(int(k), weight.size(0) - 1)
            ratios = []
            for item in tail:
                sim = torch.matmul(weight, weight[item])
                sim[item] = -torch.inf
                neighbors = torch.topk(sim, k=k_eff).indices
                ratios.append(head_mask[neighbors].float().mean())
                head_sim = torch.matmul(weight[head], weight[item])
                head_k = min(int(k), head.numel())
                thns_values[k].append(
                    torch.topk(head_sim, k=head_k, largest=True).values.mean()
                )
            result[f"TNHR@{k}"] = torch.stack(ratios).mean().item()
            result[f"THNS@{k}"] = torch.stack(thns_values[k]).mean().item()
        return result

    @torch.no_grad()
    def record_epoch_gradient_allocation(self):
        """Read the just-computed update gradient; never changes it."""
        info = getattr(self, "_diagnostic_longtail_info", None)
        grad = self.embedding.weight.grad
        if info is None or grad is None:
            return
        device = grad.device
        head = torch.as_tensor(sorted(info.get("head_items", set())), dtype=torch.long, device=device)
        tail = torch.as_tensor(sorted(info.get("tail_items", set())), dtype=torch.long, device=device)
        head = head[(head > 0) & (head < grad.size(0))]
        tail = tail[(tail > 0) & (tail < grad.size(0))]
        if head.numel() == 0 or tail.numel() == 0:
            return
        # 使用独立梯度副本计算统计量；不注册 hook、不缩放且不回写梯度。
        diag_grad = grad.detach().clone()
        norms = torch.linalg.vector_norm(diag_grad, dim=-1)
        # Sum of per-item update-gradient norms: total allocation to each group.
        self._diag_tail_grad_total += float(norms[tail].sum().item())
        self._diag_head_grad_total += float(norms[head].sum().item())
        self._diag_grad_batches += 1

    def _compute_tail_geometry_loss(self, hidden, inputs, mask_item):
        """
        长尾嵌入几何正则化损失。

        设计动机：
        - 长尾物品训练样本少，GNN 在不同会话中为其生成的上下文感知 embedding
          容易因上下文不同而漂移，甚至被热门物品的引力拉向头部中心
        - 通过显式的几何约束，让长尾物品保持独立的表示空间

        包含四个子项：
        1. Cross-context Consistency (跨上下文一致性) 🔑
           同一长尾物品 ID 出现在不同会话中时，GNN 输出的上下文 embedding
           应当彼此相似 → 用 margin hinge 互相拉近

        2. Anti-Collapse (上下文反坍缩) 🔑
           长尾上下文 embedding 不应太靠近头部物品的几何中心 →
           超过 cosine margin 的相似度部分受到惩罚

        3. Anti-Collapse (全局反坍缩) 🔑
           直接对 self.embedding.weight 中长尾物品的全局 embedding 施加反坍缩，
           确保约束被固化到保存的权重中（主模型加载的就是这张表）

        4. Tail Dispersion (长尾分散) 🔑
           随机采样的不同长尾物品之间施加互斥力，
           避免长尾物品挤成几个小聚类（只防头部坍缩是不够的）

        Args:
            hidden:    [B, L, D]  GNN 输出的上下文感知物品嵌入
            inputs:    [B, L]     物品 ID 序列
            mask_item: [B, L]     有效位置掩码 (1=有效, 0=padding)

        Returns:
            标量 loss
        """
        if not self.tail_geo_reg_enabled:
            return torch.tensor(0.0, device=hidden.device)

        if self.tail_mask is None or self.tail_mask.sum() == 0:
            return torch.tensor(0.0, device=hidden.device)

        device = hidden.device
        B, L, D = hidden.shape

        # =========================
        # 展平所有位置的 embedding 和 ID
        # =========================
        flat_hidden = hidden.reshape(-1, D)  # [B*L, D]
        flat_inputs = inputs.reshape(-1)     # [B*L]
        flat_mask = mask_item.reshape(-1).bool()  # [B*L]

        # 只保留有效位置（非 padding）
        valid_hidden = flat_hidden[flat_mask]  # [N, D]
        valid_inputs = flat_inputs[flat_mask]  # [N]

        if valid_inputs.numel() < 2:
            return torch.tensor(0.0, device=device)

        # 识别当前 batch 中的长尾物品
        is_tail = self.tail_mask[valid_inputs]  # [N]
        tail_pos = torch.where(is_tail)[0]

        if tail_pos.numel() < 2:
            return torch.tensor(0.0, device=device)

        tail_ids = valid_inputs[tail_pos]     # 长尾物品 ID
        tail_embs = valid_hidden[tail_pos]    # 对应的上下文 embedding [N_tail, D]
        tail_embs_norm = F.normalize(tail_embs, p=2.0, dim=-1)

        consist_loss = torch.tensor(0.0, device=device)
        anti_collapse_loss = torch.tensor(0.0, device=device)
        global_anti_collapse_loss = torch.tensor(0.0, device=device)
        dispersion_loss = torch.tensor(0.0, device=device)

        # ============================================================
        # 1. Cross-context Consistency (global-anchored) 🔑
        #    每个长尾位置的上下文 embedding 与其自身的全局 embedding
        #    （self.embedding.weight[id]，即最终保存的权重）保持一致。
        #    hinge 形式：只在漂移超过阈值时才拉回（sim < tail_consist_margin），
        #    允许合理的上下文语义变化，阻止极端漂移（被热门上下文带偏）。
        #    若同 ID 在同 batch 出现多次，额外用 pairwise hinge 拉近。
        # ============================================================
        global_emb_self = self.embedding.weight[tail_ids]  # [N_tail, D]
        global_emb_self_norm = F.normalize(global_emb_self, p=2.0, dim=-1)

        # 上下文 embedding 与自身全局 embedding 的余弦相似度
        sim_self = (tail_embs_norm * global_emb_self_norm).sum(dim=-1)  # [N_tail]

        # hinge：sim < tail_consist_margin 才拉回（默认 0.70，允许合理漂移）
        consist_loss = torch.clamp(
            self.tail_consist_margin - sim_self, min=0.0
        ).mean()

        # 补充 pairwise（batch 内同 ID 长尾对，命中率低但加上不亏）
        unique_ids, counts = torch.unique(tail_ids, return_counts=True)
        multi_ids = unique_ids[counts > 1]

        if multi_ids.numel() > 0:
            n_groups = 0
            pairwise_extra = torch.tensor(0.0, device=device)
            for uid in multi_ids:
                mask = tail_ids == uid
                group_embs = tail_embs_norm[mask]  # [K, D]
                if group_embs.size(0) < 2:
                    continue

                sim = torch.matmul(group_embs, group_embs.transpose(0, 1))  # [K, K]
                n = group_embs.size(0)
                triu_mask = torch.triu(
                    torch.ones(n, n, device=device), diagonal=1
                ).bool()
                ps = sim[triu_mask]

                if ps.numel() > 0:
                    pairwise_extra = pairwise_extra + torch.clamp(
                        self.tail_consist_margin - ps, min=0.0
                    ).mean()
                    n_groups += 1

            if n_groups > 0:
                consist_loss = consist_loss + pairwise_extra / n_groups

        # ============================================================
        # 2. Anti-Collapse (上下文)
        #    长尾上下文 embedding 不应太靠近头部物品的几何中心
        # ============================================================
        head_mask = ~self.tail_mask
        head_mask[0] = False  # 排除 padding 物品

        if head_mask.sum() > 1:
            weight_emb = self.embedding.weight  # [V, D]
            head_center = weight_emb[head_mask].mean(dim=0)  # [D]
            head_center = F.normalize(head_center, p=2.0, dim=-1)

            # 每个长尾上下文 embedding 与头部中心的余弦相似度
            sim_to_head = torch.matmul(tail_embs_norm, head_center)  # [N_tail]

            # 只惩罚超过 margin 的部分（已坍缩或接近坍缩的）
            margin = self.tail_anti_collapse_margin
            collapse_penalty = torch.clamp(sim_to_head - margin, min=0.0)
            anti_collapse_loss = collapse_penalty.mean()

            # ============================================================
            # 3. Anti-Collapse (全局 embedding 表)
            #    直接对保存到权重里的全局 embedding 施加反坍缩，
            #    这样约束会被固化，主模型加载后依然有效
            # ============================================================
            if self.tail_global_anti_collapse_weight > 0:
                global_tail_embs = weight_emb[self.tail_mask]  # [N_tail_global, D]
                if global_tail_embs.size(0) >= 2:
                    global_tail_norm = F.normalize(global_tail_embs, p=2.0, dim=-1)
                    sim_global_head = torch.matmul(global_tail_norm, head_center)
                    global_penalty = torch.clamp(sim_global_head - margin, min=0.0)
                    global_anti_collapse_loss = global_penalty.mean()

        # ============================================================
        # 4. Tail Dispersion (长尾分散)
        #    随机采样 batch 内不同长尾物品对，施加互斥力
        #    （排除同 ID 对，避免与一致性约束冲突）
        # ============================================================
        if self.tail_dispersion_weight > 0 and tail_embs_norm.size(0) >= 2:
            n = tail_embs_norm.size(0)
            num_pairs = min(int(self.tail_dispersion_pairs), n // 2)

            if num_pairs >= 1:
                idx = torch.randperm(n, device=device)
                pairs_a = idx[:num_pairs]
                pairs_b = idx[num_pairs:2 * num_pairs]

                sim_pairs = (tail_embs_norm[pairs_a] * tail_embs_norm[pairs_b]).sum(
                    dim=-1
                )  # [P]

                # 排除同 ID 对：同一物品的多个上下文是要拉近的，不能推远
                same_id = tail_ids[pairs_a] == tail_ids[pairs_b]

                penalty = torch.clamp(
                    sim_pairs - self.tail_dispersion_margin, min=0.0
                )
                penalty = penalty.masked_fill(same_id, 0.0)

                if (penalty > 0).any():
                    dispersion_loss = penalty.mean()

        # ============================================================
        # 组合：四个子项独立权重
        # ============================================================
        total_loss = (
            self.tail_consist_weight * consist_loss
            + self.tail_anti_collapse_weight * anti_collapse_loss
            + self.tail_global_anti_collapse_weight * global_anti_collapse_loss
            + self.tail_dispersion_weight * dispersion_loss
        )

        # =========================
        # 量级缩放：各子项加权前的原始值 ~0.1，乘以此因子后 geo_loss 量级 ~1.0。
        # 这样 tail_geo_reg_weight=0.01 表示"几何正则化贡献约 1% 的 CE loss"，
        # 语义清晰、量级可控，不再被 CE loss（~8.5）淹没。
        # =========================
        total_loss = total_loss * self.tail_geo_loss_scale

        # 记录统计信息，供 train_test 打印诊断（确认正则化真正生效）
        self.last_geo_stats = {
            "n_tail": int(tail_pos.numel()),
            "consist": float(consist_loss.detach().item()),
            "anti": float(anti_collapse_loss.detach().item()),
            "global_anti": float(global_anti_collapse_loss.detach().item()),
            "dispersion": float(dispersion_loss.detach().item()),
        }
        return total_loss

    def compute_scores(self, hidden, mask):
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

        b = self.embedding.weight  # n_nodes x latent_size
        scores = torch.matmul(select, b.transpose(1, 0))
        return scores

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
        
        # sum
        # sum_item_emb = torch.sum(item_emb, 1)
        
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

        # combine
        h_local = F.dropout(h_local, self.dropout_local, training=self.training)
        h_global = F.dropout(h_global, self.dropout_global, training=self.training)
        output = h_local + h_global

        return output


def trans_to_cuda(variable):
    if torch.cuda.is_available():
        return variable.cuda()
    else:
        return variable


def trans_to_cpu(variable):
    if torch.cuda.is_available():
        return variable.cpu()
    else:
        return variable


# =========================
# PCGrad: Gradient Surgery for Multi-Task Learning
# 参考: "Gradient Surgery for Multi-Task Learning" (Yu et al., NeurIPS 2020)
#
# 当存在多个 loss（如主推荐 loss + 长尾几何正则化 loss）时，
# PCGrad 检测梯度冲突（余弦相似度为负），并将冲突梯度投影到
# 另一任务梯度的法平面上，缓解梯度干扰。
# =========================
class PCGrad:
    """
    PCGrad: Projected Conflicting Gradients.

    用法：
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        pcgrad = PCGrad(optimizer, reduction='mean')

        # 在训练循环中：
        loss1 = ce_loss
        loss2 = geo_loss
        pcgrad.pc_backward([loss1, loss2])  # 内部自动完成 zero_grad + backward + surgery + step
    """

    def __init__(self, optimizer, reduction='mean'):
        self.optimizer = optimizer
        self.reduction = reduction  # 'mean' 或 'sum'

    def zero_grad(self):
        """代理调用内部 optimizer 的 zero_grad。"""
        self.optimizer.zero_grad()

    @torch.no_grad()
    def _flatten_grads(self):
        """
        将所有 requires_grad 参数的梯度展平并拼接成一个一维向量。

        关键修复：不用 `p.grad is not None` 过滤，而是按固定的
        `requires_grad` 顺序收集；grad 为 None 的参数按全 0 处理。
        这样无论哪个 loss 覆盖了哪些参数，返回的向量长度都恒定，
        保证 PCGrad 多任务间的 torch.dot 不会因长度不一致而崩溃。

        Returns:
            torch.Tensor: 一维梯度向量
        """
        grads = []
        for group in self.optimizer.param_groups:
            for p in group['params']:
                if not p.requires_grad:
                    continue
                if p.grad is not None:
                    grads.append(p.grad.data.flatten().clone())
                else:
                    grads.append(torch.zeros(p.numel(), device=p.device, dtype=p.dtype))
        if len(grads) == 0:
            return torch.tensor([])
        return torch.cat(grads)

    @torch.no_grad()
    def _set_grads(self, flat_grad):
        """
        将一维梯度向量写回各个参数的 grad 属性。
        与 _flatten_grads 使用完全相同的 requires_grad 顺序过滤，
        保证一一对应。

        Args:
            flat_grad: 一维梯度向量，长度必须等于所有 requires_grad 参数元素数之和
        """
        idx = 0
        for group in self.optimizer.param_groups:
            for p in group['params']:
                if not p.requires_grad:
                    continue
                n = p.numel()
                p.grad = flat_grad[idx:idx + n].reshape(p.shape).to(p.device)
                idx += n

    @torch.no_grad()
    def _pc_surgery(self, per_task_grads):
        """
        对多任务梯度执行 PCGrad 梯度手术。

        Args:
            per_task_grads: list of 1D tensors, 每个元素是一个任务的梯度向量

        Returns:
            手术后的合并梯度向量（1D tensor）
        """
        num_tasks = len(per_task_grads)
        if num_tasks <= 1:
            return per_task_grads[0] if num_tasks == 1 else torch.tensor([])

        # 深拷贝一份，避免修改原始梯度
        pc_grads = [g.clone() for g in per_task_grads]

        # 对每一对任务做梯度投影
        for i in range(num_tasks):
            for j in range(num_tasks):
                if i == j:
                    continue
                # 如果 g_i 与 g_j 冲突（点积 < 0），将 g_i 投影到 g_j 的法平面
                dot = torch.dot(pc_grads[i], per_task_grads[j])
                if dot < 0:
                    g_j_norm_sq = torch.dot(per_task_grads[j], per_task_grads[j])
                    if g_j_norm_sq > 0:
                        pc_grads[i] -= (dot / g_j_norm_sq) * per_task_grads[j]

        # 合并所有任务的手术后梯度
        if self.reduction == 'mean':
            merged_grad = torch.stack(pc_grads).mean(dim=0)
        elif self.reduction == 'sum':
            merged_grad = torch.stack(pc_grads).sum(dim=0)
        else:
            merged_grad = torch.stack(pc_grads).mean(dim=0)

        return merged_grad

    def pc_backward(self, losses):
        """
        PCGrad 反向传播入口。

        流程：
        1. 对每个 loss 分别 backward，收集各自的梯度
        2. 对梯度进行 PCGrad 手术（解决冲突）
        3. 将手术后的梯度写回各参数
        4. 调用 optimizer.step() 更新参数

        Args:
            losses: list of loss tensors, 每个元素是一个标量 loss
        """
        if len(losses) == 0:
            return

        # ---------- Step 1: 收集每个任务的梯度 ----------
        per_task_grads = []
        for loss in losses:
            self.optimizer.zero_grad()
            # 对除最后一个 loss 外的所有 loss 保留计算图
            loss.backward(retain_graph=(loss is not losses[-1]))
            per_task_grads.append(self._flatten_grads())

        # ---------- Step 2: PCGrad 梯度手术 ----------
        merged_grad = self._pc_surgery(per_task_grads)

        # ---------- Step 3: 写回梯度并更新参数 ----------
        self.optimizer.zero_grad()
        self._set_grads(merged_grad)
        self.optimizer.step()


def forward(model, data):
    alias_inputs, adj, items, mask, targets, inputs = data
    alias_inputs = trans_to_cuda(alias_inputs).long()
    items = trans_to_cuda(items).long()
    adj = trans_to_cuda(adj).float()
    mask = trans_to_cuda(mask).long()
    inputs = trans_to_cuda(inputs).long()

    hidden = model(items, adj, mask, inputs)
    get = lambda index: hidden[index][alias_inputs[index]]
    seq_hidden = torch.stack([get(i) for i in torch.arange(len(alias_inputs)).long()])
    return targets, model.compute_scores(seq_hidden, mask)


def train_test(model, train_data, test_data):
    print('start training: ', datetime.datetime.now())
    model.train()
    total_loss = 0.0

    # 用于统计几何正则化各子项 loss 的诊断数据
    model.geo_loss_batches = []
    model._diag_tail_grad_total = 0.0
    model._diag_head_grad_total = 0.0
    model._diag_grad_batches = 0

    train_loader = torch.utils.data.DataLoader(train_data, num_workers=4, batch_size=model.batch_size,
                                               shuffle=True, pin_memory=True)
    for data in train_loader:
        model.optimizer.zero_grad()

        # =========================
        # 手动展开 forward 逻辑，以便获取 hidden 用于几何正则化
        # =========================
        alias_inputs, adj, items, mask, targets, inputs = data
        alias_inputs = trans_to_cuda(alias_inputs).long()
        items = trans_to_cuda(items).long()
        adj = trans_to_cuda(adj).float()
        mask = trans_to_cuda(mask).long()
        inputs = trans_to_cuda(inputs).long()

        hidden = model(items, adj, mask, inputs)
        get = lambda index: hidden[index][alias_inputs[index]]
        seq_hidden = torch.stack([get(i) for i in torch.arange(len(alias_inputs)).long()])
        scores = model.compute_scores(seq_hidden, mask)

        targets = trans_to_cuda(targets).long()
        ce_loss = F.cross_entropy(scores, targets, ignore_index=0)

        # =========================
        # 长尾嵌入几何正则化（可选）
        # 在 pretrain 阶段对 GNN 输出的长尾物品上下文 embedding
        # 施加跨上下文一致性和反坍缩约束
        # =========================
        geo_loss = None
        if model.tail_geo_reg_enabled:
            geo_loss = model._compute_tail_geometry_loss(hidden, inputs, mask)

        # =========================
        # PCGrad: 梯度手术（可选）
        # 当开启 PCGrad 且存在多个 loss 时，使用梯度手术缓解冲突；
        # 否则退化为简单相加后反向传播。
        # =========================
        if model.pcgrad_enabled and geo_loss is not None:
            # PCGrad 内部自动完成 zero_grad + backward + surgery + step
            model.pcgrad.pc_backward([ce_loss, geo_loss])
            batch_loss = ce_loss.item() + geo_loss.item()
        else:
            loss = ce_loss
            if geo_loss is not None:
                loss = loss + geo_loss
            loss.backward()
            model.optimizer.step()
            batch_loss = loss.item()
        # 读取本 batch 刚刚用于更新的 embedding gradient；不改动梯度或参数。
        model.record_epoch_gradient_allocation()
        total_loss += batch_loss

        # 收集几何正则化诊断数据
        if model.tail_geo_reg_enabled and geo_loss is not None:
            if hasattr(model, "last_geo_stats"):
                model.geo_loss_batches.append(model.last_geo_stats)

    print('\tLoss:\t%.3f' % total_loss)

    if model._diag_grad_batches > 0:
        tail_grad = model._diag_tail_grad_total
        head_grad = model._diag_head_grad_total
        print(
            "\t[GradAlloc] TailGrad={:.6f} HeadGrad={:.6f} "
            "GradGap(Tail-Head)={:.6f} batches={}".format(
                tail_grad, head_grad, tail_grad - head_grad,
                model._diag_grad_batches
            )
        )

    center_distance = model.compute_tail_center_distance()
    if center_distance:
        print(
            "\t[GeoDistance] TailHeadCenterDistance={:.6f} "
            "TailHeadCenterCosine={:.6f} num_head_items={} num_tail_items={}".format(
                center_distance["TailHeadCenterDistance"],
                center_distance["TailHeadCenterCosine"],
                center_distance["num_head_items"],
                center_distance["num_tail_items"],
            )
        )

    tnhr = model.compute_tnhr()
    if tnhr:
        print("\t[TNHR/THNS] " + " ".join(
            f"{name}={value:.6f}" if value is not None else f"{name}=N/A"
            for name, value in tnhr.items()
        ))

    # =========================
    # 打印几何正则化诊断（确认各子项真的在贡献 loss）
    # =========================
    if model.tail_geo_reg_enabled and len(model.geo_loss_batches) > 0:
        avg = {k: np.mean([b[k] for b in model.geo_loss_batches]) for k in
               ["n_tail", "consist", "anti", "global_anti", "dispersion"]}
        print(
            "\t[GeoReg] n_tail={:.0f} consist={:.4f} anti={:.4f} "
            "global_anti={:.4f} dispersion={:.4f}".format(
                avg["n_tail"], avg["consist"], avg["anti"],
                avg["global_anti"], avg["dispersion"]
            )
        )

    model.scheduler.step()

    print('start predicting: ', datetime.datetime.now())
    model.eval()
    test_loader = torch.utils.data.DataLoader(test_data, num_workers=4, batch_size=model.batch_size,
                                              shuffle=False, pin_memory=True)
    result = []
    hit, mrr = [], []
    for data in test_loader:
        targets, scores = forward(model, data)
        sub_scores = scores.topk(20)[1]
        sub_scores = trans_to_cpu(sub_scores).detach().numpy()
        targets = targets.numpy()
        for score, target, mask in zip(sub_scores, targets, test_data.mask):
            hit.append(np.isin(target , score))
            if len(np.where(score == target)[0]) == 0:
                mrr.append(0)
            else:
                mrr.append(1 / (np.where(score == target )[0][0] + 1))

    result.append(np.mean(hit) * 100)
    result.append(np.mean(mrr) * 100)

    return result


# =========================
# Long-tail Utility Functions
# =========================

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
                        head_item_fraction=None):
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

        if (item in ranked_head) if ranked_head is not None else (ratio <= head_ratio):
            head_items.add(item)
        elif ratio <= medium_ratio:
            medium_items.add(item)
        else:
            tail_items.add(item)

    # 防止极端情况下 tail 为空
    if len(tail_items) == 0 and len(pairs) > 0:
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

    print("\n================ Long-tail Split (Pretrain) ================")
    print("Total interacted items:", len(freq_counter))
    print("Head items:", len(head_items))
    print("Medium items:", len(medium_items))
    print("Tail items:", len(tail_items))
    print("========================================================\n")

    return longtail_info
