import time
import argparse
import pickle
import random
import os
import sys
from model import *
from utils import *
import matplotlib.pyplot as plt
from tqdm import tqdm

def init_seed(seed=None):
    if seed is None:
        seed = int(time.time() * 1000 // 1000)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


parser = argparse.ArgumentParser()
parser.add_argument('--dataset', default='diginetica', help='diginetica/Nowplaying/Tmall')
parser.add_argument('--head_item_fraction', type=float, default=None,
                    help='fraction of observed items ranked by training frequency treated as head (e.g. 0.05 or 0.10)')
parser.add_argument('--tail_interaction_fraction', type=float, default=None,
                    help='binary split by cumulative training interactions; 0.05 puts the final approximately 5%% of interactions in tail')
parser.add_argument('--hiddenSize', type=int, default=100)
parser.add_argument('--epoch', type=int, default=12)
parser.add_argument('--activate', type=str, default='relu')
parser.add_argument('--n_sample_all', type=int, default=12)
parser.add_argument('--n_sample', type=int, default=12)
parser.add_argument('--batch_size', type=int, default=100)
parser.add_argument('--lr', type=float, default=0.001, help='learning rate.')
parser.add_argument('--lr_dc', type=float, default=0.1, help='learning rate decay.')
parser.add_argument('--lr_dc_step', type=int, default=3, help='the number of steps after which the learning rate decay.')
parser.add_argument('--l2', type=float, default=1e-5, help='l2 penalty ')
parser.add_argument('--n_iter', type=int, default=1)                                    # [1, 2]
parser.add_argument('--dropout_gcn', type=float, default=0, help='Dropout rate.')       # [0, 0.2, 0.4, 0.6, 0.8]
parser.add_argument('--dropout_local', type=float, default=0, help='Dropout rate.')     # [0, 0.5]
parser.add_argument('--dropout_global', type=float, default=0.5, help='Dropout rate.')
parser.add_argument('--validation', action='store_true', help='validation')
parser.add_argument('--valid_portion', type=float, default=0.1, help='split the portion')
parser.add_argument('--alpha', type=float, default=0.2, help='Alpha for the leaky_relu.')
parser.add_argument('--patience', type=int, default=3)
parser.add_argument('--seed', type=int, default=2020,
                    help='random seed for reproducible runs')
parser.add_argument('--num_latent',type=int, default=10)
# =========================
# TDIE: Tail-aware Denoised Intent Enhancement
# =========================
parser.add_argument('--use_tdie', action='store_true',
                    help='Tail-aware Denoised Intent Enhancement（三阶段元件的总开关；消融：传 --use_tdie 开，不传关）')

# =========================
# Stage 1: 表示层 - 长尾嵌入几何正则化
# =========================
parser.add_argument('--tail_geo_reg_enabled', action='store_true',
                    help='enable tail embedding geometry regularization (anti-collapse)')

parser.add_argument('--tail_geo_reg_weight', type=float, default=0.01,
                    help='weight of tail geometry regularization loss')

parser.add_argument('--tail_anti_collapse_margin', type=float, default=0.20,
                    help='cosine similarity margin for anti-collapse penalty')

# =========================
# Stage 2: 训练层 - 梯度重标定
# =========================
parser.add_argument('--grad_recalib_enabled', action='store_true',
                    help='梯度重标定：对长尾正样本按头部干扰率动态放大 CE 梯度（消融：传开不传关）')

parser.add_argument('--grad_recalib_alpha', type=float, default=0.30,
                    help='strength of gradient recalibration scale')

parser.add_argument('--grad_recalib_temp', type=float, default=2.0,
                    help='temperature for computing head interference ratio')

parser.add_argument('--grad_recalib_topk', type=int, default=50,
                    help='top-k head items considered in interference computation')

# =========================
# Stage 3: 预测层 - 置信度校准评分
# =========================
parser.add_argument('--conf_calib_enabled', action='store_true',
                    help='置信度校准评分：物品级温度系数 τ_i 的 EMA 学习（消融：传开不传关）')

parser.add_argument('--conf_calib_momentum', type=float, default=0.90,
                    help='EMA momentum for item temperature update')

parser.add_argument('--conf_calib_min_tau', type=float, default=0.50,
                    help='minimum item temperature τ_i')

parser.add_argument('--conf_calib_max_tau', type=float, default=2.00,
                    help='maximum item temperature τ_i')

parser.add_argument('--use_context_attn', action='store_true',
                    help='use query-aware attention and gate for context sessions')

parser.add_argument('--warmup_epochs', type=int, default=2,
                    help='epochs before auxiliary TDIE losses are enabled')

parser.add_argument('--tail_weight_max', type=float, default=1.30,
                    help='max weight for long-tail target CE loss')

parser.add_argument('--tail_weight_min', type=float, default=0.90,
                    help='min weight for target CE loss')

parser.add_argument('--tail_weight_beta', type=float, default=5.0,
                    help='beta for inverse log frequency weight')

parser.add_argument('--intent_aug_weight', type=float, default=0.05,
                    help='weight of denoised intent augmented CE loss')

parser.add_argument('--intent_aug_gamma', type=float, default=0.15,
                    help='blend ratio for denoised session representation')

parser.add_argument('--intent_keep_ratio', type=float, default=0.50,
                    help='ratio of suffix items used as core intent anchor')

parser.add_argument('--cons_loss_weight', type=float, default=0.01,
                    help='weight of consistency loss between original and denoised views')

parser.add_argument('--hard_neg_weight', type=float, default=0.01,
                    help='weight of mixed hard negative BPR loss')

parser.add_argument('--hard_neg_k', type=int, default=20,
                    help='number of final hard negatives used in pairwise loss')

parser.add_argument('--hard_neg_pool', type=int, default=50,
                    help='candidate pool size for each type of hard negative')

# =========================
# Tail Coverage Rerank
# 长尾覆盖率增强：TopN保护 + 长尾名额 + 热门惩罚
# =========================
parser.add_argument('--use_tail_coverage_rerank', action='store_true',
                    help='双池重排：TopN保护 + 长尾名额 + 热门惩罚（消融：传开不传关）')

parser.add_argument('--tail_cov_pool', type=int, default=300,
                    help='candidate pool size for tail coverage reranking')

parser.add_argument('--tail_cov_protect_topn', type=int, default=5,
                    help='protect top-N baseline ranking during reranking')

parser.add_argument('--tail_cov_quota20', type=int, default=5,
                    help='try to keep at least this many tail items in Top-20')

parser.add_argument('--tail_cov_lambda', type=float, default=0.10,
                    help='inverse-frequency tail bonus strength')

parser.add_argument('--pop_penalty_lambda', type=float, default=0.04,
                    help='popularity penalty strength for head/popular items')

parser.add_argument('--tail_cov_max_ratio20', type=float, default=1.0,
                    help='max allowed tail item ratio in Top-20 during reranking')

# =========================
# Popularity Debias Score
# 直接对最终推荐分数做热门惩罚：
# score' = score - lambda * normalized_log_popularity
# =========================
parser.add_argument('--use_pop_debias_score', action='store_true',
                    help='use popularity debias score correction')

parser.add_argument('--pop_debias_lambda', type=float, default=0.03,
                    help='strength of popularity debias score penalty')

parser.add_argument('--pop_debias_mode', type=str, default='eval',
                    choices=['train', 'eval', 'train_eval'],
                    help='where to apply popularity debias score')

# =========================
# CGPD: Confidence-Gated Popularity Debiasing
# 置信度门控式流行度去偏：
# 保留原始 popularity debias 主体，只把固定 lambda 改为由模型当前预测置信度控制的自适应 lambda。
# 模型越自信，越少扰动；模型越不自信，越允许 popularity debias 介入。
# =========================
parser.add_argument('--use_cgpd', action='store_true',
                    help='use Confidence-Gated Popularity Debiasing')

parser.add_argument('--cgpd_alpha', type=float, default=0.20,
                    help='strength of confidence gate; keep small to protect main metrics')

parser.add_argument('--cgpd_tau', type=float, default=0.20,
                    help='temperature for converting score gap into uncertainty')

parser.add_argument('--cgpd_topk', type=int, default=20,
                    help='top-k scores used to estimate prediction confidence')

parser.add_argument('--cgpd_min_gate', type=float, default=0.95,
                    help='minimum multiplier for pop_debias_lambda')

parser.add_argument('--cgpd_max_gate', type=float, default=1.05,
                    help='maximum multiplier for pop_debias_lambda')

parser.add_argument('--cgpd_protect_topn', type=int, default=0,
                    help='optional: protect original top-N scores after CGPD; default 0 keeps original framework closest')

# =========================
# Tail Candidate Injection + Dual-Pool Rerank
# 长尾候选补召回：base_pool + tail_only_pool 双候选池
# =========================
parser.add_argument('--use_tail_candidate_injection', action='store_true',
                    help='长尾候选注入：从 tail-only 池补召回被热门压下去的候选（消融：传开不传关）')

parser.add_argument('--tail_inject_pool', type=int, default=300,
                    help='number of extra tail-only candidates injected into rerank pool')

parser.add_argument('--tail_inject_lambda', type=float, default=0.02,
                    help='tail bonus strength used when selecting injected tail candidates')

parser.add_argument('--tail_inject_pop_penalty_lambda', type=float, default=0.00,
                    help='optional popularity penalty used when selecting injected tail candidates')

parser.add_argument('--tail_inject_quota', type=int, default=1,
                    help='V1: 注入候选强制进入 Top-K 的专属名额（优先于 base_pool 自己的 tail，计入总 tail 预算）')

parser.add_argument('--tail_inject_score_gate', type=float, default=1.0,
                    help='V2: 注入分数闸门。仅当注入候选 adjusted score >= gate * 自然Top-K边界分数时才允许被强制进Top-K。'
                         'gate=1.0: 结构性不降基础指标；gate<1.0: 以基础指标换长尾（如0.6/0.5）；gate<=0: 关闭闸门=旧行为')


allowed_options = {'--dataset', '--grad_recalib_alpha', '--tail_cov_protect_topn', '--help', '-h'}
for token in sys.argv[1:]:
    if token.startswith('-') and token.split('=', 1)[0] not in allowed_options:
        parser.error(f'Unsupported option in published preset: {token}')
opt = parser.parse_args()
# Published COLR preset: only --dataset, --grad_recalib_alpha and
# --tail_cov_protect_topn vary on the command line.
for key, value in {
    'patience': 100, 'use_tdie': True, 'use_context_attn': True,
    'warmup_epochs': 0, 'tail_weight_max': 18.0,
    'tail_weight_min': 0.10, 'intent_aug_weight': 0.05,
    'intent_aug_gamma': 0.15, 'cons_loss_weight': 0.01,
    'hard_neg_weight': 0.003, 'hard_neg_k': 20, 'hard_neg_pool': 50,
    'use_tail_coverage_rerank': True, 'tail_cov_pool': 1200,
    'tail_cov_quota20': 3, 'tail_cov_lambda': 0.035,
    'pop_penalty_lambda': 0.014, 'tail_cov_max_ratio20': 0.42,
    'use_pop_debias_score': True, 'pop_debias_lambda': 5.35,
    'pop_debias_mode': 'eval', 'use_cgpd': True, 'cgpd_alpha': 0.20,
    'cgpd_tau': 0.20, 'cgpd_topk': 20, 'cgpd_min_gate': 0.93,
    'cgpd_max_gate': 1.12, 'cgpd_protect_topn': 0,
    'grad_recalib_enabled': True, 'grad_recalib_temp': 2.5,
    'grad_recalib_topk': 5, 'conf_calib_enabled': True,
    'conf_calib_momentum': 0.85, 'conf_calib_min_tau': 0.50,
    'conf_calib_max_tau': 1.60, 'use_tail_candidate_injection': True,
    'tail_inject_pool': 600, 'tail_inject_lambda': 0.02,
    'tail_inject_pop_penalty_lambda': 0.0, 'tail_inject_quota': 3,
    'tail_inject_score_gate': 0.8,
}.items():
    setattr(opt, key, value)


def main():
    init_seed(opt.seed)

    #根据数据集自动配函数
    if opt.dataset == 'diginetica':
        num_node = 43098
        #num_node = 5590
        opt.n_iter = 2
        opt.dropout_gcn = 0.2
        opt.dropout_local = 0.0
    elif opt.dataset == 'Nowplaying':
        num_node = 60417
        #num_node = 6384
        opt.n_iter = 1
        opt.dropout_gcn = 0.0
        opt.dropout_local = 0.0
    elif opt.dataset == 'Tmall':
        num_node = 40728
        opt.n_iter = 1
        opt.dropout_gcn = 0.6
        opt.dropout_local = 0.5
    elif opt.dataset == 'lastfm':
        num_node = 38616
        opt.n_iter = 1
        opt.dropout_global = 0.1
        opt.dropout_gcn = 0
        opt.dropout_local = 0
    elif opt.dataset == 'retailrocket':
        num_node = 36969
        opt.n_iter = 1
        opt.dropout_global = 0.5
        opt.dropout_gcn = 0.8
        opt.dropout_local = 0.0
    elif opt.dataset == 'yoochoose64':
        num_node = 37484
        opt.n_iter =1
        opt.dropout_gcn = 0.2
        opt.dropout_local = 0.0   
    else:
        num_node = 310
    
    #加载数据+构建图
    # Shared model hyperparameters across the three reported datasets.
    opt.n_iter = 1
    opt.dropout_gcn = 0.8
    opt.dropout_local = 0.0
    opt.dropout_global = 0.5

    raw_train_data = pickle.load(open('pretrain/datasets/' + opt.dataset + '/train.txt', 'rb'))

    if opt.validation:
        raw_train_data, raw_valid_data = split_validation(raw_train_data, opt.valid_portion)
        raw_test_data = raw_valid_data
    else:
        raw_test_data = pickle.load(open('pretrain/datasets/' + opt.dataset + '/test.txt', 'rb'))

    # 基于原始训练集统计 item 频率，划分 head / medium / tail
    longtail_info = build_longtail_info(
        raw_train_data,
        num_node=num_node,
        head_item_fraction=opt.head_item_fraction,
        tail_interaction_fraction=opt.tail_interaction_fraction,
        medium_ratio=0.95
    )
    adj = pickle.load(open('pretrain/datasets/' + opt.dataset + '/adj_' + str(opt.n_sample_all) + '.pkl', 'rb')) #图邻接矩阵
    num = pickle.load(open('pretrain/datasets/' + opt.dataset + '/num_' + str(opt.n_sample_all) + '.pkl', 'rb')) #共现次数
        
    train_data = Data(raw_train_data)
    test_data = Data(raw_test_data)

    adj, num = handle_adj(adj, num_node, opt.n_sample_all, num)
    
    #创建模型：创建GNN特征提取器
    gnn = trans_to_cuda(CombineGraph(opt, num_node, adj, num)) 
    #创建NP-MiSR完整模型 并全部送到GPU中
    gnn_weights_path = os.path.join('pretrain', 'weights', opt.dataset, 'gnn_weights11.pth')
    model = trans_to_cuda(NP_MISR(opt, num_node, gnn, gnn_weights_path=gnn_weights_path))
    

    # 定义不同的 k 值
    k_values = [3, 5, 10, 20]
    
    print(opt)
    start = time.time()
    best_result = {k: [0, 0, 0] for k in k_values}
    best_epoch = {k: [0, 0, 0] for k in k_values}
    bad_counter = 0
    
    # 训练过程：记录最好指标 + 实时进度条
    epoch_bar = tqdm(range(opt.epoch), desc="Total Epoch Progress", dynamic_ncols=True)

    for epoch in epoch_bar:
        print('\n-------------------------------------------------------')
        print('epoch: ', epoch)

        epoch_start = time.time()

        results = train_test(
            model,
            train_data,
            test_data,
            longtail_info=longtail_info,
            epoch=epoch,
            total_epoch=opt.epoch
        )

        extra_results = getattr(model, "last_extra_results", None)

        path = os.path.join('checkpoints', opt.dataset, f'np_weights{epoch}.pth')
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(model.state_dict(), path)
        print(f"NP has been saved to '{path}'")

        epoch_improved = 0

        for i, k in enumerate(k_values):
            hit = results[k][0]
            mrr = results[k][1]
            cov_count = results[k][2]
            cov = cov_count * 100 / (num_node - 1)

            if hit >= best_result[k][0]:
                best_result[k][0] = hit
                best_epoch[k][0] = epoch
                epoch_improved = 1

            if mrr >= best_result[k][1]:
                best_result[k][1] = mrr
                best_epoch[k][1] = epoch
                epoch_improved = 1

            if cov >= best_result[k][2]:
                best_result[k][2] = cov
                best_epoch[k][2] = epoch
                epoch_improved = 1

            print(f'Current Result (k={k}):')
            print(f'\tRecall@{k}:\t{hit:.4f}\tMRR@{k}:\t{mrr:.4f}\tCov@{k}:\t{cov:.4f}')

            if extra_results is not None:
                print(
                    f"\tTailRecall@{k}:\t{extra_results[k]['tail_recall']:.4f}"
                    f"\tTailMRR@{k}:\t{extra_results[k]['tail_mrr']:.4f}"
                    f"\tTailCov@{k}:\t{extra_results[k]['tail_coverage']:.4f}"
                    f"\tTailRatio@{k}:\t{extra_results[k]['tail_item_ratio']:.4f}"
                    f"\tAvgPop@{k}:\t{extra_results[k]['avg_popularity']:.4f}"
                )

                if k == 20 and "rank_distribution@20" in extra_results:
                    rank_dist = extra_results["rank_distribution@20"]
                    print("\tRank Distribution @20:")
                    print("\t\tAll target sessions:  " + format_rank_distribution(rank_dist["all"]))
                    print("\t\tTail target sessions: " + format_rank_distribution(rank_dist["tail"]))

                    ratio = extra_results.get("mrr_recall_ratio@20")
                    tail_ratio = extra_results.get("tail_mrr_recall_ratio@20")
                    ratio_text = "N/A" if ratio is None else f"{ratio:.6f}"
                    tail_ratio_text = "N/A" if tail_ratio is None else f"{tail_ratio:.6f}"
                    print(f"\tMRR@20 / Recall@20:\t{ratio_text}")
                    print(f"\tTailMRR@20 / TailRecall@20:\t{tail_ratio_text}")

            print(f'Best Result (k={k}):')
            print(
                f'\tRecall@{k}:\t{best_result[k][0]:.4f}'
                f'\tMRR@{k}:\t{best_result[k][1]:.4f}'
                f'\tCov@{k}:\t{best_result[k][2]:.4f}'
                f'\t\tEpoch:\t{best_epoch[k][0]},\t{best_epoch[k][1]},\t{best_epoch[k][2]}'
            )

        epoch_time = time.time() - epoch_start

        # 外层 epoch 进度条显示 @20 核心指标
        postfix_info = {
            "epoch": epoch,
            "R@20": f"{results[20][0]:.2f}",
            "MRR@20": f"{results[20][1]:.2f}",
            "Cov@20": f"{results[20][2] * 100 / (num_node - 1):.2f}",
            "time": f"{epoch_time:.1f}s"
        }

        if extra_results is not None:
            postfix_info.update({
                "TailR@20": f"{extra_results[20]['tail_recall']:.2f}",
                "TailMRR@20": f"{extra_results[20]['tail_mrr']:.2f}",
                "TailCov@20": f"{extra_results[20]['tail_coverage']:.2f}",
                "TailRatio@20": f"{extra_results[20]['tail_item_ratio']:.2f}",
                "AvgPop@20": f"{extra_results[20]['avg_popularity']:.2f}"
            })

            ratio = extra_results.get("mrr_recall_ratio@20")
            tail_ratio = extra_results.get("tail_mrr_recall_ratio@20")
            if ratio is not None:
                postfix_info["MRR/R@20"] = f"{ratio:.3f}"
            if tail_ratio is not None:
                postfix_info["TailMRR/TailR@20"] = f"{tail_ratio:.3f}"

        epoch_bar.set_postfix(postfix_info)

        bad_counter += 1 - epoch_improved

        if bad_counter >= opt.patience:
            print(f"Early stop triggered. bad_counter = {bad_counter}")
            break
    
    print('-------------------------------------------------------')
    end = time.time()
    print("Run time: %f s" % (end - start))

if __name__ == '__main__':
    main()




