import time
import argparse
import pickle
import random
import os
import sys
import numpy as np
from model import *
from utils import *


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
parser.add_argument('--hiddenSize', type=int, default=100)
parser.add_argument('--epoch', type=int, default=20)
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

# =========================
# Long-tail Geometry Regularization
# 在 pretrain 阶段对长尾物品嵌入做几何正则化
# =========================
parser.add_argument('--tail_geo_reg_enabled', action='store_true',
                    help='enable tail embedding geometry regularization (anti-collapse + cross-context consistency)')

parser.add_argument('--tail_geo_reg_weight', type=float, default=0.01,
                    help='weight of tail geometry regularization loss (master weight)')

parser.add_argument('--tail_anti_collapse_margin', type=float, default=0.20,
                    help='cosine similarity margin for anti-collapse penalty; tail embeddings above this similarity to head center are penalized')

# =========================
# 进阶子项权重（不传时默认跟随 tail_geo_reg_weight）
# =========================
parser.add_argument('--tail_consist_weight', type=float, default=None,
                    help='weight of cross-context consistency loss (default: follow tail_geo_reg_weight)')

parser.add_argument('--tail_consist_margin', type=float, default=0.70,
                    help='consistency hinge threshold: only pull back context embedding when its cosine sim to the global embedding drops below this value; default 0.70 allows reasonable context drift, set 0.99+ for aggressive')

parser.add_argument('--tail_anti_collapse_weight', type=float, default=None,
                    help='weight of context anti-collapse loss (default: follow tail_geo_reg_weight)')

parser.add_argument('--tail_global_anti_collapse_weight', type=float, default=None,
                    help='weight of global embedding-table anti-collapse loss; this is what gets saved into weights (default: 0.5 * tail_geo_reg_weight)')

parser.add_argument('--tail_dispersion_weight', type=float, default=0.0,
                    help='weight of tail dispersion loss: push different tail items apart (default 0 = off)')

parser.add_argument('--tail_dispersion_margin', type=float, default=0.10,
                    help='cosine similarity above which tail-tail pairs are penalized')

parser.add_argument('--tail_dispersion_pairs', type=int, default=512,
                    help='number of random tail-tail pairs sampled per batch for dispersion')

# =========================
# 量级缩放：geo_loss 原始值 ~0.01，乘以此因子后 ~1.0
# 使 tail_geo_reg_weight 的语义变为"相对 CE loss 的贡献比例"
# =========================
parser.add_argument('--tail_geo_loss_scale', type=float, default=100.0,
                    help='scale factor for geo_loss magnitude; geo_loss raw ~0.01, scaled to ~1.0 so that tail_geo_reg_weight=0.01 means ~1% contribution relative to CE loss (default 100.0)')

# =========================
# PCGrad: Gradient Surgery
# 在多任务 loss 场景下缓解梯度冲突（主推荐 loss + 几何正则化 loss）
# =========================
parser.add_argument('--pcgrad_enabled', action='store_true',
                    help='enable PCGrad gradient surgery for multi-task loss')
parser.add_argument('--pcgrad_reduction', type=str, default='mean', choices=['mean', 'sum'],
                    help='reduction method for merging PCGrad-processed gradients (mean or sum)')

allowed_options = {'--dataset', '--tail_geo_reg_weight', '--help', '-h'}
for token in sys.argv[1:]:
    if token.startswith('-') and token.split('=', 1)[0] not in allowed_options:
        parser.error(f'Unsupported option in published preset: {token}')
opt = parser.parse_args()
# Reproducibility preset: only --dataset and --tail_geo_reg_weight vary.
for key, value in {
    'epoch': 20, 'patience': 100, 'tail_geo_reg_enabled': True,
    'tail_anti_collapse_margin': 0.0, 'tail_consist_weight': 0.005,
    'tail_consist_margin': 0.90, 'tail_anti_collapse_weight': 0.005,
    'tail_global_anti_collapse_weight': 0.003,
    'tail_dispersion_weight': 0.002, 'tail_dispersion_margin': 0.10,
    'tail_geo_loss_scale': 10.0, 'pcgrad_enabled': True,
}.items():
    setattr(opt, key, value)


def main():
    init_seed(opt.seed)

    if opt.dataset == 'diginetica':
        num_node = 43098
        opt.n_iter = 2
        opt.dropout_gcn = 0.2
        opt.dropout_local = 0.0
    elif opt.dataset == 'Nowplaying':
        num_node = 60417
        opt.n_iter = 1
        opt.dropout_gcn = 0.0
        opt.dropout_local = 0.0
    elif opt.dataset == 'Tmall':
        num_node = 40728
        opt.n_iter = 1
        opt.dropout_gcn = 0.6
        opt.dropout_local = 0.5
    elif opt.dataset == 'retailrocket':
        num_node = 36969
        opt.n_iter = 1
        opt.dropout_global = 0.5
        opt.dropout_gcn = 0.8
        opt.dropout_local = 0.0
    elif opt.dataset == 'lastfm':
        num_node = 38616
        opt.n_iter = 1
        opt.dropout_global = 0.1
        opt.dropout_gcn = 0
        opt.dropout_local = 0
    elif opt.dataset == 'yoochoose64':
        num_node = 37484
        opt.n_iter =1
        opt.dropout_gcn = 0.2
        opt.dropout_local = 0.0    
    else:
        num_node = 310

    # Shared model hyperparameters across datasets.
    opt.n_iter = 1
    opt.dropout_gcn = 0.8
    opt.dropout_local = 0.0
    opt.dropout_global = 0.5

    raw_train_data = pickle.load(open('datasets/' + opt.dataset + '/train.txt', 'rb'))
    if opt.validation:
        raw_train_data, valid_data = split_validation(raw_train_data, opt.valid_portion)
        raw_test_data = valid_data
    else:
        raw_test_data = pickle.load(open('datasets/' + opt.dataset + '/test.txt', 'rb'))

    # =========================
    # 构建长尾物品信息（用于几何正则化）
    # =========================
    longtail_info = build_longtail_info(
        raw_train_data,
        num_node=num_node,
        head_item_fraction=opt.head_item_fraction,
        medium_ratio=0.95
    )

    adj = pickle.load(open('datasets/' + opt.dataset + '/adj_' + str(opt.n_sample_all) + '.pkl', 'rb'))
    num = pickle.load(open('datasets/' + opt.dataset + '/num_' + str(opt.n_sample_all) + '.pkl', 'rb'))
    train_data = Data(raw_train_data)
    test_data = Data(raw_test_data)

    adj, num = handle_adj(adj, num_node, opt.n_sample_all, num)
    model = trans_to_cuda(CombineGraph(opt, num_node, adj, num))

    # =========================
    # 将长尾物品信息设置到模型中
    # =========================
    model.set_longtail_info(longtail_info)

    print(opt)
    start = time.time()
    best_result = [0, 0]
    best_epoch = [0, 0]
    bad_counter = 0

    for epoch in range(opt.epoch):
        print('-------------------------------------------------------')
        print('epoch: ', epoch)
        hit, mrr = train_test(model, train_data, test_data)
        path = os.path.join('weights', opt.dataset, f'gnn_weights{epoch}.pth')
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(model.state_dict(), path)
        print(f"GNN has been saved to '{path}'")
        flag = 0
        if hit >= best_result[0]:
            best_result[0] = hit
            best_epoch[0] = epoch
            flag = 1
        if mrr >= best_result[1]:
            best_result[1] = mrr
            best_epoch[1] = epoch
            flag = 1
        print('Current Result:')
        print('\tRecall@20:\t%.4f\tMMR@20:\t%.4f' % (hit, mrr))
        print('Best Result:')
        print('\tRecall@20:\t%.4f\tMMR@20:\t%.4f\tEpoch:\t%d,\t%d' % (
            best_result[0], best_result[1], best_epoch[0], best_epoch[1]))
        bad_counter += 1 - flag
        if bad_counter >= opt.patience:
            break
    print('-------------------------------------------------------')
    end = time.time()
    print("Run time: %f s" % (end - start))


if __name__ == '__main__':
    main()




