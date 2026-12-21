# import argparse
# import torch
# import numpy as np
# import logging
# # 1. 导入分层抽样模块 (替代 KFold)
# from sklearn.model_selection import KFold, train_test_split
# from src.kgcdr.data_loader_cv import load_kg, load_rating, collaboration_propagation, kg_propagation
# from src.kgcdr.train_cv import train
#
# # --- 配置区 ---
# parser = argparse.ArgumentParser()
# parser.add_argument('--data_dir', type=str, default='./data/data_4')
# parser.add_argument('--n_epoch', type=int, default=200)
# parser.add_argument('--batch_size', type=int, default=32)
# parser.add_argument('--n_layer', type=int, default=2)
# parser.add_argument('--lr', type=float, default=0.004)
# parser.add_argument('--l2_weight', type=float, default=1e-4)
# parser.add_argument('--dim', type=int, default=64)
# parser.add_argument('--drug_triple_set_size', type=int, default=40)
# parser.add_argument('--drug_potential_triple_set_size', type=int, default=128)
# parser.add_argument('--cell_origin_triple_set_size', type=int, default=40)
# parser.add_argument('--cell_triple_set_size', type=int, default=128)
# parser.add_argument('--agg', type=str, default='concat')
# parser.add_argument('--use_cuda', type=bool, default=False)
# parser.add_argument('--random_flag', type=bool, default=False)
#
# args = parser.parse_args()
#
#
# def set_random_seed(np_seed, torch_seed):
#     np.random.seed(np_seed)
#     torch.manual_seed(torch_seed)
#     if torch.cuda.is_available() and args.use_cuda:
#         torch.cuda.manual_seed(torch_seed)
#
#
# if not args.random_flag:
#     set_random_seed(304, 2018)
#
# # 配置日志输出
# logging.basicConfig(format="[%(asctime)s] %(levelname)s: %(message)s", level=logging.INFO)
#
#
# def main():
#     logging.info("================== 准备数据 ===================")
#
#     # 加载数据
#     n_entity, n_relation, kg = load_kg(args)
#     cdr_pairs = load_rating()
#
#     # --- 【核心修改 1】：提取标签 ---
#     # 确保 try 前面没有多余的空格，和上面的 cdr_pairs 保持对齐
#     try:
#         labels = cdr_pairs[:, -1]  # 提取最后一列作为标签
#         logging.info(f"数据加载成功，总样本数: {len(cdr_pairs)}, 正负样本分布: {np.bincount(labels)}")
#     except IndexError:
#         logging.warning("无法提取标签，将使用普通划分（可能导致 AUC 报错）")
#         labels = np.zeros(len(cdr_pairs))
#
#     # --- 【核心修改 2】：初始化分层K折 ---
#     skf = KFold(n_splits=5, shuffle=True, random_state=42)
#     # ... 下面的代码 ...
#
#     # --- 【核心修改 2】：初始化分层K折 ---
#     # 这能保证每一折里的正负样本比例是相同的
#     skf = KFold(n_splits=5, shuffle=True, random_state=42)
#
#     fold = 1
#     metrics = {'auc': 0, 'aupr': 0, 'f1': 0, 'acc': 0}
#
#     for train_val_index, test_index in skf.split(cdr_pairs, labels):
#         logging.info(f"--- 开始第 {fold} 折训练 ---")
#
#         # 1. 划分 训练+验证 和 测试集
#         train_val_data = cdr_pairs[train_val_index]
#         test_data = cdr_pairs[test_index]
#
#         # 提取子集的标签用于下一步分层
#         train_val_labels = labels[train_val_index]
#
#         # 2. 划分 训练 和 验证 (同样使用分层，防止验证集类别单一)
#         # 【注意】这里修正了上一版的写法，直接使用 train_test_split 的分层功能
#         train_data, val_data = train_test_split(
#             train_val_data,
#             test_size=0.2,
#             random_state=42,
#             stratify=train_val_labels  # 强制保持比例
#         )
#
#         # --- 构建图谱特征 ---
#         # 注意：这里传入的是当前 fold 的 train_data，而不是全部的 cdr_pairs
#         drug_init, cell_init, drug_pot, cell_orig = collaboration_propagation(cdr_pairs, train_data)
#
#         drug_triple_sets = kg_propagation(args, kg, drug_init, args.drug_triple_set_size, True)
#         cell_triple_sets = kg_propagation(args, kg, cell_init, args.cell_triple_set_size, False)
#         drug_pot_sets = kg_propagation(args, kg, drug_pot, args.drug_potential_triple_set_size, False)
#         cell_orig_sets = kg_propagation(args, kg, cell_orig, args.cell_origin_triple_set_size, False)
#
#         # --- 训练 ---
#         # 确保 train 函数返回 4 个指标
#         auc, aupr, f1, acc = train(
#             args, train_data, val_data, test_data,
#             n_entity, n_relation,
#             drug_triple_sets, cell_triple_sets, drug_pot_sets, cell_orig_sets, fold
#         )
#
#         print(f'Fold {fold} 结果: AUC={auc:.4f}, AUPR={aupr:.4f}, F1={f1:.4f}, ACC={acc:.4f}')
#
#         metrics['auc'] += auc
#         metrics['aupr'] += aupr
#         metrics['f1'] += f1
#         metrics['acc'] += acc
#         fold += 1
#
#     # --- 输出最终平均结果 ---
#     print('--------------------- 5折交叉验证平均结果 -------------------------')
#     print('Average Test AUC: {:.4f}'.format(metrics['auc'] / 5))
#     print('Average Test AUPR: {:.4f}'.format(metrics['aupr'] / 5))  # 修复了上一版的笔误
#     print('Average Test F1: {:.4f}'.format(metrics['f1'] / 5))
#     print('Average Test ACC: {:.4f}'.format(metrics['acc'] / 5))
#
#
# if __name__ == '__main__':
#     main()

import argparse
import torch
from sklearn.model_selection import KFold, train_test_split
from src.kgcdr.data_loader_cv import *
from src.kgcdr.train_cv import train

parser = argparse.ArgumentParser()
parser.add_argument('--n_epoch', type=int, default=200, help='the number of epochs')
parser.add_argument('--batch_size', type=int, default=32, help='batch size')
parser.add_argument('--n_layer', type=int, default=2, help='depth of layer')
parser.add_argument('--lr', type=float, default=0.004, help='learning rate')
parser.add_argument('--l2_weight', type=float, default=1e-4, help='weight of the l2 regularization term')  # movie-5

parser.add_argument('--dim', type=int, default=64, help='dimension of entity and relation embeddings')
parser.add_argument('--drug_triple_set_size', type=int, default=40, help='the number of triples in triple set of drug')
parser.add_argument('--drug_potential_triple_set_size', type=int, default=128, help='the number of triples in triple set of drug potential set')
parser.add_argument('--cell_origin_triple_set_size', type=int, default=40, help='the number of triples in triple set of cell origin')
parser.add_argument('--cell_triple_set_size', type=int, default=128, help='the number of triples in triple set of cell')

parser.add_argument('--agg', type=str, default='concat', help='the type of aggregator (sum, pool, concat, avg)')

parser.add_argument('--use_cuda', type=bool, default=True, help='whether using gpu or cpu')
parser.add_argument('--show_topk', type=bool, default=False, help='whether showing topk or not')
parser.add_argument('--random_flag', type=bool, default=False, help='whether using random seed or not')

args = parser.parse_args()


def set_random_seed(np_seed, torch_seed):
    np.random.seed(np_seed)
    torch.manual_seed(torch_seed)
    # torch.cuda.manual_seed(torch_seed)
    # torch.cuda.manual_seed_all(torch_seed)

if not args.random_flag:
    set_random_seed(304, 2018)

logging.info("================== preparing data ===================")
n_entity, n_relation, kg = load_kg(args)
cdr_pairs=load_rating()
kf = KFold(n_splits=5, shuffle=True, random_state=42)
fold = 1
sumauc=0;sumaupr=0;sumf1=0;sumacc=0
for train_index, test_index in kf.split(cdr_pairs):
    # 划分训练集和测试集
    train_data, test_data = cdr_pairs[train_index], cdr_pairs[test_index]
    # 进一步划分训练集为训练集、验证集和测试集
    train_data, remaining_data = train_test_split(train_data, test_size=0.2, random_state=42)
    eval_data, test_data = train_test_split(remaining_data, test_size=0.5, random_state=42)
    drug_init_entity_set, cell_init_entity_set, drug_potential_entity_set, cell_origin_entity_set = collaboration_propagation(
        cdr_pairs, train_data)
    logging.info("contructing drugs' kg triple sets ...")
    drug_triple_sets = kg_propagation(args, kg, drug_init_entity_set, args.drug_triple_set_size, True)
    logging.info("contructing cells' kg triple sets ...")
    cell_triple_sets = kg_propagation(args, kg, cell_init_entity_set, args.cell_triple_set_size, False)
    logging.info("constructing drugs' potential kg triple sets ... ")
    drug_potential_triple_sets = kg_propagation(args, kg, drug_potential_entity_set,
                                                args.drug_potential_triple_set_size, False)
    logging.info("constructing cells' origin kg triple sets ... ")
    cell_origin_triple_sets = kg_propagation(args, kg, cell_origin_entity_set, args.cell_origin_triple_set_size, False)


    final_AUC ,final_AUPR ,final_F1 ,final_ACC=train(args,train_data, eval_data, test_data, n_entity, n_relation, drug_triple_sets, cell_triple_sets, drug_potential_triple_sets, cell_origin_triple_sets,fold)
    print('---------------------Fold{:d}-------------------------'.format(fold))
    print('Fold:{:d} Overall best test_auc:{:.4f}, test_aupr:{:.4f}, test_f1:{:.4f}, test_acc:{:.4f}'.
          format(fold, final_AUC, final_AUPR, final_F1, final_ACC))
    fold = fold + 1









