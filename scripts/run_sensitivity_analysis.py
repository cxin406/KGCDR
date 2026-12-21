import argparse
import torch
import numpy as np
import logging
from sklearn.model_selection import StratifiedKFold, train_test_split
import matplotlib.pyplot as plt

# 【关键修改】确保从 src 目录下正确导入模块
from src.kgcdr.data_loader_cv import load_kg, load_rating, collaboration_propagation, kg_propagation
from src.kgcdr.train_cv import train

# 设置日志和基本配置
logging.basicConfig(level=logging.INFO)

# --- 【新增】配置中文字体 (防止画图时出现方块乱码) ---
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def parse_args():
    parser = argparse.ArgumentParser()
    # ... (保留你原有的所有参数定义) ...
    parser.add_argument('--n_epoch', type=int, default=200)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--n_layer', type=int, default=2)  # 这个参数会被循环覆盖
    parser.add_argument('--lr', type=float, default=0.004)
    parser.add_argument('--l2_weight', type=float, default=1e-4)
    parser.add_argument('--dim', type=int, default=64)
    parser.add_argument('--drug_triple_set_size', type=int, default=40)
    parser.add_argument('--drug_potential_triple_set_size', type=int, default=128)
    parser.add_argument('--cell_origin_triple_set_size', type=int, default=40)
    parser.add_argument('--cell_triple_set_size', type=int, default=128)
    parser.add_argument('--agg', type=str, default='concat')
    parser.add_argument('--use_cuda', type=bool, default=False)
    parser.add_argument('--random_flag', type=bool, default=False)
    return parser.parse_args()


def run_experiment(args):
    """
    运行单次参数配置下的完整交叉验证实验
    返回: (平均AUC, 平均AUPR)
    """
    print(f"{'=' * 10} 正在测试参数: n_layer={args.n_layer} {'=' * 10}")

    # 1. 全局数据加载 (只需加载一次)
    n_entity, n_relation, kg = load_kg(args)
    cdr_pairs = load_rating()

    # --- 【修复】提取标签 y ---
    # 假设 cdr_pairs 的最后一列是标签 (0 或 1)
    # 如果你的标签在第3列，请改为 cdr_pairs[:, 2]
    y = cdr_pairs[:, -1]

    # 2. 初始化交叉验证
    kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    fold_scores_auc = []
    fold_scores_aupr = []
    fold_idx = 1

    # --- 【修复】在 split 时传入标签 y ---
    for train_index, test_index in kf.split(cdr_pairs, y):
        # --- 数据划分逻辑 (完全复刻 main_cv.py) ---
        train_data_all = cdr_pairs[train_index]
        test_data = cdr_pairs[test_index]

        # --- 【修复】验证集划分也要加上 stratify ---
        # 提取训练集的标签
        y_train_all = train_data_all[:, -1]

        train_data, remaining_data = train_test_split(
            train_data_all,
            test_size=0.2,
            random_state=42,
            stratify=y_train_all  # 强制保持比例
        )
        eval_data, _ = train_test_split(remaining_data, test_size=0.5, random_state=42)

        # --- 构建当前 Fold 的知识图谱三元组集合 ---
        drug_init, cell_init, drug_pot, cell_orig = collaboration_propagation(cdr_pairs, train_data)

        drug_triple_sets = kg_propagation(args, kg, drug_init, args.drug_triple_set_size, True)
        cell_triple_sets = kg_propagation(args, kg, cell_init, args.cell_triple_set_size, False)
        drug_pot_sets = kg_propagation(args, kg, drug_pot, args.drug_potential_triple_set_size, False)
        cell_orig_sets = kg_propagation(args, kg, cell_orig, args.cell_origin_triple_set_size, False)

        # --- 调用训练函数 ---
        # 【核心修复】: train 函数内部可能返回 4 个值，但我们只关心前两个 (AUC, AUPR)
        result = train(
            args,
            train_data,
            eval_data,
            test_data,
            n_entity,
            n_relation,
            drug_triple_sets,
            cell_triple_sets,
            drug_pot_sets,
            cell_orig_sets,
            fold_idx
        )

        # 强制只取前两个返回值 (AUC 和 AUPR)
        auc, aupr = result[0], result[1]

        fold_scores_auc.append(auc)
        fold_scores_aupr.append(aupr)
        print(f"  Fold {fold_idx} 完成 | AUC: {auc:.4f} | AUPR: {aupr:.4f}")
        fold_idx += 1

    # 3. 计算平均值
    mean_auc = np.mean(fold_scores_auc)
    mean_aupr = np.mean(fold_scores_aupr)
    print(f"  >> 当前参数平均结果 | AUC: {mean_auc:.4f} | AUPR: {mean_aupr:.4f}\n")

    return mean_auc, mean_aupr


def main():
    args = parse_args()

    # === 敏感性分析配置区 ===
    param_name = 'n_layer'
    param_values = [1, 2, 3]  # 你可以根据需要增减

    results_auc = []
    results_aupr = []

    print("=" * 60)
    print(f" 开始参数敏感性分析: {param_name}")
    print("=" * 60)

    for val in param_values:
        # 动态修改 args 中的参数
        setattr(args, param_name, val)

        # 运行实验并获取结果
        avg_auc, avg_aupr = run_experiment(args)

        results_auc.append(avg_auc)
        results_aupr.append(avg_aupr)

    # === 绘图部分 ===
    print(f" 正在生成 {param_name} 敏感性分析图...")
    plt.figure(figsize=(8, 6))
    plt.plot(param_values, results_auc, marker='o', color='#D2691E', label='AUC', linewidth=2.5)
    plt.plot(param_values, results_aupr, marker='s', color='#4682B4', label='AUPR', linewidth=2.5)
    plt.title(f'KGCDR 模型参数敏感性分析: {param_name}', fontsize=16)
    plt.xlabel(param_name, fontsize=12)
    plt.ylabel('Score', fontsize=12)
    plt.legend(fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.7)

    # 保存高清图片
    plt.savefig(f'sensitivity_{param_name}.png', dpi=300, bbox_inches='tight')
    plt.show()

    print(" 任务完成！图片已保存。")


if __name__ == '__main__':
    main()
