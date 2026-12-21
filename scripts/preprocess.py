# import argparse
# import numpy as np
# import logging
#
# logging.basicConfig(format="[%(asctime)s] %(levelname)s: %(message)s", level=logging.INFO)
#
# # 数据集配置：适配dc-data的文件路径和分隔符
# RATING_FILE_NAME = dict({
#     'music': 'drug_artists.dat',
#     'book': 'BX-Book-Ratings.csv',
#     'movie': 'ratings.dat',
#     'dc-data': 'data_4.txt'  # 你的评分数据文件
# })
# SEP = dict({
#     'music': '\t',
#     'book': ';',
#     'movie': '::',
#     'dc-data': '\t'  # 数据用制表符分隔
# })
# THRESHOLD = dict({
#     'music': 0,
#     'book': 0,
#     'movie': 4,
#     'dc-data': 0  # 所有评分都是1，阈值设为0
# })
#
#
# def read_cell_index_to_entity_id_file(dataset):
#     """读取细胞索引到实体ID的映射，若不存在则自动生成"""
#     logging.warning("cell_index2entity_id.txt not found, auto-generating cell indices...")
#     return dict(), dict()
#
#
# def convert_rating(dataset, cell_index_old2new, entity_id2index):
#     """转换评分文件为模型输入格式，自动处理细胞索引"""
#     # 评分文件路径（适配data4子目录）
#     file = f'data/{dataset}/data4/{RATING_FILE_NAME[dataset]}'
#     logging.info(f"reading rating file: {file}")
#
#     # 自动生成细胞索引映射（原始索引->新索引）
#     auto_cell_old2new = dict()
#     auto_cell_index = 0
#     cell_set = set()  # 存储所有细胞新索引
#
#     # 存储药物-细胞的正负交互
#     drug_pos_ratings = dict()  # drug_old -> {cell_new1, cell_new2, ...}
#     drug_neg_ratings = dict()
#
#     # 读取评分数据（无表头，直接从第1行开始）
#     with open(file, 'r', encoding='utf-8') as f:
#         for line in f.readlines():
#             line = line.strip()
#             if not line:
#                 continue
#             array = line.split(SEP[dataset])
#             if len(array) != 3:
#                 logging.warning(f"invalid line: {line}, skip")
#                 continue
#
#             drug_index_old, cell_index_old, rating_str = array
#             try:
#                 rating = float(rating_str)
#             except ValueError:
#                 logging.warning(f"invalid rating: {rating_str}, skip line {line}")
#                 continue
#
#             # 自动分配细胞新索引
#             if cell_index_old not in auto_cell_old2new:
#                 auto_cell_old2new[cell_index_old] = auto_cell_index
#                 auto_cell_index += 1
#             cell_index_new = auto_cell_old2new[cell_index_old]
#             cell_set.add(cell_index_new)
#
#             # 根据阈值划分正负样本
#             if rating >= THRESHOLD[dataset]:
#                 if drug_index_old not in drug_pos_ratings:
#                     drug_pos_ratings[drug_index_old] = set()
#                 drug_pos_ratings[drug_index_old].add(cell_index_new)
#             else:
#                 if drug_index_old not in drug_neg_ratings:
#                     drug_neg_ratings[drug_index_old] = set()
#                 drug_neg_ratings[drug_index_old].add(cell_index_new)
#
#     # 将自动生成的细胞索引添加到实体映射中（细胞作为KG实体）
#     for cell_old, idx in auto_cell_old2new.items():
#         entity_id2index[f"cell_{cell_old}"] = idx  # 实体ID格式：cell_原始索引
#
#     # 写入处理后的评分文件
#     write_file = f'data/{dataset}/ratings_final.txt'
#     logging.info(f"converting rating file to: {write_file}")
#
#     drug_cnt = 0
#     drug_old2new = dict()  # 药物原始索引->新索引
#     writer_idx = 0
#
#     with open(write_file, 'w', encoding='utf-8') as writer:
#         # 处理正样本并生成负样本
#         for drug_old, pos_cells in drug_pos_ratings.items():
#             # 分配药物新索引
#             if drug_old not in drug_old2new:
#                 drug_old2new[drug_old] = drug_cnt
#                 drug_cnt += 1
#             drug_new = drug_old2new[drug_old]
#
#             # 写入正样本
#             for cell in pos_cells:
#                 writer.write(f"{drug_new}\t{cell}\t1\n")
#                 writer_idx += 1
#
#             # 生成负样本（从未交互的细胞中随机选择，数量与正样本相同）
#             all_cells = cell_set
#             interacted_cells = pos_cells.union(drug_neg_ratings.get(drug_old, set()))
#             unwatched_cells = all_cells - interacted_cells
#
#             if not unwatched_cells:
#                 logging.warning(f"no unwatched cells for drug {drug_old}, skip negative sampling")
#                 continue
#
#             # 负样本数量不超过可用未交互细胞数
#             neg_size = min(len(pos_cells), len(unwatched_cells))
#             neg_cells = np.random.choice(list(unwatched_cells), size=neg_size, replace=False)
#
#             for cell in neg_cells:
#                 writer.write(f"{drug_new}\t{cell}\t0\n")
#                 writer_idx += 1
#
#     logging.info(f"number of drugs: {drug_cnt}")
#     logging.info(f"number of cells: {len(cell_set)}")
#     logging.info(f"number of interactions: {writer_idx}")
#
#
# def convert_kg(dataset, entity_id2index):
#     """转换知识图谱文件，处理sub-未知dc.txt中的三元组"""
#     # 知识图谱文件路径（适配data4子目录下的sub-未知dc.txt）
#     file = f'data/{dataset}/data4/sub-未知dc.txt'
#     logging.info(f"reading kg file: {file}")
#
#     write_file = f'data/{dataset}/kg_final.txt'
#     logging.info(f"converting kg file to: {write_file}")
#
#     # 实体和关系的映射（原始ID->新索引）
#     entity_cnt = len(entity_id2index)  # 已包含细胞实体
#     relation_id2index = dict()
#     relation_cnt = 0
#
#     writer_idx = 0
#     with open(write_file, 'w', encoding='utf-8') as writer:
#         with open(file, 'r', encoding='utf-8') as f:
#             for line in f.readlines():
#                 line = line.strip()
#                 if not line:
#                     continue
#                 # sub-未知dc.txt格式：头实体\t尾实体（默认关系为"关联"）
#                 array = line.split('\t')
#                 if len(array) != 2:
#                     logging.warning(f"invalid kg line: {line}, skip")
#                     continue
#                 head_old, tail_old = array
#
#                 # 处理头实体
#                 if head_old not in entity_id2index:
#                     entity_id2index[head_old] = entity_cnt
#                     entity_cnt += 1
#                 head = entity_id2index[head_old]
#
#                 # 处理尾实体
#                 if tail_old not in entity_id2index:
#                     entity_id2index[tail_old] = entity_cnt
#                     entity_cnt += 1
#                 tail = entity_id2index[tail_old]
#
#                 # 处理关系（所有三元组默认关系为"关联"，分配一个固定关系ID）
#                 relation_str = "关联"
#                 if relation_str not in relation_id2index:
#                     relation_id2index[relation_str] = relation_cnt
#                     relation_cnt += 1
#                 relation = relation_id2index[relation_str]
#
#                 # 写入KG三元组
#                 writer.write(f"{head}\t{relation}\t{tail}\n")
#                 writer_idx += 1
#
#     logging.info(f"number of entities (including cells): {entity_cnt}")
#     logging.info(f"number of relations: {relation_cnt}")
#     logging.info(f"number of triples: {writer_idx}")
#     return entity_id2index, relation_id2index
#
#
# if __name__ == '__main__':
#     np.random.seed(555)  # 固定随机种子，保证结果可复现
#
#     parser = argparse.ArgumentParser()
#     parser.add_argument('-d', '--dataset', type=str, default='dc-data',
#                         help='which dataset to preprocess (default: dc-data)')
#     args = parser.parse_args()
#
#     # 读取细胞-实体映射（自动生成）
#     cell_index_old2new, entity_id2index = read_cell_index_to_entity_id_file(args.dataset)
#
#     # 转换评分数据
#     convert_rating(args.dataset, cell_index_old2new, entity_id2index)
#
#     # 转换知识图谱数据
#     entity_id2index, relation_id2index = convert_kg(args.dataset, entity_id2index)
#
#     logging.info(f"data {args.dataset} preprocess: done.")


import argparse
import numpy as np
import logging
from pathlib import Path

logging.basicConfig(format="[%(asctime)s] %(levelname)s: %(message)s", level=logging.INFO)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LEGACY_DATA_ROOT = PROJECT_ROOT / 'data'

RATING_FILE_NAME = dict({'music': 'drug_artists.dat', 'book': 'BX-Book-Ratings.csv', 'movie': 'ratings.dat'})
SEP = dict({'music': '\t', 'book': ';', 'movie': '::'})
THRESHOLD = dict({'music': 0, 'book': 0, 'movie': 4})



def read_cell_index_to_entity_id_file(dataset):
    file = LEGACY_DATA_ROOT / dataset / 'cell_index2entity_id.txt'
    logging.info("reading cell index to entity id file: %s", file)
    cell_index_old2new = dict()
    entity_id2index = dict()
    i = 0
    for line in open(file, encoding='utf-8').readlines():
        cell_index = line.strip().split('\t')[0]
        satori_id = line.strip().split('\t')[1]
        cell_index_old2new[cell_index] = i
        entity_id2index[satori_id] = i
        i += 1
    return cell_index_old2new, entity_id2index


def convert_rating(dataset, cell_index_old2new, entity_id2index):
    file = LEGACY_DATA_ROOT / dataset / RATING_FILE_NAME[dataset]
    logging.info("reading rating file: %s", file)

    cell_set = set(cell_index_old2new.values())
    drug_pos_ratings = dict()
    drug_neg_ratings = dict()

    for line in open(file, encoding='utf-8').readlines()[1:]:
        array = line.strip().split(SEP[dataset])
        # remove prefix and suffix quotation marks for BX dataset
        if dataset == 'book':
            array = list(map(lambda x: x[1:-1], array))
        cell_index_old = array[1]

        # if the cell is not in the final cell set
        if cell_index_old not in cell_index_old2new.keys():
            continue
        cell_index = cell_index_old2new[cell_index_old]

        drug_index_old = array[0]
        rating = float(array[2])
        if rating >= THRESHOLD[dataset]:
            if drug_index_old not in drug_pos_ratings:
                drug_pos_ratings[drug_index_old] = set()
            drug_pos_ratings[drug_index_old].add(cell_index)
        else:
            if drug_index_old not in drug_neg_ratings:
                drug_neg_ratings[drug_index_old] = set()
            drug_neg_ratings[drug_index_old].add(cell_index)

    write_file = LEGACY_DATA_ROOT / dataset / 'ratings_final.txt'
    logging.info("converting rating file to: %s", write_file)
    writer = open(write_file, 'w', encoding='utf-8')
    writer_idx = 0
    drug_cnt = 0
    drug_index_old2new = dict()
    for drug_index_old, pos_cell_set in drug_pos_ratings.cells():
        if drug_index_old not in drug_index_old2new:
            drug_index_old2new[drug_index_old] = drug_cnt
            drug_cnt += 1
        drug_index = drug_index_old2new[drug_index_old]
        for cell in pos_cell_set:
            writer_idx += 1
            writer.write('%d\t%d\t1\n' % (drug_index, cell))
        unwatched_set = cell_set - pos_cell_set
        if drug_index_old in drug_neg_ratings:
            unwatched_set -= drug_neg_ratings[drug_index_old]
        for cell in np.random.choice(list(unwatched_set), size=len(pos_cell_set), replace=False):
            writer_idx += 1
            writer.write('%d\t%d\t0\n' % (drug_index, cell))
    writer.close()

    logging.info("number of drugs: %d", drug_cnt)
    logging.info("number of cells: %d", len(cell_set))
    logging.info("number of interactions: %d", writer_idx)


def convert_kg(dataset, entity_id2index):
    file = LEGACY_DATA_ROOT / dataset / 'kg.txt'
    logging.info("reading kg file: %s", file)
    write_file = LEGACY_DATA_ROOT / dataset / 'kg_final.txt'
    logging.info("converting kg file to: %s", write_file)

    entity_cnt = len(entity_id2index)
    relation_id2index = dict()
    relation_cnt = 0

    writer = open(write_file, 'w', encoding='utf-8')
    writer_idx = 0
    for line in open(file, encoding='utf-8').readlines():
        array = line.strip().split('\t')
        head_old = array[0]
        relation_old = array[1]
        tail_old = array[2]

        if head_old not in entity_id2index:
            entity_id2index[head_old] = entity_cnt
            entity_cnt += 1
        head = entity_id2index[head_old]

        if tail_old not in entity_id2index:
            entity_id2index[tail_old] = entity_cnt
            entity_cnt += 1
        tail = entity_id2index[tail_old]

        if relation_old not in relation_id2index:
            relation_id2index[relation_old] = relation_cnt
            relation_cnt += 1
        relation = relation_id2index[relation_old]

        writer.write('%d\t%d\t%d\n' % (head, relation, tail))
        writer_idx += 1
    writer.close()

    logging.info("number of entities (containing cells): %d", entity_cnt)
    logging.info("number of relations: %d", relation_cnt)
    logging.info("number of triples: %d", writer_idx)
    return entity_id2index, relation_id2index


if __name__ == '__main__':
    # we use the same random seed as RippleNet, KGCN, KGNN-LS for better comparison
    np.random.seed(555)

    parser = argparse.ArgumentParser()
    parser.add_argument('-d', '--dataset', type=str, default='movie', help='which dataset to preprocess')
    args = parser.parse_args()

    cell_index_old2new, entity_id2index = read_cell_index_to_entity_id_file(args.dataset)
    convert_rating(args.dataset, cell_index_old2new, entity_id2index)
    entity_id2index, relation_id2index = convert_kg(args.dataset, entity_id2index)

    logging.info("data %s preprocess: done.",args.dataset)
