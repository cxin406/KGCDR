
import collections
import os
import numpy as np
import logging

import pandas as pd
from .paths import KG_DATA_ROOT

logging.basicConfig(format="[%(asctime)s] %(levelname)s: %(message)s", level=logging.INFO)


def load_data(args):
    logging.info("================== preparing data ===================")
    train_data, eval_data, test_data, drug_init_entity_set, cell_init_entity_set, drug_potential_entity_set, cell_origin_entity_set = dataset_split(load_rating())
    n_entity, n_relation, kg = load_kg(args)
    logging.info("contructing drugs' kg triple sets ...")
    drug_triple_sets = kg_propagation(args, kg, drug_init_entity_set, args.drug_triple_set_size, True)
    logging.info("contructing cells' kg triple sets ...")
    cell_triple_sets = kg_propagation(args, kg, cell_init_entity_set, args.cell_triple_set_size, False)
    logging.info("constructing drugs' potential kg triple sets ... ")
    drug_potential_triple_sets = kg_propagation(args, kg, drug_potential_entity_set, args.drug_potential_triple_set_size, False)
    logging.info("constructing irems' origin kg triple sets ... ")
    cell_origin_triple_sets = kg_propagation(args, kg, cell_origin_entity_set, args.cell_origin_triple_set_size, False)

    return train_data, eval_data, test_data, n_entity, n_relation, drug_triple_sets, cell_triple_sets, drug_potential_triple_sets, cell_origin_triple_sets


def load_rating():
    rating_file = str(KG_DATA_ROOT / 'data_4')
    logging.info("load rating file: %s.npy", rating_file)
    if os.path.exists(rating_file + '.npy'):
        rating_np = np.load(rating_file + '.npy')
    else:
        rating_np = np.loadtxt(rating_file + '.txt', dtype=np.int32)
        np.save(rating_file + '.npy', rating_np)
    return rating_np# dataset_split(rating_np)

def sub_propagation(first_drug, drug_history_cell_dict, cell_history_drug_dict,drug_potential_cell_dict):
    for first_drug in drug_history_cell_dict.keys():
        for init_cell in drug_history_cell_dict[first_drug]:
            drug_potential_cell = []
            for click_drug in cell_history_drug_dict[init_cell]:
                drug_potential_cell = np.concatenate((drug_potential_cell, drug_history_cell_dict[click_drug]))
        drug_potential_cell_dict[first_drug] = list(set(drug_potential_cell))


def dataset_split(rating_np):
    logging.info("splitting dataset to 6:2:2 ...")
    # train:eval:test = 6:2:2
    eval_ratio = 0.2
    test_ratio = 0.2
    n_ratings = rating_np.shape[0]

    eval_indices = np.random.choice(n_ratings, size=int(n_ratings * eval_ratio), replace=False)
    left = set(range(n_ratings)) - set(eval_indices)
    test_indices = np.random.choice(list(left), size=int(n_ratings * test_ratio), replace=False)
    train_indices = list(left - set(test_indices))

    drug_init_entity_set, cell_init_entity_set, drug_potential_entity_set, cell_origin_entity_set = collaboration_propagation(rating_np, train_indices)

    train_indices = [i for i in train_indices if rating_np[i][0] in drug_init_entity_set.keys()]
    eval_indices = [i for i in eval_indices if rating_np[i][0] in drug_init_entity_set.keys()]
    test_indices = [i for i in test_indices if rating_np[i][0] in drug_init_entity_set.keys()]
    train_data = rating_np[train_indices]
    eval_data = rating_np[eval_indices]
    test_data = rating_np[test_indices]

    return train_data, eval_data, test_data, drug_init_entity_set, cell_init_entity_set, drug_potential_entity_set, cell_origin_entity_set


def collaboration_propagation(rating_np, train_data):
    logging.info("contructing drugs' initial entity set ...")
    drug_history_cell_dict = dict()
    cell_history_drug_dict = dict()
    cell_neighbor_cell_dict = dict()
    drug_potential_cell_dict = dict()
    cell_origin_cell_dict = dict()
    for i in train_data:
        drug, cell, rating = i
        if rating == 1:
            if drug not in drug_history_cell_dict:
                drug_history_cell_dict[drug] = []
            drug_history_cell_dict[drug].append(cell)
            if cell not in cell_history_drug_dict:
                cell_history_drug_dict[cell] = []
            cell_history_drug_dict[cell].append(drug)

    logging.info("construct drug's potetial initial entity set ...")
    for first_drug in drug_history_cell_dict.keys():
        for init_cell in drug_history_cell_dict[first_drug]:
            drug_potential_cell = []
            for click_drug in cell_history_drug_dict[init_cell]:
                drug_potential_cell = np.concatenate((drug_potential_cell, drug_history_cell_dict[click_drug]))
        drug_potential_cell_dict[first_drug] = list(set(drug_potential_cell))

    logging.info("contructing cells' initial entity set ...")
    for cell in cell_history_drug_dict.keys():
        cell_nerghbor_cell = []
        for drug in cell_history_drug_dict[cell]:
            cell_nerghbor_cell = np.concatenate((cell_nerghbor_cell, drug_history_cell_dict[drug]))
        cell_neighbor_cell_dict[cell] = list(set(cell_nerghbor_cell))
    cell_list = set(rating_np[:, 1])
    for cell in cell_list:
        if cell not in cell_neighbor_cell_dict:
            cell_neighbor_cell_dict[cell] = [cell]

    logging.info("contructing cells' origin entity set ...")
    for cell in cell_list:
        cell_origin_cell_dict[cell] = [cell]

    return drug_history_cell_dict, cell_neighbor_cell_dict, drug_potential_cell_dict, cell_origin_cell_dict


def load_kg(args):
    kg_file = str(KG_DATA_ROOT / 'kg-id-sub1')

    logging.info("loading kg file: %s.npy", kg_file)
    if os.path.exists(kg_file + '.npy'):
        kg_np = np.load(kg_file + '.npy')
    else:
        kg_np = np.loadtxt(kg_file + '.txt', dtype=np.int32)
        np.save(kg_file + '.npy', kg_np)
    n_entity = len(set(kg_np[:, 0]) | set(kg_np[:, 2]))
    n_relation = len(set(kg_np[:, 1]))
    kg = construct_kg(kg_np)
    return n_entity, n_relation, kg


def construct_kg(kg_np):
    logging.info("constructing knowledge graph ...")
    kg = collections.defaultdict(list)
    # for head, relation, tail in kg_np:
    #     kg[head].append((tail, relation))
    for triple in kg_np:
        head = triple[0]
        relation = triple[1]
        tail = triple[2]
        # treat the KG as an undirected graph
        if head not in kg:
            kg[head] = []
        kg[head].append((tail, relation))
        if tail not in kg:
            kg[tail] = []
        kg[tail].append((head, relation))

    return kg


def kg_propagation(args, kg, init_entity_set, set_size, is_drug):
    # triple_sets: [n_obj][n_layer](h,r,t)x[set_size]
    triple_sets = collections.defaultdict(list)
    for obj in init_entity_set.keys():
        if is_drug and args.n_layer == 0:
            n_layer = 1
        else:
            n_layer = args.n_layer
        for l in range(n_layer):
            h, r, t = [], [], []
            if l == 0:
                entities = init_entity_set[obj]
                entities.append(obj)  # 添加当前对象作为实体
            else:
                entities = triple_sets[obj][-1][2]
                # entities.append(obj)  # 添加当前对象作为实体

            for entity in entities:
                for tail_and_relation in kg[entity]:
                    h.append(entity)
                    t.append(tail_and_relation[0])
                    r.append(tail_and_relation[1])

            if len(h) == 0:
                triple_sets[obj].append(triple_sets[obj][-1])
            else:
                indices = np.random.choice(len(h), size=set_size, replace=(len(h) < set_size))
                h = [h[i] for i in indices]
                r = [r[i] for i in indices]
                t = [t[i] for i in indices]
                triple_sets[obj].append((h, r, t))
    return triple_sets


