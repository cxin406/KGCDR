import copy
import numpy as np
import torch
from sklearn.metrics import roc_auc_score, f1_score, roc_curve, average_precision_score, accuracy_score
from .model import KGCDR
import logging

# 配置日志
logging.basicConfig(format="[%(asctime)s] %(levelname)s: %(message)s", level=logging.INFO)


def train(args, train_data, eval_data, test_data, n_entity, n_relation, drug_triple_set,
          cell_triple_set, drug_potential_triple_set, cell_origin_triple_set, fold):
    logging.info("================== training KGCDR ====================")

    model, optimizer, loss_func = _init_model(args, n_entity, n_relation)
    final_auc = 0
    final_aupr = 0   
    final_f1 = 0
    final_acc = 0
    best_val_auc = 0
    cnt_wait = 0

    for step in range(args.n_epoch):
        np.random.shuffle(train_data)
        start = 0
        while start < train_data.shape[0]:
            labels = _get_feed_label(args, train_data[start:start + args.batch_size, 2])

            scores, cl_loss = model(*_get_feed_data(args, train_data, drug_triple_set, cell_triple_set,
                                                    drug_potential_triple_set, cell_origin_triple_set, start,
                                                    start + args.batch_size))

            loss = loss_func(scores, labels)
            loss += cl_loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            start += args.batch_size

        # 评估模型
        eval_auc, eval_aupr, eval_f1, eval_acc = ctr_eval(args, model, eval_data, drug_triple_set,
                                                          cell_triple_set, drug_potential_triple_set,
                                                          cell_origin_triple_set)
        test_auc, test_aupr, test_f1, test_acc = ctr_eval(args, model, test_data, drug_triple_set,
                                                          cell_triple_set, drug_potential_triple_set,
                                                          cell_origin_triple_set)

        # 日志输出格式修复
        ctr_info = 'Fold%.d :  epoch %.2d    eval auc: %.4f--eval aupr: %.4f--eval f1: %.4f--eval acc: %.4f--test auc: %.4f--test aupr: %.4f--test f1: %.4f--test acc: %.4f'
        logging.info(ctr_info % (fold, step, eval_auc, eval_aupr, eval_f1, eval_acc,
                                 test_auc, test_aupr, test_f1, test_acc))

        # 更新最佳模型
        if eval_auc > best_val_auc:
            best_val_auc = eval_auc
            final_auc = test_auc
            final_aupr = test_aupr
            final_f1 = test_f1
            final_acc = test_acc
            cnt_wait = 0
        else:
            cnt_wait += 1

        # 早停机制
        if cnt_wait == 15:  # 5
            print('Early stopped.')
            break

    return final_auc, final_aupr, final_f1, final_acc


def ctr_eval(args, model, data, drug_triple_set, cell_triple_set, drug_potential_triple_set,
             cell_origin_triple_set):
    auc_list = []
    aupr_list = []
    f1_list = []
    acc_list = []  # 新增的准确率列表
    model.eval()
    start = 0

    while start < data.shape[0]:
        labels = data[start:start + args.batch_size, 2]
        scores, _ = model(*_get_feed_data(args, data, drug_triple_set, cell_triple_set,
                                          drug_potential_triple_set, cell_origin_triple_set, start,
                                          start + args.batch_size))
        scores = torch.sigmoid(scores)
        scores = scores.detach().cpu().numpy()

        # 计算各评估指标
        auc = roc_auc_score(y_true=labels, y_score=scores)

        fpr, tpr, threshold = roc_curve(labels, scores)
        # 利用Youden's index计算阈值
        spc = 1 - fpr
        j_scores = tpr - fpr
        best_youden, youden_thresh, youden_sen, youden_spc = sorted(zip(j_scores, threshold, tpr, spc))[-1]
        predicted_label = copy.deepcopy(scores)
        youden_thresh = round(youden_thresh, 3)
        predicted_label = [1 if i >= youden_thresh else 0 for i in predicted_label]

        aupr = average_precision_score(y_true=labels, y_score=scores)
        f1 = f1_score(y_true=labels, y_pred=predicted_label)
        acc = accuracy_score(y_true=labels, y_pred=predicted_label)  # 计算准确率

        # 保存指标
        auc_list.append(auc)
        aupr_list.append(aupr)
        f1_list.append(f1)
        acc_list.append(acc)

        start += args.batch_size

    model.train()
    # 计算平均指标
    auc = float(np.mean(auc_list))
    aupr = float(np.mean(aupr_list))
    f1 = float(np.mean(f1_list))
    acc = float(np.mean(acc_list))  # 计算准确率的平均值

    return auc, aupr, f1, acc  # 返回准确率


def _init_model(args, n_entity, n_relation):
    model = KGCDR(args, n_entity, n_relation)
    if args.use_cuda:
        model.cuda()
    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr,
        weight_decay=args.l2_weight,
    )
    loss_func = torch.nn.BCEWithLogitsLoss()
    return model, optimizer, loss_func


def _get_feed_data(args, data, drug_triple_set, cell_triple_set, drug_potential_triple_set,
                   cell_origin_triple_set, start, end):
    # origin cell
    cells = torch.LongTensor(data[start:end, 1])
    if args.use_cuda:
        cells = cells.cuda()
    # kg propagation embeddings
    drugs_triple = _get_triple_tensor(args, data[start:end, 0], drug_triple_set)
    cells_triple = _get_triple_tensor(args, data[start:end, 1], cell_triple_set)
    drug_potential_triple = _get_triple_tensor(args, data[start:end, 0], drug_potential_triple_set)
    cell_origin_triple = _get_triple_tensor(args, data[start:end, 1], cell_origin_triple_set)

    return cells, drugs_triple, cells_triple, drug_potential_triple, cell_origin_triple


def _get_feed_label(args, labels):
    labels = torch.FloatTensor(labels)
    if args.use_cuda:
        labels = labels.cuda()
    return labels


def _get_triple_tensor(args, objs, triple_set):
    # [h,r,t]  h: [layers, batch_size, triple_set_size]
    h, r, t = [], [], []
    for i in range(args.n_layer):
        h.append(torch.LongTensor([triple_set[obj][i][0] for obj in objs]))
        r.append(torch.LongTensor([triple_set[obj][i][1] for obj in objs]))
        t.append(torch.LongTensor([triple_set[obj][i][2] for obj in objs]))

        if args.use_cuda:
            h = list(map(lambda x: x.cuda(), h))
            r = list(map(lambda x: x.cuda(), r))
            t = list(map(lambda x: x.cuda(), t))

    return [h, r, t]
