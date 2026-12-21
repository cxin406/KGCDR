from .decoder import Mlp
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
class KGCDR(nn.Module):
    def __init__(self, args, n_entity, n_relation):
        super(KGCDR, self).__init__()
        self._parse_args(args, n_entity, n_relation)
        self.entity_emb = nn.Embedding(22245, self.dim)
        self.relation_emb = nn.Embedding(self.n_relation, self.dim)
        self.attention = nn.Sequential(
                nn.Linear(self.dim*2, self.dim, bias=False),
                nn.Sigmoid(),
                nn.Linear(self.dim, 1, bias=False),
                nn.Sigmoid(),
                )
        # parameter for contrastive learning
        self.ssl_temp = 0.2      # 0.1  movie0.5
        self.ssl_reg = 1e-6      # 1e-6 movie-7
        self.ssl_reg_inter = 1e-6  # 1e-6 movie-7

        self.fc = nn.Linear(2 * 64, 64)
        self.leakyrelu = nn.LeakyReLU(0.2)

        self.WW = nn.Linear(384, 256, bias=False)
        self.W1 = nn.Linear(self.dim, self.dim )
        self.W2 = nn.Linear(self.dim, self.dim)

        self.decoder = Mlp( class_num=1)

        self._init_weight()
        self.to(device)

    def forward(
        self,
        cells: torch.LongTensor,
        drug_triple_set: list,
        cell_triple_set: list,
        drug_potential_triple_set: list,
        cell_origin_triple_set: list,
    ):

        drug_embeddings = []
        # [batch_size, triple_set_size, dim]

        drug_emb_0 = self.entity_emb(drug_triple_set[0][0])
        # [batch_size, dim]
        drug_intial_embedding = drug_emb_0.mean(dim=1)
        drug_embeddings.append(drug_intial_embedding)
        for i in range(self.n_layer):
            # [batch_size, triple_set_size, dim]
            h_emb = self.entity_emb(drug_triple_set[0][i])
            # [batch_size, triple_set_size, dim]
            r_emb = self.relation_emb(drug_triple_set[1][i])
            # [batch_size, triple_set_size, dim]
            t_emb = self.entity_emb(drug_triple_set[2][i])
            # [batch_size, dim]
            drug_emb_i = self._knowledge_attention(h_emb, r_emb, t_emb)
            h = h_emb.sum(dim=1)
            he=h + drug_emb_i
            c=h * drug_emb_i
            drug_emb=self.leakyrelu(self.W1(he))

            drug_embeddings.append(drug_emb)


        cell_embeddings = []
        # [batch size, dim]
        cell_emb_origin = self.entity_emb(cells)

        cell_emb_0 = self.entity_emb(cell_triple_set[0][0])
        cell_intial_embedding = cell_emb_origin
        cell_embeddings.append(cell_intial_embedding)
        for i in range(self.n_layer):
            # [batch_size, triple_set_size, dim]
            h_emb = self.entity_emb(cell_triple_set[0][i])
            # [batch_size, triple_set_size, dim]
            r_emb = self.relation_emb(cell_triple_set[1][i])
            # [batch_size, triple_set_size, dim]
            t_emb = self.entity_emb(cell_triple_set[2][i])
            # [batch_size, dim]
            cell_emb_i = self._knowledge_attention(h_emb, r_emb, t_emb)

            h = h_emb.sum(dim=1)
            he = h + cell_emb_i

            cell_emb = self.leakyrelu(self.W1(he))
            cell_embeddings.append(cell_emb)


        drug_potential_embeddings = []
        drug_potential_embeddings_0 = self.entity_emb(drug_potential_triple_set[0][0])
        drug_intial_potential_embedding = drug_potential_embeddings_0.mean(dim=1)
        drug_potential_embeddings.append(drug_intial_potential_embedding)
        for i in range(self.n_layer):
            # [batch_size, triple_set_size, dim]
            h_emb = self.entity_emb(drug_potential_triple_set[0][i])
            # [batch_size, triple_set_size, dim]
            r_emb = self.relation_emb(drug_potential_triple_set[1][i])
            # [batch_size, triple_set_size, dim]
            t_emb = self.entity_emb(drug_potential_triple_set[2][i])
            # [batch_size, dim]
            drug_potential_emb_i = self._knowledge_attention(h_emb, r_emb, t_emb)

            h = h_emb.sum(dim=1)
            he = h + drug_potential_emb_i
            drug_potential_emb = self.leakyrelu(self.W1(he))



            drug_potential_embeddings.append(drug_potential_emb)


        cell_origin_embeddings = []
        cell_origin_embeddings_0 = self.entity_emb(cell_origin_triple_set[0][0])
        cell_intial_origin_embedding = cell_origin_embeddings_0.mean(dim=1)
        cell_origin_embeddings.append(cell_intial_origin_embedding)
        for i in range(self.n_layer):
            # [batch_size, triple_set_size, dim]
            h_emb = self.entity_emb(cell_origin_triple_set[0][i])
            # [batch_size, triple_set_size, dim]
            r_emb = self.relation_emb(cell_origin_triple_set[1][i])
            # [batch_size, triple_set_size, dim]
            t_emb = self.entity_emb(cell_origin_triple_set[2][i])
            # [batch_size, dim]
            cell_origin_emb_i = self._knowledge_attention(h_emb, r_emb, t_emb)

            h = h_emb.sum(dim=1)
            he = h + cell_origin_emb_i
            cell_origin_emb = self.leakyrelu(self.W1(he))
            cell_origin_embeddings.append(cell_origin_emb)

        if self.n_layer > 0 and (self.agg == 'sum' or self.agg == 'pool'):
             # [batch_size, triple_set_size, dim]
            cell_emb_0 = self.entity_emb(cell_triple_set[0][0])
            # [batch_size, dim]
            cell_embeddings.append(cell_emb_0.mean(dim=1))

        scores = self.predict(drug_embeddings, cell_embeddings, drug_potential_embeddings, cell_origin_embeddings)
        return scores

    def predict(self, drug_embeddings, cell_embeddings, drug_potential_embeddings, cell_origin_embeddings):
        e_u = drug_embeddings[0]
        e_v = cell_embeddings[0]
        e_p_u = drug_potential_embeddings[0]
        e_o_v = cell_origin_embeddings[0]
        loss = 0
        if self.agg == 'concat':
            if len(drug_embeddings) != len(cell_embeddings):
                raise Exception("Concat aggregator needs same length for drug and cell embedding")
            # intra-level contrastive learning
            loss += self.ssl_layer_loss(drug_embeddings, drug_potential_embeddings)
            loss += self.ssl_layer_loss(cell_embeddings, cell_origin_embeddings)

            # inter-level contrastive learning
            for i in range(0,  len(drug_embeddings)):
                loss += self.ssl_layer_loss_inter(drug_embeddings[i],  drug_potential_embeddings[i], drug_embeddings, drug_potential_embeddings)
                loss += self.ssl_layer_loss_inter(cell_embeddings[i], cell_origin_embeddings[i], cell_embeddings, cell_origin_embeddings)

            for i in range(1, len(drug_embeddings)):
                e_u = torch.cat((drug_embeddings[i], e_u), dim=-1)
            for i in range(1, len(cell_embeddings)):
                e_v = torch.cat((cell_embeddings[i], e_v), dim=-1)
            for i in range(1, len(drug_potential_embeddings)):
                e_p_u = torch.cat((drug_potential_embeddings[i], e_p_u), dim=-1)
            for i in range(1, len(cell_origin_embeddings)):
                e_o_v = torch.cat((cell_origin_embeddings[i], e_o_v), dim=-1)

            e_u = torch.cat((e_u, e_p_u), dim=-1)
            e_v = torch.cat((e_o_v, e_v), dim=-1)

        # scores = (e_v * e_u).sum(dim=1)
        e_v=self.WW(e_v)
        e_u = self.WW(e_u)

        scores = self.decoder(e_v, e_u)
        scores = scores.sum(dim=1)#

        return scores, loss

    def _parse_args(self, args, n_entity, n_relation):
        self.n_entity = n_entity
        self.n_relation = n_relation
        self.dim = args.dim
        self.n_layer = args.n_layer
        self.agg = args.agg

    def _init_weight(self):
        stdv = 1.0 / math.sqrt(self.dim)
        for weight in self.parameters():
            weight.data.uniform_(-stdv, stdv)

    def _knowledge_attention(self, h_emb, r_emb, t_emb):
        # [batch_size, triple_set_size]
        # a_input = torch.cat((h_emb,  t_emb), dim=-1)
        # e_input = torch.multiply(self.fc(a_input), r_emb).sum(-1)
        # e = self.leakyrelu(e_input)  # (N, e_num)
        # e_norm = F.softmax(e, dim=-1)

        att_weights = self.attention(torch.cat((h_emb, r_emb), dim=-1)).squeeze(-1)

        att_weights_norm = F.softmax(att_weights, dim=-1)
        emb_i = torch.mul(att_weights_norm.unsqueeze(-1), t_emb)
        emb_i = emb_i.sum(dim=1)
        return emb_i

    def ssl_layer_loss(self, drug_embedding, drug_embedding_h):
        # pos and neg for the first graph
        current_drug_embeddings = drug_embedding[0]
        previous_drug_embeddings = drug_embedding[1]
        if self.n_layer > 1:
            for i in range(2, self.n_layer):
                previous_drug_embeddings = torch.cat((previous_drug_embeddings, drug_embedding[i]), dim=0)
        previous_drug_embeddings_all = self.entity_emb.weight

        # pos and neg for the second graph
        current_cell_embeddings = drug_embedding_h[0]
        previous_cell_embeddings = drug_embedding_h[1]
        if self.n_layer > 1:
            for i in range(2, self.n_layer):
                previous_cell_embeddings = torch.cat((previous_cell_embeddings, drug_embedding_h[i]), dim=0)
        previous_cell_embeddings_all = self.entity_emb.weight

        norm_drug_emb1 = F.normalize(current_drug_embeddings)
        norm_drug_emb2 = F.normalize(previous_drug_embeddings)
        norm_all_drug_emb = F.normalize(previous_drug_embeddings_all)
        pos_score_drug = torch.matmul(norm_drug_emb1, norm_drug_emb2.transpose(0, 1))
        ttl_score_drug = torch.matmul(norm_drug_emb1, norm_all_drug_emb.transpose(0, 1))
        pos_score_drug = torch.exp(pos_score_drug / self.ssl_temp).sum(dim=1)
        ttl_score_drug = torch.exp(ttl_score_drug / self.ssl_temp).sum(dim=1)
        ssl_loss_drug = -torch.log(pos_score_drug / ttl_score_drug).sum()

        norm_cell_emb1 = F.normalize(current_cell_embeddings)
        norm_cell_emb2 = F.normalize(previous_cell_embeddings)
        norm_all_cell_emb = F.normalize(previous_cell_embeddings_all)
        pos_score_cell = torch.matmul(norm_cell_emb1, norm_cell_emb2.transpose(0, 1))
        ttl_score_cell = torch.matmul(norm_cell_emb1, norm_all_cell_emb.transpose(0, 1))
        pos_score_cell = torch.exp(pos_score_cell / self.ssl_temp).sum(dim=1)
        ttl_score_cell = torch.exp(ttl_score_cell / self.ssl_temp).sum(dim=1)
        ssl_loss_cell = -torch.log(pos_score_cell / ttl_score_cell).sum()

        ssl_loss = self.ssl_reg * (ssl_loss_drug + ssl_loss_cell)

        return ssl_loss

    def ssl_layer_loss_inter(self,current_drug_embeddings, current_cell_embeddings, drug_embedding, drug_embedding_h):
        previous_drug_embeddings_all = drug_embedding_h[0]
        previous_cell_embeddings_all = drug_embedding[0]
        for i in range(1, len(drug_embedding_h)):
            previous_drug_embeddings_all = torch.cat((drug_embedding_h[i], previous_drug_embeddings_all), dim=0)
        for i in range(1, len(drug_embedding)):
            previous_cell_embeddings_all = torch.cat((drug_embedding[i], previous_cell_embeddings_all), dim=0)

        norm_drug_emb1 = F.normalize(current_drug_embeddings)
        norm_drug_emb2 = F.normalize(current_cell_embeddings)
        norm_all_drug_emb = F.normalize(previous_drug_embeddings_all)
        pos_score_drug = torch.mul(norm_drug_emb1, norm_drug_emb2).sum(dim=1)
        ttl_score_drug = torch.matmul(norm_drug_emb1, norm_all_drug_emb.transpose(0, 1))
        pos_score_drug = torch.exp(pos_score_drug / self.ssl_temp)
        ttl_score_drug = torch.exp(ttl_score_drug / self.ssl_temp).sum(dim=1)
        ssl_loss_drug = -torch.log(pos_score_drug / ttl_score_drug).sum()

        norm_cell_emb1 = norm_drug_emb2
        norm_cell_emb2 = norm_drug_emb1
        norm_all_cell_emb = F.normalize(previous_cell_embeddings_all)
        pos_score_cell = torch.mul(norm_cell_emb1, norm_cell_emb2).sum(dim=1)
        ttl_score_cell = torch.matmul(norm_cell_emb1, norm_all_cell_emb.transpose(0, 1))
        pos_score_cell = torch.exp(pos_score_cell / self.ssl_temp)
        ttl_score_cell = torch.exp(ttl_score_cell / self.ssl_temp).sum(dim=1)
        ssl_loss_cell = -torch.log(pos_score_cell / ttl_score_cell).sum()

        ssl_loss = self.ssl_reg_inter * (ssl_loss_drug + ssl_loss_cell)

        return ssl_loss

