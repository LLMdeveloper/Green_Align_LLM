# !/usr/bin/python3
# -*- coding: utf-8 -*-

import torch
import torch.nn as nn
from esim_model.utils import get_mask, replace_masked
from esim_model.layers import RNNDropout, Seq2SeqEncoder, SoftmaxAttention


class ESIM(nn.Module):
    def __init__(self, hidden_size, embeddings=None, dropout=0.5, num_labels=2, device="gpu"):
        super(ESIM, self).__init__()
        self.hidden_size = hidden_size      # 隐层维度
        self.num_labels = num_labels        # 标签数目，2分类
        self.dropout = dropout              # dropout比例
        self.device = device                # device，cpu or gpu
        if embeddings is not None:        # 是否经过embedding输入，如果是，按以下初始化
            self.embedding_dim = embeddings.shape[1]                                        # 获取embedding维度，shape[1]
            self.word_embedding = nn.Embedding(embeddings.shape[0], embeddings.shape[1])    # 获取word_embedding词向量维度
            self.word_embedding.weight = nn.Parameter(torch.from_numpy(embeddings))         # 初始化参数矩阵，相当于复制了embeddings
        else:
            self.embedding_dim = 300                        # 没有输入，就指定
            self.word_embedding = nn.Embedding(43000, 300)
        self.word_embedding.float()                         # 转换float格式
        self.word_embedding.weight.requires_grad = True     # 参与训练需要梯度更新
        self.word_embedding.to(device)                      # 转换device
        if self.dropout:
            self.rnn_dropout = RNNDropout(p=self.dropout)   # rnn进行dropout

        # 第一个双向lstm做编码
        self.first_rnn = Seq2SeqEncoder(nn.LSTM, self.embedding_dim, self.hidden_size, bidirectional=True)
        # 线性局部推理
        self.projection = nn.Sequential(nn.Linear(4 * 2 * self.hidden_size, self.hidden_size), nn.ReLU())
        # softmax注意力机制层
        self.attention = SoftmaxAttention()
        # 第二个双向lstm层
        self.second_rnn = Seq2SeqEncoder(nn.LSTM, self.hidden_size, self.hidden_size, bidirectional=True)
        # 序列层
        self.classification = nn.Sequential(nn.Linear(2 * 4 * self.hidden_size, self.hidden_size),
                                            nn.ReLU(),
                                            nn.Dropout(p=self.dropout),
                                            nn.Linear(self.hidden_size, self.hidden_size // 2),
                                            nn.ReLU(),
                                            nn.Dropout(p=self.dropout),
                                            nn.Linear(self.hidden_size // 2, self.num_labels))

    def forward(self, q1, q1_lengths, q2, q2_lengths):


        #########输入编码层（Input Encoding Layer）###########

        # 1.分别对q1 batch和q2 batch进行mask矩阵
        q1_mask = get_mask(q1, q1_lengths).to(self.device)
        q2_mask = get_mask(q2, q2_lengths).to(self.device)
        # 2.对q1和q2分别进行wordembedding编码
        q1_embed = self.word_embedding(q1)
        q2_embed = self.word_embedding(q2)
        # 3.如果进行dropout，分别做
        if self.dropout:
            q1_embed = self.rnn_dropout(q1_embed)
            q2_embed = self.rnn_dropout(q2_embed)
        # 4.分别对q1和q2双向lstm编码，权重共享
        q1_encoded = self.first_rnn(q1_embed, q1_lengths)
        q2_encoded = self.first_rnn(q2_embed, q2_lengths)

        #########局部推理层（Local Inference Layer）###########

        # 1.局部推理，使用softmax+mask矩阵生成各自的atention align
        q1_aligned, q2_aligned = self.attention(q1_encoded, q1_mask, q2_encoded, q2_mask)
        # 2.局部特征增强表示
        q1_combined = torch.cat([q1_encoded, q1_aligned, q1_encoded - q1_aligned, q1_encoded * q1_aligned], dim=-1)
        q2_combined = torch.cat([q2_encoded, q2_aligned, q2_encoded - q2_aligned, q2_encoded * q2_aligned], dim=-1)
        # 3.经过线性层做特征映射
        projected_q1 = self.projection(q1_combined)
        projected_q2 = self.projection(q2_combined)
        if self.dropout:
            projected_q1 = self.rnn_dropout(projected_q1)
            projected_q2 = self.rnn_dropout(projected_q2)

        #########推理组合层（Inference Composition Layer）###########

        # 1.再次双向lstm进行特征提取，获取局部信息上下文表示
        q1_compare = self.second_rnn(projected_q1, q1_lengths)
        q2_compare = self.second_rnn(projected_q2, q2_lengths)
        # 2.采用平均池化 + 最大池化两种方式，对mask部分要遮盖
        q1_avg_pool = torch.sum(q1_compare * q1_mask.unsqueeze(1).transpose(2, 1), dim=1) / torch.sum(q1_mask, dim=1,
                                                                                                      keepdim=True)
        q2_avg_pool = torch.sum(q2_compare * q2_mask.unsqueeze(1).transpose(2, 1), dim=1) / torch.sum(q2_mask, dim=1,
                                                                                                      keepdim=True)
        # 3.还原mask部分
        q1_max_pool, _ = replace_masked(q1_compare, q1_mask, -1e7).max(dim=1)
        q2_max_pool, _ = replace_masked(q2_compare, q2_mask, -1e7).max(dim=1)
        # 4.拼接成最后的特征向量
        merged = torch.cat([q1_avg_pool, q1_max_pool, q2_avg_pool, q2_max_pool], dim=1)
        # 5.进行分类，多个线性层特征过滤
        logits = self.classification(merged)
        # 6.输出softmax后的概率矩阵
        probabilities = nn.functional.softmax(logits, dim=-1)
        return logits, probabilities
