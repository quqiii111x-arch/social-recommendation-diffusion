import os
import numpy as np
import random
import torch
from collections import defaultdict

class DoubanDataset:
    def __init__(self, ratings_file, trusts_file, min_user_inter=1, implicit_threshold=None, seed=42):
        random.seed(seed)
        np.random.seed(seed)
        self.ratings_file = ratings_file
        self.trusts_file = trusts_file

        # load ratings
        ratings = np.loadtxt(ratings_file)
        # userID itemID rating 
        users_raw = ratings[:,0].astype(int)
        items_raw = ratings[:,1].astype(int)
        ratings_vals = ratings[:,2].astype(float)

        # map ids to contiguous
        self.user_map = {}
        self.item_map = {}
        u_cnt = 0; i_cnt = 0
        for u in np.unique(users_raw):
            self.user_map[u] = u_cnt; u_cnt += 1
        for i in np.unique(items_raw):
            self.item_map[i] = i_cnt; i_cnt += 1

        mapped_users = np.array([self.user_map[u] for u in users_raw], dtype=int)
        mapped_items = np.array([self.item_map[i] for i in items_raw], dtype=int)

        # store interactions per user 
        self.user_pos = defaultdict(list)
        for u,i,r in zip(mapped_users, mapped_items, ratings_vals):
            self.user_pos[u].append((i, r))

        # build train/valid/test split
        self.train_pairs = []
        self.valid_pairs = []
        self.test_pairs = []
        for u, lst in self.user_pos.items():
            if len(lst) < 1:
                continue
            if len(lst) == 1:
                self.train_pairs.append((u, lst[0][0]))
            else:
                test = lst[-1][0]
                self.test_pairs.append((u, test))
                if len(lst) >= 3:
                    val = lst[-2][0]
                    self.valid_pairs.append((u, val))
                    for (i,r) in lst[:-2]:
                        self.train_pairs.append((u, i))
                else:
                    for (i,r) in lst[:-1]:
                        self.train_pairs.append((u, i))

        self.num_users = len(self.user_map)
        self.num_items = len(self.item_map)

        # load trust edges
        trusts = np.loadtxt(trusts_file)
        u_raw = trusts[:,0].astype(int)
        v_raw = trusts[:,1].astype(int)

        self.social_edges = set()
        for a,b in zip(u_raw, v_raw):
            if a in self.user_map and b in self.user_map:
                ua = self.user_map[a]; vb = self.user_map[b]
                self.social_edges.add((ua, vb))
                self.social_edges.add((vb, ua))

        # adjacency list
        self.social_adj = defaultdict(set)
        for u,v in self.social_edges:
            self.social_adj[u].add(v)

        # ---------------------------------------------------------
        # ✔ Compatibility patch for train.py
        # Provide user_social_adj and user_item_adj
        # ---------------------------------------------------------
        # alias
        self.user_social_adj = self.social_adj

        # user_item_adj: user -> set(items)
        self.user_item_adj = defaultdict(set)
        for u, lst in self.user_pos.items():
            for (i, r) in lst:
                self.user_item_adj[u].add(i)
        # ---------------------------------------------------------

        # build fast positive lookup set (for BPR)
        self.train_user_pos_set = defaultdict(set)
        for u,i in self.train_pairs:
            self.train_user_pos_set[u].add(i)

        self.all_items = set(range(self.num_items))

    def sample_bpr_batch(self, batch_size):
        users = random.sample(list(self.train_user_pos_set.keys()), batch_size)
        pos = []
        neg = []
        for u in users:
            pos_i = random.choice(list(self.train_user_pos_set[u]))
            n = random.randrange(self.num_items)
            while n in self.train_user_pos_set[u]:
                n = random.randrange(self.num_items)
            pos.append(pos_i); neg.append(n)
        return users, pos, neg

    def sample_diffusion_pairs(self, batch_size, neg_ratio=1.0):
        pos_edges = list(self.social_edges)
        if len(pos_edges)==0:
            return [], [], []
        samp_pos = random.choices(pos_edges, k=batch_size//(1+neg_ratio))
        labels = [1]*len(samp_pos)
        neg_count = int(len(samp_pos)*neg_ratio)
        samp_neg = []
        while len(samp_neg) < neg_count:
            u = random.randrange(self.num_users)
            v = random.randrange(self.num_users)
            if u==v: continue
            if (u,v) in self.social_edges: continue
            samp_neg.append((u,v))
        pairs = samp_pos + samp_neg
        labels = [1]*len(samp_pos) + [0]*len(samp_neg)
        random.shuffle(pairs)
        return [p[0] for p in pairs], [p[1] for p in pairs], labels

    def get_test_ground_truth(self):
        gt = {}
        for u,i in self.test_pairs:
            gt[u] = i
        return gt

