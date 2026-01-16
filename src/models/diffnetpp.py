import torch
import torch.nn as nn
import torch.nn.functional as F

class SimpleDiffNetPP(nn.Module):
    """
    - user_emb, item_emb
    - social aggregation: z_u' = ReLU( W1 * mean(neigh_emb) + W2 * z_u )
    - second social layer with residual
    """
    def __init__(self, num_users, num_items, emb_dim=64):
        super().__init__()
        self.num_users = num_users
        self.num_items = num_items
        self.emb_dim = emb_dim

        self.user_emb = nn.Embedding(num_users, emb_dim)
        self.item_emb = nn.Embedding(num_items, emb_dim)

        self.lin1 = nn.Linear(emb_dim, emb_dim)
        self.lin2 = nn.Linear(emb_dim, emb_dim)
        self.lin_res = nn.Linear(emb_dim, emb_dim)

        nn.init.xavier_uniform_(self.user_emb.weight)
        nn.init.xavier_uniform_(self.item_emb.weight)
        nn.init.xavier_uniform_(self.lin1.weight)
        nn.init.xavier_uniform_(self.lin2.weight)
        nn.init.xavier_uniform_(self.lin_res.weight)

    def social_aggregate(self, user_embs, social_adj):
        """
        social_adj: dict user -> set(neigh)
        user_embs: tensor (num_users, dim)
        returns aggregated embeddings tensor (num_users, dim)
        """
        device = user_embs.device
        out = []
        for u in range(self.num_users):
            neigh = social_adj.get(u, set())
            if len(neigh) == 0:
                neigh_mean = torch.zeros(self.emb_dim, device=device)
            else:
                neigh_idx = torch.tensor(list(neigh), dtype=torch.long, device=device)
                neigh_mean = user_embs[neigh_idx].mean(dim=0)
            out.append(neigh_mean)
        out = torch.stack(out, dim=0)
        return out

    def forward(self, users, items, social_adj=None, user_item_adj=None):
        """
        users: tensor (B,) long
        items: tensor (B,) long
        social_adj: dict mapping user -> set(neigh)
        user_item_adj: currently unused but accepted for API compatibility
        """
        device = self.user_emb.weight.device
        # compute social-aware user embeddings (dense)
        user_embs = self.user_emb.weight  # (U, d)
        if social_adj is None:
            # fallback: no social aggregation, use raw embeddings
            final_user_embs = user_embs
        else:
            neigh_mean = self.social_aggregate(user_embs, social_adj)  # (U,d)
            h1 = F.relu(self.lin1(neigh_mean) + self.lin_res(user_embs))
            neigh_mean2 = []
            for u in range(self.num_users):
                neigh = social_adj.get(u, set())
                if len(neigh) == 0:
                    neigh_mean2.append(torch.zeros(self.emb_dim, device=device))
                else:
                    idx = torch.tensor(list(neigh), dtype=torch.long, device=device)
                    neigh_mean2.append(h1[idx].mean(dim=0))
            neigh_mean2 = torch.stack(neigh_mean2, dim=0)
            h2 = F.relu(self.lin2(neigh_mean2) + h1)
            final_user_embs = h2  # (U,d)

        u = final_user_embs[users]
        i = self.item_emb(items)
        scores = (u * i).sum(dim=1)
        return scores

    def get_user_embeddings(self, social_adj=None):
        """
        returns tensor (U, d) final user embeddings (no grad)
        """
        with torch.no_grad():
            user_embs = self.user_emb.weight
            if social_adj is None:
                return user_embs
            neigh_mean = self.social_aggregate(user_embs, social_adj)
            h1 = F.relu(self.lin1(neigh_mean) + self.lin_res(user_embs))
            neigh_mean2 = []
            for u in range(self.num_users):
                neigh = social_adj.get(u, set())
                if len(neigh) == 0:
                    neigh_mean2.append(torch.zeros(self.emb_dim, device=user_embs.device))
                else:
                    idx = torch.tensor(list(neigh), dtype=torch.long, device=user_embs.device)
                    neigh_mean2.append(h1[idx].mean(dim=0))
            neigh_mean2 = torch.stack(neigh_mean2, dim=0)
            h2 = F.relu(self.lin2(neigh_mean2) + h1)
            return h2  # tensor (U, d)
import torch
import torch.nn as nn
import torch.nn.functional as F

class SimpleDiffNetPP(nn.Module):
    """
    - user_emb, item_emb
    - social aggregation: z_u' = ReLU( W1 * mean(neigh_emb) + W2 * z_u )
    - second social layer with residual
    """
    def __init__(self, num_users, num_items, emb_dim=64):
        super().__init__()
        self.num_users = num_users
        self.num_items = num_items
        self.emb_dim = emb_dim

        self.user_emb = nn.Embedding(num_users, emb_dim)
        self.item_emb = nn.Embedding(num_items, emb_dim)

        self.lin1 = nn.Linear(emb_dim, emb_dim)
        self.lin2 = nn.Linear(emb_dim, emb_dim)
        self.lin_res = nn.Linear(emb_dim, emb_dim)

        nn.init.xavier_uniform_(self.user_emb.weight)
        nn.init.xavier_uniform_(self.item_emb.weight)
        nn.init.xavier_uniform_(self.lin1.weight)
        nn.init.xavier_uniform_(self.lin2.weight)
        nn.init.xavier_uniform_(self.lin_res.weight)

    def social_aggregate(self, user_embs, social_adj):
        """
        social_adj: dict user -> set(neigh)
        user_embs: tensor (num_users, dim)
        returns aggregated embeddings tensor (num_users, dim)
        """
        device = user_embs.device
        out = []
        for u in range(self.num_users):
            neigh = social_adj.get(u, set())
            if len(neigh) == 0:
                neigh_mean = torch.zeros(self.emb_dim, device=device)
            else:
                neigh_idx = torch.tensor(list(neigh), dtype=torch.long, device=device)
                neigh_mean = user_embs[neigh_idx].mean(dim=0)
            out.append(neigh_mean)
        out = torch.stack(out, dim=0)
        return out

    def forward(self, users, items, social_adj=None, user_item_adj=None):
        """
        users: tensor (B,) long
        items: tensor (B,) long
        social_adj: dict mapping user -> set(neigh)
        user_item_adj: currently unused but accepted for API compatibility
        """
        device = self.user_emb.weight.device
        user_embs = self.user_emb.weight  # (U, d)

        if social_adj is None:
            final_user_embs = user_embs
        else:
            neigh_mean = self.social_aggregate(user_embs, social_adj)  # (U,d)
            h1 = F.relu(self.lin1(neigh_mean) + self.lin_res(user_embs))
            neigh_mean2 = []
            for u in range(self.num_users):
                neigh = social_adj.get(u, set())
                if len(neigh) == 0:
                    neigh_mean2.append(torch.zeros(self.emb_dim, device=device))
                else:
                    idx = torch.tensor(list(neigh), dtype=torch.long, device=device)
                    neigh_mean2.append(h1[idx].mean(dim=0))
            neigh_mean2 = torch.stack(neigh_mean2, dim=0)
            h2 = F.relu(self.lin2(neigh_mean2) + h1)
            final_user_embs = h2  # (U,d)

        u = final_user_embs[users]
        i = self.item_emb(items)
        scores = (u * i).sum(dim=1)
        return scores

    def get_user_embeddings(self, social_adj=None):
        """
        returns tensor (U, d) final user embeddings (no grad)
        """
        with torch.no_grad():
            user_embs = self.user_emb.weight
            if social_adj is None:
                return user_embs
            neigh_mean = self.social_aggregate(user_embs, social_adj)
            h1 = F.relu(self.lin1(neigh_mean) + self.lin_res(user_embs))
            neigh_mean2 = []
            for u in range(self.num_users):
                neigh = social_adj.get(u, set())
                if len(neigh) == 0:
                    neigh_mean2.append(torch.zeros(self.emb_dim, device=user_embs.device))
                else:
                    idx = torch.tensor(list(neigh), dtype=torch.long, device=user_embs.device)
                    neigh_mean2.append(h1[idx].mean(dim=0))
            neigh_mean2 = torch.stack(neigh_mean2, dim=0)
            h2 = F.relu(self.lin2(neigh_mean2) + h1)
            return h2  # tensor (U, d)
