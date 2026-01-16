import numpy as np
import torch
import math

def rmse(preds, truths):
    preds = np.array(preds); truths = np.array(truths)
    return np.sqrt(((preds - truths)**2).mean())

def mae(preds, truths):
    return float(np.abs(np.array(preds)-np.array(truths)).mean())

def recall_at_k(ranked_list, ground_truth, k):
    return 1.0 if ground_truth in ranked_list[:k] else 0.0

def ndcg_at_k(ranked_list, ground_truth, k):
    for idx, item in enumerate(ranked_list[:k]):
        if item == ground_truth:
            return 1.0 / math.log2(idx + 2)
    return 0.0

def evaluate_topk(model, dataset, social_adj, user_item_adj, device, k=10, num_candidates=100):
    """
    Evaluate Recall@k and NDCG@k.
    model: backbone model supporting forward(users, items, social_adj, user_item_adj=None)
    dataset: must implement get_test_ground_truth() and train_user_pos_set, num_items
    social_adj, user_item_adj: passed to model (user_item_adj currently unused in backbone but kept)
    """
    model.eval()
    gt = dataset.get_test_ground_truth()
    recalls = []
    ndcgs = []
    with torch.no_grad():
        for u, true_item in gt.items():
            # build negative candidates + true
            candidates = set()
            candidates.add(true_item)
            while len(candidates) < num_candidates:
                j = np.random.randint(0, dataset.num_items)
                if j in dataset.train_user_pos_set.get(u, set()):
                    continue
                candidates.add(j)
            cand_list = list(candidates)

            users = torch.tensor([u] * len(cand_list), dtype=torch.long, device=device)
            items = torch.tensor(cand_list, dtype=torch.long, device=device)

            # forward through backbone (accepts 4 args)
            scores = model(users, items, social_adj, user_item_adj).cpu().numpy()

            # rank by score desc
            ranked = [x for _, x in sorted(zip(scores, cand_list), key=lambda t: t[0], reverse=True)]
            recalls.append(recall_at_k(ranked, true_item, k))
            ndcgs.append(ndcg_at_k(ranked, true_item, k))
    # avoid NaN if empty
    if len(recalls) == 0:
        return 0.0, 0.0
    return float(np.mean(recalls)), float(np.mean(ndcgs))


