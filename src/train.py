import torch
import torch.optim as optim
import random
import numpy as np
from tqdm import tqdm

from config import Config
from dataset import DoubanDataset
from models.diffnetpp import SimpleDiffNetPP
from models.diffusion import HiddenSpaceDiffusion
from losses import bpr_loss
from evals import evaluate_topk


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)


def pretrain_backbone(cfg, dataset, model, device):
    optimizer = optim.Adam(model.parameters(), lr=cfg.lr_backbone)
    print("Pretraining backbone with BPR (implicit) ...")
    for ep in range(cfg.epochs_pretrain):
        model.train()
        total_loss = 0.0
        iters = 200  # per epoch iterations
        for _ in range(iters):
            users, pos, neg = dataset.sample_bpr_batch(cfg.bpr_batch)
            users_t = torch.tensor(users, dtype=torch.long, device=device)
            pos_t = torch.tensor(pos, dtype=torch.long, device=device)
            neg_t = torch.tensor(neg, dtype=torch.long, device=device)

            pos_scores = model(users_t, pos_t, dataset.social_adj, dataset.user_item_adj)
            neg_scores = model(users_t, neg_t, dataset.social_adj, dataset.user_item_adj)
            loss = bpr_loss(pos_scores, neg_scores)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"Pretrain Epoch {ep+1} Avg Loss {total_loss/iters:.4f}")


def train_diffusion(cfg, dataset, diffusion, backbone, device, iters=800):
    optimizer = optim.Adam(list(diffusion.model.parameters()) + list(diffusion.t_embed.parameters()), lr=cfg.lr_diff)
    print("Training diffusion (denoiser) on hidden user embeddings ...")
    for step in tqdm(range(iters)):
        backbone_user_embs = backbone.get_user_embeddings(dataset.social_adj).detach().to(device)
        u_idx = torch.randint(0, dataset.num_users, (cfg.diff_batch,), device=device)
        x0 = backbone_user_embs[u_idx]
        t = torch.randint(0, diffusion.T, (cfg.diff_batch,), device=device, dtype=torch.long)
        loss = diffusion.p_losses(x0, t)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if (step + 1) % 100 == 0:
            tqdm.write(f"Step {step+1} loss {loss.item():.6f}")


def load_checkpoint(path, backbone, diffusion, optim_back, optim_diff, device):
    ckpt = torch.load(path, map_location=device)
    backbone.load_state_dict(ckpt["backbone"])
    diffusion.model.load_state_dict(ckpt["diffusion_model"])
    diffusion.t_embed.load_state_dict(ckpt["diffusion_t_embed"])
    optim_back.load_state_dict(ckpt["optim_back"])
    optim_diff.load_state_dict(ckpt["optim_diff"])
    start_epoch = ckpt["epoch"]
    print(f"Checkpoint loaded. Resuming from epoch {start_epoch}")
    return start_epoch


def joint_training(cfg, dataset, backbone, diffusion, device, resume_from=None):
    optim_back = torch.optim.Adam(backbone.parameters(), lr=cfg.lr_backbone)
    optim_diff = torch.optim.Adam(
        list(diffusion.model.parameters()) +
        list(diffusion.t_embed.parameters()),
        lr=cfg.lr_diff
    )

    start_epoch = 0
    if resume_from:
        start_epoch = load_checkpoint(resume_from, backbone, diffusion, optim_back, optim_diff, device)

    print("Starting joint training ...")

    for epoch in range(start_epoch, cfg.epochs_joint):
        model_loss = 0.0
        diff_loss = 0.0
        iters = 200

        backbone.train()
        diffusion.model.train()

        for _ in range(iters):
            users, pos, neg = dataset.sample_bpr_batch(cfg.bpr_batch)
            users_t = torch.tensor(users, dtype=torch.long, device=device)
            pos_t = torch.tensor(pos, dtype=torch.long, device=device)
            neg_t = torch.tensor(neg, dtype=torch.long, device=device)

            with torch.no_grad():
                user_embs = backbone.get_user_embeddings(dataset.social_adj).detach().to(device)

            x0_batch = user_embs[users_t]
            t_rand = torch.randint(0, diffusion.T, (x0_batch.size(0),), device=device, dtype=torch.long)
            noise = torch.randn_like(x0_batch, device=device)

            a_cum = diffusion.alphas_cumprod[t_rand].unsqueeze(1).to(device)
            x_t = torch.sqrt(a_cum) * x0_batch + torch.sqrt(1.0 - a_cum) * noise

            t_norm = t_rand.float() / float(diffusion.T)
            t_emb = diffusion.t_embed(t_norm.to(device))
            pred_noise = diffusion.model(x_t, t_emb)

            loss_d = torch.nn.functional.mse_loss(pred_noise, noise)

            optim_diff.zero_grad()
            loss_d.backward()
            optim_diff.step()
            diff_loss += loss_d.item()

            x0_hat = (x_t - torch.sqrt(1.0 - a_cum) * pred_noise) / (torch.sqrt(a_cum) + 1e-8)
            fused_user_emb = 0.5 * backbone.user_emb(users_t) + 0.5 * x0_hat.detach()

            pos_i_emb = backbone.item_emb(pos_t)
            neg_i_emb = backbone.item_emb(neg_t)

            pos_scores = (fused_user_emb * pos_i_emb).sum(dim=1)
            neg_scores = (fused_user_emb * neg_i_emb).sum(dim=1)

            loss_bpr = bpr_loss(pos_scores, neg_scores)

            optim_back.zero_grad()
            loss_bpr.backward()
            optim_back.step()
            model_loss += loss_bpr.item()

        # evaluation
        recall, ndcg = evaluate_topk(
            backbone,
            dataset,
            dataset.social_adj,
            dataset.user_item_adj,
            device,
            k=cfg.topk[0],
            num_candidates=500
        )

        print(
            f"Epoch {epoch+1} | "
            f"BPR_loss {model_loss/iters:.4f} | "
            f"Diff_loss {diff_loss/iters:.6f} | "
            f"Recall@{cfg.topk[0]} {recall:.4f} "
            f"NDCG@{cfg.topk[0]} {ndcg:.4f}"
        )

        # save checkpoint
        torch.save({
            "backbone": backbone.state_dict(),
            "diffusion_model": diffusion.model.state_dict(),
            "diffusion_t_embed": diffusion.t_embed.state_dict(),
            "optim_back": optim_back.state_dict(),
            "optim_diff": optim_diff.state_dict(),
            "epoch": epoch + 1
        }, "checkpoint_final.pth")
        print("Checkpoint saved to checkpoint_final.pth")


def run_all(ratings_file, trusts_file, resume_checkpoint=None):
    cfg = Config()
    set_seed(cfg.random_seed)
    device = cfg.device

    dataset = DoubanDataset(ratings_file, trusts_file, seed=cfg.random_seed)
    backbone = SimpleDiffNetPP(dataset.num_users, dataset.num_items, emb_dim=cfg.emb_dim).to(device)
    diffusion = HiddenSpaceDiffusion(cfg.emb_dim, T=cfg.diffusion_T,
                                     beta_start=cfg.diffusion_beta_start,
                                     beta_end=cfg.diffusion_beta_end,
                                     device=device)

    # Pretrain
    pretrain_backbone(cfg, dataset, backbone, device)
    # Train diffusion
    train_diffusion(cfg, dataset, diffusion, backbone, device, iters=800)
    # Joint training
    joint_training(cfg, dataset, backbone, diffusion, device, resume_from=resume_checkpoint)

    # final eval
    recall, ndcg = evaluate_topk(backbone, dataset, dataset.social_adj, dataset.user_item_adj,
                                 device, k=cfg.topk[0], num_candidates=500)
    print("Final Recall@{0}: {1:.4f}, NDCG@{0}: {2:.4f}".format(cfg.topk[0], recall, ndcg))


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 3:
        print("Usage: python src/train.py path/to/ratings.txt path/to/trusts.txt [resume_checkpoint]")
    else:
        resume_ckpt = sys.argv[3] if len(sys.argv) > 3 else None
        run_all(sys.argv[1], sys.argv[2], resume_checkpoint=resume_ckpt)
