class Config:
    device = "cuda" if __import__("torch").cuda.is_available() else "cpu"
    emb_dim = 64
    diffusion_T = 20
    diffusion_beta_start = 1e-4
    diffusion_beta_end = 0.02
    bpr_batch = 1024
    diff_batch = 2048
    lr_backbone = 1e-3
    lr_diff = 1e-3
    epochs_pretrain = 5
    epochs_joint = 10
    topk = [10, 20]
    random_seed = 42
