"""The explicit execution settings used by rounds 21, 22 and 29."""
PROTOCOL = dict(version='round32_aligned_execution_v2', cudnn_benchmark=False,
                cudnn_deterministic=True, cuda_matmul_allow_tf32=False,
                cudnn_allow_tf32=False, cpu_thread_limit=4)


def snapshot():
    import torch
    return dict(cudnn_benchmark=bool(torch.backends.cudnn.benchmark),
                cudnn_deterministic=bool(torch.backends.cudnn.deterministic),
                cuda_matmul_allow_tf32=bool(torch.backends.cuda.matmul.allow_tf32),
                cudnn_allow_tf32=bool(torch.backends.cudnn.allow_tf32),
                cpu_threads=int(torch.get_num_threads()))


def configure():
    """Set before any reconstruction/feature extraction/cost timing."""
    import torch
    before = snapshot()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return dict(protocol=PROTOCOL, before=before, applied=snapshot())
