"""python -m src.tabx_maicc.dagger {verify-coach,preflight,run,resume}"""

import os

from .config import arguments


def main():
    args, cfg = arguments()
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    import torch.distributed as dist

    from ..__main__ import initialize
    from .pipeline import run

    device, rank, world = initialize(args.device)
    try:
        run(args, cfg, device, rank, world)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
