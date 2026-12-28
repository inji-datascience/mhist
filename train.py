"""Fine-tune a ResNet on MHIST with one of three label strategies.

hard      target = majority-vote label (0/1)                       <- baseline
soft      target = fraction of the 7 pathologists who chose SSA    (e.g. 5/7 = 0.714)
weighted  target = majority-vote label, loss weighted by agreement (unanimous images count more)

Saves val/test logits to results/<strategy>/seed<seed>.npz. evaluate.py does all the metrics.
"""
import argparse
import contextlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from data import MHISTDataset, describe, load_annotations, make_splits
from model import build_model


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--strategy", choices=["hard", "soft", "weighted"], required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--arch", choices=["resnet18", "resnet50"], default="resnet50")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--freeze-backbone", action="store_true")
    p.add_argument("--pretrained", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--annotations", default="data/mhist/annotations.csv")
    p.add_argument("--image-dir", default="data/mhist/images")
    p.add_argument("--out-dir", default="results")
    p.add_argument("--val-frac", type=float, default=0.15)
    p.add_argument("--split-seed", type=int, default=0, help="Fixed across training seeds.")
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--limit", type=int, default=0, help="Debug: use only N train images.")
    return p.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def predict_logits(model, loader, device, use_amp):
    model.eval()
    outs = []
    for x, *_ in loader:
        x = x.to(device, non_blocking=True)
        ctx = torch.autocast("cuda", dtype=torch.float16) if use_amp else contextlib.nullcontext()
        with ctx:
            z = model(x).squeeze(1)
        outs.append(z.float().cpu())
    return torch.cat(outs).numpy().astype(np.float64)


def main():
    args = parse_args()
    set_seed(args.seed)
    device = pick_device()
    use_amp = device.type == "cuda"
    print(f"device={device} strategy={args.strategy} seed={args.seed} arch={args.arch}")

    df = load_annotations(args.annotations)
    describe(df)
    train_df, val_df, test_df = make_splits(df, args.val_frac, args.split_seed)
    if args.limit:
        train_df = train_df.sample(min(args.limit, len(train_df)), random_state=0).reset_index(drop=True)
        val_df = val_df.head(max(args.limit // 4, 8)).reset_index(drop=True)
        test_df = test_df.head(max(args.limit // 2, 8)).reset_index(drop=True)
    print(f"split sizes: train={len(train_df)} val={len(val_df)} test={len(test_df)}")

    gen = torch.Generator().manual_seed(args.seed)
    kw = dict(num_workers=args.num_workers, pin_memory=device.type == "cuda")
    train_loader = DataLoader(
        MHISTDataset(train_df, args.image_dir, train=True),
        # drop_last avoids a size-1 final batch (BatchNorm needs >1), but never drop the only batch
        batch_size=args.batch_size, shuffle=True, drop_last=len(train_df) > args.batch_size,
        generator=gen, **kw,
    )
    val_loader = DataLoader(MHISTDataset(val_df, args.image_dir, train=False), batch_size=128, **kw)
    test_loader = DataLoader(MHISTDataset(test_df, args.image_dir, train=False), batch_size=128, **kw)

    model = build_model(args.arch, args.pretrained, args.freeze_backbone).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    mean_agree = float(train_df["agree"].mean())  # used to normalise weights to mean ~1

    best_auc, best_nll, best_epoch, best_state, history = -1.0, float("inf"), -1, None, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, total, count = time.time(), 0.0, 0
        for x, y, p, agree in train_loader:
            x, y, p, agree = (t.to(device, non_blocking=True) for t in (x, y, p, agree))
            target = p if args.strategy == "soft" else y
            weight = agree / mean_agree if args.strategy == "weighted" else torch.ones_like(y)

            ctx = torch.autocast("cuda", dtype=torch.float16) if use_amp else contextlib.nullcontext()
            with ctx:
                z = model(x).squeeze(1)
            loss = (F.binary_cross_entropy_with_logits(z.float(), target, reduction="none") * weight).mean()

            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total += loss.item() * len(y)
            count += len(y)
        sched.step()

        # Checkpoint selection always uses HARD validation labels, for every strategy.
        val_z = predict_logits(model, val_loader, device, use_amp)
        val_y = val_df["y"].values
        val_auc = float(roc_auc_score(val_y, val_z))
        val_nll = float(np.mean(np.logaddexp(0, val_z) - val_y * val_z))
        history.append(dict(epoch=epoch, train_loss=total / count, val_auc=val_auc, val_nll=val_nll))
        print(f"epoch {epoch:02d}  train_loss {total / count:.4f}  val_auc {val_auc:.4f}  "
              f"val_nll {val_nll:.4f}  ({time.time() - t0:.0f}s)")

        # Best val AUC; ties are broken by lower val NLL (same rule for every strategy).
        if (val_auc, -val_nll) > (best_auc, -best_nll):
            best_auc, best_nll, best_epoch = val_auc, val_nll, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    print(f"best epoch {best_epoch} (val_auc {best_auc:.4f}); computing final logits")
    val_z = predict_logits(model, val_loader, device, use_amp)
    test_z = predict_logits(model, test_loader, device, use_amp)

    out = Path(args.out_dir) / args.strategy
    out.mkdir(parents=True, exist_ok=True)
    np.savez(
        out / f"seed{args.seed}.npz",
        val_logits=val_z, val_y=val_df["y"].values,
        test_logits=test_z, test_y=test_df["y"].values,
        test_names=np.array(test_df["image"].tolist()),
        test_n_ssa=test_df["n_ssa"].values,
        best_epoch=best_epoch,
    )
    (out / f"seed{args.seed}_history.json").write_text(
        json.dumps(dict(args=vars(args), best_epoch=best_epoch, history=history), indent=2)
    )
    print(f"saved {out / f'seed{args.seed}.npz'}")


if __name__ == "__main__":
    main()
