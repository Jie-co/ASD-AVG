
import argparse
import glob
import math
import os
import random
import time
import warnings

import numpy as np
import torch

from ASD_Aware_Learning import ASD
from dataLoader import train_loader, val_loader
from utils.tools import init_args


seed = 42


def set_seed(seed=42):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def seed_worker(worker_id):
    worker_seed = seed + worker_id
    np.random.seed(worker_seed)
    random.seed(worker_seed)
    torch.manual_seed(worker_seed)


generator = torch.Generator()
generator.manual_seed(seed)


def update_status(epoch, args, model):
    if epoch < args.epochs_warmup:
        lr, selection, temp = args.lr_warmup, "random", args.temp_init
        for param in model.model.PolicyNet.parameters():
            param.requires_grad = False

    elif epoch < args.epochs_warmup + args.epochs_joint:
        lr = args.lr_joint
        selection = "gumbel-softmax"
        temp = args.temp_init * math.exp(-args.eta * (epoch - args.epochs_warmup))
        for param in model.model.PolicyNet.parameters():
            param.requires_grad = True

    else:
        lr = args.lr_fine
        selection = "gumbel-softmax"
        temp = args.temp_init * math.exp(-args.eta * (epoch - args.epochs_warmup))
        for param in model.model.PolicyNet.parameters():
            param.requires_grad = True

    return lr, selection, temp


def main():
    warnings.filterwarnings("ignore")
    parser = argparse.ArgumentParser(description="Model Training")

    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--lr_warmup", type=float, default=0.001)
    parser.add_argument("--lr_joint", type=float, default=5e-4)
    parser.add_argument("--lr_fine", type=float, default=1e-5)
    parser.add_argument("--lrDecay", type=float, default=0.95)
    parser.add_argument("--eta", type=float, default=0.05)
    parser.add_argument("--temp_init", type=float, default=5.0)
    parser.add_argument("--epochs_warmup", type=int, default=10)
    parser.add_argument("--epochs_joint", type=int, default=15)
    parser.add_argument("--epochs_fine", type=int, default=10)
    parser.add_argument("--maxEpoch", type=int, default=35)
    parser.add_argument("--testInterval", type=int, default=1)
    parser.add_argument("--batchSize", type=int, default=2000)
    parser.add_argument("--nDataLoaderThread", type=int, default=64)
    parser.add_argument("--dataPathAVA", type=str, default="/mnt/sdb2/lsj/Four_work/Light-ASD-main/AVA/")
    parser.add_argument("--savePath", type=str, default="/mnt/sdb2/lsj/Four_work/TCSVT/exp")
    parser.add_argument("--evalDataType", type=str, default="val")
    parser.add_argument("--downloadAVA", action="store_true")
    parser.add_argument("--evaluation", action="store_true")
    parser.add_argument('--use_weight_loss', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--use_history_state', type=lambda x: x.lower() == 'true', default=True)
    parser.add_argument("--Lambda", type=float, default=4e-3)
    parser.add_argument(
        "--evalModel",
        type=str,
        default="/mnt/sdb2/lsj/Four_work/TCSVT/weights/best_alpha0.8.model",
    )

    args = init_args(parser.parse_args())

    print("Resume training:", args.resume)

    trainLoader = None

    if not args.evaluation:
        dataset = train_loader(
            trialFileName=args.trainTrialAVA,
            audioPath=os.path.join(args.audioPathAVA, "train"),
            visualPath=os.path.join(args.visualPathAVA, "train"),
            **vars(args),
        )

        trainLoader = torch.utils.data.DataLoader(
            dataset,
            batch_size=1,
            shuffle=True,
            num_workers=args.nDataLoaderThread,
            pin_memory=True,
            persistent_workers=args.nDataLoaderThread > 0,
            worker_init_fn=seed_worker,
            generator=generator,
        )

    dataset = val_loader(
        trialFileName=args.evalTrialAVA,
        audioPath=os.path.join(args.audioPathAVA, args.evalDataType),
        visualPath=os.path.join(args.visualPathAVA, args.evalDataType),
        **vars(args),
    )

    valLoader = torch.utils.data.DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=args.nDataLoaderThread,
        pin_memory=True,
        persistent_workers=args.nDataLoaderThread > 0,
        worker_init_fn=seed_worker,
        generator=generator,
    )

    model = ASD(opt=args, lrDecay=args.lrDecay)

    if args.evaluation:
        model.loadParameters(args.evalModel)

        mAP, visual_usage = model.evaluate_network(
            loader=valLoader,
            selection="gumbel-softmax",
            temp=args.temp_init,
            **vars(args),
        )
 

        print("\n" + "=" * 85)
        print(f"mAP: {mAP:.2f}% | Visual Usage Rate: {visual_usage:.2f}%")
        print("=" * 85)
        return

    model_files = sorted(
        glob.glob(os.path.join(args.modelSavePath, "model_0*.model"))
    ) if args.resume else []

    if model_files:
        latest_model = model_files[-1]
        epoch = int(os.path.splitext(os.path.basename(latest_model))[0][6:]) + 1
        model.loadParameters(latest_model)
        print("Resuming from:", latest_model)
    else:
        epoch = 1
        print("Starting training from scratch.")

    if epoch > args.maxEpoch:
        print("Training already reached maxEpoch =", args.maxEpoch)
        return

    os.makedirs(args.modelSavePath, exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.scoreSavePath)), exist_ok=True)

    best_mAP = 0.0

    if args.resume and os.path.exists(args.scoreSavePath):
        with open(args.scoreSavePath, "r", encoding="utf-8") as f:
            for line in f:
                if "mAP:" in line:
                    try:
                        value = float(line.split("mAP:")[1].split("%")[0])
                        best_mAP = max(best_mAP, value)
                    except (ValueError, IndexError):
                        pass

    with open(args.scoreSavePath, "a+", encoding="utf-8") as scoreFile:
        while True:
            lr, selection, temp = update_status(epoch, args, model)

            print(
                f"\nEpoch {epoch}/{args.maxEpoch} | "
                f"LR: {lr:.6e} | "
                f"Selection: {selection} | "
                f"Temp: {temp:.4f}"
            )

            loss, lr = model.train_network(
                epoch=epoch,
                loader=trainLoader,
                lr=lr,
                selection=selection,
                temp=temp,
            )

            if epoch % args.testInterval == 0:
                checkpoint = os.path.join(
                    args.modelSavePath,
                    "model_%04d.model" % epoch,
                )
                model.saveParameters(checkpoint)

                eval_selection = (
                    "random" if selection == "random"
                    else "gumbel-softmax"
                )

                mAP, visual_usage = model.evaluate_network(
                    loader=valLoader,
                    selection=eval_selection,
                    temp=temp,
                    **vars(args),
                )

                best_mAP = max(best_mAP, mAP)

                result = (
                    f"{time.strftime('%Y-%m-%d %H:%M:%S')} | "
                    f"Epoch {epoch:03d} | "
                    f"LR: {lr:.6e} | "
                    f"Loss: {loss:.5f} | "
                    f"mAP: {mAP:.2f}% | "
                    f"Best mAP: {best_mAP:.2f}% | "
                    f"VUR: {visual_usage:.2f}%"
                )

                print("\n" + "=" * 105)
                print(result)
                print("=" * 105)

                scoreFile.write(result + "\n")
                scoreFile.flush()

            if epoch >= args.maxEpoch:
                break

            epoch += 1

    print(f"\nTraining completed. Best mAP: {best_mAP:.2f}%")


if __name__ == "__main__":
    set_seed()
    main()
