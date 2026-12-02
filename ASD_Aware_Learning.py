
import os
import random
import subprocess
import sys
import time
from subprocess import PIPE

import numpy as np
import pandas
import torch
import torch.nn as nn
import torch.nn.functional as F
import tqdm

from loss import lossAV
from model.Model import ASD_Model


device = torch.device("cuda:2")
seed = 42

os.environ["PYTHONHASHSEED"] = str(seed)
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False


class ASD(nn.Module):
    def __init__(self, opt, lr=0.001, lrDecay=0.95):
        super().__init__()
        self.args = opt
        self.use_weight_loss = getattr(opt, "use_weight_loss", True)
        self.use_history_state = getattr(opt, "use_history_state", True)
        self.model = ASD_Model(
            use_history_state=self.use_history_state
        ).to(device)
        self.lossAV = lossAV().to(device)
        self.optim = torch.optim.Adam(self.parameters(), lr=lr)
        self.scheduler = torch.optim.lr_scheduler.StepLR(
            self.optim, step_size=1, gamma=lrDecay
        )

    def train_network(self, loader, epoch, lr, selection, temp, p=0.5, use_weight_loss=None):
        self.train()
        self.scheduler.step(epoch - 1)
        self.optim.param_groups[0]["lr"] = lr

        if use_weight_loss is None:
            use_weight_loss = self.use_weight_loss

        index, top1 = 0, 0.0
        loss_av_sum, loss_penalty_sum, loss_sum = 0.0, 0.0, 0.0

        for num, (audio_feature, visual_feature, ref_speech, labels) in enumerate(loader, start=1):
            audio_feature = audio_feature.to(device, non_blocking=True)
            visual_feature = visual_feature.to(device, non_blocking=True)
            ref_speech = ref_speech.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            self.optim.zero_grad(set_to_none=True)
            flat_labels = labels[0].reshape(-1)

            _, decisions, outputs_av, _ = self.model(
                audio_feature, visual_feature, ref_speech,
                hc=None, temp=temp, selection=selection, p=p,
            )

            use_visual = decisions[:, :, 0].float()

            if use_weight_loss:
                weights = self.compute_wt(labels)
                if use_visual.shape != weights.shape:
                    raise RuntimeError(
                        f"Decision and gating-weight shapes do not match: "
                        f"{use_visual.shape} vs {weights.shape}"
                    )
                penalty = (weights * use_visual).mean()
            else:
                penalty = use_visual.mean()

            loss_av, _, _, correct_num = self.lossAV(outputs_av, flat_labels)
            loss_penalty = self.args.Lambda * penalty
            total_loss = loss_av + loss_penalty

            total_loss.backward()
            self.optim.step()

            loss_av_sum += loss_av.detach().item()
            loss_penalty_sum += loss_penalty.detach().item()
            loss_sum += total_loss.detach().item()
            top1 += correct_num.detach().item()
            index += flat_labels.numel()

            sys.stderr.write(
                f"{time.strftime('%m-%d %H:%M:%S')} [{epoch:2d}] "
                f"LR: {lr:.6e} | "
                f"Progress: {100 * num / len(loader):.2f}% | "
                f"Loss: {loss_sum / num:.5f} | "
                f"LossAV: {loss_av_sum / num:.5f} | "
                f"Penalty: {loss_penalty_sum / num:.5f} | "
                f"ACC: {100 * top1 / index:.2f}%\r"
            )
            sys.stderr.flush()

        sys.stdout.write("\n")
        sys.stdout.flush()
        return loss_sum / num, lr

    def compute_wt(self, labels, mu=5, alpha=0.5):
        if labels.dim() == 3:
            labels = labels.squeeze(0)

        labels = labels.long()
        batch_size, num_frames = labels.shape

        padded_labels = F.pad(
            labels.unsqueeze(1).float(),
            pad=(mu, mu),
            mode="replicate",
        ).squeeze(1).long()

        boundary_count = torch.zeros(
            batch_size, num_frames, device=labels.device
        )

        for offset in range(1, mu + 1):
            left = padded_labels[:, mu - offset:mu - offset + num_frames]
            right = padded_labels[:, mu + offset:mu + offset + num_frames]
            boundary_count += (left != right).float()

        weights = 1.0 / (
            torch.log(boundary_count + 1.0) + 1.0 - alpha
        )
        return weights[:, 1:]

    def evaluate_network(self, loader, evalCsvSave, evalOrig, selection, temp, p=0.5, **kwargs):
        self.eval()
        pred_scores, decision_list = [], []

        with torch.no_grad():
            for audio_feature, visual_feature, ref_speech, labels in tqdm.tqdm(loader):
                audio_feature = audio_feature.to(device, non_blocking=True)
                visual_feature = visual_feature.to(device, non_blocking=True)
                ref_speech = ref_speech.to(device, non_blocking=True)

                _, decisions, outputs_av, _ = self.model(
                    audio_feature, visual_feature, ref_speech,
                    hc=None, temp=temp, selection=selection, p=p,
                )

                pred_scores.extend(self.lossAV(outputs_av))
                decisions_np = decisions[:, :, 0].detach().cpu().numpy()
                first_frame = np.ones(
                    (decisions_np.shape[0], 1), dtype=decisions_np.dtype
                )
                decisions_np = np.concatenate((first_frame, decisions_np), axis=1)
                decision_list.append(decisions_np.reshape(-1))

        if not decision_list:
            raise RuntimeError("Validation loader is empty.")

        visual_decisions = np.hstack(decision_list)
        visual_usage = float(np.mean(visual_decisions) * 100)

        with open(evalOrig, encoding="utf-8") as file:
            eval_lines = file.read().splitlines()[1:]

        if len(pred_scores) != len(eval_lines):
            raise RuntimeError(
                f"The number of prediction scores does not match the number of "
                f"evaluation samples: {len(pred_scores)} vs {len(eval_lines)}"
            )

        eval_labels = pandas.Series(["SPEAKING_AUDIBLE" for _ in eval_lines])
        scores = pandas.Series(pred_scores)
        eval_result = pandas.read_csv(evalOrig)
        eval_result["score"] = scores
        eval_result["label"] = eval_labels
        eval_result.drop(["label_id", "instance_id"], axis=1, inplace=True)
        eval_result.to_csv(evalCsvSave, index=False)

        command = (
            "python -O utils/get_ava_active_speaker_performance.py "
            f"-g {evalOrig} -p {evalCsvSave}"
        )

        result = subprocess.run(
            command,
            shell=True,
            stdout=PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
        )

        if result.returncode != 0:
            raise RuntimeError("AVA evaluation failed:\n" + result.stdout)

        try:
            mAP = float(result.stdout[-7:-2])
        except ValueError as exc:
            raise RuntimeError(
                "Unable to parse AVA mAP from evaluation output:\n"
                + result.stdout
            ) from exc

        return mAP, visual_usage

    def saveParameters(self, path):
        torch.save(self.state_dict(), path)

    def loadParameters(self, path):
        loaded_state = torch.load(path, map_location=device)

        if isinstance(loaded_state, dict) and "state_dict" in loaded_state:
            loaded_state = loaded_state["state_dict"]

        filtered_state = {}
        for name, parameter in loaded_state.items():
            name = name.replace("module.", "")
            if (
                name.endswith("total_ops")
                or name.endswith("total_params")
                or name.startswith("lossA.")
                or name.startswith("lossV.")
            ):
                continue
            filtered_state[name] = parameter

        missing_keys, unexpected_keys = self.load_state_dict(
            filtered_state, strict=False
        )

        important_missing_keys = [
            name for name in missing_keys
            if not name.endswith("total_ops")
            and not name.endswith("total_params")
        ]

        important_unexpected_keys = [
            name for name in unexpected_keys
            if not name.endswith("total_ops")
            and not name.endswith("total_params")
            and not name.startswith("lossA.")
            and not name.startswith("lossV.")
        ]

        if important_missing_keys:
            print("Missing model parameters:")
            for name in important_missing_keys:
                print(name)

        if important_unexpected_keys:
            print("Unexpected model parameters:")
            for name in important_unexpected_keys:
                print(name)
