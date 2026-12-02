# ASD-AVG

## Listen to Decide When to Look: Efficient Audio-Visual Active Speaker Detection


PyTorch implementation of **ASD-AVG**, an active speaker detection framework with adaptive visual gating.

> **Listen to decide when to look.** Use current audio cues and historical audio-visual states to decide when fresh visual evidence is needed.

[Overview](#overview) · [Results](#results) · [Setup](#setup) · [Data](#data-preparation) · [Evaluation](#evaluation) · [Training](#training)

## Overview

Active speaker detection determines whether a visible person is speaking. ASD-AVG learns to allocate visual evidence selectively while retaining temporal audio context.

The framework contains three components:

- **Feature extraction:** causal audio and visual encoders, together with a speaker encoder for enrollment speech.
- **Adaptive visual gating:** a lightweight policy network uses the current audio representation and the previous recurrent state to make a binary decision. Training uses straight-through Gumbel-Softmax; evaluation uses argmax.
- **Activity detection:** an LSTM integrates audio, speaker, and gated visual features to predict frame-level speaking activity. A boundary-aware gating penalty encourages visual usage near activity transitions.

This version implements **serial gating with zero-filled skipped visual features**. The first frame always uses visual evidence. Parallel gating, feature reuse, and learnable replacement embeddings are not included.

## Results

Results reported in Table I of the accompanying manuscript on AVA-ActiveSpeaker:

| Method | Parameters (M) | FLOPs (G) | mAP (%) | Visual encoder usage rate (%) |
| :--- | ---: | ---: | ---: | ---: |
| ASD-AV (without AVG) | 1.2 | 0.153 | 92.6 | 100.0 |
| ASD-AVG (alpha = 0.5) | 1.2 | 0.050 | 91.4 | 28.3 |
| ASD-AVG (alpha = 0.8) | 1.2 | 0.018 | 89.3 | 7.8 |

These are manuscript results, not measurements rerun with this checkout. The supplied `ASD_Model.forward` computes visual features for the full sequence before applying the gate. It therefore evaluates feature gating, but does not itself skip visual encoder execution. The FLOPs and edge-device speedups reported in the manuscript should not be interpreted as measured runtime savings of this forward path.

## Setup

Run commands from the repository root. Python 3.9 or newer is required by the argument parser. Install mutually compatible builds of PyTorch, torchvision, and torchaudio for your CUDA environment, followed by the packages used by the data and evaluation code:

```bash
pip install numpy scipy pandas opencv-python python_speech_features soundfile tqdm matplotlib
```

The exact training environment is not pinned in this checkout. The manuscript reports experiments on an NVIDIA L40S with 48 GB memory. Dataset preprocessing also uses FFmpeg and command-line download/extraction utilities.

Before running:

1. Set `device` in `ASD_Aware_Learning.py` to your available GPU. It currently uses `torch.device("cuda:2")`; on a single-GPU machine, use `cuda:0`.
2. Set `self.enroll_speech_folder` in both `train_loader` and `val_loader` in `dataLoader.py` to your training and validation enrollment directories.
3. Pass your dataset and output locations explicitly with `--dataPathAVA` and `--savePath`.

## Data preparation

Prepare AVA face crops, audio clips, and annotations using the conventions of [Light-ASD](https://github.com/Junhua-Liao/Light-ASD). The expected layout is:

```text
AVA/
├── csv/
│   ├── train_loader.csv
│   ├── val_loader.csv
│   └── val_orig.csv
├── clips_audios/
│   ├── train/<video_id>/<entity_id>.wav
│   └── val/<video_id>/<entity_id>.wav
└── clips_videos/
    ├── train/<video_id>/<entity_id>/*.jpg
    └── val/<video_id>/<entity_id>/*.jpg
```

Loader files use tab-separated records containing the entity ID, frame count, frame rate, and frame labels. Preserve the upstream annotation ordering: evaluation associates predictions with the rows of `val_orig.csv`.

Prepare enrollment speech following [TS-TalkNet](https://github.com/Jiang-Yidi/TS-TalkNet). Each enrollment split should contain:

```text
enrollment_split/
└── <video_id>/
    └── <entity_id>/
        └── *.wav
```

The loader samples one enrollment recording per entity. If none is found, it supplies a zero waveform; this does not disable the speaker encoder.

Preprocessing helpers are provided in `utils/tools.py`. The `--downloadAVA` argument in the current training entry point does not invoke these helpers, so prepare the data before starting training or evaluation.

## Evaluation

Two checkpoints are included:

| Checkpoint | Configuration indicated by filename |
| :--- | :--- |
| `weights/best_alpha0.5.model` | alpha = 0.5 |
| `weights/best_alpha0.8.model` | alpha = 0.8 |

After completing the setup and data configuration, evaluate on the validation split:

```bash
python train.py --evaluation \
  --dataPathAVA /path/to/AVA \
  --savePath exps/eval_alpha05 \
  --evalDataType val \
  --evalModel weights/best_alpha0.5.model \
  --nDataLoaderThread 4
```

To evaluate the second checkpoint, use `--evalModel weights/best_alpha0.8.model` and a separate output directory.

Evaluation prints mAP and visual usage, and writes `val_res.csv` under `--savePath`. It invokes `utils/get_ava_active_speaker_performance.py` to compute AVA mAP. Visual usage includes the mandatory first frame, which is counted as using visual evidence.

## Training

Train with boundary-aware gating loss and historical state enabled:

```bash
python train.py \
  --dataPathAVA /path/to/AVA \
  --savePath exps/asd_avg \
  --nDataLoaderThread 4 \
  --use_weight_loss \
  --use_history_state true \
  --Lambda 0.004 \
  --lr_warmup 0.0001
```

The command explicitly sets the warm-up learning rate reported in the manuscript; the source default is `0.001`.

| Setting | Current implementation |
| :--- | :--- |
| Warm-up | Random visual selection with probability 0.5; policy parameters frozen |
| Joint training | Learned Gumbel-Softmax policy; learning rate `0.0005` |
| Fine-tuning | Learned policy; learning rate `0.00001` |
| Temperature | Initial value 5.0; exponential decay coefficient 0.05 |
| Gating loss | `Lambda = 0.004`, `mu = 5`, `alpha = 0.5` |
| Training length | 35 epochs by default |

`alpha` is currently a default argument of `ASD.compute_wt`, not a command-line option. To train the alpha = 0.8 variant, change that default to `0.8` before launching a separate experiment. `--batchSize` controls the loader's approximate frame budget, not the number of clips in a conventional minibatch.

The scheduler uses strict `<` comparisons with epoch numbering starting at 1: its defaults run warm-up at epochs 1–9, joint training at 10–24, and fine-tuning at 25–35. Exact reproduction of the manuscript's 10/15/10 schedule requires aligning these boundaries. The supplied training entry point also does not automatically load `speaker_pretrain/pretrain.model`.

Training outputs are written to:

```text
exps/asd_avg/
├── model/model_XXXX.model
├── score.txt
└── val_res.csv
```

To continue from the latest saved model, repeat the training command with `--resume`. This restores model parameters and infers the next epoch from the filename; optimizer state is not restored.

## Repository structure

```text
.
├── train.py                    # Training and evaluation entry point
├── ASD_Aware_Learning.py        # Optimization, gating loss, evaluation, checkpoints
├── dataLoader.py               # AVA clips and enrollment speech loading
├── loss.py                     # Activity classification loss
├── model/
│   ├── Model.py                # Serial visual gating and recurrent detection
│   ├── Encoder.py           # Causal audio and visual encoders
│   └── Learnspeakerencoder.py  # Lightweight speaker encoder
├── utils/                      # AVA preprocessing and evaluation utilities
├── weights/                    # ASD checkpoints
└── speaker_pretrain/           # Speaker pretraining checkpoint
```

## Citation

Please cite *Listen to Decide When to Look: Efficient Audio-Visual Active Speaker Detection* when using this work. Final bibliographic metadata and the public paper link will be added when available.

## Acknowledgments

This project builds on the active speaker detection research ecosystem, including [Light-ASD](https://github.com/Junhua-Liao/Light-ASD), [TalkNet](https://github.com/TaoRuijie/TalkNet-ASD), and [TS-TalkNet](https://github.com/Jiang-Yidi/TS-TalkNet). The AVA preprocessing code credits [active-speakers-context](https://github.com/fuankarion/active-speakers-context).

## License

See [LICENSE](LICENSE). The existing MIT license includes the original Light-ASD copyright notice, which is retained.

