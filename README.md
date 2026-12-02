# Listen to Decide When to Look: Efficient Audio-Visual Active Speaker Detection



## Training

Install compatible **PyTorch, torchvision, and torchaudio** packages for your CUDA environment, then install the remaining dependencies (Python 3.9+):

```bash
pip install numpy scipy pandas opencv-python python_speech_features soundfile tqdm matplotlib
```

Prepare AVA data using the [Light-ASD](https://github.com/Junhua-Liao/Light-ASD) conventions:

```text
AVA/
├── csv/             # train_loader.csv, val_loader.csv, val_orig.csv
├── clips_audios/    # train/ and val/: <video_id>/<entity_id>.wav
└── clips_videos/    # train/ and val/: <video_id>/<entity_id>/*.jpg
```

Prepare enrollment speech following [TS-TalkNet](https://github.com/Jiang-Yidi/TS-TalkNet), organized as `<split>/<video_id>/<entity_id>/*.wav`. Before running:

- Set `device` in `ASD_Aware_Learning.py` to your GPU (currently `cuda:2`; use `cuda:0` for one GPU).
- Set `self.enroll_speech_folder` in both loaders in `dataLoader.py` to your training and validation enrollment directories.

Run from the repository root:

```bash
python train.py --dataPathAVA /path/to/AVA --savePath exp/asd_avg 
```

Training uses random visual selection during warm-up, then learns the gating policy with joint training and fine-tuning. The current defaults run 35 epochs: warm-up at epochs 1–9, joint training at 10–24, and fine-tuning at 25–35, with learning rates `0.001`, `0.0005`, and `0.00001`. These retain the existing script settings; the manuscript instead specifies a 10/15/10 schedule and a warm-up learning rate of `0.0001`.

The gating loss uses `Lambda=0.004` and `alpha=0.5`. To train the alpha = 0.8 variant, change the default `alpha` in `ASD.compute_wt` to `0.8`. Training saves checkpoints to `exp/asd_avg/model/` and metrics to `exp/asd_avg/score.txt`. Add `--resume` to reload the latest model weights and continue at the next epoch; optimizer state is not restored.

## Testing

Evaluate a supplied checkpoint on the AVA validation split:

```bash
python train.py --evaluation --dataPathAVA /path/to/AVA --savePath exp/eval --evalModel weights/best_alpha0.5.model 
```


Built on the work of [Light-ASD](https://github.com/Junhua-Liao/Light-ASD), [TalkNet](https://github.com/TaoRuijie/TalkNet-ASD), and [TS-TalkNet](https://github.com/Jiang-Yidi/TS-TalkNet). See [LICENSE](LICENSE) for the existing MIT license and attribution.
