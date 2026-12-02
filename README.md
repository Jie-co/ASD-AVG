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

 

Run from the repository root:

```bash
python train.py --dataPathAVA /path/to/AVA --savePath exp/asd_avg 
```

 

## Testing

Evaluate a supplied checkpoint on the AVA validation split:

```bash
python train.py --evaluation --dataPathAVA /path/to/AVA --savePath exp/eval --evalModel weights/best_alpha0.5.model 
```


Built on the work of [Light-ASD](https://github.com/Junhua-Liao/Light-ASD), [TalkNet](https://github.com/TaoRuijie/TalkNet-ASD), and [TS-TalkNet](https://github.com/Jiang-Yidi/TS-TalkNet). See [LICENSE](LICENSE) for the existing MIT license and attribution.
