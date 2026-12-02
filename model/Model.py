import torch
import torch.nn as nn
import torch.nn.functional as F

from model.Encoder import audio_encoder, visual_encoder
from model.Learnspeakerencoder import TCNN


class PolicyNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(256, 256), nn.LeakyReLU(0.1, inplace=True), nn.BatchNorm1d(256), nn.Linear(256, 32), nn.LeakyReLU(0.1, inplace=True), nn.BatchNorm1d(32), nn.Linear(32, 2))

    def forward(self, x, temp):
        logits = self.net(x)
        if self.training:
            decision = F.gumbel_softmax(logits, tau=temp, hard=True, dim=-1)
        else:
            index = torch.argmax(logits, dim=-1)
            decision = F.one_hot(index, num_classes=2).to(dtype=logits.dtype)
        return decision


class Pose_LSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.rnn = nn.LSTM(input_size=256, hidden_size=128, num_layers=2, dropout=0.3, batch_first=True)
        self.rnn_drop_out = nn.Dropout(0.3)
        self.regressor = nn.Sequential(nn.Linear(128, 128), nn.LeakyReLU(0.1, inplace=True), nn.Linear(128, 2))

    def forward(self, visual_embed, audio_speaker_embed, decision=None, prev=None):
        if prev is not None:
            prev = tuple(state.transpose(1, 0).contiguous() for state in prev)
        visual_input = visual_embed if decision is None else visual_embed * decision[:, :, :1]
        fused = torch.cat((visual_input, audio_speaker_embed), dim=-1)
        output, hc = self.rnn(fused) if prev is None else self.rnn(fused, prev)
        prediction = self.regressor(self.rnn_drop_out(output))
        hc = tuple(state.transpose(1, 0).contiguous() for state in hc)
        return prediction, hc


class ASD_Model(nn.Module):
    def __init__(self, use_history_state=True, use_enrollment=True):
        super().__init__()
        self.visualEncoder = visual_encoder()
        self.audioEncoder = audio_encoder()
        self.PolicyNet = PolicyNet()
        self.Pose_LSTM = Pose_LSTM()
        self.use_enrollment = use_enrollment
        self.speaker_encoder = TCNN() if use_enrollment else None
        self.conv_speaker = nn.Conv1d(208, 128, 1) if use_enrollment else None
        self.use_history_state = use_history_state

    def train(self, mode=True):
        super().train(mode)
        if self.speaker_encoder is not None:
            self.speaker_encoder.eval()
        return self

    def forward_visual_frontend(self, x):
        batch_size, seq_len, width, height = x.shape
        x = x.view(batch_size, 1, seq_len, width, height)
        return self.visualEncoder((x / 255 - 0.4161) / 0.1688)

    def forward_audio_frontend(self, x):
        return self.audioEncoder(x.unsqueeze(1).transpose(2, 3))

    def forward_speaker_encoder(self, x):
        if self.speaker_encoder is None:
            raise RuntimeError("Speaker encoder is disabled")
        return self.speaker_encoder(x)

    def forward_pretrained_speaker_encoder(self, x):
        if self.speaker_encoder is None:
            raise RuntimeError("Speaker encoder is disabled")
        self.speaker_encoder.eval()
        with torch.no_grad():
            return self.speaker_encoder(x)

    def forward_audio_refspeaker_concat(self, audio_embed, speaker_embed):
        speaker_embed = speaker_embed.unsqueeze(1).expand(-1, audio_embed.shape[1], -1)
        fused = torch.cat((audio_embed, speaker_embed), dim=-1)
        return self.conv_speaker(fused.permute(0, 2, 1)).permute(0, 2, 1)

    def _make_decision(self, policy_input, temp, selection, p):
        if selection == "gumbel-softmax":
            decision = self.PolicyNet(policy_input.detach(), temp)
        elif selection == "random":
            use_visual = (torch.rand(policy_input.shape[0], 1, device=policy_input.device) < p).to(policy_input.dtype)
            decision = torch.cat((use_visual, 1.0 - use_visual), dim=-1)
        else:
            raise ValueError(f"Unsupported selection: {selection}")
        return decision.unsqueeze(1)

    def _forward_serial(self, visual_embed, audio_speaker_embed, hc, temp, selection, p):
        poses, decisions = [], []
        batch_size, seq_len, _ = audio_speaker_embed.shape
        hidden = audio_speaker_embed.new_zeros(batch_size, 128)

        for frame_idx in range(seq_len):
            visual_t = visual_embed[:, frame_idx:frame_idx + 1]
            audio_t = audio_speaker_embed[:, frame_idx:frame_idx + 1]
            if frame_idx == 0:
                pose, hc = self.Pose_LSTM(visual_t, audio_t, prev=hc)
            else:
                history = hidden if self.use_history_state else torch.zeros_like(hidden)
                policy_input = torch.cat((audio_speaker_embed[:, frame_idx], history), dim=-1)
                decision = self._make_decision(policy_input, temp, selection, p)
                pose, hc = self.Pose_LSTM(visual_t, audio_t, decision, hc)
                decisions.append(decision)
            poses.append(pose)
            hidden = hc[0][:, -1].contiguous()
        return poses, decisions, hc

    @staticmethod
    def _stack_policy_outputs(outputs, reference):
        return torch.cat(outputs, dim=1) if outputs else reference.new_empty(reference.shape[0], 0, 2)

    def forward(self, audioFeature, visualFeature, ref_speech=None, hc=None, temp=5, selection="gumbel-softmax", p=0.5):
        audio_embed = self.forward_audio_frontend(audioFeature[0])
        visual_embed = self.forward_visual_frontend(visualFeature[0])
        if self.use_enrollment:
            if ref_speech is None:
                raise ValueError("use_enrollment=True requires ref_speech")
            speaker_embed = self.forward_speaker_encoder(ref_speech[0])
            audio_speaker_embed = self.forward_audio_refspeaker_concat(audio_embed, speaker_embed)
        else:
            audio_speaker_embed = audio_embed

        poses, decisions, hc = self._forward_serial(visual_embed, audio_speaker_embed, hc, temp, selection, p)
        outsAV = torch.cat(poses, dim=1)
        decisions = self._stack_policy_outputs(decisions, visual_embed)
        return poses, decisions, outsAV, hc
