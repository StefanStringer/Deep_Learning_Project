from torch.nn import Sequential
from torch import nn
from torch.nn import TransformerEncoder
import torch

"""
miniVLA(nn.Module)
│
├── vision_encoder
│
├── state_encoder
│
├── language_encoder
│   ├── token_embedding
│   ├── position_embedding
│   └── transformer
│
├── fusion
│
├── joint_head
│
└── gripper_head
"""
class miniVLA(nn.Module):
    def __init__(self, vocab_size=512, d_model=128):
        super().__init__()

        self.vision_encoder = Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(128 * 1 * 1, d_model),
        )

        self.state_encoder = Sequential(
            # 9+9 states
            nn.LayerNorm(18),
            nn.Linear(18, d_model),
            nn.ReLU(),
        )

        self.token_embedding = nn.Embedding(vocab_size, d_model,padding_idx=0)
        #max_length = 128
        self.position_embedding = nn.Embedding(128, d_model)

        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=4, dim_feedforward=2*d_model, batch_first=True)

        self.language_encoder = TransformerEncoder(encoder_layer, num_layers=2)

        self.fusion = Sequential(
            nn.Linear(d_model * 3, d_model),
            nn.ReLU(),
        )

        self.joint_head = Sequential(
            # 7 joints with 8 horizon
            nn.Linear(d_model, 8*7),
        )

        self.gripper_head = Sequential(
            nn.Linear(d_model, 8*1),
        )

    def forward(self, image, state, input_ids, attention_mask):
        # image: [B, 3, 128, 128]
        # state: [B, 18]
        # input_ids: [B, L]
        # attention_mask: [B, L]

        vision_feat = self.vision_encoder(image)
        state_feat = self.state_encoder(state)

        token_emb = self.token_embedding(input_ids)
        position_ids = torch.arange(input_ids.size(1), device=input_ids.device).unsqueeze(0).expand_as(input_ids)
        position_emb = self.position_embedding(position_ids)

        language_feat = self.language_encoder(token_emb + position_emb, src_key_padding_mask=~attention_mask.bool())
        language_feat = language_feat[:, 0, :]

        fused_feat = self.fusion(torch.cat([vision_feat, state_feat, language_feat], dim=-1))

        joint_actions = self.joint_head(fused_feat).reshape(-1, 8, 7)
        gripper_actions = self.gripper_head(fused_feat).reshape(-1, 8, 1)
        gripper_logits = self.gripper_head(fused_feat)

        return {
            "joint_actions": joint_actions,
            "gripper_actions": gripper_actions,
            "gripper_logits": gripper_logits
        }