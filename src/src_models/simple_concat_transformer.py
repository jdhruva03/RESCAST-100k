import torch
import torch.nn as nn

from typing import Optional
from src_models.model_cfg import ModelCfg


class SimpleEncDecTransformer(nn.Module):
    """
    Minimal encoder-decoder Transformer for:
      past:  prev_target + prev_weather + prev_hvac_setpoint
      future: fut_weather + fut_hvac_setpoint
      optional: house_properties -> prepended "house token" to encoder sequence

    Inputs:
      prev_target:        [B, Lc]
      prev_weather:       [B, Lc, W]
      prev_hvac_setpoint: [B, Lc, H]
      fut_weather:        [B, Lf, W]
      fut_hvac_setpoint:  [B, Lf, H]
      house_properties:   [B, P] or None

    Output:
      y_pred:             [B, Lf]
    """

    def __init__(self, n_past_in: int, n_fut_in: int, n_house: Optional[int], cfg: ModelCfg):
        super().__init__()
        self.cfg = cfg

        self.loss_name = cfg.loss_name

        # Defining head first 
        if self.loss_name == "quantile":
            self.quantiles = cfg.quantiles # List of quantiles to predict, e.g., [0.05, 0.15, ..., 0.95]
            print(f"Model configured for quantile regression with quantiles: {self.quantiles}")
            out_dim = len(self.quantiles)
            print(f"Output layer will have {out_dim} dimensions for quantile regression.")
            self.out = nn.Linear(cfg.d_model, out_dim)
        elif self.loss_name == "da_ce":
            out_dim = int(getattr(cfg, "da_ce_num_bins", 0))
            if out_dim <= 0:
                raise ValueError("DA-CE requires cfg.da_ce_num_bins > 0 before model build.")
            print(f"Model configured for DA-CE with {out_dim} bins.")
            self.out = nn.Linear(cfg.d_model, out_dim)
        else:
            self.out = nn.Linear(cfg.d_model, 1)

        # feature -> token
        self.past_proj = nn.Linear(n_past_in, cfg.d_model)
        self.fut_proj  = nn.Linear(n_fut_in,  cfg.d_model)
        # self.past_proj = nn.Linear(4, cfg.d_model)
        # self.fut_proj  = nn.Linear(3,  cfg.d_model)


        self.house_proj = nn.Linear(n_house, cfg.d_model) if (n_house or 0) > 0 else None

        # simplest positional encoding: learned position embeddings
        self.enc_pos_emb = nn.Embedding(cfg.max_len, cfg.d_model)
        self.dec_pos_emb = nn.Embedding(cfg.max_len, cfg.d_model)

        # (optional but often helps) token norm
        self.enc_in_norm = nn.LayerNorm(cfg.d_model)
        self.dec_in_norm = nn.LayerNorm(cfg.d_model)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=cfg.d_model,
            nhead=cfg.nhead,
            dim_feedforward=cfg.dim_feedforward,
            dropout=cfg.dropout,
            batch_first=True,
            norm_first=True,
        )
        dec_layer = nn.TransformerDecoderLayer(
            d_model=cfg.d_model,
            nhead=cfg.nhead,
            dim_feedforward=cfg.dim_feedforward,
            dropout=cfg.dropout,
            batch_first=True,
            norm_first=True,
        )

        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=cfg.enc_layers)
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=cfg.dec_layers)

        # === Attention capture hooks (last encoder layer) ===
        # --- Hook state is disabled by default to avoid changing normal behavior. ---
        self._capture_last_encoder_attn_enabled = False
        self._capture_last_encoder_attn_sum: Optional[torch.Tensor] = None   # [H, K, K] on CPU
        self._capture_last_encoder_attn_count: int = 0
        self._last_encoder_attn_shape: Optional[tuple[int, int, int]] = None
        self._capture_last_encoder_attn_shape_mismatch_warned = False
        self._last_encoder_attn_pre_hook_handle = None
        self._last_encoder_attn_fwd_hook_handle = None
        self._register_last_encoder_attn_hooks()

        # self.out = nn.Linear(cfg.d_model, 1)

        self._reset_parameters()

    def _reset_parameters(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    @staticmethod
    def _causal_mask(L: int, device: torch.device) -> torch.Tensor:
        # additive mask: -inf above diagonal
        return torch.triu(torch.full((L, L), float("-inf"), device=device), diagonal=1)

    # === Attention capture hooks (last encoder layer) ===
    def _register_last_encoder_attn_hooks(self) -> None:
        # --- Register hooks once on the last encoder self-attention block. ---
        if not hasattr(self.encoder, "layers") or len(self.encoder.layers) == 0:
            return
        last_encoder_layer = self.encoder.layers[-1]
        self_attn = last_encoder_layer.self_attn

        self._last_encoder_attn_pre_hook_handle = self_attn.register_forward_pre_hook(
            self._last_encoder_attn_pre_hook,
            with_kwargs=True,
        )
        self._last_encoder_attn_fwd_hook_handle = self_attn.register_forward_hook(
            self._last_encoder_attn_forward_hook
        )

    def _last_encoder_attn_pre_hook(self, module, args, kwargs):
        # --- Ask MHA to return per-head weights only while capture is enabled. ---
        if not self._capture_last_encoder_attn_enabled:
            return None

        next_kwargs = dict(kwargs) if kwargs is not None else {}
        next_kwargs["need_weights"] = True
        next_kwargs["average_attn_weights"] = False
        return args, next_kwargs

    def _last_encoder_attn_forward_hook(self, module, inputs, output) -> None:
        # --- Accumulate batch-summed attention maps [B, H, K, K] -> [H, K, K]. ---
        if not self._capture_last_encoder_attn_enabled:
            return

        attn_weights = None
        if isinstance(output, tuple) and len(output) > 1:
            attn_weights = output[1]

        if attn_weights is None:
            return

        if attn_weights.dim() == 3:
            # Fallback path if averaged weights are returned unexpectedly.
            attn_weights = attn_weights.unsqueeze(1)

        if attn_weights.dim() != 4:
            return

        batch_count = int(attn_weights.shape[0])
        if batch_count == 0:
            return

        batch_sum = attn_weights.detach().float().sum(dim=0).cpu()  # [H, K, K]
        batch_shape = tuple(batch_sum.shape)

        if self._capture_last_encoder_attn_sum is None:
            self._capture_last_encoder_attn_sum = batch_sum
            self._last_encoder_attn_shape = batch_shape
            self._capture_last_encoder_attn_count = batch_count
            return

        if batch_shape != self._last_encoder_attn_shape:
            if not self._capture_last_encoder_attn_shape_mismatch_warned:
                print(
                    f"[AttentionCapture] Skipping attention batch due to shape mismatch: "
                    f"expected={self._last_encoder_attn_shape}, got={batch_shape}"
                )
                self._capture_last_encoder_attn_shape_mismatch_warned = True
            return

        self._capture_last_encoder_attn_sum += batch_sum
        self._capture_last_encoder_attn_count += batch_count

    def enable_last_encoder_attn_capture(self, enabled: bool = True, reset: bool = True) -> None:
        # --- Public API for test-time capture control. ---
        self._capture_last_encoder_attn_enabled = bool(enabled)
        if enabled and reset:
            self.reset_last_encoder_attn_capture()

    def reset_last_encoder_attn_capture(self) -> None:
        # --- Clear running sums/counts accumulated over test batches. ---
        self._capture_last_encoder_attn_sum = None
        self._capture_last_encoder_attn_count = 0
        self._last_encoder_attn_shape = None
        self._capture_last_encoder_attn_shape_mismatch_warned = False

    def get_last_encoder_attn_average(self) -> Optional[dict]:
        # --- Return averaged per-head map [H, K, K] and sample count. ---
        if self._capture_last_encoder_attn_sum is None or self._capture_last_encoder_attn_count <= 0:
            return None
        avg_attention = self._capture_last_encoder_attn_sum / float(self._capture_last_encoder_attn_count)
        return {
            "avg_attention": avg_attention,
            "num_samples": int(self._capture_last_encoder_attn_count),
        }

    def forward(
        self,
        prev_target: torch.Tensor,          # [B, Lc]
        prev_weather: torch.Tensor,         # [B, Lc, W]
        prev_hvac_setpoint: torch.Tensor,   # [B, Lc, H]
        fut_weather: torch.Tensor,          # [B, Lf, W]
        fut_hvac_setpoint: torch.Tensor,    # [B, Lf, H]
        house_properties: Optional[torch.Tensor] = None,  # [B, P]
    ) -> torch.Tensor:
        B, Lc0 = prev_target.shape
        Lf = fut_weather.size(1)
        device = prev_target.device

        # ---- encoder tokens (past) ----
        enc_feats = torch.cat(
            [
            prev_target.unsqueeze(-1), 
            prev_weather,
            # prev_weather[:, :, [0]],  # select only outdoor temp
            prev_hvac_setpoint
            ],
            dim=-1,
        )  # [B, Lc0, 1+W+H]
        enc_tok = self.past_proj(enc_feats)  # [B, Lc0, D]

        # ---- optional house token prepended ----
        if self.house_proj is not None and house_properties is not None:
            house_tok = self.house_proj(house_properties).unsqueeze(1)  # [B,1,D]
            enc_tok = torch.cat([house_tok, enc_tok], dim=1)            # [B,1+Lc0,D]

        Lc = enc_tok.size(1)

        # ---- decoder tokens (future known covariates) ----
        dec_feats = torch.cat(
            [
            fut_weather,
            # fut_weather[:, :, [0]],  # select only outdoor temp 
            fut_hvac_setpoint
            ], 
            dim=-1)  # [B,Lf,W+H]
        dec_tok = self.fut_proj(dec_feats)                               # [B,Lf,D]

        # ---- add learned positional embeddings ----
        enc_pos = torch.arange(Lc, device=device).unsqueeze(0).expand(B, Lc)   # [B,Lc]
        dec_pos = torch.arange(Lf, device=device).unsqueeze(0).expand(B, Lf)   # [B,Lf]
        enc_tok = self.enc_in_norm(enc_tok + self.enc_pos_emb(enc_pos))
        dec_tok = self.dec_in_norm(dec_tok + self.dec_pos_emb(dec_pos))

        # ---- transformer ----
        mem = self.encoder(enc_tok)  # [B,Lc,D]
        # tgt_mask = self._causal_mask(Lf, device=device)  # [Lf,Lf]
        # dec_states = self.decoder(tgt=dec_tok, memory=mem, tgt_mask=tgt_mask)  # [B,Lf,D]
        dec_states = self.decoder(tgt=dec_tok, memory=mem)  # [B,Lf,D] Note: no causal mask over future covariates since they are known in advance

        # ---- output ----
        # y = self.out(dec_states).squeeze(-1)  # [B,Lf]

        # Output depending on loss type
        if self.loss_name in {"quantile", "da_ce"}:
            y = self.out(dec_states)  # [B, Lf, num_quantiles]
        else:
            y = self.out(dec_states).squeeze(-1)  # [B, Lf]

        return y
