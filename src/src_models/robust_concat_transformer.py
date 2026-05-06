import torch
import torch.nn as nn

from typing import Optional
from src_models.model_cfg import ModelCfg


class ScalarVariableEncoder(nn.Module):
    """
    Encodes each scalar variable independently using:
      input = [value_filled, observed_mask]
    where:
      value_filled = 0 if missing
      observed_mask = 1 if present else 0

    Input:
      x: [B, L, C]
      obs_mask: [B, L, C]  (1 = observed, 0 = missing)

    Output:
      e: [B, L, C, D]
    """

    def __init__(self, d_model: int, hidden_dim: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, d_model),
        )

    def forward(self, x: torch.Tensor, obs_mask: torch.Tensor) -> torch.Tensor:
        # fill missing values with 0; mask tells model whether 0 is real or imputed
        x_filled = torch.where(obs_mask > 0, x, torch.zeros_like(x))
        inp = torch.stack([x_filled, obs_mask], dim=-1)  # [B, L, C, 2]
        return self.net(inp)  # [B, L, C, D]


class MaskedVariableSelection(nn.Module):
    """
    Variable selection over per-variable embeddings.

    Given:
      var_emb: [B, L, C, D]
      raw_x:   [B, L, C]
      obs_mask:[B, L, C]

    Produces:
      tok:     [B, L, D]

    Design:
      - build selection logits from [value_filled, observed_mask] plus variable embeddings
      - masked softmax so unavailable vars get zero weight
      - weighted sum over variables
    """

    def __init__(self, d_model: int, selector_hidden: int, dropout: float):
        super().__init__()
        self.score_net = nn.Sequential(
            nn.Linear(d_model + 2, selector_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(selector_hidden, 1),
        )
        self.out_norm = nn.LayerNorm(d_model)

    @staticmethod
    def _masked_softmax(logits: torch.Tensor, mask: torch.Tensor, dim: int) -> torch.Tensor:
        """
        logits: [..., C]
        mask:   [..., C] with 1 for valid, 0 for invalid
        """
        very_neg = torch.finfo(logits.dtype).min
        masked_logits = logits.masked_fill(mask <= 0, very_neg)
        weights = torch.softmax(masked_logits, dim=dim)
        # in case all vars are missing at a timestep, softmax can become undefined numerically.
        # renormalize safely.
        weights = weights * mask
        denom = weights.sum(dim=dim, keepdim=True).clamp_min(1e-8)
        weights = weights / denom
        return weights

    def forward(
        self,
        var_emb: torch.Tensor,   # [B, L, C, D]
        raw_x: torch.Tensor,     # [B, L, C]
        obs_mask: torch.Tensor,  # [B, L, C]
    ) -> torch.Tensor:
        x_filled = torch.where(obs_mask > 0, raw_x, torch.zeros_like(raw_x))
        selector_inp = torch.cat(
            [
                var_emb,
                x_filled.unsqueeze(-1),
                obs_mask.unsqueeze(-1),
            ],
            dim=-1,
        )  # [B, L, C, D+2]

        logits = self.score_net(selector_inp).squeeze(-1)  # [B, L, C]
        weights = self._masked_softmax(logits, obs_mask, dim=-1)  # [B, L, C]

        tok = (weights.unsqueeze(-1) * var_emb).sum(dim=2)  # [B, L, D]
        tok = self.out_norm(tok)
        return tok


class VariableSelectionTokenizer(nn.Module):
    """
    Full front-end:
      scalar variables -> per-variable embeddings -> masked variable selection -> token per timestep

    Input:
      x: [B, L, C] with NaNs allowed to indicate missingness

    Output:
      tok: [B, L, D]
    """

    def __init__(
        self,
        n_vars: int,
        d_model: int,
        var_hidden: int,
        selector_hidden: int,
        dropout: float,
    ):
        super().__init__()
        self.n_vars = n_vars
        self.d_model = d_model

        self.scalar_encoder = ScalarVariableEncoder(
            d_model=d_model,
            hidden_dim=var_hidden,
            dropout=dropout,
        )

        self.selector = MaskedVariableSelection(
            d_model=d_model,
            selector_hidden=selector_hidden,
            dropout=dropout,
        )

        # learned identity for each variable
        self.var_id_emb = nn.Embedding(n_vars, d_model)

        # optional post-mix refinement
        self.refine = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )
        self.refine_norm = nn.LayerNorm(d_model)

    @staticmethod
    def _build_missing_mask(x: torch.Tensor) -> torch.Tensor:
        # 1 where observed, 0 where missing
        return torch.isfinite(x).to(x.dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, L, C], may contain NaNs for missing values
        """
        B, L, C = x.shape
        device = x.device
        assert C == self.n_vars, f"Expected {self.n_vars} vars, got {C}"

        obs_mask = self._build_missing_mask(x)  # [B, L, C]
        var_emb = self.scalar_encoder(x, obs_mask)  # [B, L, C, D]

        var_ids = torch.arange(C, device=device)
        var_emb = var_emb + self.var_id_emb(var_ids).unsqueeze(0).unsqueeze(0)  # [B, L, C, D]

        tok = self.selector(var_emb, x, obs_mask)  # [B, L, D]

        refined = self.refine(tok)
        tok = self.refine_norm(tok + refined)
        return tok


class SimpleRobustVariableTokenizer(nn.Module):
    """
    Simpler robust tokenizer for local robust models.

    Design:
      - encode each variable independently from [value_filled, observed_mask]
      - masked mean-pool over variables
      - single output LayerNorm

    This removes learned variable selection, variable-ID embeddings, and the
    post-mix refinement block to reduce optimization burden.
    """

    def __init__(
        self,
        n_vars: int,
        d_model: int,
        var_hidden: int,
        selector_hidden: int,
        dropout: float,
    ):
        super().__init__()
        del selector_hidden  # Kept in signature for drop-in compatibility at call sites.
        self.n_vars = n_vars
        self.d_model = d_model
        self.scalar_encoder = ScalarVariableEncoder(
            d_model=d_model,
            hidden_dim=var_hidden,
            dropout=dropout,
        )
        self.out_norm = nn.LayerNorm(d_model)

    @staticmethod
    def _build_missing_mask(x: torch.Tensor) -> torch.Tensor:
        return torch.isfinite(x).to(x.dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, L, C], may contain NaNs for missing values
        """
        _, _, C = x.shape
        assert C == self.n_vars, f"Expected {self.n_vars} vars, got {C}"

        obs_mask = self._build_missing_mask(x)  # [B, L, C]
        var_emb = self.scalar_encoder(x, obs_mask)  # [B, L, C, D]

        weights = obs_mask.unsqueeze(-1)
        tok = (var_emb * weights).sum(dim=2)  # [B, L, D]
        denom = obs_mask.sum(dim=2, keepdim=True).clamp_min(1.0)
        tok = tok / denom
        return self.out_norm(tok)


class RobustEncDecTransformer(nn.Module):
    """
    Encoder-decoder Transformer with masked variable-selection front-end.

    Recommended usage for missing-covariate robustness:
      - during training, randomly mask subsets of covariates by setting them to NaN
      - this model will infer missingness internally from non-finite values

    Inputs:
      prev_target:        [B, Lc]
      prev_weather:       [B, Lc, W]
      prev_hvac_setpoint: [B, Lc, H]
      fut_weather:        [B, Lf, W]
      fut_hvac_setpoint:  [B, Lf, H]
      house_properties:   [B, P] or None

    Output:
      y_pred:             [B, Lf]            if point forecast
                         [B, Lf, Q]         if quantile forecast
    """

    def __init__(self, n_past_in: int, n_fut_in: int, n_house: Optional[int], cfg: ModelCfg):
        super().__init__()
        self.cfg = cfg
        self.loss_name = cfg.loss_name
        self.use_static_house_token = bool((n_house or 0) > 0 and getattr(cfg, "use_static_house_token", True))

        # Output head
        if self.loss_name == "quantile":
            self.quantiles = cfg.quantiles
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

        # Variable-selection tokenizers
        # These replace the old past_proj / fut_proj
        self.past_tokenizer = SimpleRobustVariableTokenizer(
            n_vars=n_past_in,
            d_model=cfg.d_model,
            var_hidden=cfg.dim_feedforward,
            selector_hidden=max(cfg.d_model, cfg.dim_feedforward // 2),
            dropout=cfg.dropout,
        )
        self.fut_tokenizer = SimpleRobustVariableTokenizer(
            n_vars=n_fut_in,
            d_model=cfg.d_model,
            var_hidden=cfg.dim_feedforward,
            selector_hidden=max(cfg.d_model, cfg.dim_feedforward // 2),
            dropout=cfg.dropout,
        )

        # Optional house token (NaN-aware for masked house features)
        self.house_tokenizer = (
            SimpleRobustVariableTokenizer(
                n_vars=n_house,
                d_model=cfg.d_model,
                var_hidden=cfg.dim_feedforward,
                selector_hidden=max(cfg.d_model, cfg.dim_feedforward // 2),
                dropout=cfg.dropout,
            )
            if self.use_static_house_token
            else None
        )

        # Learned temporal position embeddings
        self.enc_pos_emb = nn.Embedding(cfg.max_len, cfg.d_model)
        self.dec_pos_emb = nn.Embedding(cfg.max_len, cfg.d_model)

        # Token norms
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

        self._reset_parameters()

    def _reset_parameters(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)

    @staticmethod
    def _causal_mask(L: int, device: torch.device) -> torch.Tensor:
        return torch.triu(torch.full((L, L), float("-inf"), device=device), diagonal=1)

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

        # ---- encoder features (past) ----
        # Shape: [B, Lc, 1 + W + H]
        enc_feats = torch.cat(
            [
                prev_target.unsqueeze(-1),
                prev_weather,
                prev_hvac_setpoint,
            ],
            dim=-1,
        )

        # Variable-selection tokenizer -> [B, Lc, D]
        enc_tok = self.past_tokenizer(enc_feats)

        # ---- optional house token prepended ----
        # if self.house_tokenizer is not None and house_properties is not None:
        #     # Treat static features as a single-timestep variable set so NaNs are handled
        #     # through the same observed-mask path as time-varying covariates.
        #     house_tok = self.house_tokenizer(house_properties.unsqueeze(1))  # [B, 1, D]
        #     enc_tok = torch.cat([enc_tok, house_tok], dim=1)            # [B, Lc+1, D]

        Lc = enc_tok.size(1)

        # ---- decoder features (future known covariates) ----
        # Shape: [B, Lf, W + H]
        dec_feats = torch.cat(
            [
                fut_weather,
                fut_hvac_setpoint,
            ],
            dim=-1,
        )

        # Variable-selection tokenizer -> [B, Lf, D]
        dec_tok = self.fut_tokenizer(dec_feats)



        # ---- add learned temporal position embeddings ----
        enc_pos = torch.arange(Lc, device=device).unsqueeze(0).expand(B, Lc)  # [B, Lc]
        dec_pos = torch.arange(Lf, device=device).unsqueeze(0).expand(B, Lf)  # [B, Lf]

        enc_tok = self.enc_in_norm(enc_tok + self.enc_pos_emb(enc_pos))
        dec_tok = self.dec_in_norm(dec_tok + self.dec_pos_emb(dec_pos))

        # ---- transformer ----
        mem = self.encoder(enc_tok)  # [B, Lc, D]

        # No causal mask on decoder self-attention because decoder inputs are only known future covariates
        dec_states = self.decoder(tgt=dec_tok, memory=mem)  # [B, Lf, D]

        # ---- output ----
        if self.loss_name in {"quantile", "da_ce"}:
            y = self.out(dec_states)  # [B, Lf, Q]
        else:
            y = self.out(dec_states).squeeze(-1)  # [B, Lf]

        return y
