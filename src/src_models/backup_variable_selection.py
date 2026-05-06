import torch
import torch.nn as nn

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
