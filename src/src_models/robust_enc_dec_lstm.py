import torch
import torch.nn as nn

from src_models.model_cfg import ModelCfg
from src_models.robust_concat_transformer import SimpleRobustVariableTokenizer


class RobustEncDecLSTM(nn.Module):
    """
    House-aware encoder-decoder LSTM with NaN-aware variable tokenization.

    This mirrors EncDecLSTM's overall forecasting structure while replacing raw
    past/future feature ingestion with the same missingness-aware front end used
    by the robust transformer family.
    """

    def __init__(
        self,
        n_enc_in: int,
        n_fut_in: int,
        n_house: int,
        cfg: ModelCfg,
        d_model: int = 256,
        dropout: float = 0.1,
        decoder_bidirectional: bool = False,
        n_enc_layers: int = 3,
        n_dec_layers: int = 3,
    ):
        super().__init__()
        assert d_model % 2 == 0, "d_model must be even for BiLSTM encoder."

        self.cfg = cfg
        self.d_model = d_model
        self.n_fut_in = n_fut_in
        self.decoder_bidirectional = decoder_bidirectional
        self.n_enc_layers = n_enc_layers
        self.n_dec_layers = n_dec_layers
        self.loss_name = cfg.loss_name

        self.past_tokenizer = SimpleRobustVariableTokenizer(
            n_vars=n_enc_in,
            d_model=d_model,
            var_hidden=cfg.dim_feedforward,
            selector_hidden=max(d_model, cfg.dim_feedforward // 2),
            dropout=dropout,
        )
        self.fut_tokenizer = SimpleRobustVariableTokenizer(
            n_vars=n_fut_in,
            d_model=d_model,
            var_hidden=cfg.dim_feedforward,
            selector_hidden=max(d_model, cfg.dim_feedforward // 2),
            dropout=dropout,
        )
        self.house_tokenizer = (
            SimpleRobustVariableTokenizer(
                n_vars=n_house,
                d_model=d_model,
                var_hidden=cfg.dim_feedforward,
                selector_hidden=max(d_model, cfg.dim_feedforward // 2),
                dropout=dropout,
            )
            if n_house > 0
            else None
        )

        self.enc_hidden_per_dir = d_model // 2
        self.enc_lstm = nn.LSTM(
            input_size=d_model,
            hidden_size=self.enc_hidden_per_dir,
            num_layers=n_enc_layers,
            batch_first=True,
            dropout=dropout if n_enc_layers > 1 else 0.0,
            bidirectional=True,
        )

        self.house_proj_enc = nn.Linear(d_model, d_model)

        dec_hidden = d_model
        self.dec_lstm = nn.LSTM(
            input_size=d_model,
            hidden_size=dec_hidden,
            num_layers=n_dec_layers,
            batch_first=True,
            dropout=dropout if n_dec_layers > 1 else 0.0,
            bidirectional=decoder_bidirectional,
        )

        dec_out_dim = dec_hidden * (2 if decoder_bidirectional else 1)
        if self.loss_name == "quantile":
            self.quantiles = cfg.quantiles
            out_dim = len(self.quantiles)
        elif self.loss_name == "da_ce":
            out_dim = int(getattr(cfg, "da_ce_num_bins", 0))
            if out_dim <= 0:
                raise ValueError("DA-CE requires cfg.da_ce_num_bins > 0 before model build.")
        else:
            out_dim = 1

        self.out = nn.Linear(dec_out_dim, out_dim)

        self._reset_parameters()

    def _reset_parameters(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def _encode_house(self, house_properties: torch.Tensor, batch_size: int, device: torch.device) -> torch.Tensor:
        if self.house_tokenizer is None:
            return torch.zeros(batch_size, self.d_model, device=device)
        return self.house_tokenizer(house_properties.unsqueeze(1)).squeeze(1)

    def forward(
        self,
        prev_target: torch.Tensor,
        prev_weather: torch.Tensor,
        prev_hvac_setpoint: torch.Tensor,
        fut_weather: torch.Tensor,
        fut_hvac_setpoint: torch.Tensor,
        house_properties: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, _ = prev_target.shape
        device = prev_target.device

        enc_feats = torch.cat(
            [
                prev_target.unsqueeze(-1),
                prev_weather,
                prev_hvac_setpoint,
            ],
            dim=-1,
        )
        enc_tok = self.past_tokenizer(enc_feats)

        house_context = self._encode_house(house_properties, batch_size, device)
        enc_tok = enc_tok + self.house_proj_enc(house_context).unsqueeze(1)

        _, (h_n, c_n) = self.enc_lstm(enc_tok)

        h_n = h_n.view(self.n_enc_layers, 2, batch_size, self.enc_hidden_per_dir)
        c_n = c_n.view(self.n_enc_layers, 2, batch_size, self.enc_hidden_per_dir)
        h_last = torch.cat([h_n[-1, 0], h_n[-1, 1]], dim=-1)
        c_last = torch.cat([c_n[-1, 0], c_n[-1, 1]], dim=-1)

        h0 = h_last
        c0 = c_last

        num_dirs_dec = 2 if self.decoder_bidirectional else 1
        num_layers_dirs = self.n_dec_layers * num_dirs_dec
        h0_dec = h0.unsqueeze(0).repeat(num_layers_dirs, 1, 1)
        c0_dec = c0.unsqueeze(0).repeat(num_layers_dirs, 1, 1)

        fut_cov = torch.cat([fut_weather, fut_hvac_setpoint], dim=-1)
        dec_tok = self.fut_tokenizer(fut_cov)
        dec_h, _ = self.dec_lstm(dec_tok, (h0_dec, c0_dec))

        if self.loss_name in {"quantile", "da_ce"}:
            return self.out(dec_h)
        return self.out(dec_h).squeeze(-1)
