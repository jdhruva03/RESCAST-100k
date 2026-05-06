import torch
import torch.nn as nn

from src_models.model_cfg import ModelCfg

class BaselineLSTM(nn.Module):
    """
    MODIFIED VERSION:
    - Matches the architecture from the paper's Figure 3.
    - A single LSTM reads the past sequence.
    - The *final* hidden state from the last layer is fed to a single fully connected layer.
    - The fully connected layer projects *directly* to the entire forecast horizon.
    - This is a Many-to-One -> One-to-Many architecture.

    Inputs:
      - prev_target:           [B, Lc]
      - prev_weather:          [B, Lc, W]
      - prev_hvac_setpoint:    [B, Lc, H]
      - fut_weather:           [B, Lf, W] (IGNORED)
      - fut_hvac_setpoint:     [B, Lf, H] (IGNORED)
      - house_properties:      [B, P] (IGNORED)

    __init__ args:
    - `n_fut_out` (new) is required for the output horizon length.
    - `n_fut_in`, `n_house`, `decoder_bidirectional`, `n_dec_layers` are IGNORED.

    # NOTE : Even though it takes all the inputs, only the target feature is used in the model as input.
    """

    def __init__(
        self,
        n_enc_in: int,          # Encoder Input 
        n_fut_out: int,         # The forecast horizon length (e.g., Lf)
        cfg: ModelCfg,
        d_hidden: int = 125,    # Paper's hidden size (125 neurons)
        dropout: float = 0.1,
        n_enc_layers: int = 3,  # Matches paper's 3 layers <- More like 3 lstm layers
    ):
        super().__init__()

        self.cfg = cfg
        self.d_hidden = d_hidden
        self.n_enc_layers = n_enc_layers
        self.n_fut_out = n_fut_out # Store the output horizon length
        self.loss_name = cfg.loss_name


        # ----- LSTM over past window (non-bidirectional) -----
        # This is the "LSTM" block from the diagram
        self.lstm = nn.LSTM(
            input_size=n_enc_in, # Univariate input (target lagged values)
            hidden_size=self.d_hidden,
            num_layers=self.n_enc_layers,
            batch_first=True,
            dropout=dropout if n_enc_layers > 1 else 0.0,
            bidirectional=False, # Paper's diagram is one-directional
        )

        # ----- Output projection -----
        # This is the "fully connected layer" from the diagram
        # It maps the *final* hidden state [B, d_hidden] to the *entire*
        # output horizon [B, n_fut_out]
        if self.loss_name == "quantile":
            self.quantiles = cfg.quantiles
            out_dim = self.n_fut_out * len(self.quantiles)
        elif self.loss_name == "da_ce":
            out_dim = self.n_fut_out * int(getattr(cfg, "da_ce_num_bins", 0))
            if out_dim <= 0:
                raise ValueError("DA-CE requires cfg.da_ce_num_bins > 0 before model build.")
        else:
            out_dim = self.n_fut_out

        self.out = nn.Linear(self.d_hidden, out_dim)

        self._reset_parameters()

    def _reset_parameters(self):
        # Xavier for linears; LSTM default init is fine
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(
        self,
        prev_target: torch.Tensor,        # [B, Lc]
        prev_weather: torch.Tensor,       # [B, Lc, W]
        prev_hvac_setpoint: torch.Tensor, # [B, Lc, H]
        fut_weather: torch.Tensor,        # [B, Lf, W] (IGNORED)
        fut_hvac_setpoint: torch.Tensor,  # [B, Lf, H] (IGNORED)
        house_properties: torch.Tensor,   # [B, P] (IGNORED)
    ) -> torch.Tensor:
        
        # ----- Build past sequence features -----
        # # This is the "input" from the diagram [t-lookback+1 ... t]
        # input_feats = torch.cat([
        #     prev_target.unsqueeze(-1),   # [B,Lc,1]
        #     prev_weather,                # [B,Lc,W]
        #     prev_hvac_setpoint           # [B,Lc,H]
        # ], dim=-1)                       # [B,Lc, n_enc_in]

        # Only use indices 0, 4, 5 from prev_weather (out_temp, diffuse solar rad, direct solar rad)
        input_feats = torch.cat([
            prev_target.unsqueeze(-1),      # [B,Lc,1]
            prev_weather[:, :, [0, 4, 5]],  # [B,Lc,3]
            prev_hvac_setpoint              # [B,Lc,2]
        ], dim=-1)                          # [B,Lc, n_enc_in]

        # ----- LSTM forward pass -----
        # We only care about the final hidden and cell states
        # h_n shape: [n_enc_layers, B, d_hidden]
        # c_n shape: [n_enc_layers, B, d_hidden]
        _, (h_n, c_n) = self.lstm(input_feats)

        # ----- Get final hidden state -----
        # Get the hidden state from the *last* layer
        # This is the input to the "fully connected layer"
        # final_hidden_state shape: [B, d_hidden]
        final_hidden_state = h_n[-1] 
        
        # ----- Project to output horizon -----
        # Project from [B, d_hidden] -> [B, n_fut_out]
        # This is the "output" from the diagram [t+1 ... t+horizon]
        y = self.out(final_hidden_state)

        if self.loss_name == "quantile":
            y = y.view(y.size(0), self.n_fut_out, len(self.quantiles))
        elif self.loss_name == "da_ce":
            y = y.view(y.size(0), self.n_fut_out, int(self.cfg.da_ce_num_bins))
        return y
