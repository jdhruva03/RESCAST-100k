from dataclasses import dataclass, field

# ---------------------------
# ModelsCFG
# ---------------------------
@dataclass
class ModelCfg:
    d_model: int = 256
    nhead: int = 8
    enc_layers: int = 3
    dec_layers: int = 2
    dim_feedforward: int = 512
    dropout: float = 0.
    context_len: int = 384  # default; used for past window
    pred_len: int = 96  # default; used for learned queries
    
    patch_len: int = 12 # unused I think
    
    batch_size: int = 128  # default; used for learned queries
    model_name: str = "transformer"
    do_mask_training: bool = False
    nan_fill_value: float = -1.0
    residual_connection: bool = False
    use_endogenous_house_path: bool = False
    use_exogenous_context: bool = True
    use_static_house_token: bool = True
    endog_path: str = "lstm"
    temporal_pool_len: int = 0
    
    # Loss configuration
    loss_name: str = "mse"  # "mse", "quantile", "physics_hybrid", or "da_ce"
    quantiles: list[float] = field(
        default_factory=lambda: [
            0.05, 0.15, 0.25, 0.35, 0.45,
            0.55, 0.65, 0.75, 0.85, 0.95
        ]
    )
    quantile_latent_dim: int = 32
    da_ce_sigma_bins: float = 1.0
    da_ce_num_bins: int = 0

    # Physics-hybrid loss and model settings
    physics_lambda_data: float = 1.0
    physics_lambda_rollout: float = 0.5
    physics_lambda_direction: float = 0.2
    physics_lambda_param_reg: float = 1e-4

    physics_latent_dim: int = 32
    physics_dt_hours: float = 0.25  # 15-min step
    physics_temp_tau: float = 0.5
    physics_cold_ref_c: float = -5.0
    physics_cold_tau: float = 3.0
    physics_enable_non_temp_fallback: bool = True

    # For positional encoding
    max_len: int = 512
    
