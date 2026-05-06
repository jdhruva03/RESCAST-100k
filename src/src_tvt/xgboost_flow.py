import numpy as np

def train_xgboost_flow(model, loaders, device, model_name, model_cfg, run_eval_fn):
    """
    Handles the batch-based training logic for XGBoost.
    """
    print(f"--- Starting XGBoost Training Flow ---")
    
    # 1. Aggregate Training Data
    all_X, all_y = [], []
    print("Collecting and flattening training data...")
    for batch_num, batch in enumerate(loaders["train"]):
        X_flat = model._flatten_inputs(
            batch["prev_target"], batch["prev_weather"], 
            batch["prev_hvac_setpoint"], batch["fut_weather"], 
            batch["fut_hvac_setpoint"], batch.get("house_properties")
        )
        all_X.append(X_flat)
        all_y.append(batch["target"].detach().cpu().numpy())
        
        if (batch_num % 500) == 0:
            print(f"Processing batch {batch_num}...", flush=True)
    
    X_train = np.concatenate(all_X, axis=0)
    y_train = np.concatenate(all_y, axis=0)

    # 2. Fit the model
    print(f"Fitting XGBoost on {X_train.shape[0]} samples...")
    model.model.fit(X_train, y_train)

    # 3. Validation
    print("Evaluating on Validation Set...")
    val_metrics = run_eval_fn(model, loaders["val"], device, model_name=model_name, model_cfg=model_cfg)
    
    # 4. Final Test
    print("Evaluating on Test Set...")
    test_metrics = run_eval_fn(model, loaders["test"], device, model_name=model_name, model_cfg=model_cfg)
    
    return model
