import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import math
import numpy as np
import matplotlib.pyplot as plt
import os
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import optuna
from gpu_utils import get_trial_device, release_trial_gpu

def get_enhanced_lr_scheduler(optimizer, total_epochs, min_lr, initial_lr):

    warmup_epochs = int(total_epochs * 0.1)

    def lr_lambda(epoch):
        if epoch < warmup_epochs:

            return min_lr / initial_lr + (1 - min_lr / initial_lr) * epoch / warmup_epochs
        else:

            progress = (epoch - warmup_epochs) / (total_epochs - warmup_epochs)
            return min_lr / initial_lr + (1 - min_lr / initial_lr) * 0.5 * (1 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda), warmup_epochs

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.2, max_len=1000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model).float()
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):

        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)

class LearnablePositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.2, max_len=300):
        super(LearnablePositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        self.position_embeddings = nn.Parameter(torch.zeros(1, max_len, d_model))

        self._init_weights()

    def _init_weights(self):

        position = torch.arange(0, self.position_embeddings.size(1)).unsqueeze(1).float()
        div_term = torch.exp(torch.arange(0, self.position_embeddings.size(2), 2).float() *
                            (-math.log(10000.0) / self.position_embeddings.size(2)))
        pe = torch.zeros_like(self.position_embeddings[0])
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.position_embeddings.data.copy_(pe.unsqueeze(0))

    def forward(self, x):
        x = x + self.position_embeddings[:, :x.size(1), :]
        return self.dropout(x)

class MultiScaleTransformerFeatureExtractor(nn.Module):
    def __init__(self, input_dim=1, d_model=64, nhead=4, num_layers=2, dim_feedforward=128, dropout=0.2,
                 kernel_sizes=None):
        super(MultiScaleTransformerFeatureExtractor, self).__init__()

        if kernel_sizes is None:
            kernel_sizes = [3, 11, 25]

        self.conv_scales = nn.ModuleList()
        for kernel_size in kernel_sizes:
            padding = kernel_size // 2
            self.conv_scales.append(self._create_conv_block(input_dim, d_model//4, kernel_size, padding))

        self.embedding = nn.Linear(input_dim, d_model//4)
        self.norm = nn.LayerNorm(d_model//4)
        self.pos_encoder = LearnablePositionalEncoding(d_model//4, dropout)
        encoder_layer = nn.TransformerEncoderLayer(d_model//4, nhead, dim_feedforward, dropout, batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers)

        self.fusion_attention = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.fusion_norm = nn.LayerNorm(d_model)
        self.fusion_feedforward = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model)
        )
        self.final_norm = nn.LayerNorm(d_model)

        self.dropout = nn.Dropout(dropout)
        self.output_projection = nn.Linear(d_model, d_model)

    def _create_conv_block(self, in_channels, out_channels, kernel_size, padding):

        return nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size=kernel_size, padding=padding),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=3, stride=1, padding=1)
        )

    def forward(self, x):

        batch_size, seq_len, _ = x.shape

        x_conv = x.permute(0, 2, 1)

        conv_features = []
        for conv_block in self.conv_scales:
            features = conv_block(x_conv)

            features = features.permute(0, 2, 1)
            conv_features.append(features)

        trans_features = self.embedding(x)
        trans_features = self.norm(trans_features)
        trans_features = self.pos_encoder(trans_features)
        trans_features = self.transformer_encoder(trans_features)

        combined_features = torch.cat(conv_features + [trans_features], dim=2)

        attn_output, _ = self.fusion_attention(
            combined_features, combined_features, combined_features
        )
        combined_features = combined_features + self.dropout(attn_output)
        combined_features = self.fusion_norm(combined_features)

        ff_output = self.fusion_feedforward(combined_features)
        combined_features = combined_features + self.dropout(ff_output)
        combined_features = self.final_norm(combined_features)

        global_features = combined_features.mean(dim=1)

        output = self.output_projection(global_features)

        return output

class MultiScaleTransformerRegressor(nn.Module):
    def __init__(self, feature_extractor, output_size=1):
        super(MultiScaleTransformerRegressor, self).__init__()
        self.feature_extractor = feature_extractor

        d_model = feature_extractor.output_projection.out_features

        self.regressor_head = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, output_size)
        )

    def forward(self, x):
        features = self.feature_extractor(x)
        output = self.regressor_head(features)
        return output.squeeze(-1)

def weighted_log_mse_loss(pred, target, small_value_weight=2.0, threshold=5.0):

    squared_error = (pred - target) ** 2

    weights = torch.ones_like(target)
    weights[target < threshold] = small_value_weight

    weighted_squared_error = weights * squared_error

    return weighted_squared_error.mean()

def huber_loss(pred, target, delta=1.0):

    abs_error = torch.abs(pred - target)
    quadratic = torch.min(abs_error, torch.tensor(delta, device=abs_error.device))
    linear = abs_error - quadratic
    return (0.5 * quadratic ** 2 + delta * linear).mean()

def objective_transformer_wrapper(trial, X_opt_train, y_opt_train, X_opt_val, y_opt_val, device,
                                 initial_lr, min_lr, tuning_epochs, batch_size, **hyperparams):

    if 'ff_multiplier' in hyperparams and 'd_model' in hyperparams:
        d_model = hyperparams['d_model']
        ff_multiplier = hyperparams['ff_multiplier']

        hyperparams['dim_feedforward'] = int(d_model * ff_multiplier)

        del hyperparams['ff_multiplier']

    val_loss, model = objective_transformer(
        trial, X_opt_train, y_opt_train, X_opt_val, y_opt_val, device,
        initial_lr, min_lr, tuning_epochs, batch_size,
        **hyperparams
    )

    trial.set_user_attr("model_info", (val_loss, model))
    return val_loss

def objective_transformer(trial, X_train_folds, y_train_folds, X_val_folds, y_val_folds, device,
                         initial_lr, min_lr, tuning_epochs, batch_size,
                         **hyperparams):

    trial_device, gpu_id = get_trial_device(trial)
    print(f"Trial {trial.number} 使用设备: {trial_device}")

    try:

        d_model = hyperparams.get('d_model')
        nhead = hyperparams.get('nhead')
        num_layers = hyperparams.get('num_layers')
        dim_feedforward = hyperparams.get('dim_feedforward')
        dropout = hyperparams.get('dropout')
        weight_decay = hyperparams.get('weight_decay')
        grad_accum_steps = hyperparams.get('grad_accum_steps')

        kernel_config = hyperparams.get('kernel_config', 'default')
        if kernel_config == 'small':
            kernel_sizes = [3, 5, 7]
        elif kernel_config == 'medium':
            kernel_sizes = [7, 15, 25]
        elif kernel_config == 'large':
            kernel_sizes = [15, 31, 51]
        elif kernel_config == 'hybrid':
            kernel_sizes = [5, 15, 41]
        else:
            kernel_sizes = [3, 11, 25]

        loss_type = trial.suggest_categorical('loss_type', ['huber'])

        if loss_type == 'weighted_log_mse':

            small_value_weight = trial.suggest_float('small_value_weight', 1.5, 3.0)
            threshold = trial.suggest_float('threshold', 3.5, 5.5)

            def criterion(pred, target):
                return weighted_log_mse_loss(pred, target, small_value_weight, threshold)

        elif loss_type == 'huber':

            delta = trial.suggest_float('delta', 0.5, 2.0)

            def criterion(pred, target):
                return huber_loss(pred, target, delta)
        else:

            criterion = nn.MSELoss()

        fold_val_losses = []

        for fold_idx in range(len(X_train_folds)):
            X_train = X_train_folds[fold_idx]
            y_train = y_train_folds[fold_idx]
            X_val = X_val_folds[fold_idx]
            y_val = y_val_folds[fold_idx]

            feature_extractor = MultiScaleTransformerFeatureExtractor(
                input_dim=1,
                d_model=d_model,
                nhead=nhead,
                num_layers=num_layers,
                dim_feedforward=dim_feedforward,
                dropout=dropout,
                kernel_sizes=kernel_sizes
            ).to(trial_device)

            model = MultiScaleTransformerRegressor(feature_extractor).to(trial_device)

            optimizer = optim.AdamW(model.parameters(), lr=initial_lr, weight_decay=weight_decay)

            scheduler, _ = get_enhanced_lr_scheduler(optimizer, tuning_epochs, min_lr, initial_lr)

            X_train_tensor = torch.tensor(X_train, dtype=torch.float32).unsqueeze(2).to(trial_device)
            y_train_tensor = torch.tensor(y_train, dtype=torch.float32).to(trial_device)
            train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
            train_loader = DataLoader(train_dataset, batch_size=min(batch_size, len(X_train)), shuffle=True)

            X_val_tensor = torch.tensor(X_val, dtype=torch.float32).unsqueeze(2).to(trial_device)
            y_val_tensor = torch.tensor(y_val, dtype=torch.float32).to(trial_device)

            for epoch_num in range(tuning_epochs):
                model.train()
                running_loss = 0.0

                for i, (X_batch, y_batch) in enumerate(train_loader):
                    outputs = model(X_batch)
                    loss = criterion(outputs, y_batch)

                    loss = loss / grad_accum_steps
                    loss.backward()

                    if (i + 1) % grad_accum_steps == 0 or i == len(train_loader) - 1:

                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                        optimizer.step()
                        optimizer.zero_grad()

                    running_loss += loss.item() * grad_accum_steps

                scheduler.step()

            model.eval()
            with torch.no_grad():
                val_outputs = model(X_val_tensor)
                val_loss = criterion(val_outputs, y_val_tensor).item()

            fold_val_losses.append(val_loss)

            del model, feature_extractor, optimizer, scheduler
            del X_train_tensor, y_train_tensor, X_val_tensor, y_val_tensor
            torch.cuda.empty_cache()

        avg_val_loss = sum(fold_val_losses) / len(fold_val_losses)

        trial.set_user_attr('fold_losses', fold_val_losses)

        return avg_val_loss, None

    finally:

        release_trial_gpu(gpu_id)
        torch.cuda.empty_cache()

def train_model_on_outer_fold(X_train, y_train, device, transformer_params,
                             initial_lr, min_lr, epochs, batch_size):

    d_model = transformer_params['d_model']
    nhead = transformer_params['nhead']
    num_layers = transformer_params['num_layers']

    kernel_config = transformer_params.get('kernel_config', 'default')
    if kernel_config == 'small':
        kernel_sizes = [3, 5, 7]
    elif kernel_config == 'medium':
        kernel_sizes = [7, 15, 25]
    elif kernel_config == 'large':
        kernel_sizes = [15, 31, 51]
    elif kernel_config == 'hybrid':
        kernel_sizes = [5, 15, 41]
    else:
        kernel_sizes = [3, 11, 25]

    if 'ff_multiplier' in transformer_params and 'd_model' in transformer_params:

        dim_feedforward = int(d_model * transformer_params['ff_multiplier'])
    else:

        dim_feedforward = transformer_params.get('dim_feedforward', 2048)

    dropout = transformer_params['dropout']
    weight_decay = transformer_params['weight_decay']
    grad_accum_steps = transformer_params.get('grad_accum_steps', 1)

    transformer_params['kernel_sizes'] = kernel_sizes

    feature_extractor = MultiScaleTransformerFeatureExtractor(
        input_dim=1,
        d_model=d_model,
        nhead=nhead,
        num_layers=num_layers,
        dim_feedforward=dim_feedforward,
        dropout=dropout,
        kernel_sizes=kernel_sizes
    ).to(device)

    model = MultiScaleTransformerRegressor(feature_extractor).to(device)

    criterion = nn.MSELoss()
    optimizer = optim.AdamW(model.parameters(), lr=initial_lr, weight_decay=weight_decay)
    scheduler, warmup_epochs = get_enhanced_lr_scheduler(optimizer, epochs, min_lr, initial_lr)

    X_train_tensor = torch.tensor(X_train, dtype=torch.float32).unsqueeze(2).to(device)
    y_train_tensor = torch.tensor(y_train, dtype=torch.float32).to(device)
    train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
    train_loader = DataLoader(train_dataset, batch_size=min(batch_size, len(X_train)), shuffle=True)

    metrics_history = {
        'epoch': [],
        'train_loss': [],
        'train_mse': [],
        'train_r2': [],
        'train_rmse': [],
        'train_mae': []
    }

    lr_history = {
        'epoch': [],
        'learning_rate': []
    }

    for epoch_num in range(epochs):
        model.train()
        running_loss = 0.0

        for i, (X_batch, y_batch) in enumerate(train_loader):
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)

            loss = loss / grad_accum_steps
            loss.backward()

            if (i + 1) % grad_accum_steps == 0 or i == len(train_loader) - 1:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                optimizer.zero_grad()

            running_loss += loss.item() * grad_accum_steps

        current_lr = optimizer.param_groups[0]['lr']
        scheduler.step()

        model.eval()
        with torch.no_grad():
            train_outputs = model(X_train_tensor)
            train_preds = train_outputs.cpu().numpy()
            train_loss = criterion(train_outputs, y_train_tensor).item()
            train_mse = mean_squared_error(y_train, train_preds)
            train_r2 = r2_score(y_train, train_preds)
            train_rmse = np.sqrt(train_mse)
            train_mae = mean_absolute_error(y_train, train_preds)

        metrics_history['epoch'].append(epoch_num + 1)
        metrics_history['train_loss'].append(train_loss)
        metrics_history['train_mse'].append(train_mse)
        metrics_history['train_r2'].append(train_r2)
        metrics_history['train_rmse'].append(train_rmse)
        metrics_history['train_mae'].append(train_mae)

        lr_history['epoch'].append(epoch_num + 1)
        lr_history['learning_rate'].append(current_lr)

        if (epoch_num + 1) % 10 == 0:
            print(f"Epoch {epoch_num+1}/{epochs}, Loss: {running_loss/len(train_loader):.6f}, MSE: {train_mse:.6f}, R²: {train_r2:.6f}, RMSE: {train_rmse:.6f}, MAE: {train_mae:.6f}, LR: {current_lr:.8f}")

    return model, metrics_history, lr_history

def optimize_transformer_hyperparameters(X_train_folds, y_train_folds, X_val_folds, y_val_folds,
                                       device, initial_lr, min_lr, tuning_epochs, batch_size,
                                       n_trials=30, n_jobs=1, output_dir=None):

    def objective(trial):

        transformer_params = {

            'd_model': trial.suggest_categorical('d_model', [1280]),
            'nhead': trial.suggest_categorical('nhead', [2, 4]),
            'num_layers':trial.suggest_categorical('num_layers', [1,2]),
            'ff_multiplier': trial.suggest_categorical('ff_multiplier', [2, 4]),
            'dropout': trial.suggest_float('dropout', 0.01, 0.15),
            'weight_decay': trial.suggest_float('weight_decay', 1e-6, 5e-5, log=True),
            'grad_accum_steps': trial.suggest_categorical('grad_accum_steps', [1]),
            'kernel_config': trial.suggest_categorical('kernel_config',
                                                     ['medium', 'large', 'hybrid']),

        }

        return objective_transformer_wrapper(
            trial,
            X_train_folds, y_train_folds, X_val_folds, y_val_folds,
            device, initial_lr, min_lr, tuning_epochs, batch_size,
            **transformer_params
        )

    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        log_file = os.path.join(output_dir, 'optimization_trials.csv')

        with open(log_file, 'w') as f:
            f.write("trial_id,d_model,nhead,num_layers,ff_multiplier,dropout,weight_decay,grad_accum_steps,kernel_config,val_loss\n")
    else:
        log_file = None

    def logging_callback(study, trial):
        if log_file:
            params = trial.params
            val_loss = trial.value

            with open(log_file, 'a') as f:
                f.write(f"{trial.number},{params['d_model']},{params['nhead']},{params['num_layers']},")
                f.write(f"{params['ff_multiplier']:.4f},{params['dropout']:.4f},{params['weight_decay']:.6f},")
                f.write(f"{params['grad_accum_steps']},\"{params['kernel_config']}\",{val_loss:.6f}\n")

    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=n_trials, n_jobs=n_jobs, callbacks=[logging_callback])

    best_params = study.best_params

    if 'ff_multiplier' in best_params and 'd_model' in best_params:
        d_model = best_params['d_model']
        ff_multiplier = best_params['ff_multiplier']
        best_params['dim_feedforward'] = int(d_model * ff_multiplier)

    if output_dir:
        with open(os.path.join(output_dir, 'best_hyperparameters.txt'), 'w') as f:
            f.write("Feature Engineering Best Hyperparameters:\n")
            for param_name, param_value in best_params.items():
                f.write(f"{param_name}: {param_value}\n")

    return best_params
