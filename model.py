import torch.nn as nn
import torch
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from scipy.stats import skew, kurtosis
from scipy.signal import find_peaks
import numpy as np

class LSTMClassifier(nn.Module):
    def __init__(self, input_dim, hidden_dims, num_classes, dropout=0.3):
        super(LSTMClassifier, self).__init__()

        self.lstm_layers = nn.ModuleList()
        prev_dim = input_dim

        # build each LSTM layer with its own hidden size
        for h_dim in hidden_dims:
            self.lstm_layers.append(
                nn.LSTM(prev_dim, h_dim, num_layers=1, batch_first=True)
            )
            prev_dim = h_dim

        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dims[-1], num_classes)

    def forward(self, x):
        out = x
        # pass through each LSTM layer in sequence
        for lstm in self.lstm_layers:
            out, _ = lstm(out)  
            # out has shape (batch_size, seq_len, current_hidden_dim)

        last_output = out[:, -1, :]  # shape (batch_size, hidden_dims[-1])
        dropped = self.dropout(last_output)
        logits = self.fc(dropped)
        return logits



class GRUClassifier(nn.Module):
    def __init__(self, input_dim, hidden_dims, num_classes, dropout=0.3):
        super(GRUClassifier, self).__init__()

        self.num_layers = len(hidden_dims)
        self.gru_layers = nn.ModuleList()

        # build each GRU layer with its own hidden size
        prev_dim = input_dim
        for h_dim in hidden_dims:
            self.gru_layers.append(
                nn.GRU(prev_dim, h_dim, num_layers=1, batch_first=True)
            )
            prev_dim = h_dim

        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dims[-1], num_classes)

    def forward(self, x):
        out = x
        # pass through each GRU layer in sequence
        for gru in self.gru_layers:
            out, _ = gru(out)

        # take the last timestep's hidden state from the final layer
        last_hidden = out[:, -1, :]  # shape (batch_size, hidden_dims[-1])
        dropped = self.dropout(last_hidden)
        logits = self.fc(dropped)
        return logits


class TransformerDecoderClassifier(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_classes, nhead=2, num_layers=1, dropout=0.5):
        super(TransformerDecoderClassifier, self).__init__()
        # Project input features to hidden_dim
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        
        decoder_layer = nn.TransformerDecoderLayer(d_model=hidden_dim, nhead=nhead, dropout=dropout, batch_first=False)
        self.transformer_decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)
        
        # Shape: (target_seq_len=1, 1, hidden_dim)
        self.cls_token = nn.Parameter(torch.randn(1, 1, hidden_dim))
        
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        batch_size = x.size(0)
        # Project input: shape becomes (batch_size, sequence_length, hidden_dim)
        memory = self.input_proj(x)
        # Transformer modules expect sequence-first shape: (sequence_length, batch_size, hidden_dim)
        memory = memory.transpose(0, 1)
        
        # Prepare target query for the decoder using the learned cls_token:
        # Expand cls_token along the batch dimension to shape (1, batch_size, hidden_dim)
        tgt = self.cls_token.expand(-1, batch_size, -1)
        
        # Pass through the transformer decoder. The decoder output has the same shape as the target input.
        decoder_out = self.transformer_decoder(tgt, memory)
        # Take the first (and only) token from the target sequence; shape: (batch_size, hidden_dim)
        out = decoder_out[0]
        
        # Apply dropout and the classification layer
        out = self.dropout(out)
        logits = self.fc(out)
        return logits

class TransformerDecoderClassifierWithStats(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_classes, nhead=8, num_layers=1, dropout=0.1):
        super(TransformerDecoderClassifierWithStats, self).__init__()
        # Project input features to hidden_dim
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        
        # Define a transformer decoder with the specified number of layers and attention heads.
        decoder_layer = nn.TransformerDecoderLayer(d_model=hidden_dim, nhead=nhead, dropout=dropout, batch_first=False)
        self.transformer_decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)
        
        # Learnable classification token (cls token) for aggregation.
        self.cls_token = nn.Parameter(torch.randn(1, 1, hidden_dim))
        
        # Dropout layer for regularization.
        self.dropout = nn.Dropout(dropout)
        # Final classification layer receives the concatenated [transformer_out, max_features, min_features]
        self.fc = nn.Linear(hidden_dim + 2 * input_dim, num_classes)

    def forward(self, x):
        batch_size = x.size(0)
        # Project the input: shape (batch_size, sequence_length, hidden_dim)
        memory = self.input_proj(x)
        # Transpose for transformer convention: (sequence_length, batch_size, hidden_dim)
        memory = memory.transpose(0, 1)
        
        # Prepare target query for the decoder using the learned cls token:
        # Shape becomes (1, batch_size, hidden_dim)
        tgt = self.cls_token.expand(-1, batch_size, -1)
        
        # Pass through the transformer decoder.
        decoder_out = self.transformer_decoder(tgt, memory)
        # Extract the aggregated representation from the decoder output (shape: (batch_size, hidden_dim))
        transformer_rep = decoder_out[0]
        
        # Compute extra statistical features from original input x along the time dimension.
        # Each returns a tensor of shape (batch_size, input_dim)
        max_features, _ = torch.max(x, dim=1)
        min_features, _ = torch.min(x, dim=1)
        
        # Concatenate the transformer representation with the additional statistics.
        # Resulting shape: (batch_size, hidden_dim + 2 * input_dim)
        combined_features = torch.cat([transformer_rep, max_features, min_features], dim=1)
        
        # Apply dropout and then pass through the classification layer.
        combined_features = self.dropout(combined_features)
        logits = self.fc(combined_features)
        return logits

class MLPClassifier(nn.Module):
    def __init__(self, input_dim, num_classes, num_hidden_layers=3, dropout=0.2):
        super(MLPClassifier, self).__init__()
        input_size = 4 * input_dim  # Input is the concatenation of min, max, and mean
        layers = []
        hidden_size = input_size
        
        for _ in range(num_hidden_layers):
            # Halve the size of the previous layer.
            next_size = max(hidden_size // 2, 1)
            layers.append(nn.Linear(hidden_size, next_size))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            hidden_size = next_size
        
        # Final classification layer maps the last hidden size to num_classes.
        layers.append(nn.Linear(hidden_size, num_classes))
        
        # Combine all layers into a sequential model.
        self.model = nn.Sequential(*layers)
    
    def forward(self, x):
        max_features, _ = torch.max(x, dim=1)
        min_features, _ = torch.min(x, dim=1)
        mean_features  = torch.mean(x, dim=1)
        std_features = torch.std(x, dim = 1)
        # combined_features = torch.cat([ min_features, std_features], dim=1)
        combined_features = torch.cat([max_features, min_features, mean_features, std_features], dim=1)
        # combined_features = torch.cat([max_features, min_features], dim=1)
        # print(combined_features.shape)
        return self.model(combined_features)
    
class MLPClassifier_BN(nn.Module):
    def __init__(self, input_dim, num_classes, num_hidden_layers=3, dropout=0.2):
        super(MLPClassifier_BN, self).__init__()
        input_size = 3 * input_dim  # Input is the concatenation of min, max, and mean
        layers = []
        hidden_size = input_size

        for _ in range(num_hidden_layers):
            next_size = max(hidden_size // 2, 1)
            layers.append(nn.Linear(hidden_size, next_size))
            layers.append(nn.BatchNorm1d(next_size))  # BatchNorm added here
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            hidden_size = next_size

        layers.append(nn.Linear(hidden_size, num_classes))
        self.model = nn.Sequential(*layers)
    
    def forward(self, x):
        max_features, _ = torch.max(x, dim=1)
        min_features, _ = torch.min(x, dim=1)
        mean_features = torch.mean(x, dim=1)
        combined_features = torch.cat([max_features, min_features, mean_features], dim=1)
        return self.model(combined_features)


class TransformerEncoderClassifier(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_classes, nhead=2, num_layers=1, dropout=0.2):
        super().__init__()
        # Project input features to hidden_dim
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        
        # Encoder layers
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=nhead,
            dropout=dropout,
            batch_first=False
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Learnable classification token ([CLS])
        # Shape: (1, 1, hidden_dim)
        self.cls_token = nn.Parameter(torch.randn(1, 1, hidden_dim))
        
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        batch_size = x.size(0)
        # Project to hidden_dim
        memory = self.input_proj(x)            # (B, L, H)
        memory = memory.transpose(0, 1)        # (L, B, H)

        # Expand cls_token to batch size: (1, B, H)
        cls = self.cls_token.expand(-1, batch_size, -1)
        # Prepend CLS token to the sequence
        seq = torch.cat([cls, memory], dim=0)  # (L+1, B, H)

        # Pass through encoder
        encoded = self.transformer_encoder(seq)  # (L+1, B, H)

        # Take CLS embedding (first position)
        out = encoded[0]  # (B, H)
        out = self.dropout(out)
        logits = self.fc(out)
        return logits


class MLPClassifier_Tree(nn.Module):
    def __init__(self, input_dim, num_classes, num_hidden_layers=3, dropout=0.2):
        super().__init__()
        D = input_dim
        stats_per_view = 7
        num_views = 3
        input_size = D * stats_per_view * num_views

        # build MLP
        layers = []
        hidden_size = input_size
        for _ in range(num_hidden_layers):
            next_size = max(hidden_size // 2, num_classes)  # keep at least num_classes units
            layers += [
                nn.Linear(hidden_size, next_size),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
            ]
            hidden_size = next_size

        layers.append(nn.Linear(hidden_size, num_classes))
        self.model = nn.Sequential(*layers)


    def _compute_stats(self, x):
        eps = 1e-6
        # basic moments
        min_f  = x.min(dim=1).values
        max_f  = x.max(dim=1).values
        mean_f = x.mean(dim=1)
        std_f  = x.std(dim=1)

        # # percentiles
        pct25 = torch.quantile(x, 0.25, dim=1)
        # pct50 = torch.quantile(x, 0.50, dim=1)
        pct75 = torch.quantile(x, 0.75, dim=1)
        iqr   = pct75 - pct25

        # # autocorrelation lag-1
        x0 = x - mean_f.unsqueeze(1)
        num = (x0[:, 1:, :] * x0[:, :-1, :]).sum(dim=1)
        den = (x0 * x0).sum(dim=1) + eps
        acf1 = num / den

        # # skewness & kurtosis
        # m3   = (x0**3).mean(dim=1)
        # m4   = (x0**4).mean(dim=1)
        # skew = m3 / (std_f**3 + eps)
        # kurt = m4 / (std_f**4 + eps)

        # # RMS
        rms = torch.sqrt((x**2).mean(dim=1) + eps)

        return torch.cat([
            min_f, max_f, mean_f, std_f,
            # pct25, pct50, pct75, 
            iqr,
            acf1, 
            # skew, kurt,
             rms
        ], dim=1)


    def forward(self, x):
        """
        x: Tensor[B, seq_len, feature_dim]
        returns logits: Tensor[B, num_classes]
        """
        # original stats
        s0 = self._compute_stats(x)

        # first-order difference along time
        dx = torch.diff(x, n=1, dim=1)          # shape (B, L-1, D)
        s1 = self._compute_stats(dx)

        # second-order difference
        ddx = torch.diff(x, n=2, dim=1)         # shape (B, L-2, D)
        s2 = self._compute_stats(ddx)

        # concatenate all three views → (B, 36*D)
        feats = torch.cat([s0, s1, s2], dim=1)

        return self.model(feats)


def extract_sequence_stats(X_seq):
    X = np.asarray(X_seq)  # ensure ndarray
    # # compute along the time axis
    # max_f  = X.max(axis=1)   # (n_samples, feature_dim)
    # min_f  = X.min(axis=1)
    # mean_f = X.mean(axis=1)
    # std_f  = X.std(axis=1)
    # # concatenate in the same order as your MLP: [max, min, mean, std]
    # return np.concatenate([max_f, min_f, mean_f, std_f], axis=1)
    min_f  = X.min(axis=1)
    max_f  = X.max(axis=1)
    mean_f = X.mean(axis=1)
    std_f  = X.std(axis=1)

    # # Percentiles
    pct25  = np.percentile(X, 25, axis=1)
    pct50  = np.percentile(X, 50, axis=1)
    pct75  = np.percentile(X, 75, axis=1)
    iqr    = pct75 - pct25

    # # Higher‑order moments
    # skew_f = skew(X, axis=1, nan_policy='omit')
    # kurt_f = kurtosis(X, axis=1, nan_policy='omit')

    # RMS
    rms_f  = np.sqrt((X**2).mean(axis=1))

    # Autocorr lag‑1
    X0 = X - mean_f[:,None,:]
    num = np.sum(X0[:,1:,:] * X0[:,:-1,:], axis=1)
    den = np.sum(X0**2, axis=1)
    acf1 = num / (den + 1e-8)

    # Concatenate all
    return np.concatenate([
        min_f, max_f, mean_f, std_f,
        pct25, pct50, pct75, iqr,
        acf1,
        # skew_f, kurt_f,
        rms_f
    ], axis=1)

class SequenceClassifierWrapper:
    def __init__(self, model):
        self.model = model

    def fit(self, X_seq, y):
        X_feat = extract_sequence_stats(X_seq)
        self.model.fit(X_feat, y)
        return self

    def predict(self, X_seq):
        X_feat = extract_sequence_stats(X_seq)
        return self.model.predict(X_feat)

    def predict_proba(self, X_seq):
        X_feat = extract_sequence_stats(X_seq)
        return self.model.predict_proba(X_feat)

