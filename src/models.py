"""
All model definitions for Poker Hand Prediction.
Supports both raw (10-col) and feature-engineered (N-col) inputs.
"""
import torch
import torch.nn as nn
import numpy as np
import xgboost as xgb
import lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier


def get_vanilla_models():
    return {
        "LogisticRegression": LogisticRegression(max_iter=1000, random_state=42, n_jobs=-1),
        "DecisionTree": DecisionTreeClassifier(random_state=42),
        "RandomForest": RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
        "SVM_linear": SVC(kernel="linear", random_state=42),
        "SVM_rbf": SVC(kernel="rbf", random_state=42),
        "SVM_poly": SVC(kernel="poly", degree=3, random_state=42),
        # Force 10 classes so tiny CV folds with missing rare classes don't crash
        "XGBoost": xgb.XGBClassifier(
            n_estimators=100, random_state=42, n_jobs=-1, verbosity=0,
            objective="multi:softprob", num_class=10
        ),
        "LightGBM": lgb.LGBMClassifier(
            n_estimators=100, random_state=42, n_jobs=-1, verbose=-1,
            objective="multiclass", num_class=10
        ),
        "MLP": MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=300, random_state=42),
    }


def get_tuned_models():
    return {
        "LogisticRegression": LogisticRegression(max_iter=2000, random_state=42, n_jobs=-1, C=1.0),
        "DecisionTree": DecisionTreeClassifier(max_depth=20, random_state=42),
        "RandomForest": RandomForestClassifier(n_estimators=300, max_depth=25, random_state=42, n_jobs=-1),
        "SVM_linear": SVC(kernel="linear", C=1.0, random_state=42),
        "SVM_rbf": SVC(kernel="rbf", C=10.0, gamma="scale", random_state=42),
        "SVM_poly": SVC(kernel="poly", degree=4, C=10.0, random_state=42),
        # Force 10 classes so tiny CV folds with missing rare classes don't crash
        "XGBoost": xgb.XGBClassifier(
            n_estimators=500, max_depth=10, learning_rate=0.1,
            random_state=42, n_jobs=-1, verbosity=0,
            objective="multi:softprob", num_class=10,
            eval_metric="mlogloss"
        ),
        "LightGBM": lgb.LGBMClassifier(
            n_estimators=500, max_depth=15, learning_rate=0.1,
            random_state=42, n_jobs=-1, verbose=-1,
            objective="multiclass", num_class=10
        ),
        "MLP": MLPClassifier(hidden_layer_sizes=(256, 128, 64), max_iter=500,
                             random_state=42, early_stopping=True),
    }


# ============================================================
# Transformer Models - unified architecture for raw & FE data
# ============================================================

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=100, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        if d_model > 1:
            pe[:, 1::2] = torch.cos(position * div_term[:d_model // 2])
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)


class PokerTransformer(nn.Module):
    """
    Unified Transformer for poker hand prediction.
    Handles both raw 10-col input and feature-engineered input.

    For raw (10 features, 5 cards):
      - Treats each of 5 cards as a token: (suit * 14 + rank) -> embed
      - Transformer processes 5 card tokens
      - CLS token for classification

    For FE (N features):
      - Flattens all features into a single sequence via patch embedding
      - Transformer processes patch tokens
      - CLS token for classification
    """

    def __init__(self, num_classes=10, num_features=10,
                 embed_dim=128, num_heads=8, num_layers=4,
                 ff_dim=256, dropout=0.1, patch_size=5):
        super().__init__()
        self.num_features = num_features
        self.patch_size = patch_size
        self.num_cards = 5

        if num_features == 10:
            # --- Raw mode: card embedding ---
            # suit (1-4) * 14 + rank (1-13) can reach ~4*14+13=69 → use safe vocab size
            self.card_embed = nn.Embedding(128, embed_dim)
            self.pos_enc = PositionalEncoding(embed_dim, max_len=20, dropout=dropout)
            self.use_raw = True
            self.raw_seq_len = 5
            # We fuse CLS + flattened card tokens via concatenation
            mlp_input = embed_dim * (1 + self.raw_seq_len)
        else:
            # --- FE mode: patch embedding ---
            self.use_raw = False
            self.patch_proj = nn.Linear(patch_size, embed_dim)
            self.pos_enc = PositionalEncoding(embed_dim, max_len=200, dropout=dropout)

            # Handle feature counts that are not perfect multiples of patch_size
            # by computing how many patches we need after padding
            self._fe_pad = (patch_size - num_features % patch_size) % patch_size
            effective_feats = num_features + self._fe_pad
            n_patches = effective_feats // patch_size
            self.num_patches = n_patches
            self.effective_num_features = effective_feats

            # We fuse CLS + flattened patch tokens via concatenation
            mlp_input = embed_dim * (1 + n_patches)

        # CLS token
        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=num_heads, dim_feedforward=ff_dim,
            dropout=dropout, batch_first=True, activation="gelu"
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.norm = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)

        # Classification head
        self.head = nn.Sequential(
            nn.Linear(mlp_input, 512),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        B = x.size(0)
        if self.use_raw:
            # x shape: (B, 10) -> split into 5 cards
            # Each card: suit * 14 + rank
            suits = x[:, 0::2]   # (B, 5) S1,S2,S3,S4,S5
            ranks = x[:, 1::2]   # (B, 5) C1,C2,C3,C4,C5
            # Embedding requires Long indices, not Float
            card_tokens = (suits * 14 + ranks).long()  # (B, 5) unique card ID

            tokens = self.card_embed(card_tokens)  # (B, 5, embed_dim)
            tokens = self.pos_enc(tokens)
        else:
            # x shape: (B, N) -> chunk into patches
            # Pad if necessary so that num_features is divisible by patch_size
            if self._fe_pad > 0:
                x = torch.nn.functional.pad(x, (0, self._fe_pad))
            x_2d = x.view(B, self.num_patches, self.patch_size)  # (B, n_patches, patch_size)
            tokens = self.patch_proj(x_2d)  # (B, n_patches, embed_dim)
            tokens = self.pos_enc(tokens)

        # Prepend CLS token
        cls_tokens = self.cls_token.expand(B, -1, -1)
        tokens = torch.cat([cls_tokens, tokens], dim=1)  # (B, seq+1, embed_dim)

        out = self.transformer(tokens)
        out = self.norm(out)
        cls_out = out[:, 0]  # CLS token
        flat_out = out[:, 1:].flatten(1)  # all other tokens

        # Correct fusion: concatenate CLS + flattened tokens (matches mlp_input size)
        combined = torch.cat([cls_out, flat_out], dim=1)
        return self.head(self.dropout(combined))


class TransformerSmall(nn.Module):
    def __init__(self, num_classes=10, num_features=10):
        super().__init__()
        self.model = PokerTransformer(
            num_classes=num_classes, num_features=num_features,
            embed_dim=64, num_heads=4, num_layers=2,
            ff_dim=128, dropout=0.2, patch_size=5
        )

    def forward(self, x):
        return self.model(x)


class TransformerMedium(nn.Module):
    def __init__(self, num_classes=10, num_features=10):
        super().__init__()
        self.model = PokerTransformer(
            num_classes=num_classes, num_features=num_features,
            embed_dim=128, num_heads=8, num_layers=4,
            ff_dim=256, dropout=0.15, patch_size=7
        )

    def forward(self, x):
        return self.model(x)


class TransformerBig(nn.Module):
    def __init__(self, num_classes=10, num_features=10):
        super().__init__()
        self.model = PokerTransformer(
            num_classes=num_classes, num_features=num_features,
            embed_dim=256, num_heads=16, num_layers=6,
            ff_dim=512, dropout=0.1, patch_size=7
        )

    def forward(self, x):
        return self.model(x)


# ============================================================
# Training & Evaluation
# ============================================================

def train_transformer(model, X, y, epochs=50, batch_size=512, lr=1e-3,
                      weight_decay=1e-4, device="cuda", class_weights=None,
                      scheduler=True, early_stopping_patience=7):
    from torch.utils.data import TensorDataset, DataLoader
    from torch.optim import AdamW
    from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts

    model = model.to(device)
    if class_weights is not None:
        class_weights = torch.FloatTensor(class_weights).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    if scheduler:
        scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2)

    X_tensor = torch.FloatTensor(X).to(device)
    y_tensor = torch.LongTensor(y).to(device)
    dataset = TensorDataset(X_tensor, y_tensor)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0,
                        drop_last=False)

    best_loss = float("inf")
    patience_counter = 0
    best_state = None

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0
        for batch_X, batch_y in loader:
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch_loss += loss.item()
        if scheduler:
            scheduler.step()

        avg_loss = epoch_loss / max(len(loader), 1)
        if avg_loss < best_loss:
            best_loss = avg_loss
            patience_counter = 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1
            if patience_counter >= early_stopping_patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.to(device)
    return model


def evaluate_transformer(model, X, y, device="cuda", batch_size=4096):
    from torch.utils.data import TensorDataset, DataLoader
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

    model.eval()
    X_tensor = torch.FloatTensor(X).to(device)
    y_tensor = torch.LongTensor(y).to(device)
    dataset = TensorDataset(X_tensor, y_tensor)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch_X, batch_y in loader:
            outputs = model(batch_X)
            preds = outputs.argmax(dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(batch_y.cpu().numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    metrics = {
        "accuracy": accuracy_score(all_labels, all_preds),
        "f1_macro": f1_score(all_labels, all_preds, average="macro", zero_division=0),
        "f1_weighted": f1_score(all_labels, all_preds, average="weighted", zero_division=0),
        "precision": precision_score(all_labels, all_preds, average="weighted", zero_division=0),
        "recall": recall_score(all_labels, all_preds, average="weighted", zero_division=0),
        "error_count": int(np.sum(all_preds != all_labels)),
    }
    return all_preds, all_labels, metrics


def predict_transformer(model, X, device="cuda", batch_size=4096):
    from torch.utils.data import TensorDataset, DataLoader

    model.eval()
    X_tensor = torch.FloatTensor(X).to(device)
    dataset = TensorDataset(X_tensor)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    all_preds = []
    with torch.no_grad():
        for (batch_X,) in loader:
            outputs = model(batch_X)
            preds = outputs.argmax(dim=1)
            all_preds.extend(preds.cpu().numpy())
    return np.array(all_preds)
