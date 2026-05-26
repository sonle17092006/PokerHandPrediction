"""
All model definitions for Poker Hand Prediction.
"""
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
import xgboost as xgb
import lightgbm as lgb


def get_vanilla_models():
    """Return dict of models for vanilla benchmark (no hyperparams tuned yet)."""
    return {
        "LogisticRegression": LogisticRegression(max_iter=1000, random_state=42, n_jobs=-1),
        "DecisionTree": DecisionTreeClassifier(random_state=42),
        "RandomForest": RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
        "SVM_linear": SVC(kernel="linear", random_state=42),
        "SVM_rbf": SVC(kernel="rbf", random_state=42),
        "SVM_poly": SVC(kernel="poly", degree=3, random_state=42),
        "XGBoost": xgb.XGBClassifier(n_estimators=100, random_state=42, n_jobs=-1, verbosity=0),
        "LightGBM": lgb.LGBMClassifier(n_estimators=100, random_state=42, n_jobs=-1, verbose=-1),
        "MLP": MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=300, random_state=42),
    }


def get_tuned_models():
    """Return dict of tuned models for feature-engineered benchmark."""
    return {
        "LogisticRegression": LogisticRegression(max_iter=2000, random_state=42, n_jobs=-1, C=1.0),
        "DecisionTree": DecisionTreeClassifier(max_depth=20, random_state=42),
        "RandomForest": RandomForestClassifier(n_estimators=300, max_depth=25, random_state=42, n_jobs=-1),
        "SVM_linear": SVC(kernel="linear", C=1.0, random_state=42),
        "SVM_rbf": SVC(kernel="rbf", C=10.0, gamma="scale", random_state=42),
        "SVM_poly": SVC(kernel="poly", degree=4, C=10.0, random_state=42),
        "XGBoost": xgb.XGBClassifier(n_estimators=500, max_depth=10, learning_rate=0.1,
                                     random_state=42, n_jobs=-1, verbosity=0,
                                     eval_metric="mlogloss"),
        "LightGBM": lgb.LGBMClassifier(n_estimators=500, max_depth=15, learning_rate=0.1,
                                        random_state=42, n_jobs=-1, verbose=-1),
        "MLP": MLPClassifier(hidden_layer_sizes=(256, 128, 64), max_iter=500,
                             random_state=42, early_stopping=True),
    }


class TransformerSmall(nn.Module):
    def __init__(self, num_classes=10, vocab_size=32, embed_dim=64, num_heads=4,
                 num_layers=2, ff_dim=128, dropout=0.2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.pos_embedding = nn.Parameter(torch.randn(1, 10, embed_dim) * 0.02)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=num_heads, dim_feedforward=ff_dim,
            dropout=dropout, batch_first=True, activation="gelu"
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Sequential(
            nn.Linear(embed_dim * 10, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.embedding(x) + self.pos_embedding
        x = self.transformer(x)
        x = x.flatten(1)
        return self.fc(self.dropout(x))


class TransformerMedium(nn.Module):
    def __init__(self, num_classes=10, vocab_size=32, embed_dim=128, num_heads=8,
                 num_layers=4, ff_dim=256, dropout=0.15):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.pos_embedding = nn.Parameter(torch.randn(1, 10, embed_dim) * 0.02)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=num_heads, dim_feedforward=ff_dim,
            dropout=dropout, batch_first=True, activation="gelu"
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Sequential(
            nn.Linear(embed_dim * 10, 512),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.embedding(x) + self.pos_embedding
        x = self.transformer(x)
        x = x.flatten(1)
        return self.fc(self.dropout(x))


class TransformerBig(nn.Module):
    def __init__(self, num_classes=10, vocab_size=32, embed_dim=256, num_heads=16,
                 num_layers=6, ff_dim=512, dropout=0.1):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.pos_embedding = nn.Parameter(torch.randn(1, 10, embed_dim) * 0.02)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=num_heads, dim_feedforward=ff_dim,
            dropout=dropout, batch_first=True, activation="gelu"
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Sequential(
            nn.Linear(embed_dim * 10, 1024),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(1024, 512),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.embedding(x) + self.pos_embedding
        x = self.transformer(x)
        x = x.flatten(1)
        return self.fc(self.dropout(x))


def train_transformer(model, X, y, epochs=30, batch_size=512, lr=1e-3,
                      weight_decay=1e-4, device="cuda", class_weights=None,
                      scheduler=True, early_stopping_patience=5):
    """Train a PyTorch Transformer model."""
    from torch.utils.data import TensorDataset, DataLoader
    from torch.optim import AdamW
    from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts

    model = model.to(device)

    # Create class weights if provided
    if class_weights is not None:
        class_weights = torch.FloatTensor(class_weights).to(device)

    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    if scheduler:
        scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2)

    X_tensor = torch.LongTensor(X).to(device)
    y_tensor = torch.LongTensor(y).to(device)
    dataset = TensorDataset(X_tensor, y_tensor)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)

    best_loss = float("inf")
    patience_counter = 0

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

        avg_loss = epoch_loss / len(loader)
        if avg_loss < best_loss:
            best_loss = avg_loss
            patience_counter = 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1
            if patience_counter >= early_stopping_patience:
                break

    if patience_counter > 0 and "best_state" in dir():
        model.load_state_dict(best_state)
    model.to(device)
    return model


def evaluate_transformer(model, X, y, device="cuda", batch_size=2048):
    """Evaluate a PyTorch Transformer model."""
    from torch.utils.data import TensorDataset, DataLoader

    model.eval()
    X_tensor = torch.LongTensor(X).to(device)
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
    return all_preds, all_labels


def predict_transformer(model, X, device="cuda", batch_size=2048):
    """Predict with a PyTorch Transformer model."""
    from torch.utils.data import TensorDataset, DataLoader

    model.eval()
    X_tensor = torch.LongTensor(X).to(device)
    dataset = TensorDataset(X_tensor)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    all_preds = []
    with torch.no_grad():
        for (batch_X,) in loader:
            outputs = model(batch_X)
            preds = outputs.argmax(dim=1)
            all_preds.extend(preds.cpu().numpy())

    return np.array(all_preds)
