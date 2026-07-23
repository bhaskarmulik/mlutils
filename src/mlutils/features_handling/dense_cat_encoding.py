"""
Entity embeddings for tabular data (PyTorch + scikit-learn compatible).
===========================================================================

This module provides two sklearn-style transformers that learn dense vector
representations ("entity embeddings") for the categorical columns of a
pandas DataFrame, then expand each categorical column into several float
columns you can feed to any downstream model.

    EmbeddingGenerator            -- SUPERVISED. Learns embeddings by training
                                     a small MLP to predict your target `y`.
                                     Embeddings are organized around that one
                                     downstream label. Needs `y` in fit().

    EntityEmbeddingAutoencoder    -- UNSUPERVISED. Learns embeddings with a
                                     denoising autoencoder that reconstructs
                                     corrupted rows of X. Embeddings capture
                                     cross-column structure in the data itself,
                                     independent of any label. Ignores `y`.

Both follow the fit / transform contract, so they drop into a Pipeline.

---------------------------------------------------------------------------
INPUT DATA FORMAT
---------------------------------------------------------------------------
`X` must be a pandas DataFrame. Column roles are inferred from dtype:

    * CATEGORICAL  -> columns with dtype `object` or `category`
                      (strings, pandas Categoricals). One embedding table is
                      learned per such column.
    * NUMERICAL    -> every other column (int, float, bool, datetime-as-number
                      ...). Passed through as-is (EmbeddingGenerator applies
                      BatchNorm; the autoencoder standardizes internally).

So make sure your categoricals are actually typed as object/category and your
numericals as a numeric dtype. A column of integer-coded categories (e.g.
zip codes stored as int) will be treated as NUMERICAL unless you cast it:
    X["zip"] = X["zip"].astype(str)          # or .astype("category")

`y` (EmbeddingGenerator only):
    * regression      -> array/Series of floats (any real values).
    * classification  -> array/Series of labels. Labels may be strings or
                         non-contiguous ints; they are factorized internally.
                         The fitted label order is stored in `.classes_`.
EntityEmbeddingAutoencoder takes `y=None` (accepted and ignored, purely for
Pipeline compatibility).

Missing values: handle NaNs before fitting (e.g. fill categoricals with a
sentinel string like "NA", impute numericals). Raw NaNs are not handled here.

---------------------------------------------------------------------------
OUTPUT OF transform()
---------------------------------------------------------------------------
For each categorical column `col` with an embedding of dimension d, transform
appends columns `col_embed_0 ... col_embed_{d-1}`. By default the original
categorical column is DROPPED (`drop_original=True`) so the result is fully
numeric and safe to feed to a numeric estimator. Set `drop_original=False`
to keep the original string columns alongside the new embedding columns.
Numerical columns are always passed through unchanged.

Unknown / unseen categories (anything not present during fit, including NaN)
map to a fixed all-zeros embedding vector (embedding row 0, pinned via
`padding_idx=0` so it never drifts during training).

Embedding width: if you pass `embedding_size`, every categorical column gets
that width. Otherwise each column gets `min(50, ceil(n_categories / 2))`.

---------------------------------------------------------------------------
QUICK START
---------------------------------------------------------------------------
Supervised (target-aware) embeddings:

    import pandas as pd
    from entity_embeddings import EmbeddingGenerator

    X = pd.DataFrame({
        "city":  ["NY", "LA", "SF", "LA"],     # object  -> categorical
        "brand": ["a", "b", "a", "c"],         # object  -> categorical
        "price": [10.0, 22.5, 8.0, 30.0],      # float   -> numerical
    })
    y = pd.Series([1.2, 3.4, 0.9, 5.1])        # regression target

    gen = EmbeddingGenerator(target_obj="regression", epochs=20,
                             early_stopping=True)
    gen.fit(X, y)
    X_emb = gen.transform(X)      # price + city_embed_* + brand_embed_*

Classification is identical except `target_obj="classification"` and a
label-valued `y`; `gen.classes_` then holds the class order.

Unsupervised (label-free) embeddings:

    from entity_embeddings import EntityEmbeddingAutoencoder

    ae = EntityEmbeddingAutoencoder(epochs=30, swap_prob=0.15,
                                    early_stopping=True)
    ae.fit(X)                     # no y needed
    X_emb = ae.transform(X)

In a Pipeline (embeddings then a downstream model):

    from sklearn.pipeline import Pipeline
    from sklearn.ensemble import HistGradientBoostingRegressor

    pipe = Pipeline([
        ("emb", EmbeddingGenerator(target_obj="regression")),
        ("model", HistGradientBoostingRegressor()),
    ])
    pipe.fit(X, y)                # drop_original=True keeps it all numeric

---------------------------------------------------------------------------
KEY HYPERPARAMETERS
---------------------------------------------------------------------------
    embedding_size      fixed width for every embedding (else auto per column)
    embedding_dropout   dropout on categorical embeddings (regularizes rare
                        categories); 0.0 = off
    weight_decay        L2 penalty for Adam; 0.0 = off
    early_stopping      hold out `validation_split`, stop after `patience`
                        epochs without validation-loss improvement, restore
                        best weights
    loss_fn             "mse" or "mae"  (EmbeddingGenerator regression only;
                        classification always uses CrossEntropyLoss)
    swap_prob           (autoencoder) fraction of values corrupted per column
                        per step; 0.0 turns it into a plain autoencoder
    drop_original       drop the raw categorical columns from transform output
                        (default True)
"""

from typing import Annotated, Literal

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import OrdinalEncoder
from sklearn.model_selection import train_test_split
import copy
import numpy as np
import pandas as pd


class _PyTorchEmbeddingModel(nn.Module):
    def __init__(self, embedding_configs, n_numerical, hidden_units=100,
                 target_obj="regression", n_classes=None, embedding_dropout=0.0):
        super(_PyTorchEmbeddingModel, self).__init__()
        self.embeddings = nn.ModuleList()
        total_embed_dim = 0
        for n_cat, embed_dim in embedding_configs:
            # n_cat already includes +1 for unknown padding from the Generator.
            # padding_idx=0 pins the "unknown" row to a fixed zero vector that
            # receives no gradient, so every unseen category maps to the same
            # stable zero embedding at transform time (instead of a leftover
            # random init).
            self.embeddings.append(nn.Embedding(n_cat, embed_dim, padding_idx=0))
            total_embed_dim += embed_dim

        # Dropout applied only to the categorical embedding output, before it
        # joins the numerical features. This is the standard entity-embedding
        # regularizer: it stops the network from leaning too hard on any one
        # category's embedding, which matters most for rare categories that
        # only get a handful of gradient updates during training.
        self.emb_dropout = nn.Dropout(embedding_dropout) if embedding_dropout > 0 else None

        self.num_bn = nn.BatchNorm1d(n_numerical) if n_numerical > 0 else None

        # Dense Layers
        input_dim = total_embed_dim + n_numerical
        self.fc1 = nn.Linear(input_dim, hidden_units)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Linear(hidden_units, hidden_units)
        self.relu2 = nn.ReLU()
        # Output head depends on the task:
        # - regression: single unit, raw value (paired with MSE/MAE loss)
        # - classification: one unit per class, raw logits (paired with
        #   CrossEntropyLoss, which applies log-softmax internally -- do NOT
        #   add a Softmax here)
        self.target_obj = target_obj
        if target_obj == "classification":
            if not n_classes or n_classes < 2:
                raise ValueError("n_classes must be >= 2 for classification")
            self.output = nn.Linear(hidden_units, n_classes)
        else:
            self.output = nn.Linear(hidden_units, 1)

    def forward(self, x_num, x_cat):
        embedded = []
        for i, emb_layer in enumerate(self.embeddings):
            col_data = x_cat[:, i].long()
            embed_out = emb_layer(col_data)
            embedded.append(embed_out)

        if embedded:
            cat_out = torch.cat(embedded, dim=1)
            if self.emb_dropout is not None:
                cat_out = self.emb_dropout(cat_out)
        else:
            cat_out = torch.zeros((x_num.shape[0], 0), device=x_num.device)

        if self.num_bn is not None and x_num.shape[1] > 0:
            num_out = self.num_bn(x_num)
        else:
            num_out = x_num

        if embedded and x_num.shape[1] > 0:
            x = torch.cat([num_out, cat_out], dim=1)
        elif embedded:
            x = cat_out
        else:
            x = num_out

        x = self.relu1(self.fc1(x))
        x = self.relu2(self.fc2(x))
        return self.output(x)


class EmbeddingGenerator(BaseEstimator, TransformerMixin):
    def __init__(self, epochs=5, batch_size=128, embedding_size=None,
                 learning_rate=0.001, loss_fn="mse", target_obj="regression",
                 embedding_dropout=0.0, weight_decay=0.0,
                 early_stopping=False, validation_split=0.1, patience=5,
                 drop_original=True):
        self.epochs = epochs
        self.batch_size = batch_size
        self.embedding_size = embedding_size
        self.learning_rate = learning_rate
        self.loss_fn = loss_fn
        if target_obj not in ("regression", "classification"):
            raise ValueError("target_obj must be 'regression' or 'classification'")
        self.target_obj = target_obj

        # embedding_dropout: dropout applied to categorical embedding outputs
        #   during training (default 0.0 = off, matches prior behavior).
        # weight_decay: L2 penalty passed to Adam (default 0.0 = off).
        # early_stopping: if True, holds out `validation_split` fraction of
        #   the training data, tracks validation loss each epoch, and stops
        #   once it hasn't improved for `patience` epochs -- restoring the
        #   best-seen weights before returning. Off by default so existing
        #   callers of fit() keep training on 100% of their data unless they
        #   opt in.
        # drop_original: if True (default), transform() drops the raw
        #   categorical columns and returns a fully-numeric frame. Set False
        #   to keep them alongside the new *_embed_* columns.
        self.embedding_dropout = embedding_dropout
        self.weight_decay = weight_decay
        self.early_stopping = early_stopping
        self.validation_split = validation_split
        self.patience = patience
        self.drop_original = drop_original

        self.model = None
        self.classes_ = None  # populated on fit() for classification
        self.categorical_columns = []
        self.numerical_columns = []
        self.category_maps = {}  # Stores {col: {category: index}}
        self.embedding_dims = {}
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # We handle encoding manually to strictly control the Unknown Index
        self.oe = OrdinalEncoder(
            handle_unknown='use_encoded_value',
            unknown_value=-1,
            dtype=np.int32
        )

    def _needs_drop_last(self, n_train):
        # BatchNorm1d raises in train mode on a batch of exactly 1. Only the
        # trailing remainder batch can be size 1, so drop it -- but never when
        # doing so would empty the loader (i.e. there must be at least one
        # full batch left). Only relevant when numerical features exist (the
        # only path that builds a BatchNorm); harmless otherwise.
        return (n_train % self.batch_size == 1) and (n_train > self.batch_size)

    def fit(self, X, y):
        # 1. Identify Columns
        self.categorical_columns = X.select_dtypes(include=['object', 'category']).columns.tolist()
        self.numerical_columns = X.select_dtypes(exclude=['object', 'category']).columns.tolist()

        # 2. Fit Encoder & Prepare Categorical Data
        if self.categorical_columns:
            self.oe.fit(X[self.categorical_columns])
            # Extract categories to create a reliable map
            for i, col in enumerate(self.categorical_columns):
                cats = self.oe.categories_[i]
                # Map category -> int.
                # We shift everything by +1, leaving 0 for "Unknown"
                self.category_maps[col] = {cat: idx + 1 for idx, cat in enumerate(cats)}  # type: ignore

        # 3. Process Data for Training
        X_cat_tensor, X_num_tensor = self._prepare_tensors(X)
        y_arr = y.values if hasattr(y, "values") else np.asarray(y)

        if self.target_obj == "classification":
            # Map arbitrary labels (strings, non-contiguous ints, etc.) to
            # contiguous 0..n_classes-1 indices, as CrossEntropyLoss requires.
            codes, uniques = pd.factorize(y_arr, sort=True)
            self.classes_ = uniques
            y_tensor = torch.tensor(codes, dtype=torch.long).to(self.device)
        else:
            self.classes_ = None
            y_tensor = torch.tensor(y_arr, dtype=torch.float32).view(-1, 1).to(self.device)

        # 3b. Optional train/validation split for early stopping
        n_samples = X_num_tensor.shape[0]
        val_dataloader = None
        if self.early_stopping:
            indices = np.arange(n_samples)
            stratify = y_arr if self.target_obj == "classification" else None
            try:
                train_idx, val_idx = train_test_split(
                    indices, test_size=self.validation_split,
                    stratify=stratify, random_state=0
                )
            except ValueError:
                # Stratify fails if some class has too few members for a
                # split -- fall back to a plain random split in that case.
                train_idx, val_idx = train_test_split(
                    indices, test_size=self.validation_split, random_state=0
                )
            train_idx_t = torch.as_tensor(train_idx, dtype=torch.long, device=self.device)
            val_idx_t = torch.as_tensor(val_idx, dtype=torch.long, device=self.device)

            train_dataset = TensorDataset(X_num_tensor[train_idx_t], X_cat_tensor[train_idx_t], y_tensor[train_idx_t])
            val_dataset = TensorDataset(X_num_tensor[val_idx_t], X_cat_tensor[val_idx_t], y_tensor[val_idx_t])
            dataloader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True,
                                    drop_last=self._needs_drop_last(len(train_idx)))
            # Val loader runs in eval mode (BatchNorm uses running stats), so a
            # batch of 1 is fine -- no drop_last needed.
            val_dataloader = DataLoader(val_dataset, batch_size=self.batch_size, shuffle=False)
        else:
            dataset = TensorDataset(X_num_tensor, X_cat_tensor, y_tensor)
            dataloader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True,
                                    drop_last=self._needs_drop_last(n_samples))

        # 4. Create Model
        self._create_model()
        if self.model is not None:
            self.model.to(self.device)
        else:
            raise AttributeError("Model assigned to None. Please check model initialization")

        # 5. Train
        if self.target_obj == "classification":
            # loss_fn ("mae"/"mse") only applies to regression; classification
            # always uses CrossEntropyLoss since the output head emits logits.
            criterion = nn.CrossEntropyLoss()
        else:
            criterion = nn.L1Loss() if self.loss_fn == "mae" else nn.MSELoss()
        optimizer = optim.Adam(
            self.model.parameters(), lr=self.learning_rate,  # type: ignore
            weight_decay=self.weight_decay
        )

        best_val_loss = float("inf")
        best_state = None
        epochs_without_improvement = 0

        for epoch in range(self.epochs):
            self.model.train()  # type: ignore
            epoch_loss = 0.0
            for batch_num, batch_cat, batch_y in dataloader:
                optimizer.zero_grad()
                outputs = self.model(batch_num, batch_cat)  # type: ignore
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()
            # Optional: print(f"Epoch {epoch+1} Loss: {epoch_loss/len(dataloader)}")

            if self.early_stopping and val_dataloader is not None:
                self.model.eval()  # type: ignore
                val_loss = 0.0
                with torch.no_grad():
                    for batch_num, batch_cat, batch_y in val_dataloader:
                        outputs = self.model(batch_num, batch_cat)  # type: ignore
                        val_loss += criterion(outputs, batch_y).item()
                val_loss /= max(len(val_dataloader), 1)

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_state = copy.deepcopy(self.model.state_dict())  # type: ignore
                    epochs_without_improvement = 0
                else:
                    epochs_without_improvement += 1
                    if epochs_without_improvement >= self.patience:
                        break

        if self.early_stopping and best_state is not None:
            self.model.load_state_dict(best_state)  # type: ignore

        return self

    def transform(self, X):
        if self.model is None:
            return X

        self.model.eval()
        X_copy = X.copy()

        # We iterate over stored columns to ensure consistency
        for idx, col in enumerate(self.categorical_columns):
            if col not in X_copy.columns:
                raise ValueError(f"Column {col} missing from input data")

            # Get Learned Embeddings (CPU numpy)
            # The weight matrix is size (N+1, dim)
            emb_matrix = self.model.embeddings[idx].weight.data.cpu().numpy()  # type: ignore

            # Create a dictionary map: {Category_Name: Embedding_Vector}
            # 1. Start with the Known categories
            cat_to_vec = {}
            for cat, vocab_idx in self.category_maps[col].items():
                cat_to_vec[cat] = emb_matrix[vocab_idx]  # vocab_idx is already shifted by +1

            # 2. Handle the "Unknown" case (Index 0). With padding_idx=0 this
            #    row is a fixed zero vector.
            unknown_vec = emb_matrix[0]

            # 3. Apply map to the column
            # This is much faster and safer than merge
            def map_val(val):
                return cat_to_vec.get(val, unknown_vec)

            # Apply transformation
            # Result is a Series of numpy arrays
            vectors = X_copy[col].map(map_val)

            # Expand into columns
            # This handles the creation of new columns efficiently
            col_names = [f"{col}_embed_{i}" for i in range(emb_matrix.shape[1])]
            embed_df = pd.DataFrame(vectors.tolist(), index=X_copy.index, columns=col_names)

            # Concat original + embeddings
            X_copy = pd.concat([X_copy, embed_df], axis=1)

        # Drop the raw categorical columns so the output is fully numeric and
        # Pipeline-safe. Done once, after the loop, so the mapping above can
        # still read each original column.
        if self.drop_original and self.categorical_columns:
            X_copy = X_copy.drop(columns=self.categorical_columns)

        return X_copy

    def _prepare_tensors(self, X):
        n_samples = len(X)

        # Handle Categorical
        if self.categorical_columns:
            # Transform returns 0..N-1, with -1 for unknowns
            encoded = self.oe.transform(X[self.categorical_columns])
            # Shift everything by +1. Now: Unknown=0, Cats=1..N
            encoded = encoded + 1
            X_cat_tensor = torch.tensor(encoded, dtype=torch.long).to(self.device)
        else:
            # FIX: must carry the sample count (N, 0), not a bare (0,) tensor,
            # or TensorDataset will raise a size mismatch against X_num_tensor.
            X_cat_tensor = torch.zeros((n_samples, 0), dtype=torch.long, device=self.device)

        # Handle Numerical
        if self.numerical_columns:
            X_num_tensor = torch.tensor(X[self.numerical_columns].values, dtype=torch.float32).to(self.device)
        else:
            # FIX: same issue as above, mirrored for the numerical side.
            X_num_tensor = torch.zeros((n_samples, 0), dtype=torch.float32, device=self.device)

        return X_cat_tensor, X_num_tensor

    def _create_model(self):
        embedding_configs = []
        for col in self.categorical_columns:
            # number of unique categories + 1 for Unknown
            n_cat = len(self.category_maps[col]) + 1
            if self.embedding_size:
                dim = self.embedding_size
            else:
                dim = min(50, int(np.ceil((n_cat) / 2)))
            embedding_configs.append((n_cat, dim))

        n_classes = len(self.classes_) if self.target_obj == "classification" and self.classes_ is not None else None

        self.model = _PyTorchEmbeddingModel(
            embedding_configs=embedding_configs,
            n_numerical=len(self.numerical_columns),
            target_obj=self.target_obj,
            n_classes=n_classes,
            embedding_dropout=self.embedding_dropout
        )


# ---------------------------------------------------------------------------
# General-purpose (target-independent) entity embeddings via a Denoising
# Autoencoder with swap noise. See conversation for the conceptual walkthrough.
#
# Unlike EmbeddingGenerator above, fit() here takes no y: the network is
# trained purely to reconstruct corrupted rows of X, so the resulting
# embeddings capture cross-column structure in the data itself rather than
# being organized around any one downstream label.
#
# NOTE: this duplicates some column-bookkeeping / transform logic from
# EmbeddingGenerator rather than sharing a base class with it. That's a
# deliberate, conservative choice to avoid touching the already-working
# EmbeddingGenerator code. If this class earns its keep, factoring the shared
# bits (column identification, ordinal encoding, embedding extraction) into
# a common base class would be a reasonable follow-up cleanup.
# ---------------------------------------------------------------------------

def _swap_noise(tensor, swap_prob):
    """Corrupts a 2D (batch, n_cols) tensor by replacing, independently per
    column and with probability `swap_prob`, each value with another value
    drawn (with replacement) from that same column within the batch.

    Because replacements are sampled i.i.d. from the column's own values, a
    given value may be reused or omitted within a step, so the column's
    marginal distribution is preserved only in expectation -- not exactly.
    What matters is that replacements come from the *same* column, so no
    out-of-distribution values are injected; only the row-wise associations
    *between* columns are broken, which is exactly what the model must learn
    to undo.
    """
    if swap_prob <= 0 or tensor.shape[1] == 0 or tensor.shape[0] < 2:
        return tensor

    batch_size, n_cols = tensor.shape
    noisy = tensor.clone()
    for col in range(n_cols):
        mask = torch.rand(batch_size, device=tensor.device) < swap_prob
        n_swap = int(mask.sum())
        if n_swap > 0:
            # Draw sources only for the masked positions -- avoids permuting /
            # copying the whole tensor per column, which is wasteful on wide
            # tables. A self-draw is possible and harmless.
            src = torch.randint(0, batch_size, (n_swap,), device=tensor.device)
            noisy[mask, col] = tensor[src, col]
    return noisy


class _DAEModel(nn.Module):
    def __init__(self, embedding_configs, n_numerical, hidden_units=128, embedding_dropout=0.0):
        super().__init__()
        # padding_idx=0 pins the "unknown" embedding row to a fixed zero vector
        # (never appears in training input, handed out for unseen categories at
        # transform time).
        self.embeddings = nn.ModuleList(
            [nn.Embedding(n_cat, dim, padding_idx=0) for n_cat, dim in embedding_configs]
        )
        self.n_numerical = n_numerical
        total_embed_dim = sum(dim for _, dim in embedding_configs)
        self.emb_dropout = nn.Dropout(embedding_dropout) if embedding_dropout > 0 else None

        input_dim = total_embed_dim + n_numerical
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_units),
            nn.ReLU(),
            nn.Linear(hidden_units, hidden_units),
            nn.ReLU(),
        )

        # Reconstruction heads, discarded after training -- one classifier
        # per categorical column (predicts the original category index) and
        # one shared regressor for all numerical columns at once.
        self.cat_heads = nn.ModuleList([nn.Linear(hidden_units, n_cat) for n_cat, _ in embedding_configs])
        self.num_head = nn.Linear(hidden_units, n_numerical) if n_numerical > 0 else None

    def _encode(self, x_num, x_cat):
        embedded = []
        for i, emb_layer in enumerate(self.embeddings):
            embedded.append(emb_layer(x_cat[:, i].long()))

        if embedded:
            cat_out = torch.cat(embedded, dim=1)
            if self.emb_dropout is not None:
                cat_out = self.emb_dropout(cat_out)
        else:
            cat_out = torch.zeros((x_num.shape[0], 0), device=x_num.device)

        if embedded and x_num.shape[1] > 0:
            x = torch.cat([x_num, cat_out], dim=1)
        elif embedded:
            x = cat_out
        else:
            x = x_num

        return self.encoder(x)

    def forward(self, x_num, x_cat):
        h = self._encode(x_num, x_cat)
        cat_logits = [head(h) for head in self.cat_heads]
        num_recon = self.num_head(h) if self.num_head is not None else None
        return cat_logits, num_recon


class EntityEmbeddingAutoencoder(BaseEstimator, TransformerMixin):
    def __init__(self, epochs=10, batch_size=128, embedding_size=None, hidden_units=128,
                 learning_rate=0.001, swap_prob=0.15, embedding_dropout=0.0, weight_decay=0.0,
                 early_stopping=False, validation_split=0.1, patience=5,
                 drop_original=True):
        self.epochs = epochs
        self.batch_size = batch_size
        self.embedding_size = embedding_size
        self.hidden_units = hidden_units
        self.learning_rate = learning_rate
        # Fraction of each column's values swapped with another row's value
        # per training step. 0.0 disables corruption entirely (plain
        # autoencoder instead of denoising autoencoder) -- generally worse
        # embeddings, since the network can partially "cheat" by passing
        # values straight through instead of learning cross-column structure.
        self.swap_prob = swap_prob
        self.embedding_dropout = embedding_dropout
        self.weight_decay = weight_decay
        self.early_stopping = early_stopping
        self.validation_split = validation_split
        self.patience = patience
        # drop_original: if True (default), transform() drops the raw
        # categorical columns and returns a fully-numeric frame.
        self.drop_original = drop_original

        self.model = None
        self.categorical_columns = []
        self.numerical_columns = []
        self.category_maps = {}
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.oe = OrdinalEncoder(
            handle_unknown='use_encoded_value',
            unknown_value=-1,
            dtype=np.int32
        )

    def fit(self, X, y=None):
        # y is accepted-and-ignored only for sklearn Pipeline compatibility.
        # This class learns purely from the structure of X.
        self.categorical_columns = X.select_dtypes(include=['object', 'category']).columns.tolist()
        self.numerical_columns = X.select_dtypes(exclude=['object', 'category']).columns.tolist()

        if self.categorical_columns:
            self.oe.fit(X[self.categorical_columns])
            for i, col in enumerate(self.categorical_columns):
                cats = self.oe.categories_[i]
                self.category_maps[col] = {cat: idx + 1 for idx, cat in enumerate(cats)}  # type: ignore

        X_cat_tensor, X_num_tensor = self._prepare_tensors(X)
        n_samples = X_num_tensor.shape[0]

        # Decide the train/val split FIRST so numerical standardization can be
        # computed from training rows only (avoids leaking held-out stats into
        # the early-stopping validation loss).
        if self.early_stopping:
            indices = np.arange(n_samples)
            train_idx, val_idx = train_test_split(
                indices, test_size=self.validation_split, random_state=0
            )
        else:
            train_idx, val_idx = np.arange(n_samples), None

        # Standardize numerical columns for training stability / to keep the
        # reconstruction MSE on a comparable scale to the categorical
        # cross-entropy terms. Stats come from the training rows only and are
        # used inside fit() alone -- transform() never runs data through the
        # model (it only reads the embedding tables), so no scaler persists.
        if self.numerical_columns:
            train_idx_stats = torch.as_tensor(train_idx, dtype=torch.long, device=self.device)
            num_mean = X_num_tensor[train_idx_stats].mean(dim=0, keepdim=True)
            num_std = X_num_tensor[train_idx_stats].std(dim=0, keepdim=True)
            num_std = torch.where(num_std < 1e-8, torch.ones_like(num_std), num_std)
            X_num_tensor = (X_num_tensor - num_mean) / num_std

        val_dataloader = None
        if self.early_stopping:
            train_idx_t = torch.as_tensor(train_idx, dtype=torch.long, device=self.device)
            val_idx_t = torch.as_tensor(val_idx, dtype=torch.long, device=self.device)

            train_dataset = TensorDataset(X_num_tensor[train_idx_t], X_cat_tensor[train_idx_t])
            val_dataset = TensorDataset(X_num_tensor[val_idx_t], X_cat_tensor[val_idx_t])
            dataloader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True)
            val_dataloader = DataLoader(val_dataset, batch_size=self.batch_size, shuffle=False)
        else:
            dataset = TensorDataset(X_num_tensor, X_cat_tensor)
            dataloader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        self._create_model()
        if self.model is None:
            raise AttributeError("Model assigned to None. Please check model initialization")
        self.model.to(self.device)  # type: ignore

        cat_criterion = nn.CrossEntropyLoss()
        num_criterion = nn.MSELoss()
        optimizer = optim.Adam(
            self.model.parameters(), lr=self.learning_rate,  # type: ignore
            weight_decay=self.weight_decay
        )

        def reconstruction_loss(batch_num, batch_cat):
            noisy_num = _swap_noise(batch_num, self.swap_prob)
            noisy_cat = _swap_noise(batch_cat, self.swap_prob)
            cat_logits, num_recon = self.model(noisy_num, noisy_cat)  # type: ignore

            loss = 0.0
            for i, logits in enumerate(cat_logits):
                loss = loss + cat_criterion(logits, batch_cat[:, i])
            if num_recon is not None:
                loss = loss + num_criterion(num_recon, batch_num)
            return loss

        best_val_loss = float("inf")
        best_state = None
        epochs_without_improvement = 0

        for epoch in range(self.epochs):
            self.model.train()  # type: ignore
            for batch_num, batch_cat in dataloader:
                optimizer.zero_grad()
                loss = reconstruction_loss(batch_num, batch_cat)
                loss.backward()
                optimizer.step()
            # Optional: print(f"Epoch {epoch+1} done")

            if self.early_stopping and val_dataloader is not None:
                self.model.eval()  # type: ignore
                val_loss = 0.0
                with torch.no_grad():
                    for batch_num, batch_cat in val_dataloader:
                        val_loss += reconstruction_loss(batch_num, batch_cat).item()
                val_loss /= max(len(val_dataloader), 1)

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_state = copy.deepcopy(self.model.state_dict())  # type: ignore
                    epochs_without_improvement = 0
                else:
                    epochs_without_improvement += 1
                    if epochs_without_improvement >= self.patience:
                        break

        if self.early_stopping and best_state is not None:
            self.model.load_state_dict(best_state)  # type: ignore

        return self

    def transform(self, X):
        if self.model is None:
            return X

        self.model.eval()
        X_copy = X.copy()

        for idx, col in enumerate(self.categorical_columns):
            if col not in X_copy.columns:
                raise ValueError(f"Column {col} missing from input data")

            emb_matrix = self.model.embeddings[idx].weight.data.cpu().numpy()  # type: ignore

            cat_to_vec = {}
            for cat, vocab_idx in self.category_maps[col].items():
                cat_to_vec[cat] = emb_matrix[vocab_idx]

            unknown_vec = emb_matrix[0]

            def map_val(val):
                return cat_to_vec.get(val, unknown_vec)

            vectors = X_copy[col].map(map_val)
            col_names = [f"{col}_embed_{i}" for i in range(emb_matrix.shape[1])]
            embed_df = pd.DataFrame(vectors.tolist(), index=X_copy.index, columns=col_names)

            X_copy = pd.concat([X_copy, embed_df], axis=1)

        if self.drop_original and self.categorical_columns:
            X_copy = X_copy.drop(columns=self.categorical_columns)

        return X_copy

    def _prepare_tensors(self, X):
        n_samples = len(X)

        if self.categorical_columns:
            encoded = self.oe.transform(X[self.categorical_columns])
            encoded = encoded + 1
            X_cat_tensor = torch.tensor(encoded, dtype=torch.long).to(self.device)
        else:
            X_cat_tensor = torch.zeros((n_samples, 0), dtype=torch.long, device=self.device)

        if self.numerical_columns:
            X_num_tensor = torch.tensor(X[self.numerical_columns].values, dtype=torch.float32).to(self.device)
        else:
            X_num_tensor = torch.zeros((n_samples, 0), dtype=torch.float32, device=self.device)

        return X_cat_tensor, X_num_tensor

    def _create_model(self):
        embedding_configs = []
        for col in self.categorical_columns:
            n_cat = len(self.category_maps[col]) + 1
            if self.embedding_size:
                dim = self.embedding_size
            else:
                dim = min(50, int(np.ceil(n_cat / 2)))
            embedding_configs.append((n_cat, dim))

        self.model = _DAEModel(
            embedding_configs=embedding_configs,
            n_numerical=len(self.numerical_columns),
            hidden_units=self.hidden_units,
            embedding_dropout=self.embedding_dropout
        )
