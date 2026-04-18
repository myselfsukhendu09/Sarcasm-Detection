import torch
from transformers import DistilBertTokenizer, AdamW, get_linear_schedule_with_warmup
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report
import numpy as np
import os

from src.core.config import (
    MODEL_NAME, BATCH_SIZE, MAX_LENGTH, EPOCHS, LEARNING_RATE, 
    DEVICE, MODELS_DIR, REPORTS_DIR, RANDOM_SEED
)
from src.core.dataset import load_and_preprocess_data, SarcasmDataset
from src.core.feature_engineering import extract_features
from src.core.model import HybridSarcasmModel

def train_hybrid_pipeline():
    # Set seeds for reproducibility
    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    # 1. Load Data & Apply Expert Feature Engineering
    train_df, test_df = load_and_preprocess_data()
    if train_df is None: return
    
    train_df = extract_features(train_df)
    test_df = extract_features(test_df)

    # Select numerical features for the hybrid layer
    feature_cols = ['is_onion', 'exclamation_count', 'question_count', 'has_quotes', 'upper_ratio', 'word_count']
    num_extra = len(feature_cols)

    # 2. Setup Tokenizer & DataLoaders
    tokenizer = DistilBertTokenizer.from_pretrained(MODEL_NAME)
    
    train_dataset = SarcasmDataset(
        headlines=train_df.headline.to_numpy(),
        extra_features=train_df[feature_cols].to_numpy(),
        labels=train_df.is_sarcastic.to_numpy(),
        tokenizer=tokenizer,
        max_len=MAX_LENGTH
    )
    
    test_dataset = SarcasmDataset(
        headlines=test_df.headline.to_numpy(),
        extra_features=test_df[feature_cols].to_numpy(),
        labels=test_df.is_sarcastic.to_numpy(),
        tokenizer=tokenizer,
        max_len=MAX_LENGTH
    )

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE)

    # 3. Initialize Hybrid Model
    model = HybridSarcasmModel(MODEL_NAME, num_extra_features=num_extra)
    model.to(DEVICE)

    # 4. Optimization Sequence
    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE, correct_bias=False)
    total_steps = len(train_loader) * EPOCHS
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=0, num_training_steps=total_steps)
    loss_fn = torch.nn.CrossEntropyLoss().to(DEVICE)

    print(f"--- Initiating Hybrid Model Optimization on {DEVICE} ---")
    
    for epoch in range(EPOCHS):
        model.train()
        train_losses = []
        for batch in train_loader:
            optimizer.zero_grad()
            
            input_ids = batch['input_ids'].to(DEVICE)
            attention_mask = batch['attention_mask'].to(DEVICE)
            extra_f = batch['extra_features'].to(DEVICE)
            labels = batch['labels'].to(DEVICE)

            logits = model(input_ids=input_ids, attention_mask=attention_mask, extra_features=extra_f)
            loss = loss_fn(logits, labels)
            train_losses.append(loss.item())
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

        print(f"Epoch {epoch + 1}/{EPOCHS} | Train Loss: {np.mean(train_losses):.4f}")

    # 5. Evaluation Phase
    print("\n--- Examining Hybrid Model Performance (Target Accuracy: 95%+) ---")
    model.eval()
    predictions = []
    real_values = []

    with torch.no_grad():
        for batch in test_loader:
            input_ids = batch['input_ids'].to(DEVICE)
            attention_mask = batch['attention_mask'].to(DEVICE)
            extra_f = batch['extra_features'].to(DEVICE)
            labels = batch['labels'].to(DEVICE)

            logits = model(input_ids=input_ids, attention_mask=attention_mask, extra_features=extra_f)
            _, preds = torch.max(logits, dim=1)
            
            predictions.extend(preds.cpu().tolist())
            real_values.extend(labels.cpu().tolist())

    # 6. Reporting Artifacts
    report = classification_report(real_values, predictions, target_names=['Neutral', 'Sarcastic'])
    print(report)
    
    if not os.path.exists(REPORTS_DIR): os.makedirs(REPORTS_DIR)
    with open(os.path.join(REPORTS_DIR, "hybrid_classification_report.txt"), "w") as f:
        f.write(report)

    # 7. Persistence
    if not os.path.exists(MODELS_DIR): os.makedirs(MODELS_DIR)
    torch.save(model.state_dict(), os.path.join(MODELS_DIR, "hybrid_sarcasm_model.pth"))
    tokenizer.save_pretrained(os.path.join(MODELS_DIR, "hybrid_sarcasm_tokenizer"))
    print(f"\n[Artifact] Hybrid Model weights safely committed to {MODELS_DIR}")

if __name__ == "__main__":
    train_hybrid_pipeline()
