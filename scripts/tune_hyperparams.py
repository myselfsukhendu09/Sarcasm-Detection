import optuna
import torch
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification, AdamW
from torch.utils.data import DataLoader
import numpy as np
import os

from src.core.config import (
    MODEL_NAME, BATCH_SIZE, MAX_LENGTH, DEVICE, RANDOM_SEED
)
from src.core.dataset import load_and_preprocess_data, SarcasmDataset

def objective(trial):
    # Hyperparameters to tune natively through Bayesian Optimization limits
    lr = trial.suggest_float("lr", 1e-6, 5e-5, log=True)
    batch_size = trial.suggest_categorical("batch_size", [16, 32])
    num_epochs = trial.suggest_int("epochs", 2, 4)

    # 1. Setup Data
    train_df, val_df = load_and_preprocess_data()
    # Use small subset for faster tuning cycles
    train_df = train_df.sample(frac=0.2, random_state=RANDOM_SEED)
    val_df = val_df.sample(frac=0.2, random_state=RANDOM_SEED)

    tokenizer = DistilBertTokenizer.from_pretrained(MODEL_NAME)
    
    train_dataset = SarcasmDataset(
        headlines=train_df.headline.to_numpy(),
        labels=train_df.is_sarcastic.to_numpy(),
        tokenizer=tokenizer,
        max_len=MAX_LENGTH
    )
    
    val_dataset = SarcasmDataset(
        headlines=val_df.headline.to_numpy(),
        labels=val_df.is_sarcastic.to_numpy(),
        tokenizer=tokenizer,
        max_len=MAX_LENGTH
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size)

    # 2. Build Model
    model = DistilBertForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)
    model.to(DEVICE)
    optimizer = AdamW(model.parameters(), lr=lr)

    # 3. Training Loop
    for epoch in range(num_epochs):
        model.train()
        for batch in train_loader:
            optimizer.zero_grad()
            input_ids = batch['input_ids'].to(DEVICE)
            attention_mask = batch['attention_mask'].to(DEVICE)
            labels = batch['labels'].to(DEVICE)
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss
            loss.backward()
            optimizer.step()

    # 4. Evaluation
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for batch in val_loader:
            input_ids = batch['input_ids'].to(DEVICE)
            attention_mask = batch['attention_mask'].to(DEVICE)
            labels = batch['labels'].to(DEVICE)
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            _, preds = torch.max(outputs.logits, dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    accuracy = correct / total
    return accuracy

def run_tuning():
    print("--- Initiating Optuna Hyperparameter Optimization Study ---")
    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=5) # 5 trials for demonstration purposes

    print("\n--- Tuning Study Complete ---")
    print(f"Best Trial Accuracy: {study.best_trial.value:.4f}")
    print("Best Parameters:")
    for key, value in study.best_trial.params.items():
        print(f"  {key}: {value}")

if __name__ == "__main__":
    run_tuning()
