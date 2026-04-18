import torch
import torch.nn as nn
from transformers import DistilBertModel

class HybridSarcasmModel(nn.Module):
    """
    Expert Hybrid Architecture:
    Combines Contextual Transformer Embeddings (DistilBERT) with 
    Engineered Numerical Features (Domain, Punctuation, Caps).
    """
    def __init__(self, model_name, num_extra_features):
        super(HybridSarcasmModel, self).__init__()
        self.distilbert = DistilBertModel.from_pretrained(model_name)
        
        # BERT hidden size is 768
        self.dropout = nn.Dropout(0.3)
        
        # Feature fusion layer
        # 768 from BERT + N from feature engineering
        self.fc1 = nn.Linear(768 + num_extra_features, 256)
        self.relu = nn.ReLU()
        self.classifier = nn.Linear(256, 2) # Binary: Sarcastic or not

    def forward(self, input_ids, attention_mask, extra_features):
        # 1. Get Transformer Embeddings
        bert_output = self.distilbert(input_ids=input_ids, attention_mask=attention_mask)
        # We take the [CLS] token representation (index 0)
        cls_output = bert_output.last_hidden_state[:, 0, :]
        
        # 2. Concat with Numerical Features
        combined = torch.cat((cls_output, extra_features), dim=1)
        
        # 3. Decision Sequence
        x = self.dropout(combined)
        x = self.fc1(x)
        x = self.relu(x)
        logits = self.classifier(x)
        
        return logits
