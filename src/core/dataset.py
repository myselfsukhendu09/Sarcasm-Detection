import json
import pandas as pd
from sklearn.model_selection import train_test_split
from .config import RAW_DATA_PATH, TRAIN_SPLIT, RANDOM_SEED

def load_and_preprocess_data(path=RAW_DATA_PATH):
    """
    Loads the news headlines dataset from JSON and performs initial split.
    The dataset is expected in a line-by-line JSON format common for this task.
    """
    data = []
    try:
        with open(path, 'r') as f:
            for line in f:
                data.append(json.loads(line))
    except FileNotFoundError:
        print(f"[ERROR] Dataset not found at {path}. Please run scripts/setup_dataset.py first.")
        return None, None

    df = pd.DataFrame(data)
    
    # 80-20 professional split requested by stakeholders
    train_df, test_df = train_test_split(
        df, 
        test_size=(1 - TRAIN_SPLIT), 
        random_state=RANDOM_SEED, 
        stratify=df['is_sarcastic']
    )
    
    return train_df, test_df

class SarcasmDataset(torch.utils.data.Dataset):
    """
    Production-grade PyTorch Dataset for Transformer-based Tokenization 
    and Numerical Feature Integration.
    """
    def __init__(self, headlines, extra_features, labels, tokenizer, max_len):
        self.headlines = headlines
        self.extra_features = extra_features
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.headlines)

    def __getitem__(self, item):
        headline = str(self.headlines[item])
        label = self.labels[item]
        extra = torch.tensor(self.extra_features[item], dtype=torch.float)

        encoding = self.tokenizer.encode_plus(
            headline,
            add_special_tokens=True,
            max_length=self.max_len,
            return_token_type_ids=False,
            padding='max_length',
            truncation=True,
            return_attention_mask=True,
            return_tensors='pt',
        )

        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'extra_features': extra,
            'labels': torch.tensor(label, dtype=torch.long)
        }
