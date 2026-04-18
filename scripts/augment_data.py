import nlpaug.augmenter.word as naw
import os
import pandas as pd
from tqdm import tqdm
from src.core.config import DATA_DIR
from src.core.dataset import load_and_preprocess_data

def augment_sarcasm_data():
    """
    Apply Data Augmentation to the minority or training set to boost model robustness.
    Uses contextual word embeddings or synonym replacement for linguistic variety.
    """
    print("--- Initiating NLP Data Augmentation Pipeline ---")
    
    train_df, _ = load_and_preprocess_data()
    if train_df is None: return

    # Sarcastic headlines often have specific patterns; synonym replacement 
    # preserves the ironical sentiment while changing the vocabulary.
    aug = naw.SynonymAug(aug_src='wordnet')

    # Filter only sarcastic headlines for augmentation (to balance if needed or just boost)
    sarcastic_only = train_df[train_df['is_sarcastic'] == 1].copy()
    
    print(f"Applying synonym replacement to {len(sarcastic_only)} sarcastic headlines...")
    
    augmented_headlines = []
    # We'll just do a small sample or full set for demonstration
    for headline in tqdm(sarcastic_only['headline']):
        augmented_text = aug.augment(headline)
        # aug.augment returns a list
        if isinstance(augmented_text, list):
            augmented_headlines.append(augmented_text[0])
        else:
            augmented_headlines.append(augmented_text)

    # Create Augmented DataFrame
    aug_df = pd.DataFrame({
        'headline': augmented_headlines,
        'is_sarcastic': 1,
        'article_link': 'augmented'
    })

    # Combine and Save
    final_train_df = pd.concat([train_df, aug_df]).sample(frac=1, random_state=42).reset_index(drop=True)
    
    output_path = os.path.join(DATA_DIR, "augmented_train.csv")
    final_train_df.to_csv(output_path, index=False)
    
    print(f"\n--- Augmentation Success ---")
    print(f"Original Train Samples: {len(train_df)}")
    print(f"New Augmented Train Samples: {len(final_train_df)}")
    print(f"[Artifact] Augmented training set saved to {output_path}")

if __name__ == "__main__":
    augment_sarcasm_data()
