import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
import os

from src.core.config import RAW_DATA_PATH, OUTPUTS_DIR
from src.core.dataset import load_and_preprocess_data

def perform_eda():
    print("--- Initiating Exploratory Data Analysis (EDA) Sequence ---")
    
    if not os.path.exists(OUTPUTS_DIR):
        os.makedirs(OUTPUTS_DIR)

    # Load Full Data
    train_df, test_df = load_and_preprocess_data()
    df = pd.concat([train_df, test_df])

    # 1. Class Distribution
    plt.figure(figsize=(8, 6))
    sns.countplot(x='is_sarcastic', data=df, palette='viridis')
    plt.title('Target Class Distribution (0: Neutral, 1: Sarcastic)')
    plt.savefig(os.path.join(OUTPUTS_DIR, "class_distribution.png"))
    print(f"[Artifact] Class distribution plot saved to {OUTPUTS_DIR}")

    # 2. Headline Length Analysis
    df['char_count'] = df['headline'].apply(len)
    df['word_count'] = df['headline'].apply(lambda x: len(x.split()))

    plt.figure(figsize=(12, 6))
    sns.histplot(data=df, x='word_count', hue='is_sarcastic', kde=True, bins=30, palette='magma')
    plt.title('Word Count Distribution by Class')
    plt.savefig(os.path.join(OUTPUTS_DIR, "word_count_distribution.png"))

    # 3. Word Cloud for Sarcastic Content
    sarcastic_text = " ".join(df[df['is_sarcastic'] == 1]['headline'])
    wc = WordCloud(width=800, height=400, background_color='black', colormap='YlOrRd').generate(sarcastic_text)
    
    plt.figure(figsize=(15, 7))
    plt.imshow(wc, interpolation='bilinear')
    plt.axis("off")
    plt.title('Sarcastic Vocabulary Heatmap (WordCloud)')
    plt.savefig(os.path.join(OUTPUTS_DIR, "sarcastic_wordcloud.png"))

    print("\n--- EDA Telemetry Summary ---")
    print(f"Total Headlines: {len(df)}")
    print(f"Sarcastic: {len(df[df['is_sarcastic'] == 1])} ({len(df[df['is_sarcastic'] == 1])/len(df):.2%})")
    print(f"Neutral: {len(df[df['is_sarcastic'] == 0])} ({len(df[df['is_sarcastic'] == 0])/len(df):.2%})")
    print(f"Avg Word Count: {df['word_count'].mean():.2f}")
    
    # Save descriptive statistics
    stats = df.groupby('is_sarcastic')[['char_count', 'word_count']].describe()
    stats.to_csv(os.path.join(OUTPUTS_DIR, "data_statistics.csv"))
    print(f"[Artifact] Descriptive statistics saved to {OUTPUTS_DIR}")

if __name__ == "__main__":
    perform_eda()
