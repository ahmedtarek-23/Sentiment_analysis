import pandas as pd
import re


def clean_for_model(text):
    """Clean the text for the model by removing special character and extra spaces.
    We keep punctuation but swap out links and mentions for standard tokens
    """
    if not isinstance(text, str):
        return ""
    
    text = re.sub(r'@\w+', "@user", text)  # Replace mentions with @user
    text = re.sub(r'http\S+|www\S+|https\S+', 'http', text, flags=re.MULTILINE)
    text = re.sub(r'\s+', ' ', text).strip()  # Remove extra spaces
    return text


def prepare_dataset(twitter_file, reddit_file):
    twitter_df = pd.read_csv(twitter_file)
    reddit_df = pd.read_csv(reddit_file)
    
    # Standardize column names
    reddit_df.rename(columns={'clean_comment': 'text'}, inplace=True)
    twitter_df.rename(columns={'clean_text': 'text'}, inplace=True)
    df = pd.concat([reddit_df, twitter_df], ignore_index=True)

    sentiment_map = {1: 'Positive', 0: 'Neutral', -1: 'Negative'}
    df['sentiment_label'] = df['category'].map(sentiment_map)
    df['model_text'] = df['text'].apply(clean_for_model)
    
    return df

# If you run this file directly, it will test the pipeline
if __name__ == "__main__":
    df = prepare_dataset('data/Reddit_Data.csv', 'data/Twitter_Data.csv')
    print(f"\nPipeline Complete! Total clean rows: {len(df)}")
    print(df[['model_text', 'sentiment_label']].head()) 