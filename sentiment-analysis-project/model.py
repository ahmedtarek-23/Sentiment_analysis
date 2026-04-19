from transformers import pipeline

class SentimentAnalyzer:
    def __init__(self):
        """
        This is the constructor. It runs ONCE when you start your app.
        We load the heavy Hugging Face model here so we don't have to 
        re-download or reload it for every single tweet.
        """
       
        self.analyzer = pipeline(
            task="sentiment-analysis",
            model="cardiffnlp/twitter-roberta-base-sentiment",
            tokenizer="cardiffnlp/twitter-roberta-base-sentiment"
        )
        
        # cardiffnlp/twitter-roberta-base-sentiment outputs LABEL_0/1/2
        # LABEL_0 = Negative, LABEL_1 = Neutral, LABEL_2 = Positive
        self.label_mapping = {
            'LABEL_0': 'Negative',
            'LABEL_1': 'Neutral',
            'LABEL_2': 'Positive'
        }

    def predict_single(self, text):
        """
        Takes a single clean text string, feeds it to the model, 
        and returns the human-readable sentiment and the confidence score.
        """
        # Defensive check: If the text is empty or not a string, default to Neutral
        if not text or not isinstance(text, str):
            return "Neutral", 0.0
            
        try:
            # We slice the text [:512] because Transformers crash if given more than 512 tokens
            result = self.analyzer(text[:512])[0] 
            
            raw_label = result['label']
            confidence = result['score']
            
            # Look up the human label, default to "Unknown" if something weird happens
            human_label = self.label_mapping.get(raw_label, "Unknown")
            
            return human_label, confidence
            
        except Exception as e:
            print(f"Error predicting text: {text}. Error: {e}")
            return "Neutral", 0.0

# --- Quick Local Test ---
# If you run this file directly in the terminal (python model.py), 
# it will test the code below. If you import it into another file, this won't run.
if __name__ == "__main__":
    bot = SentimentAnalyzer()
    
    # Let's test a sample Reddit/Twitter style comment
    test_comment = "Honestly, this code is pretty clean ngl 🔥"
    label, score = bot.predict_single(test_comment)
    
    print("-" * 30)
    print(f"Input: '{test_comment}'")
    print(f"Prediction: {label}")
    print(f"Confidence: {score:.4f} (or {score * 100:.1f}%)")
    print("-" * 30)