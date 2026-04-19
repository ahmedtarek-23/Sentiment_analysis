# 🧠 Social Media Sentiment Analysis (Reddit & Twitter)

An end-to-end Machine Learning pipeline that classifies the sentiment of real, noisy social media data using **Transfer Learning** and **Hugging Face Transformers**. 

This project was built as part of the **Uneeq Interns (Task 3)** machine learning challenge. It goes beyond simple word-counting by utilizing a RoBERTa model to natively understand internet sarcasm, slang, and context.

## 🚀 Features

* **Advanced Text Normalization:** Custom Regex pipelines to strip URLs, normalize whitespace, and anonymize user tags (`@user`) to prevent model bias.
* **Deep Learning Inference:** Integrates the `twitter-roberta-base-sentiment` model, pre-trained on 58 million tweets.
* **Batch Processing:** An automated conveyor belt (`batch_process.py`) that rapidly feeds thousands of rows through the AI and saves the output.
* **Interactive Dashboard:** A clean, minimalistic web UI built with Dash and Plotly to visualize the emotional pulse of the dataset.

## 🛠️ Tech Stack

* **Language:** Python
* **AI/NLP:** Hugging Face Transformers (`pipeline`), PyTorch
* **Data Processing:** Pandas, Regex, `tqdm`
* **Frontend UI:** Dash, Plotly

## 📂 Project Structure

```text
├── data/
│   ├── Reddit_Data.csv           # Raw Reddit data
│   ├── Twitter_Data.csv          # Raw Twitter data
│   └── final_dashboard_data.csv  # Cleaned & labeled data (Generated)
├── preprocess.py                 # The data cleaning engine
├── model.py                      # The RoBERTa AI class
├── batch_process.py              # The automation script
├── app.py                        # The interactive web dashboard
└── README.md
