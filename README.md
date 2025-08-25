# Spam Mail Detector

## Project Overview
This project builds a machine learning classifier that distinguishes between spam and non-spam (ham) emails using textual data. It demonstrates the complete workflow of a text classification problem, from data preprocessing to model evaluation.

## Objective
Build a classifier that can accurately identify spam emails based on their content.

## Dataset
We use the SMS Spam Collection dataset from UCI Machine Learning Repository, which contains a set of SMS messages tagged as spam or ham (legitimate).

## Project Structure
- `spam_detector.py`: Main implementation of the spam detector
- `requirements.txt`: List of required Python packages
- `README.md`: Project documentation

## Steps Implemented
1. Loading the dataset (spam or ham messages)
2. Text preprocessing (lowercasing, removing stopwords, tokenization)
3. Feature extraction (converting text to numeric features using TF-IDF)
4. Splitting data into training and testing sets
5. Training a classification model (Naive Bayes and Logistic Regression)
6. Evaluating model performance using accuracy, precision, recall, and F1 score
7. Visualizing results

## Skills Demonstrated
- Text preprocessing techniques
- Feature extraction methods for text data
- Basic Natural Language Processing (NLP)
- Classification algorithms
- Model evaluation metrics
- Data visualization

## How to Run
1. Install the required packages:
   ```
   pip install -r requirements.txt
   ```
2. Run the spam detector script:
   ```
   python spam_detector.py
   ```

## Expected Output
The script will output the performance metrics of the trained models and display visualizations of the results.