#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Simplified Spam Mail Detector

This script implements a simplified version of the spam detector that doesn't rely on NLTK.
It demonstrates the complete workflow of a text classification problem, including:
- Data loading and exploration
- Text preprocessing
- Feature extraction
- Model training and evaluation
- Results visualization
"""

# Import necessary libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import re
import string
import time
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import confusion_matrix, classification_report

# Set random seed for reproducibility
np.random.seed(42)

# Create a simple stopwords list
ENGLISH_STOPWORDS = ['i', 'me', 'my', 'myself', 'we', 'our', 'ours', 'ourselves', 'you', "you're", "you've", "you'll", "you'd", 'your', 'yours', 'yourself', 'yourselves', 'he', 'him', 'his', 'himself', 'she', "she's", 'her', 'hers', 'herself', 'it', "it's", 'its', 'itself', 'they', 'them', 'their', 'theirs', 'themselves', 'what', 'which', 'who', 'whom', 'this', 'that', "that'll", 'these', 'those', 'am', 'is', 'are', 'was', 'were', 'be', 'been', 'being', 'have', 'has', 'had', 'having', 'do', 'does', 'did', 'doing', 'a', 'an', 'the', 'and', 'but', 'if', 'or', 'because', 'as', 'until', 'while', 'of', 'at', 'by', 'for', 'with', 'about', 'against', 'between', 'into', 'through', 'during', 'before', 'after', 'above', 'below', 'to', 'from', 'up', 'down', 'in', 'out', 'on', 'off', 'over', 'under', 'again', 'further', 'then', 'once', 'here', 'there', 'when', 'where', 'why', 'how', 'all', 'any', 'both', 'each', 'few', 'more', 'most', 'other', 'some', 'such', 'no', 'nor', 'not', 'only', 'own', 'same', 'so', 'than', 'too', 'very', 's', 't', 'can', 'will', 'just', 'don', "don't", 'should', "should've", 'now', 'd', 'll', 'm', 'o', 're', 've', 'y', 'ain', 'aren', "aren't", 'couldn', "couldn't", 'didn', "didn't", 'doesn', "doesn't", 'hadn', "hadn't", 'hasn', "hasn't", 'haven', "haven't", 'isn', "isn't", 'ma', 'mightn', "mightn't", 'mustn', "mustn't", 'needn', "needn't", 'shan', "shan't", 'shouldn', "shouldn't", 'wasn', "wasn't", 'weren', "weren't", 'won', "won't", 'wouldn', "wouldn't"]

# Step 1: Load the dataset
def load_data():
    """
    Load the sample spam dataset.
    
    Returns:
        pandas.DataFrame: DataFrame containing the messages and their labels
    """
    print("Step 1: Loading dataset...")
    
    # Create a sample dataset for demonstration
    print("Using sample dataset for demonstration...")
    messages = [
        "Free entry in 2 a wkly comp to win FA Cup final tkts 21st May 2005. Text FA to 87121 to receive entry question(std txt rate)T&C's apply 08452810075over18's",
        "Nah I don't think he goes to usf, he lives around here though",
        "URGENT! You have won a 1 week FREE membership in our £100,000 Prize Jackpot! Txt the word: CLAIM to No: 81010 T&C www.dbuk.net LCCLTD POBOX 4403LDNW1A7RW18",
        "I'm gonna be home soon and i don't want to talk about this stuff anymore tonight, k? I've cried enough today.",
        "SIX chances to win CASH! From 100 to 20,000 pounds txt> CSH11 and send to 87575. Cost 150p/day, 6days, 16+ TsandCs apply Reply HL 4 info",
        "I've been searching for the right words to thank you for this breather. I promise i wont take your help for granted and will fulfil my promise. You have been wonderful and a blessing at all times.",
        "I HAVE A DATE ON SUNDAY WITH WILL!!",
        "XXXMobileMovieClub: To use your credit, click the WAP link in the next txt message or click here>> http://wap. xxxmobilemovieclub.com?n=QJKGIGHJJGCBL",
        "Oh k...i'm watching here:)",
        "Congratulations ur awarded 500 of CD vouchers or 125gift guaranteed & Free entry 2 100 wkly draw txt MUSIC to 87066 TnCs www.Ldew.com1win150ppmx3age16"
    ]
    labels = ['spam', 'ham', 'spam', 'ham', 'spam', 'ham', 'ham', 'spam', 'ham', 'spam']
    df = pd.DataFrame({'label': labels, 'message': messages})
    print(f"Sample dataset created with {df.shape[0]} messages.")
    return df

# Step 2: Explore the dataset
def explore_data(df):
    """
    Explore the dataset to understand its structure and characteristics.
    
    Args:
        df (pandas.DataFrame): DataFrame containing the messages and their labels
    """
    print("\nStep 2: Exploring dataset...")
    
    # Display basic information about the dataset
    print("\nDataset Information:")
    print(f"Total number of messages: {df.shape[0]}")
    print(f"Number of features: {df.shape[1]}")
    
    # Check for missing values
    print("\nMissing values:")
    print(df.isnull().sum())
    
    # Display class distribution
    print("\nClass distribution:")
    class_distribution = df['label'].value_counts()
    print(class_distribution)
    print(f"Percentage of ham messages: {class_distribution['ham']/len(df)*100:.2f}%")
    print(f"Percentage of spam messages: {class_distribution['spam']/len(df)*100:.2f}%")
    
    # Display some sample messages
    print("\nSample ham messages:")
    print(df[df['label'] == 'ham']['message'].sample(min(3, len(df[df['label'] == 'ham']))).values)
    
    print("\nSample spam messages:")
    print(df[df['label'] == 'spam']['message'].sample(min(3, len(df[df['label'] == 'spam']))).values)
    
    # Visualize class distribution
    plt.figure(figsize=(8, 6))
    sns.countplot(x='label', data=df)
    plt.title('Class Distribution: Spam vs Ham')
    plt.xlabel('Message Type')
    plt.ylabel('Count')
    plt.savefig('class_distribution.png')
    plt.close()
    
    # Analyze message length
    df['message_length'] = df['message'].apply(len)
    
    plt.figure(figsize=(10, 6))
    sns.histplot(data=df, x='message_length', hue='label', bins=50, kde=True)
    plt.title('Distribution of Message Length by Class')
    plt.xlabel('Message Length (number of characters)')
    plt.ylabel('Frequency')
    plt.savefig('message_length_distribution.png')
    plt.close()
    
    # Calculate average message length by class
    avg_length_by_class = df.groupby('label')['message_length'].mean()
    print("\nAverage message length by class:")
    print(avg_length_by_class)
    
    print("Data exploration completed.")

# Step 3: Preprocess the text data
def preprocess_text(df):
    """
    Preprocess the text data by cleaning and normalizing the messages.
    
    Args:
        df (pandas.DataFrame): DataFrame containing the messages and their labels
    
    Returns:
        pandas.DataFrame: DataFrame with preprocessed messages
    """
    print("\nStep 3: Preprocessing text data...")
    
    # Create a copy of the dataframe
    processed_df = df.copy()
    
    # Convert labels to binary (0 for ham, 1 for spam)
    processed_df['label_num'] = processed_df['label'].map({'ham': 0, 'spam': 1})
    
    # Get English stopwords
    stop_words = set(ENGLISH_STOPWORDS)
    
    # Define text cleaning function
    def clean_text(text):
        """
        Clean and normalize text data.
        
        Args:
            text (str): Input text to be cleaned
            
        Returns:
            str: Cleaned text
        """
        # Convert to lowercase
        text = text.lower()
        
        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        
        # Remove HTML tags
        text = re.sub(r'<.*?>', '', text)
        
        # Remove punctuation
        text = text.translate(str.maketrans('', '', string.punctuation))
        
        # Remove numbers
        text = re.sub(r'\d+', '', text)
        
        # Tokenize the text (simple split)
        tokens = text.split()
        
        # Remove stopwords and short words
        cleaned_tokens = [word for word in tokens if word not in stop_words and len(word) > 2]
        
        # Join tokens back into a string
        cleaned_text = ' '.join(cleaned_tokens)
        
        return cleaned_text
    
    # Apply text cleaning to all messages
    print("Cleaning and normalizing messages...")
    processed_df['processed_message'] = processed_df['message'].apply(clean_text)
    
    # Display sample of processed messages
    print("\nSample of processed messages:")
    sample_processed = processed_df[['message', 'processed_message', 'label']].sample(min(5, len(processed_df)))
    print(sample_processed)
    
    print("Text preprocessing completed.")
    return processed_df

# Step 4: Feature extraction
def extract_features(processed_df, feature_type='tfidf'):
    """
    Convert text data into numerical features using Bag of Words or TF-IDF.
    
    Args:
        processed_df (pandas.DataFrame): DataFrame with preprocessed messages
        feature_type (str): Type of feature extraction ('bow' for Bag of Words, 'tfidf' for TF-IDF)
    
    Returns:
        tuple: X_train, X_test, y_train, y_test, vectorizer
    """
    print("\nStep 4: Extracting features from text...")
    
    # Split the data into training and testing sets
    X = processed_df['processed_message']
    y = processed_df['label_num']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print(f"Training set size: {len(X_train)}")
    print(f"Testing set size: {len(X_test)}")
    
    # Feature extraction
    if feature_type == 'bow':
        print("Using Bag of Words (CountVectorizer) for feature extraction...")
        vectorizer = CountVectorizer(max_features=5000)
    else:
        print("Using TF-IDF (TfidfVectorizer) for feature extraction...")
        vectorizer = TfidfVectorizer(max_features=5000)
    
    # Transform the text data into feature vectors
    X_train_features = vectorizer.fit_transform(X_train)
    X_test_features = vectorizer.transform(X_test)
    
    print(f"Number of features: {X_train_features.shape[1]}")
    
    # Display the top features (words) based on their importance
    feature_names = vectorizer.get_feature_names_out()
    
    if feature_type == 'tfidf':
        # For TF-IDF, get the features with highest mean TF-IDF score
        tfidf_scores = np.asarray(X_train_features.mean(axis=0)).flatten()
        top_features_idx = tfidf_scores.argsort()[-20:][::-1]
        top_features = [(feature_names[i], tfidf_scores[i]) for i in top_features_idx]
        
        print("\nTop 20 features based on TF-IDF scores:")
        for feature, score in top_features:
            print(f"{feature}: {score:.4f}")
    else:
        # For BoW, get the most frequent words
        bow_sums = np.asarray(X_train_features.sum(axis=0)).flatten()
        top_features_idx = bow_sums.argsort()[-20:][::-1]
        top_features = [(feature_names[i], bow_sums[i]) for i in top_features_idx]
        
        print("\nTop 20 features based on frequency:")
        for feature, count in top_features:
            print(f"{feature}: {int(count)}")
    
    print("Feature extraction completed.")
    return X_train_features, X_test_features, y_train, y_test, vectorizer

# Step 5: Train and evaluate models
def train_and_evaluate_models(X_train, X_test, y_train, y_test):
    """
    Train and evaluate multiple classification models.
    
    Args:
        X_train: Training features
        X_test: Testing features
        y_train: Training labels
        y_test: Testing labels
    
    Returns:
        dict: Dictionary containing trained models and their performance metrics
    """
    print("\nStep 5: Training and evaluating models...")
    
    # Initialize models
    models = {
        'Multinomial Naive Bayes': MultinomialNB(),
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42)
    }
    
    # Dictionary to store results
    results = {}
    
    # Train and evaluate each model
    for name, model in models.items():
        print(f"\nTraining {name}...")
        start_time = time.time()
        
        # Train the model
        model.fit(X_train, y_train)
        
        # Make predictions
        y_pred = model.predict(X_test)
        
        # Calculate training time
        training_time = time.time() - start_time
        
        # Calculate performance metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        
        print(f"Training time: {training_time:.2f} seconds")
        print(f"Accuracy: {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall: {recall:.4f}")
        print(f"F1 Score: {f1:.4f}")
        
        # Generate confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        
        # Plot confusion matrix
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
                   xticklabels=['Ham', 'Spam'], yticklabels=['Ham', 'Spam'])
        plt.title(f'Confusion Matrix - {name}')
        plt.xlabel('Predicted Label')
        plt.ylabel('True Label')
        plt.savefig(f'{name.lower().replace(" ", "_")}_confusion_matrix.png')
        plt.close()
        
        # Print classification report
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred, target_names=['Ham', 'Spam']))
        
        # Store results
        results[name] = {
            'model': model,
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'training_time': training_time,
            'confusion_matrix': cm
        }
    
    print("Model training and evaluation completed.")
    return results

# Step 6: Compare models
def compare_models(results):
    """
    Compare the performance of different models.
    
    Args:
        results (dict): Dictionary containing model results
    
    Returns:
        tuple: Best model name and the model object
    """
    print("\nStep 6: Comparing models...")
    
    # Create a dataframe for comparison
    comparison_df = pd.DataFrame({
        'Model': list(results.keys()),
        'Accuracy': [results[model]['accuracy'] for model in results],
        'Precision': [results[model]['precision'] for model in results],
        'Recall': [results[model]['recall'] for model in results],
        'F1 Score': [results[model]['f1'] for model in results],
        'Training Time (s)': [results[model]['training_time'] for model in results]
    })
    
    # Sort by F1 score (you can change this to any other metric)
    comparison_df = comparison_df.sort_values('F1 Score', ascending=False).reset_index(drop=True)
    
    print("\nModel Comparison:")
    print(comparison_df)
    
    # Visualize model comparison
    plt.figure(figsize=(12, 6))
    
    # Plot accuracy, precision, recall, and F1 score
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1 Score']
    comparison_df_melted = pd.melt(comparison_df, id_vars=['Model'], value_vars=metrics,
                                 var_name='Metric', value_name='Score')
    
    sns.barplot(x='Model', y='Score', hue='Metric', data=comparison_df_melted)
    plt.title('Model Performance Comparison')
    plt.ylim(0, 1.0)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig('model_comparison.png')
    plt.close()
    
    # Determine the best model based on F1 score
    best_model_name = comparison_df.iloc[0]['Model']
    best_model = results[best_model_name]['model']
    
    print(f"\nBest model based on F1 score: {best_model_name}")
    print(f"F1 Score: {results[best_model_name]['f1']:.4f}")
    
    return best_model_name, best_model

# Step 7: Test with custom messages
def test_custom_messages(best_model, vectorizer, custom_messages=None):
    """
    Test the best model with custom messages.
    
    Args:
        best_model: The best performing model
        vectorizer: The vectorizer used for feature extraction
        custom_messages (list): List of custom messages to test
    """
    print("\nStep 7: Testing with custom messages...")
    
    if custom_messages is None:
        custom_messages = [
            "Congratulations! You've won a $1000 gift card. Click here to claim now!",
            "Hey, can we reschedule our meeting to tomorrow at 2pm?",
            "URGENT: Your account has been compromised. Reply with your details to secure your account.",
            "The project report is ready for your review. Let me know your thoughts."
        ]
    
    # Preprocess custom messages
    processed_messages = []
    for message in custom_messages:
        # Apply the same preprocessing steps
        text = message.lower()
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        text = re.sub(r'<.*?>', '', text)
        text = text.translate(str.maketrans('', '', string.punctuation))
        text = re.sub(r'\d+', '', text)
        tokens = text.split()
        cleaned_tokens = [word for word in tokens if word not in ENGLISH_STOPWORDS and len(word) > 2]
        cleaned_text = ' '.join(cleaned_tokens)
        processed_messages.append(cleaned_text)
    
    # Transform messages to feature vectors
    custom_features = vectorizer.transform(processed_messages)
    
    # Make predictions
    predictions = best_model.predict(custom_features)
    
    # Get probability estimates
    if hasattr(best_model, 'predict_proba'):
        probabilities = best_model.predict_proba(custom_features)[:, 1]  # Probability of being spam
    else:
        probabilities = [0.5 if pred == 1 else 0.5 for pred in predictions]  # Placeholder if not available
    
    # Display results
    print("\nPrediction Results:")
    for i, (message, prediction, probability) in enumerate(zip(custom_messages, predictions, probabilities)):
        label = "Spam" if prediction == 1 else "Ham"
        print(f"\nMessage {i+1}: {message}")
        print(f"Prediction: {label}")
        print(f"Spam Probability: {probability:.4f}")
    
    # Visualize predictions
    plt.figure(figsize=(10, 6))
    plt.barh(range(len(custom_messages)), probabilities, color=['red' if p > 0.5 else 'green' for p in probabilities])
    plt.yticks(range(len(custom_messages)), [f"Message {i+1}" for i in range(len(custom_messages))])
    plt.xlabel('Spam Probability')
    plt.title('Spam Probability for Custom Messages')
    plt.axvline(x=0.5, color='black', linestyle='--')
    plt.xlim(0, 1)
    plt.tight_layout()
    plt.savefig('custom_message_predictions.png')
    plt.close()
    
    print("\nCustom message testing completed.")

# Main function
def main():
    """
    Main function to run the spam detector pipeline.
    """
    print("=== Spam Mail Detector ===")
    
    # Step 1: Load the dataset
    df = load_data()
    
    # Step 2: Explore the dataset
    explore_data(df)
    
    # Step 3: Preprocess the text data
    processed_df = preprocess_text(df)
    
    # Step 4: Extract features
    X_train, X_test, y_train, y_test, vectorizer = extract_features(processed_df, feature_type='tfidf')
    
    # Step 5: Train and evaluate models
    results = train_and_evaluate_models(X_train, X_test, y_train, y_test)
    
    # Step 6: Compare models
    best_model_name, best_model = compare_models(results)
    
    # Step 7: Test with custom messages
    test_custom_messages(best_model, vectorizer)
    
    print("\n=== Spam Detection Pipeline Completed ===")

# Run the main function
if __name__ == "__main__":
    main()