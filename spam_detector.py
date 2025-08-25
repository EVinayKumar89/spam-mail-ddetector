#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Spam Mail Detector

This script implements a machine learning model to classify emails/messages as spam or ham (non-spam).
It demonstrates the complete workflow of a text classification problem, including:
- Data loading and exploration
- Text preprocessing
- Feature extraction
- Model training and evaluation
- Results visualization

Author: [Your Name]
Date: [Current Date]
"""

# Import necessary libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import re
import string
import time
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import confusion_matrix, classification_report
from wordcloud import WordCloud

# Set random seed for reproducibility
np.random.seed(42)

# Download NLTK resources (uncomment first time)
print("Note: Skipping NLTK downloads due to potential SSL issues.")
# Uncomment these lines if you need to download NLTK resources
# nltk.download('punkt')
# nltk.download('stopwords')
print("Using local stopwords list instead.\n")

# Create a simple stopwords list to use if NLTK download fails
ENGLISH_STOPWORDS = ['i', 'me', 'my', 'myself', 'we', 'our', 'ours', 'ourselves', 'you', "you're", "you've", "you'll", "you'd", 'your', 'yours', 'yourself', 'yourselves', 'he', 'him', 'his', 'himself', 'she', "she's", 'her', 'hers', 'herself', 'it', "it's", 'its', 'itself', 'they', 'them', 'their', 'theirs', 'themselves', 'what', 'which', 'who', 'whom', 'this', 'that', "that'll", 'these', 'those', 'am', 'is', 'are', 'was', 'were', 'be', 'been', 'being', 'have', 'has', 'had', 'having', 'do', 'does', 'did', 'doing', 'a', 'an', 'the', 'and', 'but', 'if', 'or', 'because', 'as', 'until', 'while', 'of', 'at', 'by', 'for', 'with', 'about', 'against', 'between', 'into', 'through', 'during', 'before', 'after', 'above', 'below', 'to', 'from', 'up', 'down', 'in', 'out', 'on', 'off', 'over', 'under', 'again', 'further', 'then', 'once', 'here', 'there', 'when', 'where', 'why', 'how', 'all', 'any', 'both', 'each', 'few', 'more', 'most', 'other', 'some', 'such', 'no', 'nor', 'not', 'only', 'own', 'same', 'so', 'than', 'too', 'very', 's', 't', 'can', 'will', 'just', 'don', "don't", 'should', "should've", 'now', 'd', 'll', 'm', 'o', 're', 've', 'y', 'ain', 'aren', "aren't", 'couldn', "couldn't", 'didn', "didn't", 'doesn', "doesn't", 'hadn', "hadn't", 'hasn', "hasn't", 'haven', "haven't", 'isn', "isn't", 'ma', 'mightn', "mightn't", 'mustn', "mustn't", 'needn', "needn't", 'shan', "shan't", 'shouldn', "shouldn't", 'wasn', "wasn't", 'weren', "weren't", 'won', "won't", 'wouldn', "wouldn't"]

# Step 1: Load the dataset
def load_data():
    """
    Load the SMS Spam Collection dataset.
    
    The dataset contains SMS messages labeled as spam or ham (non-spam).
    
    Returns:
        pandas.DataFrame: DataFrame containing the messages and their labels
    """
    print("Step 1: Loading dataset...")
    
    # URL for the dataset
    url = "https://raw.githubusercontent.com/mohitgupta-omg/Kaggle-SMS-Spam-Collection-Dataset-/master/spam.csv"
    
    # Load the dataset
    try:
        df = pd.read_csv(url, encoding='latin-1')
        # Keep only the relevant columns
        df = df[['v1', 'v2']]
        # Rename columns for clarity
        df.columns = ['label', 'message']
        print(f"Dataset loaded successfully with {df.shape[0]} messages.")
        return df
    except Exception as e:
        print(f"Error loading dataset: {e}")
        # If online loading fails, try to load from a local file
        try:
            df = pd.read_csv('spam.csv', encoding='latin-1')
            df = df[['v1', 'v2']]
            df.columns = ['label', 'message']
            print(f"Dataset loaded from local file with {df.shape[0]} messages.")
            return df
        except:
            # Create a small sample dataset for demonstration
            print("Creating a sample dataset for demonstration...")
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
    print(df[df['label'] == 'ham']['message'].sample(3).values)
    
    print("\nSample spam messages:")
    print(df[df['label'] == 'spam']['message'].sample(3).values)
    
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
    
    # Generate word clouds for spam and ham messages
    print("\nGenerating word clouds...")
    generate_word_clouds(df)
    
    print("Data exploration completed.")

def generate_word_clouds(df):
    """
    Generate word clouds for spam and ham messages.
    
    Args:
        df (pandas.DataFrame): DataFrame containing the messages and their labels
    """
    # Word cloud for spam messages
    spam_messages = ' '.join(df[df['label'] == 'spam']['message'])
    spam_wordcloud = WordCloud(width=800, height=400, background_color='white', 
                              max_words=100, contour_width=3, contour_color='steelblue')
    spam_wordcloud.generate(spam_messages)
    
    plt.figure(figsize=(10, 6))
    plt.imshow(spam_wordcloud, interpolation='bilinear')
    plt.title('Word Cloud for Spam Messages')
    plt.axis('off')
    plt.savefig('spam_wordcloud.png')
    plt.close()
    
    # Word cloud for ham messages
    ham_messages = ' '.join(df[df['label'] == 'ham']['message'])
    ham_wordcloud = WordCloud(width=800, height=400, background_color='white',
                             max_words=100, contour_width=3, contour_color='steelblue')
    ham_wordcloud.generate(ham_messages)
    
    plt.figure(figsize=(10, 6))
    plt.imshow(ham_wordcloud, interpolation='bilinear')
    plt.title('Word Cloud for Ham Messages')
    plt.axis('off')
    plt.savefig('ham_wordcloud.png')
    plt.close()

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
    
    # Initialize stemmer
    stemmer = PorterStemmer()
    
    # Get English stopwords (use custom list if NLTK download failed)
    try:
        stop_words = set(stopwords.words('english'))
    except:
        stop_words = set(ENGLISH_STOPWORDS)
        print("Using custom stopwords list.")

    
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
        
        # Tokenize the text (simple split if nltk tokenizer fails)
        try:
            tokens = nltk.word_tokenize(text)
        except:
            tokens = text.split()

        
        # Remove stopwords and apply stemming
        cleaned_tokens = [stemmer.stem(word) for word in tokens if word not in stop_words and len(word) > 2]
        
        # Join tokens back into a string
        cleaned_text = ' '.join(cleaned_tokens)
        
        return cleaned_text
    
    # Apply text cleaning to all messages
    print("Cleaning and normalizing messages...")
    processed_df['processed_message'] = processed_df['message'].apply(clean_text)
    
    # Display sample of processed messages
    print("\nSample of processed messages:")
    sample_processed = processed_df[['message', 'processed_message', 'label']].sample(5)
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
    else:  # tfidf
        print("Using TF-IDF for feature extraction...")
        vectorizer = TfidfVectorizer(max_features=5000)
    
    # Transform the text data into feature vectors
    X_train_features = vectorizer.fit_transform(X_train)
    X_test_features = vectorizer.transform(X_test)
    
    print(f"Number of features: {X_train_features.shape[1]}")
    print(f"Training features shape: {X_train_features.shape}")
    print(f"Testing features shape: {X_test_features.shape}")
    
    # Get the most important features
    if feature_type == 'tfidf':
        feature_names = vectorizer.get_feature_names_out()
        print("\nTop 20 features by TF-IDF score:")
        # Get the sum of TF-IDF values for each term across all documents
        tfidf_sum = X_train_features.sum(axis=0).A1
        # Get the indices of the top features
        top_indices = tfidf_sum.argsort()[-20:][::-1]
        # Print the top features and their scores
        for idx in top_indices:
            print(f"{feature_names[idx]}: {tfidf_sum[idx]:.4f}")
    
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
        'Naive Bayes': MultinomialNB(),
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42)
    }
    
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
        
        # Create confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        
        # Store results
        results[name] = {
            'model': model,
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'confusion_matrix': cm,
            'training_time': training_time
        }
        
        # Print performance metrics
        print(f"Training time: {training_time:.2f} seconds")
        print(f"Accuracy: {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall: {recall:.4f}")
        print(f"F1 Score: {f1:.4f}")
        
        # Print classification report
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred, target_names=['Ham', 'Spam']))
        
        # Plot confusion matrix
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['Ham', 'Spam'], yticklabels=['Ham', 'Spam'])
        plt.title(f'Confusion Matrix - {name}')
        plt.xlabel('Predicted Label')
        plt.ylabel('True Label')
        plt.savefig(f'confusion_matrix_{name.replace(" ", "_").lower()}.png')
        plt.close()
    
    print("Model training and evaluation completed.")
    return results

# Step 6: Compare model performance
def compare_models(results):
    """
    Compare the performance of different models.
    
    Args:
        results (dict): Dictionary containing model results
    """
    print("\nStep 6: Comparing model performance...")
    
    # Create a DataFrame to compare model performance
    model_names = list(results.keys())
    metrics = ['accuracy', 'precision', 'recall', 'f1_score', 'training_time']
    
    comparison_data = []
    for name in model_names:
        row = [name]
        for metric in metrics:
            row.append(results[name][metric])
        comparison_data.append(row)
    
    comparison_df = pd.DataFrame(comparison_data, columns=['Model'] + metrics)
    print("\nModel Comparison:")
    print(comparison_df)
    
    # Plot model performance comparison
    plt.figure(figsize=(12, 8))
    
    # Create a bar plot for each metric
    metrics_to_plot = ['accuracy', 'precision', 'recall', 'f1_score']
    x = np.arange(len(model_names))
    width = 0.2
    
    for i, metric in enumerate(metrics_to_plot):
        values = [results[name][metric] for name in model_names]
        plt.bar(x + i*width, values, width, label=metric.capitalize())
    
    plt.xlabel('Models')
    plt.ylabel('Score')
    plt.title('Model Performance Comparison')
    plt.xticks(x + width*1.5, model_names)
    plt.legend()
    plt.ylim(0, 1.1)
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.savefig('model_comparison.png')
    plt.close()
    
    # Find the best model based on F1 score
    best_model_name = comparison_df.loc[comparison_df['f1_score'].idxmax()]['Model']
    best_f1 = comparison_df['f1_score'].max()
    
    print(f"\nBest performing model based on F1 score: {best_model_name} with F1 score of {best_f1:.4f}")
    print("Model comparison completed.")

# Step 7: Test with custom messages
def test_custom_messages(vectorizer, best_model):
    """
    Test the best model with custom messages.
    
    Args:
        vectorizer: The fitted vectorizer
        best_model: The best performing model
    """
    print("\nStep 7: Testing with custom messages...")
    
    # Define custom messages
    custom_messages = [
        "Congratulations! You've won a $1000 gift card. Click here to claim your prize: http://bit.ly/claim-prize",
        "Hey, can we reschedule our meeting to tomorrow at 2pm?",
        "URGENT: Your account has been compromised. Reply with your password to secure your account.",
        "I'll be home by 6pm. Do you need me to pick up anything from the store?",
        "FREE entry to the biggest show in town! Text YES to 12345 to claim your tickets now!"
    ]
    
    # Preprocess custom messages
    stemmer = PorterStemmer()
    stop_words = set(stopwords.words('english'))
    
    def clean_text(text):
        text = text.lower()
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        text = re.sub(r'<.*?>', '', text)
        text = text.translate(str.maketrans('', '', string.punctuation))
        text = re.sub(r'\d+', '', text)
        tokens = nltk.word_tokenize(text)
        cleaned_tokens = [stemmer.stem(word) for word in tokens if word not in stop_words and len(word) > 2]
        cleaned_text = ' '.join(cleaned_tokens)
        return cleaned_text
    
    processed_messages = [clean_text(msg) for msg in custom_messages]
    
    # Extract features
    features = vectorizer.transform(processed_messages)
    
    # Make predictions
    predictions = best_model.predict(features)
    probabilities = best_model.predict_proba(features)[:, 1]  # Probability of being spam
    
    # Display results
    print("\nCustom Message Test Results:")
    print("-" * 80)
    print(f"{'Message':<60} | {'Prediction':<10} | {'Spam Probability':<15}")
    print("-" * 80)
    
    for i, msg in enumerate(custom_messages):
        prediction = "Spam" if predictions[i] == 1 else "Ham"
        print(f"{msg[:57]+'...' if len(msg) > 57 else msg:<60} | {prediction:<10} | {probabilities[i]:.4f}")
    
    print("-" * 80)
    print("Custom message testing completed.")

# Main function
def main():
    """
    Main function to run the spam detector.
    """
    print("=== Spam Mail Detector ===\n")
    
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
    
    # Step 6: Compare model performance
    compare_models(results)
    
    # Step 7: Test with custom messages
    # Find the best model based on F1 score
    best_model_name = max(results, key=lambda x: results[x]['f1_score'])
    best_model = results[best_model_name]['model']
    
    test_custom_messages(vectorizer, best_model)
    
    print("\n=== Spam Mail Detector Completed ===")

# Run the main function
if __name__ == "__main__":
    main()