import os
import pandas as pd
import re
import nltk
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
import zeyrek
import warnings
from nltk.corpus import stopwords

warnings.filterwarnings('ignore')

# NLTK gereksinimleri
nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)
turkish_stopwords = set(stopwords.words('turkish'))

print("Zeyrek analizörü başlatılıyor...")
analyzer = zeyrek.MorphAnalyzer()

def preprocess_with_lemmatization(text):
    text = text.lower()
    text = re.sub(r'<[^>]+>', ' ', text)
    text = re.sub(r'\d+', '', text)
    text = re.sub(r'[^\w\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    
    tokens = nltk.word_tokenize(text, language='turkish')
    lemma_tokens = []
    
    for token in tokens:
        results = analyzer.analyze(token)
        if results and len(results[0]) > 0:
            lemma_tokens.append(results[0][0].lemma)
        else:
            lemma_tokens.append(token)
            
    final_tokens = [t for t in lemma_tokens if t not in turkish_stopwords]
    return ' '.join(final_tokens)

if __name__ == '__main__':
    base_folder = 'Classification'
    data = []

    print("Veriler yükleniyor ve ön işlemden geçiyor...")
    for category in os.listdir(base_folder):
        category_path = os.path.join(base_folder, category)
        if os.path.isdir(category_path):
            for filename in os.listdir(category_path):
                if filename.endswith('.txt'):
                    with open(os.path.join(category_path, filename), 'r', encoding='utf-8') as f:
                        data.append({'text': f.read().strip(), 'category': category})

    df = pd.DataFrame(data)
    df['clean_text'] = df['text'].apply(preprocess_with_lemmatization)

    vectorizer = CountVectorizer(token_pattern=r'[a-zA-ZıİğĞüÜşŞöÖçÇ]+')
    X = vectorizer.fit_transform(df['clean_text'])
    y = df['category']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1, random_state=42)

    # Modelleri Eğit
    svm_model = SVC(kernel='linear', random_state=42).fit(X_train, y_train)
    nb_model = MultinomialNB().fit(X_train, y_train)

    # Tahminler
    y_pred_svm = svm_model.predict(X_test)
    y_pred_nb = nb_model.predict(X_test)

    print("\n--- SVM Modeli Sonuçları ---")
    print(f"Doğruluk Oranı: %{accuracy_score(y_test, y_pred_svm)*100:.2f}")
    
    print("\n--- Naive Bayes Modeli Sonuçları ---")
    print(f"Doğruluk Oranı: %{accuracy_score(y_test, y_pred_nb)*100:.2f}")

    # Karmaşıklık Matrisleri (Görselleştirme)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    sns.heatmap(confusion_matrix(y_test, y_pred_svm), annot=True, fmt="d", cmap="Blues", ax=axes[0], xticklabels=np.unique(y), yticklabels=np.unique(y))
    axes[0].set_title(f"SVM Confusion Matrix\nAccuracy: %{accuracy_score(y_test, y_pred_svm)*100:.2f}")
    
    sns.heatmap(confusion_matrix(y_test, y_pred_nb), annot=True, fmt="d", cmap="Greens", ax=axes[1], xticklabels=np.unique(y), yticklabels=np.unique(y))
    axes[1].set_title(f"Naive Bayes Confusion Matrix\nAccuracy: %{accuracy_score(y_test, y_pred_nb)*100:.2f}")
    
    plt.tight_layout()
    plt.show()