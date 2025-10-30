from flask import Flask, request, render_template
import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import re
import numpy as np
from collections import defaultdict
import math
from bs4 import BeautifulSoup

# Khởi tạo Flask app
app = Flask(__name__)

# Tải và tiền xử lý dữ liệu (tương tự Cell 2, 3, 4, 5)
print("Loading and preprocessing data...")
df = pd.read_csv('webmd_crawled_data_SUCCESS.csv')
df['document'] = df['title'] + ' ' + df['content']
df = df.dropna(subset=['document']).drop_duplicates(subset=['url'])

stop_words = set(stopwords.words('english'))
stemmer = PorterStemmer()

def preprocess(text):
    soup = BeautifulSoup(text, 'html.parser')
    text = soup.get_text(separator=' ')
    text = text.encode('ascii', 'ignore').decode('ascii')
    text = text.lower()
    text = re.sub(r'[^\w\s]', '', text)
    tokens = nltk.word_tokenize(text)
    tokens = [word for word in tokens if word not in stop_words]
    tokens = [stemmer.stem(word) for word in tokens]
    return ' '.join(tokens)

df['processed_document'] = df['document'].apply(preprocess)
df['tokenized_document'] = df['processed_document'].apply(lambda x: x.split())
corpus = df['tokenized_document'].tolist()

# Xây dựng TF-IDF model
vectorizer = TfidfVectorizer(max_features=10000, min_df=2)
tfidf_matrix = vectorizer.fit_transform(df['processed_document'])

# Xây dựng BM25 model
class BM25:
    def __init__(self, corpus, k1=1.5, b=0.75):
        self.corpus = corpus
        self.k1 = k1
        self.b = b
        self.num_docs = len(corpus)
        self.avgdl = sum(len(doc) for doc in corpus) / self.num_docs
        self.idf = self._compute_idf()

    def _compute_idf(self):
        idf = defaultdict(float)
        for doc in self.corpus:
            for term in set(doc):
                idf[term] += 1
        for term, df in idf.items():
            idf[term] = math.log((self.num_docs - df + 0.5) / (df + 0.5) + 1)
        return idf

    def get_scores(self, query):
        scores = np.zeros(self.num_docs)
        query_terms = query.split()
        for term in query_terms:
            if term in self.idf:
                for i, doc in enumerate(self.corpus):
                    tf = doc.count(term)
                    if tf > 0:
                        score = self.idf[term] * (tf * (self.k1 + 1)) / (tf + self.k1 * (1 - self.b + self.b * len(doc) / self.avgdl))
                        scores[i] += score
        return scores

bm25 = BM25(corpus)

# Hàm search (tương tự Cell 6)
def search(query, top_k=10, tfidf_weight=0.5, bm25_weight=0.5):
    processed_query = preprocess(query)
    query_vec = vectorizer.transform([processed_query])
    tfidf_scores = cosine_similarity(query_vec, tfidf_matrix).flatten()
    bm25_scores = bm25.get_scores(processed_query)
    
    if np.max(tfidf_scores) > 0:
        tfidf_scores = tfidf_scores / np.max(tfidf_scores)
    if np.max(bm25_scores) > 0:
        bm25_scores = bm25_scores / np.max(bm25_scores)
    
    hybrid_scores = tfidf_weight * tfidf_scores + bm25_weight * bm25_scores
    top_indices = hybrid_scores.argsort()[-top_k:][::-1]
    
    results = []
    for idx in top_indices:
        if hybrid_scores[idx] > 0:
            results.append({
                'title': df.iloc[idx]['title'],
                'url': df.iloc[idx]['url'],
                'score': hybrid_scores[idx],
                'snippet': df.iloc[idx]['content'][:200] + '...'
            })
    return results

# Route cho trang chủ
@app.route('/')
def index():
    return render_template('index.html')

# Route cho tìm kiếm
@app.route('/search', methods=['GET', 'POST'])
def search_route():
    if request.method == 'POST':
        query = request.form['query']
        results = search(query)
        return render_template('results.html', query=query, results=results)
    return render_template('index.html')

if __name__ == '__main__':
    print("Starting Flask server...")
    app.run(debug=True)