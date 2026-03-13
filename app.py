from flask import Flask, render_template, request, session
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import random

app = Flask(__name__)
app.secret_key = 'simple-key-12345'

# Sample products data - THIS IS A LIST, NOT A FUNCTION
products_list = [
    {'id': 1, 'name': 'Laptop Pro', 'category': 'Electronics', 'price': 999, 'rating': 4.5, 
     'description': 'Powerful laptop for work and gaming'},
    {'id': 2, 'name': 'Wireless Headphones', 'category': 'Electronics', 'price': 79, 'rating': 4.8, 
     'description': 'Noise cancelling bluetooth headphones'},
    {'id': 3, 'name': 'Smart Watch', 'category': 'Electronics', 'price': 199, 'rating': 4.3, 
     'description': 'Track your fitness and notifications'},
    {'id': 4, 'name': 'Running Shoes', 'category': 'Sports', 'price': 89, 'rating': 4.6, 
     'description': 'Comfortable shoes for running'},
    {'id': 5, 'name': 'Coffee Maker', 'category': 'Home', 'price': 149, 'rating': 4.4, 
     'description': 'Brew perfect coffee every morning'},
    {'id': 6, 'name': 'Gaming Mouse', 'category': 'Electronics', 'price': 49, 'rating': 4.7, 
     'description': 'RGB mouse with programmable buttons'},
    {'id': 7, 'name': 'Yoga Mat', 'category': 'Sports', 'price': 25, 'rating': 4.5, 
     'description': 'Non-slip mat for yoga and exercise'},
    {'id': 8, 'name': 'Backpack', 'category': 'Fashion', 'price': 45, 'rating': 4.2, 
     'description': 'Waterproof laptop backpack'},
    {'id': 9, 'name': 'Tablet', 'category': 'Electronics', 'price': 299, 'rating': 4.4, 
     'description': '10-inch screen perfect for media'},
    {'id': 10, 'name': 'Desk Lamp', 'category': 'Home', 'price': 35, 'rating': 4.3, 
     'description': 'LED lamp with adjustable brightness'},
]

# User purchase history (simulated)
user_history = {
    1: [1, 3, 5],  # User 1 bought: Laptop, Smart Watch, Coffee Maker
    2: [2, 6, 8],  # User 2 bought: Headphones, Gaming Mouse, Backpack
    3: [4, 7],     # User 3 bought: Running Shoes, Yoga Mat
    4: [1, 2, 6],  # User 4 bought: Laptop, Headphones, Gaming Mouse
    5: [3, 5, 8],  # User 5 bought: Smart Watch, Coffee Maker, Backpack
}

# Prepare content-based features
def prepare_content_features():
    texts = []
    for p in products_list:
        text = f"{p['name']} {p['category']} {p['description']}"
        texts.append(text)
    
    vectorizer = TfidfVectorizer(stop_words='english')
    feature_matrix = vectorizer.fit_transform(texts)
    return feature_matrix, vectorizer

feature_matrix, vectorizer = prepare_content_features()

# Calculate similarity matrix
similarity_matrix = cosine_similarity(feature_matrix)

@app.route('/')
def home():
    # Get or create user session
    if 'user_id' not in session:
        session['user_id'] = random.randint(1, 5)
    
    # Get popular products (by rating)
    popular = sorted(products_list, key=lambda x: x['rating'], reverse=True)[:4]
    
    # Get personalized recommendations
    recommendations = get_personalized_recommendations(session['user_id'])
    
    return render_template('home.html', 
                         popular=popular,
                         recommendations=recommendations,
                         user_id=session['user_id'])

@app.route('/products')
def products():
    category = request.args.get('category', 'all')
    
    if category != 'all':
        filtered = [p for p in products_list if p['category'].lower() == category.lower()]
    else:
        filtered = products_list
    
    categories = list(set(p['category'] for p in products_list))
    
    return render_template('products.html', 
                         products=filtered,
                         categories=categories,
                         selected=category)

@app.route('/product/<int:product_id>')
def product_detail(product_id):
    product = next((p for p in products_list if p['id'] == product_id), None)
    
    if not product:
        return "Product not found", 404
    
    # Get similar products
    similar = get_similar_products(product_id, 4)
    
    # Track view
    session['last_viewed'] = product_id
    
    return render_template('product.html', 
                         product=product,
                         similar=similar)

@app.route('/recommendations')
def recommendations():
    user_id = session.get('user_id', 1)
    
    # Get different types of recommendations
    personalized = get_personalized_recommendations(user_id, 6)
    
    # Get content-based (based on last viewed)
    last_viewed = session.get('last_viewed', 1)
    content_based = get_similar_products(last_viewed, 4)
    
    return render_template('recommendations.html',
                         personalized=personalized,
                         content_based=content_based,
                         user_id=user_id)

def get_personalized_recommendations(user_id, top_n=4):
    """Simple collaborative filtering"""
    if user_id not in user_history:
        return sorted(products_list, key=lambda x: x['rating'], reverse=True)[:top_n]
    
    user_purchases = set(user_history[user_id])
    
    # Find similar users
    similar_users = []
    for uid, purchases in user_history.items():
        if uid != user_id:
            common = user_purchases.intersection(set(purchases))
            if common:
                similarity = len(common) / len(set(purchases + list(user_purchases)))
                similar_users.append((uid, similarity))
    
    similar_users.sort(key=lambda x: x[1], reverse=True)
    
    # Get recommendations
    recommendations = []
    seen = set(user_purchases)
    
    for similar_user, _ in similar_users[:2]:
        for pid in user_history[similar_user]:
            if pid not in seen:
                product = next(p for p in products_list if p['id'] == pid)
                recommendations.append(product)
                seen.add(pid)
                if len(recommendations) >= top_n:
                    break
        if len(recommendations) >= top_n:
            break
    
    # Fill with popular if needed
    if len(recommendations) < top_n:
        popular = sorted(products_list, key=lambda x: x['rating'], reverse=True)
        for p in popular:
            if p['id'] not in seen:
                recommendations.append(p)
                seen.add(p['id'])
                if len(recommendations) >= top_n:
                    break
    
    return recommendations[:top_n]

def get_similar_products(product_id, top_n=4):
    """Get similar products using content-based filtering"""
    idx = product_id - 1
    similarities = list(enumerate(similarity_matrix[idx]))
    similarities.sort(key=lambda x: x[1], reverse=True)
    
    similar = []
    for i, score in similarities[1:top_n+1]:
        product = products_list[i].copy()
        product['score'] = round(score * 100, 1)
        similar.append(product)
    
    return similar

if __name__ == '__main__':
    app.run(debug=True, port=5000)