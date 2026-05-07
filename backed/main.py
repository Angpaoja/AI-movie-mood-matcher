from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import pandas as pd
import requests
import numpy as np
import random
import ast #
from functools import lru_cache

app = FastAPI(title="Mood-based Movie Matcher API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_credentials=True,
    allow_methods=["*"], 
    allow_headers=["*"],
)

TMDB_API_KEY = "10bdd8455f996fcf5303d179bba458e8"

print("Starting AI training")
model = SentenceTransformer('all-MiniLM-L6-v2')
df = pd.read_csv('tmdb_5000_movies.csv')
df = df.dropna(subset=['overview', 'title', 'id', 'genres', 'keywords'])
df = df.reset_index(drop=True)

def extract_words(text):
    try:
        data = ast.literal_eval(text)
        return " ".join([item['name'] for item in data]) 
    except:
        return ""

print("🧠 Still trained ...")
df['genres_text'] = df['genres'].apply(extract_words)
df['keywords_text'] = df['keywords'].apply(extract_words)

df['ai_training_text'] = df['genres_text'] + " " + df['keywords_text'] + " " + df['overview']

movie_ids = df['id'].tolist()
movie_titles = df['title'].tolist()
movie_overviews = df['overview'].tolist()

movie_vectors = model.encode(df['ai_training_text'].tolist())
print(f" หลังบ้านพร้อมทำงานกับหนัง {len(movie_titles)} เรื่อง ")

def get_poster_url(movie_id):
    try:
        url = f"https://api.themoviedb.org/3/movie/{movie_id}?api_key={TMDB_API_KEY}"
        response = requests.get(url, timeout=2) 
        data = response.json()
        poster_path = data.get('poster_path')
        if poster_path:
            return f"https://image.tmdb.org/t/p/w500{poster_path}"
    except:
        pass
    return "https://via.placeholder.com/500x750?text=No+Image"

class MoodInput(BaseModel):
    text: str

@app.post("/match-mood")
def match_mood_to_movies(mood: MoodInput):
    input_vector = model.encode([mood.text])
    similarities = cosine_similarity(input_vector, movie_vectors)[0]
    
    temp_results = []
    for idx in range(len(movie_titles)):
        if df.iloc[idx]['vote_count'] >= 500:
            match_score = float(similarities[idx]) * 100
            rating_score = float(df.iloc[idx]['vote_average']) * 10
            hybrid_score = round((match_score * 0.7) + (rating_score * 0.3), 2)
            
            temp_results.append({
                "id": int(movie_ids[idx]),
                "title": movie_titles[idx],
                "match_score": hybrid_score,
                "rating": df.iloc[idx]['vote_average'],
                "overview": movie_overviews[idx]
            })
            
    top_30_movies = sorted(temp_results, key=lambda x: x['match_score'], reverse=True)[:30]
    final_results = []
    for movie in top_30_movies:
        movie["poster_url"] = get_poster_url(movie["id"])
        final_results.append(movie)
    
    return {"your_mood": mood.text, "top_matches": final_results}

@app.get("/random-movies")
def get_random_movies():
    random_indices = random.sample(range(len(movie_titles)), 10)
    
    results = []
    for idx in random_indices:
        m_id = int(movie_ids[idx])
        results.append({
            "id": m_id,
            "title": movie_titles[idx],
            "overview": movie_overviews[idx],
            "poster_url": get_poster_url(m_id)
        })
    return results
@app.get("/movie-reviews/{movie_id}")
@lru_cache(maxsize=100) 
def get_movie_reviews(movie_id: int):
    url = f"https://api.themoviedb.org/3/movie/{movie_id}/reviews?api_key={TMDB_API_KEY}&language=en-US&page=1"
    response = requests.get(url).json()
    
    reviews = []
    if "results" in response:
        for r in response["results"][:3]:
            reviews.append({
                "author": r["author"],
                "content": r["content"][:300] + "..."
            })
    return reviews