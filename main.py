import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from textblob import TextBlob
import tkinter as tk
from tkinter import ttk, messagebox

# --- Load & preprocess dataset ---
DATA_PATH = "netflix_titles.csv"

def load_data(path=DATA_PATH):
    df = pd.read_csv(path)
    # Filter only movies (optional)
    df = df[df['type'].str.lower() == 'movie']
    # Clean & fill missing
    df['description'] = df['description'].fillna('')
    df['genres'] = df['listed_in'].fillna('')
    df['cast'] = df['cast'].fillna('')
    # Extract duration (e.g., “90 min”) → integer minutes
    def parse_duration(x):
        try:
            return int(str(x).strip().split()[0])
        except:
            return None
    df['duration_min'] = df['duration'].apply(parse_duration)
    # For language/country we can use 'country' column, split by comma and pick first.
    df['language'] = df['country'].fillna('').apply(lambda x: x.split(',')[0].strip() if x else '')
    # Create combined features string
    df['combined'] = df['genres'] + ' ' + df['cast'] + ' ' + df['description']
    return df.reset_index(drop=True)

movies_df = load_data()

# --- Vectorize ---
tfidf = TfidfVectorizer(stop_words='english')
tfidf_matrix = tfidf.fit_transform(movies_df['combined'])
cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)

# Mapping title → index
title_to_idx = pd.Series(movies_df.index, index=movies_df['title'].str.lower())

# --- Recommendation function with filters ---
def recommend_movies(genre=None, duration_range=None, language=None, cast_name=None, mood=None, top_n=5):
    # Apply filters
    df = movies_df.copy()
    if genre:
        df = df[df['genres'].str.contains(genre, case=False, na=False)]
    if duration_range:
        min_d, max_d = duration_range
        df = df[(df['duration_min'] >= min_d) & (df['duration_min'] <= max_d)]
    if language:
        df = df[df['language'].str.contains(language, case=False, na=False)]
    if cast_name:
        df = df[df['cast'].str.contains(cast_name, case=False, na=False)]
    if df.empty:
        return []

    # Mood analysis: sentiment of description
    if mood:
        sentiment_scores = df['description'].apply(lambda x: TextBlob(x).sentiment.polarity)
        if mood.lower() == 'happy':
            df = df[sentiment_scores > 0]
        elif mood.lower() == 'sad':
            df = df[sentiment_scores < 0]
        # else neutral or any

        if df.empty:
            return []

    # Pick a random movie from filtered set as the “seed”
    seed_idx = df.sample(1).index[0]
    sim_scores = list(enumerate(cosine_sim[seed_idx]))
    # Sort by similarity
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    recommended = []
    for idx, score in sim_scores[1:]:  # skip seed itself
        rec = movies_df.iloc[idx]
        if rec['title'] not in recommended:
            recommended.append((rec['title'], rec['duration_min'], rec['language'], score))
        if len(recommended) >= top_n:
            break
    return recommended

# --- GUI using Tkinter ---
class MovieApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Movie Recommendation Assistant")
        self.geometry("600x400")

        # UI elements
        ttk.Label(self, text="Genre:").grid(row=0, column=0, sticky='w')
        self.genre_var = tk.StringVar()
        ttk.Entry(self, textvariable=self.genre_var).grid(row=0, column=1, sticky='ew')

        ttk.Label(self, text="Duration (min):").grid(row=1, column=0, sticky='w')
        self.min_dur = tk.StringVar()
        self.max_dur = tk.StringVar()
        ttk.Entry(self, textvariable=self.min_dur, width=5).grid(row=1, column=1, sticky='w')
        ttk.Label(self, text="to").grid(row=1, column=1, padx=(60,0), sticky='w')
        ttk.Entry(self, textvariable=self.max_dur, width=5).grid(row=1, column=1, padx=(90,0), sticky='w')

        ttk.Label(self, text="Language/Country:").grid(row=2, column=0, sticky='w')
        self.lang_var = tk.StringVar()
        ttk.Entry(self, textvariable=self.lang_var).grid(row=2, column=1, sticky='ew')

        ttk.Label(self, text="Cast name contains:").grid(row=3, column=0, sticky='w')
        self.cast_var = tk.StringVar()
        ttk.Entry(self, textvariable=self.cast_var).grid(row=3, column=1, sticky='ew')

        ttk.Label(self, text="Mood (happy/sad/any):").grid(row=4, column=0, sticky='w')
        self.mood_var = tk.StringVar(value="any")
        ttk.Entry(self, textvariable=self.mood_var).grid(row=4, column=1, sticky='ew')

        ttk.Button(self, text="Get Recommendations", command=self.show_recs).grid(row=5, column=0, columnspan=2)

        self.output = tk.Text(self, height=10)
        self.output.grid(row=6, column=0, columnspan=2, sticky='nsew')

        # Configure grid resizing
        self.columnconfigure(1, weight=1)
        self.rowconfigure(6, weight=1)

    def show_recs(self):
        genre = self.genre_var.get().strip() or None
        try:
            min_d = int(self.min_dur.get().strip()) if self.min_dur.get().strip() else None
            max_d = int(self.max_dur.get().strip()) if self.max_dur.get().strip() else None
            duration_range = (min_d, max_d) if min_d is not None and max_d is not None else None
        except ValueError:
            messagebox.showerror("Input Error", "Duration must be integers.")
            return
        lang = self.lang_var.get().strip() or None
        cast_name = self.cast_var.get().strip() or None
        mood = self.mood_var.get().strip().lower() or None

        recs = recommend_movies(genre=genre, duration_range=duration_range, language=lang, cast_name=cast_name, mood=mood, top_n=5)

        self.output.delete(1.0, tk.END)
        if not recs:
            self.output.insert(tk.END, "No suitable movie recommendations found.\n")
        else:
            self.output.insert(tk.END, "Here are your recommendations:\n\n")
            for title, dur, lang, score in recs:
                self.output.insert(tk.END, f"Title: {title} | Duration: {dur} min | Language: {lang} | Similarity: {score:.2f}\n")

if __name__ == "__main__":
    app = MovieApp()
    app.mainloop()
