import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Page setup
st.set_page_config(page_title="Movie Recommender", layout="wide")
st.title("🎬 AI Movie Recommendation Engine")
st.write("Select a movie title to get instant AI recommendations based on plot tags, genres, and keywords.")

# Self-contained dataset
data = {
    'Movie_ID': [1, 2, 3, 4, 5, 6, 7, 8],
    'Movie_Title': [
        'Avatar', 'The Dark Knight', 'Interstellar', 'Inception', 
        'Titanic', 'The Avengers', 'Man of Steel', 'The Notebook'
    ],
    'Movie_Genre': [
        'Action Adventure Sci-Fi', 'Action Crime Drama', 'Adventure Drama Sci-Fi', 
        'Action Adventure Sci-Fi', 'Drama Romance', 'Action Sci-Fi', 
        'Action Adventure Sci-Fi', 'Drama Romance'
    ],
    'Movie_Keywords': [
        'alien planet space military', 'gotham joker hero vigilante', 
        'black hole space time relativity', 'dreams heist subconscious mind', 
        'shipwreck ocean love history', 'superheroes team marvel alien invasion', 
        'superman alien hero earth', 'love story romance tears lifetime'
    ],
    'Movie_Tagline': [
        'Enter the World of Pandora', 'Welcome to a world without rules', 
        'Mankind was born on Earth it was never meant to die here', 
        'Your mind is the scene of the crime', 'Nothing on Earth could come between them', 
        'Some assembly required', 'You are not alone', 'Behind every great love is a great story'
    ]
}

movies_df = pd.DataFrame(data)

# Combine text features into tags
movies_df['tags'] = (movies_df['Movie_Genre'] + ' ' + 
                     movies_df['Movie_Keywords'] + ' ' + 
                     movies_df['Movie_Tagline']).str.lower()

# Vectorization & Similarity Matrix
cv = CountVectorizer(stop_words='english')
vectors = cv.fit_transform(movies_df['tags']).toarray()
similarity = cosine_similarity(vectors)

# Dropdown UI
selected_movie = st.selectbox(
    "Select or Type a Movie Title:",
    options=movies_df['Movie_Title'].values
)

if st.button("Get Recommendations"):
    matching = movies_df[movies_df['Movie_Title'].str.lower() == selected_movie.lower()]
    
    if not matching.empty:
        movie_idx = matching.index[0]
        distances = similarity[movie_idx]
        rec_indices = sorted(list(enumerate(distances)), reverse=True, key=lambda x: x[1])[1:6]
        
        st.subheader(f"Top 5 Movies Similar to '{selected_movie}':")
        cols = st.columns(5)
        
        for i, item in enumerate(rec_indices):
            title = movies_df.iloc[item[0]]['Movie_Title']
            genre = movies_df.iloc[item[0]]['Movie_Genre']
            with cols[i]:
                st.info(f"**{i+1}. {title}**")
                st.caption(f"🏷️ {genre}")
