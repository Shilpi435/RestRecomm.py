import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Create sample restaurant dataset
data = {
    "Restaurant Name": [
        "Cafe Coffee Day",
        "Starbucks",
        "Barista",
        "Dominos",
        "Pizza Hut",
        "Tea Villa"
    ],

    "Cuisines": [
        "Coffee Cafe",
        "Coffee Beverages",
        "Coffee Snacks",
        "Pizza Fast Food",
        "Pizza Italian",
        "Tea Cafe"
    ]
}

# Convert into dataframe
df = pd.DataFrame(data)

# Create feature column
df['features'] = df['Cuisines']

# Convert text data into vectors
vectorizer = TfidfVectorizer()

feature_vectors = vectorizer.fit_transform(df['features'])

# Similarity matrix
similarity = cosine_similarity(feature_vectors)

# Recommendation function
def recommend_restaurant(name):

    index = df[df['Restaurant Name'] == name].index[0]

    scores = list(enumerate(similarity[index]))

    sorted_scores = sorted(scores, key=lambda x: x[1], reverse=True)

    print("Recommended Restaurants:\n")

    for i in sorted_scores[1:6]:
        print(df.iloc[i[0]]['Restaurant Name'])

# Example
recommend_restaurant("Cafe Coffee Day")