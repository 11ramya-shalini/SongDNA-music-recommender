# 🎵 SongDNA: Content-Based Music Recommender using Machine Learning

## 🚀 Overview
SongDNA is a machine learning-based music recommendation system that suggests songs based on audio feature similarity rather than just genre or popularity.

It treats each song as a **feature vector (DNA of music)** and finds similar songs using Nearest Neighbors algorithm.

---

## 🧠 What I Built

I bilt a full end-to-end ML pipeline that:

- Cleans and preprocesses Spotify dataset (114K+ rows)
- Handles missing values and duplicates
- Converts songs into numerical feature vectors
- Scales features for fair comparison
- Uses K-Nearest Neighbors for similarity search
- Returns top 5 similar songs for any input song

---

## 📊 Dataset

Spotify Tracks Dataset (Kaggle)

Link: https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset

Features used:
- danceability
- energy
- speechiness
- acousticness
- instrumentalness
- liveness
- valence
- tempo
- tack_name
- artists
- tack_genre

---

## ⚙️ Tech Stack

- Python 🐍
- Pandas
- NumPy
- Scikit-learn
- Jupyter Notebook/VS Code

---

## 🧠 Machine Learning Concept

**Unsupervised Learning**

I use Nearest Neighbors (KNN - unsupervised) to find songs close to each other in feature space.

**Idea:**
Each song = point in 8D space
Similarity = distance between points

---

## 🔄 Workflow

### 1. Data Cleaning
- Removed null values
- Handled duplicate songs
- Standardized dataset

---

### 2. Feature Engineering
Selected only numerical audio features:
- danceability
- energy
- speechiness
- acousticness
- instrumentalness
- liveness
- valence
- tempo

---

### 3. Feature Scaling
Applied StandardScaler to normalize values for fair comparison.

---

### 4. Model
Used:

```python
from sklearn.neighbors import NearestNeighbors

model = NearestNeighbors(metric='euclidean')
```
The model learns similarity between songs based on distance in feature space.

---

### 5. Recommendation Engine
The recommendation engine takes a song title and artist as input, extracts its feature vector, and utilizes the trained `Nearest Neighbors` model to find the most similar tracks based on Euclidean distance.

```python
recommend("Blinding Lights", "The Weeknd")
```
Returns:

- Top similar songs
- Artist names
- Similarity score

 --- 
## 📸 Snap of Results

Here is an example of the recommendation output:

![Song Recommendation Output1](images/output1.png)
![Song Recommendation Output2](images/output2.png)
![Song Recommendation Output3](images/output3.png)

---

# 📈 What I Learned

💡 Technical Skills
- Data cleaning at scale (100K+ rows)
- Feature engineering for ML
- Feature scaling importance
- Unsupervised learning (KNN)
- Vector-based similarity systems
💡 Conceptual Understanding
- Songs can be represented as mathematical vectors
- Similarity ≠ same genre
- Distance metrics define recommendation quality
💡 Real-world thinking
- Building recommender systems like Spotify / YouTube
- Handling duplicates & messy real-world data
- Designing ML pipelines end-to-end


---

# 🐞 Challenges & Errors Faced
1. Duplicate Songs Issue

Many songs appeared multiple times due to dataset structure.

✔ Fixed using:
```python
drop_duplicates()
```
---
2. Duplicate Songs Appearing Multiple Times

One major issue in the dataset was that the same song appeared multiple times with slight variations (different genres or repeated entries).

This created noise in the recommendation results and affected similarity accuracy.

✔ Solution:
To solve this, I grouped songs by:
- track_name
- artists

Then I computed the **average of all numerical audio features** to create a single clean representation per song.

This helped in:
- Removing duplicate noise
- Creating a more stable feature representation
- Improving recommendation quality

---
3. Scaling Confusion

Original vs scaled dataset mismatch caused confusion.

✔ Solved by clearly separating:

songs_unique (display)
X_scaled (model input)

---
# 📌 Future Improvements:
- Add fuzzy search (typo tolerance)
- Improve diversity in recommendations
- Add “listener personality detection”

---
# 📂 Project Structure

```
SongDNA/
│
├── data/
│     └── dataset.csv
│
│  ── images/
│     └── output1.png
│     └── output2.png
│     └── output3.png
│
├── notebooks/
│     └── recom_sys.ipynb
│
├── .gitignore
├── README.md
├── requirements.txt
└── LICENSE 
```