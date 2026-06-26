import json
import random
import spacy
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
# 1. Load spaCy
nlp = spacy.load("en_core_web_sm")

def preprocess_text(text):
    """ Cleans text: Tokenizes, lemmatizes, and removes stop words/punctuation """
    doc = nlp(text.lower())
    clean_tokens = [token.lemma_ for token in doc if not token.is_stop and not token.is_punct]
    return " ".join(clean_tokens)

# 2. Load dataset
with open("intents.json", "r") as file:
    intents_data = json.load(file)

training_sentences = []
training_labels = []
responses_map = {}

for intent in intents_data["intents"]:
    tag = intent["tag"]
    responses_map[tag] = intent["responses"]
    for pattern in intent["patterns"]:
        cleaned_pattern = preprocess_text(pattern)
        training_sentences.append(cleaned_pattern)
        training_labels.append(tag)

# 3. Vectorization & ML Training
vectorizer = TfidfVectorizer()
X_train = vectorizer.fit_transform(training_sentences)
y_train = np.array(training_labels)

model = LogisticRegression(class_weight="balanced")
model.fit(X_train, y_train)

def get_bot_response(user_input):
    cleaned_input = preprocess_text(user_input)
    if not cleaned_input.strip():
        return "I am here to help. Could you please clarify your request?"
    
    input_vector = vectorizer.transform([cleaned_input])
    probabilities = model.predict_proba(input_vector)[0]
    max_idx = np.argmax(probabilities)
    confidence_score = probabilities[max_idx]
    
    if confidence_score < 0.10:
        return "I apologize, but I didn't quite catch that. Could you try rephrasing your question?"
    
    predicted_tag = model.classes_[max_idx]
    return random.choice(responses_map[predicted_tag])

# 4. Run loop
if __name__ == "__main__":
    print("\n🚀 NLP Chatbot is online! Type 'exit' to quit.\n")
    while True:
        user_message = input("You: ")
        if user_message.lower() == "exit":
            print("Bot: Goodbye!")
            break
        print(f"Bot: {get_bot_response(user_message)}\n")