# ml-intent-chatbot
Console-based chatbot that predicts user intent and responds using Machine Learning.
# ==========================================================
# MACHINE LEARNING INTENT CHATBOT
# Beginner-Friendly Project
#
# Technologies Used:
# 1. Scikit-Learn
# 2. TF-IDF Vectorizer
# 3. Naive Bayes Classifier
#
# What this chatbot does:
# - Learns from example sentences
# - Predicts user intent
# - Gives a response based on intent
#
# Intents:
# - Greeting
# - Farewell
# - Ask Name
# - Ask Time
#
# ==========================================================

# Import required libraries

# Converts text into numerical features
from sklearn.feature_extraction.text import TfidfVectorizer

# Machine Learning algorithm
from sklearn.naive_bayes import MultinomialNB

# ----------------------------------------------------------
# STEP 1: Create Training Data
# ----------------------------------------------------------

# Example user messages
training_sentences = [
    # Greetings
    "hello",
    "hi",
    "hey",
    "good morning",
    "good evening",
    "how are you",

    # Farewell
    "bye",
    "goodbye",
    "see you later",
    "take care",
    "see you",
    "have a nice day",

    # Ask Name
    "what is your name",
    "who are you",
    "tell me your name",
    "what should i call you",
    "introduce yourself",

    # Ask Time
    "what time is it",
    "tell me the time",
    "current time",
    "can you tell me the time",
    "time now"
]

# Intent label for each sentence
training_labels = [
    "greeting",
    "greeting",
    "greeting",
    "greeting",
    "greeting",
    "greeting",

    "farewell",
    "farewell",
    "farewell",
    "farewell",
    "farewell",
    "farewell",

    "ask_name",
    "ask_name",
    "ask_name",
    "ask_name",
    "ask_name",

    "ask_time",
    "ask_time",
    "ask_time",
    "ask_time",
    "ask_time"
]

# ----------------------------------------------------------
# STEP 2: Convert Text into Numbers using TF-IDF
# ----------------------------------------------------------

# Create TF-IDF object
vectorizer = TfidfVectorizer()

# Learn vocabulary and transform text into vectors
X = vectorizer.fit_transform(training_sentences)

# ----------------------------------------------------------
# STEP 3: Train Machine Learning Model
# ----------------------------------------------------------

# Create Naive Bayes model
model = MultinomialNB()

# Train model using text vectors and labels
model.fit(X, training_labels)

# ----------------------------------------------------------
# STEP 4: Create Responses for Each Intent
# ----------------------------------------------------------

responses = {
    "greeting": "Hello! How can I help you today?",

    "farewell": "Goodbye! Have a great day!",

    "ask_name": "My name is ML ChatBot.",

    "ask_time": "I cannot access real time, but you can check your system clock."
}

# ----------------------------------------------------------
# STEP 5: Chat Loop
# ----------------------------------------------------------

print("=" * 50)
print(" MACHINE LEARNING INTENT CHATBOT ")
print("=" * 50)
print("Type 'exit' to stop chatting.\n")

while True:

    # Take user input
    user_message = input("You: ")

    # Exit condition
    if user_message.lower() == "exit":
        print("Bot: Goodbye!")
        break

    # ------------------------------------------------------
    # Convert user message into TF-IDF features
    # ------------------------------------------------------
    user_vector = vectorizer.transform([user_message])

    # ------------------------------------------------------
    # Predict Intent
    # ------------------------------------------------------
    predicted_intent = model.predict(user_vector)[0]

    # ------------------------------------------------------
    # Get Response
    # ------------------------------------------------------
    bot_response = responses[predicted_intent]

    # Show predicted intent (for learning purpose)
    print("Predicted Intent:", predicted_intent)

    # Show chatbot response
    print("Bot:", bot_response)
    print()
