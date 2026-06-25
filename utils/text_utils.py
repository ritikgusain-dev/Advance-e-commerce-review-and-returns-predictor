import re

POSITIVE_WORDS = {
    "good", "great", "excellent", "happy", "love", "fast", "easy", "nice", "perfect", "best"
}
NEGATIVE_WORDS = {
    "bad", "poor", "slow", "late", "damage", "broken", "disappointed", "worst", "terrible", "return"
}

STOPWORDS_BASIC = {
    "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for", "of", "with", "by",
    "is", "are", "was", "were", "be", "been", "being", "have", "has", "had", "do", "does", "did",
    "will", "would", "could", "should", "may", "might", "must", "can", "i", "you", "he", "she", "it",
    "we", "they", "this", "that", "these", "those", "what", "which", "who", "when", "where", "why", "how"
}

def clean_review(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def simple_lemmatize(word):
    # Simple rule-based lemmatization (no NLTK dependency)
    if word.endswith("ing"):
        return word[:-3]
    elif word.endswith("ed"):
        return word[:-2]
    elif word.endswith("ly"):
        return word[:-2]
    elif word.endswith("ies"):
        return word[:-3] + "y"
    elif word.endswith("es"):
        return word[:-2]
    elif word.endswith("s"):
        return word[:-1]
    return word

def tokenize_and_lemmatize(text):
    tokens = text.split()
    clean_tokens = []
    for token in tokens:
        if token in STOPWORDS_BASIC or token.isdigit() or len(token) < 2:
            continue
        lemma = simple_lemmatize(token)
        clean_tokens.append(lemma)
    return clean_tokens

def count_sentiment_words(tokens):
    positive = sum(1 for token in tokens if token in POSITIVE_WORDS)
    negative = sum(1 for token in tokens if token in NEGATIVE_WORDS)
    return positive, negative
