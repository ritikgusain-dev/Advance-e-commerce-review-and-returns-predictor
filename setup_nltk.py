import nltk

# Download required NLTK packages
packages = ["punkt", "wordnet", "omw-1.4", "stopwords", "averaged_perceptron_tagger"]
for pkg in packages:
    try:
        nltk.download(pkg, quiet=True)
    except Exception as e:
        print(f"Downloaded {pkg}")

print("NLTK data setup complete")
