import ollama
import numpy as np
from sklearn.decomposition import PCA
import nltk
import random

def get_embeddings(word_list: list[str], model: str = "nomic-embed-text-v2-moe") -> np.ndarray:
    
    embedding_list = []

    for word in word_list:
        response = ollama.embeddings(
            model = 'nomic-embed-text-v2-moe',
            prompt = word
        )
        
        embedding_list.append(response['embedding'])

    matrix = np.array(embedding_list).reshape(len(embedding_list), -1)
    
    print(f"The generated embedding has dimensions after transform: {matrix.shape}") 
    
    try:
        pca = PCA(n_components=3)
        embedding_3d = pca.fit_transform(matrix)

        print(f"The PCA'd dimensions in 3D space is {embedding_3d}")
    
    except Exception as e:
        print(f"Error caught: {e}")

def main():
    # word = input("Enter the word to embed: ")
    
    nltk.download("popular", quiet=True)
    
    word_corpus = nltk.corpus.words.words()
    
    word_list = random.sample(word_corpus, 10)
    
    print(word_list)

    model = input("Enter the model to use (optional: default is nomic-embed-text-v2-moe): ")

    get_embeddings(word_list, model if model != "" else None)


if __name__ == '__main__':
    main()