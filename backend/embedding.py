import ollama
import numpy as np
from sklearn.decomposition import PCA

def getEmbeddings():
    word = input("Enter the word to embed: ")

    response = ollama.embeddings(
        model = 'nomic-embed-text',
        prompt = word
    )

    embedding = np.array(response['embedding'])
    print(f"The generated embedding has dimensions : {embedding.shape}") 

    # pca = PCA(n_components=3)
    # embedding_3d = pca.fit_transform(embedding)

    # print(f"The PCA'd dimensions in 3D space is {embedding_3d}")

def main():
    getEmbeddings()


if __name__ == '__main__':
    main()