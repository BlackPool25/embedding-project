from embedding import *

import plotly.express as px


def plot_graph(df):
    fig = px.scatter_3d(df, x='x', y='y', z='z', text='word')
    fig.show()
    
    
def main():
    # nltk.download("popular", quiet=True)
    
    # word_corpus = nltk.corpus.words.words()
    
    # word_list = random.sample(word_corpus, 10)
    
    animals = ['cat', 'dog', 'lion', 'tiger', 'eagle'] 
    royalty = ['king', 'queen', 'prince', 'princess', 'throne']
    emotions = ["happy", "sad", "angry", "fearful", "joyful"]
    
    word_list = animals + royalty + emotions
    
    print(word_list)

    model = input("Enter the model to use (optional: default is nomic-embed-text-v2-moe): ")

    df = get_embeddings(word_list, model if model != "" else None)
    
    print(df)
    
    plot_graph(df)
    
if __name__ == "__main__":
    main()