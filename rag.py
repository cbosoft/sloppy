import re
from pathlib import Path
import hashlib
import yaml
import pickle
from glob import glob
from argparse import ArgumentParser

from rich import print
import ollama
from tqdm import tqdm


def read_chunks_by_newline(path: str) -> list[str]:
    with open(path) as f:
        chunks = [l.strip() for l in f.readlines()]
    tqdm.write(f'Loaded {len(chunks)} chunks from {path}')
    return chunks


def read_chunks_by_paragraph(path: str) -> list[str]:
    with open(path) as f:
        text = f.read()
        chunks = [p.strip() for p in text.split('\n\n')]
    tqdm.write(f'Loaded {len(chunks)} chunks from {path}')
    return chunks


def read_chunks(path: str, method: str):
    if method == 'by_paragraph':
        return read_chunks_by_paragraph(path)
    elif method == 'by_newline':
        return read_chunks_by_newline(path)
    else:
        raise ValueError(f'Unknown chunk method "{method}"')


class VectorDB:

    def __init__(self, encoder_model: str):
        self.data: list[tuple[str, str, list[float]]] = list()
        self.encoder_model = encoder_model

    def add(self, source_path: str, chunk: str):
        try:
            embedding = ollama.embed(model=self.encoder_model, input=chunk)['embeddings'][0]
            self.data.append((source_path, chunk, embedding))
        except Exception as e:
            tqdm.write(f'Failed to add chunk: "{chunk}" due to {e}')

    def add_source(self, source: str, chunk_method: str, exclude: re.Pattern|None):
        if '*' in source:
            sources = list(glob(source, recursive=True))
            for path in tqdm(sources, unit='files'):
                if (exclude is None) or (not exclude.match(path)):
                    self.add_source(path, chunk_method, exclude=exclude)
        else:
            self.add(source, source)
            for chunk in tqdm(read_chunks(source, chunk_method), unit='chunks'):
                self.add(source, chunk)

    def retrieve(self, query, top_n=3):
        query_embedding = ollama.embed(model=self.encoder_model, input=query)['embeddings'][0]
        # temporary list to store (chunk, similarity) pairs
        similarities = []
        for source, chunk, embedding in self.data:
           similarity = cosine_similarity(query_embedding, embedding)
           similarities.append((source, chunk, similarity))
        # sort by similarity in descending order, because higher similarity means more relevant chunks
        similarities.sort(key=lambda x: x[-1], reverse=True)
        # TODO: option to return all values with sim > thresh?
        # finally, return the top N most relevant chunks
        return similarities[:top_n]
        # return [s for s in similarities if s[-1] > 0.75][:top_n]


def cosine_similarity(a, b):
   dot_product = sum([x * y for x, y in zip(a, b)])
   norm_a = sum([x ** 2 for x in a]) ** 0.5
   norm_b = sum([x ** 2 for x in b]) ** 0.5
   return dot_product / (norm_a * norm_b)


class RAG:

    def __init__(self, config_path: str):
        with open(config_path) as f:
            config = yaml.safe_load(f)
        print('Using config:')
        print(config)

        self.slop_model = config['slop']
        self.system_prompt = config['prompt']

        hsh = hashlib.sha256((str(config['sources']) + config['enc']).encode()).hexdigest()
        cache_name = Path(f'.{hsh}.pkl')
        if cache_name.exists():
            print('Using cached DB')
            with open(cache_name, 'rb') as f:
                self.db = pickle.load(f)
        else:
            print('Creating new DB')
            self.db = VectorDB(config['enc'])
            if 'exclude' in config:
                exclude = re.compile(config['exclude'])
            else:
                exclude = None
            for source in config['sources']:
                if isinstance(source, str):
                    self.db.add_source(source, chunk_method='by_newline', exclude=exclude)
                elif isinstance(source, dict):
                    path = source['path']
                    chunk_method = source.get('chunk_method', 'by_newline')
                    self.db.add_source(path, chunk_method=chunk_method, exclude=exclude)
            with open(cache_name, 'wb') as f:
                pickle.dump(self.db, f)
    
    def run_one(self):
        print('-----')
        query = input('Query: ')
        result = self.db.retrieve(query, top_n=5)
        chunks = []
        print(f'[yellow bold]Data:[/yellow bold][yellow]')
        sources = set()
        for source, chunk, _ in result:
            print(f' - [yellow bold]{source}[/yellow bold][yellow]: {chunk}[/yellow]')
            sources.add(source)
            chunks.append(f'"{chunk}"')

        if not chunks:
            data = '(no information available)'
            print('[yellow bold]No data available.[/yellow bold]')
        else:
            data = ', '.join(chunks[:-1])
            data += ', and ' + chunks[-1]

        chunks = []
        for source in list(sources):
            with open(source) as f:
                data = f.read()
            chunks.append(data)
        data = '\n\n'.join(chunks)

        stream = ollama.chat(
          model=self.slop_model,
          messages=[
            {'role': 'system', 'content': self.system_prompt.format(data=data)},
            {'role': 'user', 'content': query},
          ],
          stream=True,
        )
        response = ''
        for chunk in tqdm(stream, desc='Generating..'):
          response += chunk['message']['content']
        
        print(f'[yellow bold]System prompt[/yellow bold][yellow]: {self.system_prompt} [/yellow]')
        print('[blue bold]Slop response:[/blue bold]')
        print(f'[blue]{response}[/blue]')

    def run(self):
        while True:
            self.run_one()


def parse_args():
    parser = ArgumentParser()
    parser.add_argument('config', type=str, help='path to config file')
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    rag = RAG(args.config)
    rag.run()
