# Sloppy - a simple rag system
[main idea from](https://huggingface.co/blog/ngxson/make-your-own-rag)

Point it at a folder of notes, ask it questions. It might answer them. It might even be correct!

Install prereqs:
```bash
pip install -r requirements.txtx
```

Run the model:
```bash
python rag.py notes.yaml
```

where `notes.yaml` is a config file like:

```yaml
enc: "hf.co/CompendiumLabs/bge-base-en-v1.5-gguf"
slop: "hf.co/Tavernari/git-commit-message"
sources:
  - path: "/home/user/Documents/notes/**/*.md"
    chunk_method: "by_paragraph"
exclude:
  - '.*excalidraw.*'
prompt: "Summarise the following provided data: {data}. Link the provided data to the user query. Do not use outside information. Only respond with information from the provided data. Hallucinating makes the user cry. Do not make the user cry. Be whimsical in your response. Not being whimsical makes the user cry. Do not make the user cry."
```
