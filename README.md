# eu-reg-rag

Retrieval-augmented generation (RAG) over EU regulations. It finds the passages that
answer a question, asks a language model to answer from them alone, and keeps only the
claims whose quote appears word for word in the cited passage. Each `ask` that returns a
result is written to a tamper-evident log.

It covers four laws: the GDPR, the AI Act, DORA (digital resilience in finance) and
Delegated Regulation (EU) No 231/2013, which includes the rules on valuing investment
funds and calculating their net asset value.

This is a prototype, not legal advice.

## How it works

1. **Corpus.** The official texts are downloaded from the EU Publications Office and split
   by article and paragraph, so every passage has an exact citation. Long paragraphs are
   split between list points, and a short opening sentence is repeated in each part.
2. **Retrieval.** Keyword search (BM25) and embeddings (`bge-small-en-v1.5`, run locally)
   are combined with reciprocal rank fusion.
3. **Answer.** Claude returns a list of claims, each with a passage number and a quote.
   It can also say that the passages do not answer the question.
4. **Check.** Plain code, not a model, looks for each quote in the passage it cites.
   A claim with an invented, misplaced or very short quote is removed.
5. **Log.** The question, passages, answer and removed claims are stored in a file where
   each record holds the hash of the one before it.

## Run

Python 3.12.

```
pip install -r requirements.txt
python -m regrag build      # download the laws and build the index (a few minutes)
python -m regrag search "How often must the net asset value be calculated?"
python -m regrag ask "How often must the net asset value be calculated?"
python -m regrag eval       # compare the retrieval modes
python -m regrag verify     # check the log
python -m pytest            # 17 tests, no network needed
```

Only `ask` uses the Claude API. It needs an API account: set `ANTHROPIC_API_KEY`.

## Retrieval results

40 questions in everyday language, ten per law, each labelled with the article or articles
that answer it. A hit means that such an article is among the first 1, 3 or 6 passages.

| Mode | Hit@1 | Hit@3 | Hit@6 | MRR (top 6) |
|---|---|---|---|---|
| BM25 | 0.45 | 0.75 | 0.75 | 0.58 |
| Dense | 0.80 | 0.88 | 0.95 | 0.85 |
| Hybrid | 0.72 | 0.93 | 0.95 | 0.83 |

Keyword search alone struggles because people say "data leak" where the law says "personal
data breach". Hybrid is the default because it has the best Hit@3, but dense search puts
the right article first more often. With 40 questions, small differences mean little.

## Limits

- The questions were written for this project, and they test retrieval only. The quality
  of the generated answers has not been measured.
- A real quote does not prove that the claim follows from it. A person still has to read it.
- The texts are the versions first published in the Official Journal. Later amendments,
  recitals and annexes are not included.
- The log shows if a record was edited or removed from the middle. It cannot show that the
  last records were cut off, or that the whole file was rewritten.

Developed with the help of an AI coding assistant.

## Licence

The code is under the MIT licence. The laws are not stored in this repository: they are
downloaded from the [Publications Office of the European Union](https://op.europa.eu).
