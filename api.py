"""Single-user, loopback-only API. An upload replaces the in-memory corpus."""

from fastapi import FastAPI, HTTPException, UploadFile
from pydantic import BaseModel, Field, field_validator
from requests import RequestException
from benchmark import OUT, data, load
from src.engine import Index
from src.ingestion import read_upload, LIMIT
from src.generation import ask

app = FastAPI(title="VerityRAG")
index = None


class Query(BaseModel):
    question: str = Field(min_length=1, max_length=800)
    method: str = Field(default="H", pattern="^[A-H]$")
    version: str = Field(default="", max_length=50)
    source: str = Field(default="", max_length=250)
    date: str = Field(default="", max_length=40)
    threshold: float | None = Field(None, allow_inf_nan=False)

    @field_validator("question")
    @classmethod
    def valid(cls, v):
        if not v.strip():
            raise ValueError("Empty question")
        return v

    def filters(self):
        return {
            k: v
            for k, v in self.model_dump(include={"version", "date", "source"}).items()
            if v
        }


def current():
    global index
    if index is None:
        index = Index(data("B", "corpus"))
    return index


@app.get("/health")
def health():
    return {"status": "ok", "indexed": index is not None}


@app.post("/index")
def upload(file: UploadFile, version: str = "", date: str = ""):
    global index
    try:
        docs, issues = read_upload(
            file.filename, file.file.read(LIMIT + 1), version, date
        )
    except Exception as exc:
        raise HTTPException(400, str(exc)) from exc
    try:
        index = Index(docs)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return dict(issues=issues, **index.stats)


@app.post("/retrieve")
def retrieve(query: Query):
    hits, timing = current().search(query.question, query.method, **query.filters())
    return dict(passages=hits, **timing)


@app.post("/answer")
def answer(query: Query):
    try:
        return ask(
            current(), query.question, query.method, query.threshold, **query.filters()
        )
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except RequestException as exc:
        raise HTTPException(
            503, "Check the local model server and prompt size"
        ) from exc


@app.get("/results")
def results():
    return load(OUT / "answers.json")
