"""학습(부록 ①): 임베딩은 대조 학습, 리랭커는 이진 분류.

임베딩  (질문, 정답 조각, 하드 네거티브) 세 짝으로
        MultipleNegativesRankingLoss: 정답 조각은 가깝게, 같은 배치의
        다른 조각과 하드 네거티브는 멀게
리랭커  (질문, 조각, 1 또는 0)으로 BinaryCrossEntropyLoss

설정은 결과를 보기 전에 정했고, 평가 점수를 보며 고치지 않았다.
"""

import time
from dataclasses import dataclass
from pathlib import Path

from ragkit.embed import OpenModel, OpenModelError, device, load_model
from ragkit.rerank import Model, device_name

MODELS_DIR = Path("models")  # 학습한 모델(커밋하지 않음)
EMBED_EPOCHS = 3  # 임베딩 학습을 몇 바퀴 도나
RERANK_EPOCHS = 1  # 리랭커는 빨리 과적합해서 한 바퀴만
BATCH = 16
LEARNING_RATE = 2e-5
WARMUP = 0.1  # 처음 10% 걸음은 학습률을 천천히 올린다
MAX_LENGTH = 512  # 토큰 상한(이 청크들은 최대 약 300토큰)
SEED = 0

TRAIN_HELP = """\
학습용 패키지가 설치되어 있지 않습니다.
  uv sync --locked --group finetune
으로 설치한 뒤 다시 실행하세요(open 그룹 + datasets·accelerate)."""


@dataclass(frozen=True)
class Example:
    query: str
    positive: str  # 정답 조각 글
    negative: str  # 하드 네거티브 조각 글


@dataclass(frozen=True)
class Trained:
    folder: Path
    seconds: float  # 학습에 걸린 시간(모델 불러오기·저장 빼고)
    examples: int  # 학습 줄 수
    device: str


def train_embedder(base: OpenModel, examples: list[Example],
                   folder: Path) -> Trained:
    require_training()
    from datasets import Dataset
    from sentence_transformers import (
        SentenceTransformerTrainer, SentenceTransformerTrainingArguments,
    )
    from sentence_transformers.losses import MultipleNegativesRankingLoss
    from sentence_transformers.training_args import BatchSamplers

    model = load_model(base)
    model.max_seq_length = MAX_LENGTH
    data = Dataset.from_dict({  # 열 이름이 아니라 차례가 중요하다
        "anchor": [base.query_prefix + e.query for e in examples],
        "positive": [base.doc_prefix + e.positive for e in examples],
        "negative": [base.doc_prefix + e.negative for e in examples],
    })
    args = SentenceTransformerTrainingArguments(
        # 같은 배치에 같은 조각이 두 번 들면 서로 오답 취급되므로 막는다
        batch_sampler=BatchSamplers.NO_DUPLICATES,
        num_train_epochs=EMBED_EPOCHS, **common_args(folder))
    loss = MultipleNegativesRankingLoss(model)
    trainer = SentenceTransformerTrainer(
        model=model, args=args, train_dataset=data, loss=loss)
    seconds = timed(trainer.train)
    model.save(str(folder))
    return Trained(folder, seconds, len(examples), device_label())


def train_reranker(base: Model, examples: list[Example],
                   folder: Path) -> Trained:
    require_training()
    from datasets import Dataset
    from sentence_transformers import (
        CrossEncoder, CrossEncoderTrainer, CrossEncoderTrainingArguments,
    )
    from sentence_transformers.cross_encoder.losses import (
        BinaryCrossEntropyLoss,
    )

    model = CrossEncoder(base.name, revision=base.revision,
                            device=device(), max_length=MAX_LENGTH)
    rows = {"query": [], "passage": [], "label": []}
    for e in examples:  # 정답 1줄 + 하드 네거티브 1줄
        for text, label in ((e.positive, 1.0), (e.negative, 0.0)):
            rows["query"].append(e.query)
            rows["passage"].append(text)
            rows["label"].append(label)
    args = CrossEncoderTrainingArguments(
        num_train_epochs=RERANK_EPOCHS, **common_args(folder))
    trainer = CrossEncoderTrainer(
        model=model, args=args, train_dataset=Dataset.from_dict(rows),
        loss=BinaryCrossEntropyLoss(model))
    seconds = timed(trainer.train)
    model.save(str(folder))
    return Trained(folder, seconds, len(rows["label"]), device_label())


def common_args(folder: Path) -> dict:
    return {
        "output_dir": str(folder.parent / "_trainer"),
        "per_device_train_batch_size": BATCH,
        "learning_rate": LEARNING_RATE, "warmup_steps": WARMUP,
        "seed": SEED, "save_strategy": "no", "report_to": "none",
        "logging_strategy": "no", "disable_tqdm": True,
        "dataloader_pin_memory": device() == "cuda",  # CPU면 경고만 남
    }


def require_training() -> None:
    """학습에만 쓰는 패키지가 없으면 설치 안내만 찍는다."""
    try:
        import accelerate  # noqa: F401
        import datasets  # noqa: F401
        import sentence_transformers  # noqa: F401
    except ImportError:
        raise OpenModelError(TRAIN_HELP) from None


def timed(fn) -> float:
    start = time.perf_counter()
    fn()
    return round(time.perf_counter() - start, 1)


def device_label() -> str:
    return device_name(device())
