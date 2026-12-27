from typing import Annotated

import numpy as np

from pydantic import BaseModel, ConfigDict, Field

from src.schema import FEATURES


PaymentStatus = Annotated[
    int,
    Field(ge=-2, le=8)
]

PaymentAmount = Annotated[
    int,
    Field(ge=0)
]

class ClientFeatures(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        strict=True
    )

    LIMIT_BAL: int = Field(
        gt=0,
        description="Кредитный лимит",
        examples=[120000]
    )

    SEX: int = Field(
        ge=1,
        le=2,
        description="Пол клиента",
        examples=[2]
    )

    EDUCATION: int = Field(
        ge=0,
        le=6,
        description="Уровень образования",
        examples=[2]
    )

    MARRIAGE: int = Field(
        ge=0,
        le=3,
        description="Семейное положение",
        examples=[1]
    )

    AGE: int = Field(
        gt=0,
        description="Возраст клиента",
        examples=[35]
    )
    
    # Статусы платежей за 6 месяцев
    PAY_0: PaymentStatus
    PAY_2: PaymentStatus
    PAY_3: PaymentStatus
    PAY_4: PaymentStatus
    PAY_5: PaymentStatus
    PAY_6: PaymentStatus

    # Суммы счетов за 6 месяцев
    BILL_AMT1: int
    BILL_AMT2: int
    BILL_AMT3: int
    BILL_AMT4: int
    BILL_AMT5: int
    BILL_AMT6: int

    # Суммы платежей за 6 месяцев
    PAY_AMT1: PaymentAmount
    PAY_AMT2: PaymentAmount
    PAY_AMT3: PaymentAmount
    PAY_AMT4: PaymentAmount
    PAY_AMT5: PaymentAmount
    PAY_AMT6: PaymentAmount
    
    def to_model_input(self) -> np.ndarray:
        data = self.model_dump()

        values = [
            data[feature]
            for feature in FEATURES
        ]

        return np.array(
            [values],
            dtype=np.float32
        )
        
class PredictionResponse(BaseModel):

    default_probability: float = Field(
        ge=0,
        le=1,
        description="Вероятность дефолта клиента",
        examples=[0.7854]
    )

    predicted_class: int = Field(
        ge=0,
        le=1,
        description="Предсказанный класс: 0 или 1",
        examples=[1]
    )

    threshold: float = Field(
        ge=0,
        le=1,
        description="Порог классификации",
        examples=[0.5]
    )
    
class BatchPredictionRequest(BaseModel):

    model_config = ConfigDict(
        extra="forbid"
    )

    clients: list[ClientFeatures] = Field(
        min_length=1,
        max_length=256,
        description="Список клиентов для пакетного предсказания"
    )
    
    def to_model_input(self) -> np.ndarray:

        inputs = [
            client.to_model_input()
            for client in self.clients
        ]

        return np.concatenate(inputs, axis=0)
    
class ModelInfoResponse(BaseModel):

    model_name: str

    model_version: str

    api_version: str

    model_format: str

    model_sha256: str = Field(
        min_length=64,
        max_length=64
    )

    providers: list[str]

    feature_count: int = Field(gt=0)

    features: list[str]

    threshold: float = Field(
        ge=0,
        le=1
    )