"""Loads the fan types. They are data: edit fan_types.yaml, not this file."""

from functools import lru_cache
from importlib.resources import files

import yaml
from pydantic import BaseModel, Field, model_validator

from analyzer.ingestion.scrapers.audience.schema import Role


class FanType(BaseModel):
    id: str
    name: str
    group: str
    definition: str


class Group(BaseModel):
    name: str
    role: Role
    definition: str


class FanTypes(BaseModel):
    version: int
    groups: dict[str, Group]
    types: list[FanType] = Field(min_length=1)

    @model_validator(mode="after")
    def _check(self) -> "FanTypes":
        ids = [fan_type.id for fan_type in self.types]
        if len(set(ids)) != len(ids):
            raise ValueError("two fan types have the same id")
        if unknown := {fan_type.group for fan_type in self.types} - self.groups.keys():
            raise ValueError(f"unknown groups: {sorted(unknown)}")
        return self

    def role(self, type_id: str) -> Role:
        return self.groups[self.by_id[type_id].group].role

    def group_ids(self, role: Role) -> list[str]:
        return [group_id for group_id, group in self.groups.items() if group.role == role]

    @property
    def by_id(self) -> dict[str, FanType]:
        return {fan_type.id: fan_type for fan_type in self.types}


@lru_cache(maxsize=1)
def load_fan_types() -> FanTypes:
    text = files(__package__).joinpath("fan_types.yaml").read_text(encoding="utf-8")
    return FanTypes.model_validate(yaml.safe_load(text))


@lru_cache
def load_instructions(name: str) -> str:
    return files(__package__).joinpath(name).read_text(encoding="utf-8")
