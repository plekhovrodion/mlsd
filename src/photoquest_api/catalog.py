"""Каталог заданий первого пилота (design doc, раздел 3.3).

Задания включены для классов с AUC «предмет против похожего» не ниже 0,75 у
YOLO11s (отчёт ДЗ №3, раздел 5.3). Ваза, рюкзак и телевизор ждут второй ступени.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

from photoquest_eval.config import TARGETS


@dataclass(frozen=True)
class Task:
    task_id: str
    target: str
    """Класс модели; совпадает с ключом в порогах."""
    prompt_ru: str
    word_en: str
    enabled: bool
    room: str

    def as_dict(self) -> dict:
        return asdict(self)


TASKS: tuple[Task, ...] = (
    Task("find-laptop", "laptop", "Найди ноутбук и сфотографируй его", "laptop", True, "комната"),
    Task(
        "find-keyboard",
        "keyboard",
        "Найди клавиатуру и сфотографируй её",
        "keyboard",
        True,
        "комната",
    ),
    Task("find-banana", "banana", "Найди банан и сфотографируй его", "banana", True, "кухня"),
    Task("find-bottle", "bottle", "Найди бутылку и сфотографируй её", "bottle", True, "кухня"),
    Task("find-phone", "cell phone", "Найди телефон и сфотографируй его", "phone", True, "комната"),
    Task("find-clock", "clock", "Найди часы и сфотографируй их", "clock", True, "комната"),
    Task(
        "find-plant",
        "potted plant",
        "Найди растение в горшке и сфотографируй его",
        "plant",
        True,
        "комната",
    ),
    Task("find-vase", "vase", "Найди вазу и сфотографируй её", "vase", False, "комната"),
    Task(
        "find-backpack",
        "backpack",
        "Найди рюкзак и сфотографируй его",
        "backpack",
        False,
        "прихожая",
    ),
    Task("find-tv", "tv", "Найди телевизор и сфотографируй его", "TV", False, "комната"),
)

if {task.target for task in TASKS} != set(TARGETS):
    raise RuntimeError("Каталог заданий должен покрывать ровно классы модели")
