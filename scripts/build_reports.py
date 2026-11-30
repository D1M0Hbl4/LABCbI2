"""Сборка итоговых отчётов из шаблонов.

В шаблонах используются две подстановки:
    {{t:Название раздела}}  — вставить Markdown-таблицу из work_0X_tables.md;
    {{f:имя_файла|подпись}} — вставить рисунок из figures/.
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = ROOT / "reports"
TEMPLATES_DIR = ROOT / "scripts" / "templates"

PATTERN = re.compile(r"\{\{(t|f):([^}|]+?)(?:\|([^}]*))?\}\}")


def load_table_sections() -> dict[str, str]:
    sections: dict[str, str] = {}
    for path in sorted(REPORTS_DIR.glob("work_0*_tables.md")):
        text = path.read_text(encoding="utf-8")
        for chunk in re.split(r"^## ", text, flags=re.MULTILINE)[1:]:
            title, _, body = chunk.partition("\n")
            title = title.strip()
            if title in sections:
                raise ValueError(f"Повторяющийся раздел таблиц: {title}")
            sections[title] = body.strip()
    return sections


def render(template: Path, sections: dict[str, str]) -> tuple[str, str]:
    text = template.read_text(encoding="utf-8")
    missing: list[str] = []

    def replace(match: re.Match) -> str:
        kind, name, argument = match.group(1), match.group(2).strip(), match.group(3) or ""
        if kind == "t":
            if name not in sections:
                missing.append(name)
                return f"[[НЕТ ТАБЛИЦЫ: {name}]]"
            return f"*{name}*\n\n{sections[name]}"
        caption = argument.strip()
        return f"![{caption}](../figures/{name}.png)\n\n*{caption}*"

    rendered = PATTERN.sub(replace, text)
    if missing:
        raise KeyError(f"{template.name}: не найдены таблицы {missing}")
    return template.name, rendered


def main() -> None:
    sections = load_table_sections()
    for template_path in sorted(TEMPLATES_DIR.glob("*.md")):
        name, rendered = render(template_path, sections)
        output = REPORTS_DIR / name
        output.write_text(rendered, encoding="utf-8")
        print(f"[отчёт] {output.name}")

    leftover = re.findall(r"\{\{[^}]+\}\}", "".join(
        (REPORTS_DIR / path.name).read_text(encoding="utf-8")
        for path in sorted(TEMPLATES_DIR.glob("*.md"))
    ))
    if leftover:
        raise ValueError(f"Не заменены подстановки: {leftover}")


if __name__ == "__main__":
    main()