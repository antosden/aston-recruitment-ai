"""Offline command-line demo. Use --serve for the local web interface."""

import argparse
import json
import sys

from src.llm import ChatCompletions
from src.service import RecruitmentService, UnknownPair


def main(argv=None):
    parser = argparse.ArgumentParser(description="Скор и карточка кандидата для рекрутера")
    parser.add_argument("--candidate", help="ID кандидата, например C00023")
    parser.add_argument("--vacancy", help="ID вакансии, например V0001")
    parser.add_argument("--strict", action="store_true", help="Использовать строгий порог")
    parser.add_argument("--llm", action="store_true", help="Явно включить настроенный LLM-провайдер")
    parser.add_argument("--serve", action="store_true", help="Запустить веб-демо на 127.0.0.1")
    parser.add_argument("--port", type=int, default=8765, help="Порт веб-демо")
    args = parser.parse_args(argv)
    if args.serve and (args.candidate or args.vacancy or args.strict):
        parser.error("В веб-демо пара и режим порога выбираются в браузере.")
    if not args.serve and not (args.candidate and args.vacancy):
        parser.error("Укажите --candidate и --vacancy или запустите --serve.")
    if not 1 <= args.port <= 65535:
        parser.error("--port должен быть числом от 1 до 65535.")

    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    try:
        provider = ChatCompletions.from_env() if args.llm else None
        service = RecruitmentService()
        if args.serve:
            from src.web import serve

            serve(service, provider, args.port)
            return 0
        card, notice = service.score(args.candidate.strip().upper(), args.vacancy.strip().upper(),
                                     strict=args.strict, provider=provider)
    except (UnknownPair, OSError, ValueError) as error:
        print(f"Ошибка. {error}", file=sys.stderr)
        return 2
    if notice:
        print(notice, file=sys.stderr)
    print(json.dumps(card, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
