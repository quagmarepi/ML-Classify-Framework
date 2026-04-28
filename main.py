from src.lightgbm.menu import run_main_menu


def main() -> None:
    run_main_menu()


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"运行失败：{exc}")
        raise SystemExit(1)

