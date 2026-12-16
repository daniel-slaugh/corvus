import argparse


def main() -> None:
    parser = argparse.ArgumentParser(prog="corvus")
    parser.parse_args()
    parser.print_help()


if __name__ == "__main__":
    main()
