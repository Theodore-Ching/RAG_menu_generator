import argparse
from generation import display_menu_result, generate_menu

PRESET_DEMOS = {
    "simple": (
        "Suggest a 3-course dinner menu: a soup starter, a chicken main dish, and a cake for dessert."
    ),
    "italian": (
        "Plan a 3-course Italian dinner (starter, pasta main, dessert)."
    ),
    "vegetarian": (
        "Create a low-fat, vegetarian 3-course dinner. "
        "Avoid cheese or cream."
    ),
}


def main():
    parser = argparse.ArgumentParser(description="Run menu-generation demos.")
    parser.add_argument(
        "--preset",
        choices=PRESET_DEMOS,
        help="Run a preset demo: simple, italian, or vegetarian.",
    )
    parser.add_argument(
        "--custom",
        help="Run a custom demo.",
    )
    args = parser.parse_args()

    if args.preset and args.custom:
        raise ValueError("Only one of --preset or --custom can be specified.")

    demos_to_run = (
        {args.preset: PRESET_DEMOS[args.preset]} if args.preset else PRESET_DEMOS
    ) if not args.custom else {args.custom: args.custom}

    for name, request in demos_to_run.items():
        print(f"\nDEMO: {name}")
        result = generate_menu(request)
        display_menu_result(result)


if __name__ == "__main__":
    main()