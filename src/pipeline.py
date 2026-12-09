"""Run every step in order.

    python -m src.pipeline                 # everything after collection
    python -m src.pipeline --collect       # also download fresh reviews first
    python -m src.pipeline --from cluster  # resume from a step
"""
import argparse
import time

from src import clean, cluster, embed, label, memo, translate, trends

STEPS = [("clean", clean.main), ("translate", translate.main), ("embed", embed.main),
         ("cluster", cluster.main), ("label", label.main), ("trends", trends.main),
         ("memo", memo.main)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--collect", action="store_true", help="download reviews first")
    ap.add_argument("--from", dest="start", choices=[s for s, _ in STEPS], default="clean")
    args = ap.parse_args()

    if args.collect:
        print("\n=== collect ===")
        from src import collect
        collect.main()
    names = [s for s, _ in STEPS]
    for name, fn in STEPS[names.index(args.start):]:
        print(f"\n=== {name} ===")
        t = time.time()
        fn()
        print(f"({time.time() - t:.0f}s)")
    print("\nDone. Start the dashboard with:  streamlit run app.py")


if __name__ == "__main__":
    main()
