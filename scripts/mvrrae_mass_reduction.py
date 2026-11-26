import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def cheapest_feasible(directory):
    best = None
    for k in range(10):
        d = json.load(open(directory / f"latent_prot__s{k}.json"))
        for r in d["runs"]:
            if r["round_trip"]["feasible"] and (best is None or r["realized_cost"] < best[1]["realized_cost"]):
                best = (d["seed"], r)
    if best is None:
        raise SystemExit(f"no feasible protein-floor run in {directory}")
    return best


def base_total(database, run):
    db = json.load(open(database))
    base = next(r for r in db if r["source"].startswith("Wu, X."))
    # rows without a dose (n.s.) have concentration None and add nothing
    total = sum(c["concentration"] for c in base["components"] if c["concentration"] is not None)
    return total - sum(d["concentration"] for d in run["removed_duplicates"])


def main():
    ap = argparse.ArgumentParser(
        description="Total mass of the Wu base and of the cheapest feasible protein-floor recipe, in mg/L.")
    ap.add_argument("--optimizer", type=Path, default=ROOT / "artifacts" / "optimizer")
    ap.add_argument("--database", type=Path, default=ROOT / "data" / "database_graded.json")
    ap.add_argument("--out", type=Path, default=None, help="JSON path; stdout when omitted")
    args = ap.parse_args()

    seed, run = cheapest_feasible(args.optimizer)
    base = base_total(args.database, run)
    recipe = sum(i["concentration"] for i in run["ingredients"])
    result = {
        "base_total_mg_per_l": round(base, 2),
        "recipe_total_mg_per_l": round(recipe, 2),
        "reduction_fraction": (base - recipe) / base,
        "seed": seed,
        "cost_weight": run["cost_weight"],
        "cost": run["realized_cost"],
    }
    text = json.dumps(result, indent=2) + "\n"
    if args.out:
        args.out.write_text(text)
    else:
        sys.stdout.write(text)


if __name__ == "__main__":
    main()
