"""
ML-Assisted Evolutionary Algorithm for CVRPTW (ML4VRP 2026 homework).

Built on top of the structure used for the CVRP track (cvrp.py):

  * build_routes checks that each *new* route is feasible from the depot
    (distance(depot, first_customer) <= first_customer.due).
  * max_vehicle_number is treated as a hard constraint (CVRPTW-specific).
  * Infeasible decodings incur a large penalty so the search is steered
    toward feasible regions.
  * Intra-route 2-opt is applied only when the swap leaves the route
    time-window feasible.
  * Every produced solution is round-tripped through the official
    evaluator.py to confirm feasibility before logging.

Usage:
    python cvrptw.py                    # demo instance
    python cvrptw.py toy C104           # specific instances
    python cvrptw.py --all              # all 73 instances
"""

import os
import sys
import json
import random
import time
import subprocess
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

REPO = Path(__file__).resolve().parent
INSTANCES_DIR = REPO / "Instances" / "cvrptw" / "json"
SOLUTIONS_DIR = REPO / "Solutions" / "cvrptw"
BASELINE_DIR = SOLUTIONS_DIR / "baseline"
HYBRID_DIR = SOLUTIONS_DIR / "hybrid"
RESULTS_CSV = REPO / "results_cvrptw.csv"

FLEET_PENALTY = 1000          # matches evaluator.py: fitness = 1000*K + D
INFEASIBLE_PENALTY = 1e7      # strong signal to steer search away from infeasibility


# ---------------------------------------------------------
# 1. LOAD INSTANCE
# ---------------------------------------------------------
def load_cvrptw(instance_name):
    path = INSTANCES_DIR / f"{instance_name}.json"
    with open(path) as f:
        data = json.load(f)

    customers = {}
    for k, v in data.items():
        if k.startswith("customer_"):
            cid = int(k.split("_")[1])
            customers[cid] = {
                "x": v["coordinates"]["x"],
                "y": v["coordinates"]["y"],
                "demand": v["demand"],
                "ready": v["ready_time"],
                "due": v["due_time"],
                "service": v["service_time"],
            }
    depot = data["depart"]
    return {
        "name": instance_name,
        "capacity": data["vehicle_capacity"],
        "max_vehicles": data["max_vehicle_number"],
        "dist": np.array(data["distance_matrix"]),
        "depot": (depot["coordinates"]["x"], depot["coordinates"]["y"]),
        "depot_ready": depot.get("ready_time", 0.0),
        "depot_due": depot.get("due_time", float("inf")),
        "customers": customers,
        "ids": sorted(customers.keys()),
    }


# ---------------------------------------------------------
# 2. DECODE  (best-insertion with Solomon push-forward feasibility)
# ---------------------------------------------------------
def _route_cache(route, inst):
    """
    Precompute per-position start-times b[i] and 'latest allowable start'
    latest[i] for a single route, plus its total demand. Together with
    `latest`, an O(1) feasibility check for inserting a new customer at any
    position becomes possible (Solomon's push-forward argument).
    """
    dist = inst["dist"]
    n = len(route)
    b = [0.0] * n
    t, prev = 0.0, 0
    load = 0.0
    for i, cid in enumerate(route):
        c = inst["customers"][cid]
        arrive = t + dist[prev][cid]
        b[i] = max(arrive, c["ready"])
        t = b[i] + c["service"]
        prev = cid
        load += c["demand"]
    latest = [0.0] * n
    for i in range(n - 1, -1, -1):
        c = inst["customers"][route[i]]
        if i == n - 1:
            latest[i] = c["due"]
        else:
            nxt = route[i + 1]
            latest[i] = min(c["due"], latest[i + 1] - c["service"] - dist[route[i]][nxt])
    return b, latest, load


def _best_insertion_in_route(route, b, latest, load, cid, inst):
    """Return (best_pos, best_added_cost) or (None, None) if no feasible position."""
    dist = inst["dist"]
    c = inst["customers"][cid]
    if load + c["demand"] > inst["capacity"]:
        return None, None
    best_pos, best_cost = None, float("inf")
    n = len(route)
    service_cid = c["service"]
    ready_cid, due_cid = c["ready"], c["due"]
    for pos in range(n + 1):
        if pos == 0:
            arrive_cid = dist[0][cid]
        else:
            prev_cid = route[pos - 1]
            arrive_cid = b[pos - 1] + inst["customers"][prev_cid]["service"] + dist[prev_cid][cid]
        start_cid = arrive_cid if arrive_cid > ready_cid else ready_cid
        if start_cid > due_cid:
            continue
        if pos < n:
            nxt = route[pos]
            new_arrive_next = start_cid + service_cid + dist[cid][nxt]
            nc = inst["customers"][nxt]
            new_start_next = new_arrive_next if new_arrive_next > nc["ready"] else nc["ready"]
            if new_start_next > latest[pos]:
                continue
        before = 0 if pos == 0 else route[pos - 1]
        after = 0 if pos == n else route[pos]
        cost = dist[before][cid] + dist[cid][after] - dist[before][after]
        if cost < best_cost:
            best_cost = cost
            best_pos = pos
    return best_pos, (best_cost if best_pos is not None else None)


def build_routes(sequence, inst):
    """
    Best-insertion decoder (Solomon-style). For each customer in the sequence
    we find the position across all existing routes that keeps the route
    feasible AND minimises added distance. Only open a new route when no
    existing route can absorb the customer. Returns (routes, feasible).
    """
    dist = inst["dist"]
    routes = []
    caches = []  # aligned with routes: (b, latest, load)
    feasible = True

    for cid in sequence:
        best = None  # (route_idx, pos, cost)
        for ri, r in enumerate(routes):
            b, latest, load = caches[ri]
            pos, cost = _best_insertion_in_route(r, b, latest, load, cid, inst)
            if pos is not None and (best is None or cost < best[2]):
                best = (ri, pos, cost)

        if best is not None:
            ri, pos, _ = best
            routes[ri].insert(pos, cid)
            caches[ri] = _route_cache(routes[ri], inst)
        else:
            c = inst["customers"][cid]
            if max(dist[0][cid], c["ready"]) > c["due"]:
                feasible = False
            new_route = [cid]
            routes.append(new_route)
            caches.append(_route_cache(new_route, inst))

    if len(routes) > inst["max_vehicles"]:
        feasible = False

    return routes, feasible


# --- fallback feasibility check used by 2-opt ---
def _route_feasible_and_load(route, inst):
    """Check route TW + capacity feasibility (used by 2-opt acceptance test)."""
    dist = inst["dist"]
    cap = inst["capacity"]
    load, t, prev = 0.0, 0.0, 0
    for cid in route:
        c = inst["customers"][cid]
        load += c["demand"]
        if load > cap:
            return False, load
        t = max(t + dist[prev][cid], c["ready"])
        if t > c["due"]:
            return False, load
        t += c["service"]
        prev = cid
    return True, load


def route_distance(route, dist):
    if not route:
        return 0.0
    total = dist[0][route[0]]
    for i in range(len(route) - 1):
        total += dist[route[i]][route[i + 1]]
    total += dist[route[-1]][0]
    return total


def total_distance(routes, dist):
    return sum(route_distance(r, dist) for r in routes)


def score(routes, dist, feasible):
    s = FLEET_PENALTY * len(routes) + total_distance(routes, dist)
    return s + (0 if feasible else INFEASIBLE_PENALTY)


# ---------------------------------------------------------
# 3. TW-AWARE 2-OPT (intra-route)
# ---------------------------------------------------------
def route_tw_feasible(route, inst):
    ok, _ = _route_feasible_and_load(route, inst)
    return ok


def two_opt_route(route, inst):
    """Intra-route 2-opt, but a swap is only accepted if TW stays feasible."""
    if len(route) < 4:
        return route
    dist = inst["dist"]
    best = list(route)
    n = len(best)
    improved = True
    while improved:
        improved = False
        for i in range(n - 1):
            for j in range(i + 1, n):
                a = 0 if i == 0 else best[i - 1]
                b = best[i]
                c = best[j]
                d = 0 if j == n - 1 else best[j + 1]
                if a == c or b == d:
                    continue
                delta = (dist[a][c] + dist[b][d]) - (dist[a][b] + dist[c][d])
                if delta < -1e-9:
                    candidate = best[:i] + best[i:j + 1][::-1] + best[j + 1:]
                    if route_tw_feasible(candidate, inst):
                        best = candidate
                        improved = True
    return best


def apply_2opt(routes, inst):
    return [two_opt_route(r, inst) for r in routes]


def exact_eval(sequence, inst, use_2opt=True):
    routes, feasible = build_routes(sequence, inst)
    if use_2opt and feasible:
        routes = apply_2opt(routes, inst)
    s = score(routes, inst["dist"], feasible)
    return s, routes, feasible


# ---------------------------------------------------------
# 4. INITIAL HEURISTIC SEQUENCES
# ---------------------------------------------------------
def due_sequence(inst):
    return sorted(inst["ids"], key=lambda c: (inst["customers"][c]["due"],
                                              inst["customers"][c]["ready"]))

def ready_sequence(inst):
    return sorted(inst["ids"], key=lambda c: (inst["customers"][c]["ready"],
                                              inst["customers"][c]["due"]))

def nn_sequence(inst):
    dist = inst["dist"]
    remaining = set(inst["ids"])
    seq, current = [], 0
    while remaining:
        nxt = min(remaining, key=lambda c: dist[current][c])
        seq.append(nxt)
        remaining.remove(nxt)
        current = nxt
    return seq

def angle_sequence(inst):
    dx, dy = inst["depot"]
    def angle(cid):
        c = inst["customers"][cid]
        return np.arctan2(c["y"] - dy, c["x"] - dx)
    return sorted(inst["ids"], key=angle)

def initial_sequences(inst):
    return [due_sequence(inst), ready_sequence(inst), nn_sequence(inst), angle_sequence(inst)]


# ---------------------------------------------------------
# 5. MUTATIONS (identical to CVRP solver)
# ---------------------------------------------------------
def mutate(seq):
    s = seq.copy()
    n = len(s)
    if n < 2:
        return s
    op = random.choice(["swap", "reverse", "insert"])
    if op == "swap":
        i, j = random.sample(range(n), 2)
        s[i], s[j] = s[j], s[i]
    elif op == "reverse":
        i, j = sorted(random.sample(range(n), 2))
        if j - i > 25:
            j = i + random.randint(2, 25)
        s[i:j + 1] = list(reversed(s[i:j + 1]))
    else:
        i, j = random.sample(range(n), 2)
        node = s.pop(i)
        s.insert(j, node)
    return s


# ---------------------------------------------------------
# 6. FEATURES — CVRP features + a couple of TW-aware ones
# ---------------------------------------------------------
def extract_features(routes, feasible, inst):
    dist = inst["dist"]
    if not routes:
        return np.zeros(12)
    route_lengths = [len(r) for r in routes]
    route_demands = [sum(inst["customers"][c]["demand"] for c in r) for r in routes]
    route_dists = [route_distance(r, dist) for r in routes]
    cap = inst["capacity"]
    utils = [d / cap for d in route_demands]

    # TW-aware features
    due_list = [inst["customers"][c]["due"] for r in routes for c in r]
    win_widths = [inst["customers"][c]["due"] - inst["customers"][c]["ready"]
                  for r in routes for c in r]

    return np.array([
        len(routes),
        sum(route_dists),
        float(np.mean(route_lengths)),
        float(np.max(route_lengths)),
        float(np.std(route_lengths)),
        float(np.mean(route_dists)),
        float(np.std(route_dists)),
        float(np.mean(utils)),
        float(np.std(utils)),
        float(np.max(utils)),
        float(np.mean(win_widths)) if win_widths else 0.0,
        0.0 if feasible else 1.0,  # infeasibility flag
    ])


def generate_training_data(inst, base_seqs, n_per_base=40):
    X, y = [], []
    for base in base_seqs:
        routes, feas = build_routes(base, inst)
        s = score(routes, inst["dist"], feas)
        X.append(extract_features(routes, feas, inst))
        y.append(s)
        for _ in range(n_per_base):
            seq = base.copy()
            for _ in range(random.randint(1, 3)):
                seq = mutate(seq)
            routes, feas = build_routes(seq, inst)
            s = score(routes, inst["dist"], feas)
            X.append(extract_features(routes, feas, inst))
            y.append(s)
    return np.array(X), np.array(y)


# ---------------------------------------------------------
# 7. SOLVERS
# ---------------------------------------------------------
def _seed_best(inst, use_2opt):
    best_seq, best_score, best_routes, best_feas = None, float("inf"), None, False
    for seq in initial_sequences(inst):
        s, routes, feas = exact_eval(seq, inst, use_2opt=use_2opt)
        if s < best_score:
            best_seq, best_score, best_routes, best_feas = seq, s, routes, feas
    return best_seq, best_score, best_routes, best_feas


def solve_baseline(inst, iterations=500, use_2opt=True, verbose=True):
    t0 = time.time()
    best_seq, best_score, best_routes, best_feas = _seed_best(inst, use_2opt)
    pbar = tqdm(range(iterations), desc=f"[baseline] {inst['name']:<14}",
                disable=not verbose, ncols=100, unit="it")
    pbar.set_postfix(obj=f"{best_score:.0f}", K=len(best_routes), feas="Y" if best_feas else "N")
    for _ in pbar:
        seq = mutate(best_seq)
        s, routes, feas = exact_eval(seq, inst, use_2opt=use_2opt)
        if s < best_score:
            best_seq, best_score, best_routes, best_feas = seq, s, routes, feas
            pbar.set_postfix(obj=f"{best_score:.0f}", K=len(best_routes), feas="Y" if feas else "N")
    pbar.close()
    return {"routes": best_routes, "score": best_score,
            "feasible": best_feas, "time": time.time() - t0}


def solve_hybrid(inst, iterations=500, candidates_per_iter=6, use_2opt=True, verbose=True):
    t0 = time.time()
    best_seq, best_score, best_routes, best_feas = _seed_best(inst, use_2opt)

    if verbose:
        print(f"[hybrid]   {inst['name']}: training surrogate…")
    X, y = generate_training_data(inst, initial_sequences(inst), n_per_base=40)
    scaler = StandardScaler().fit(X)
    model = RandomForestRegressor(n_estimators=60, max_depth=10, n_jobs=-1, random_state=SEED)
    model.fit(scaler.transform(X), y)

    pbar = tqdm(range(iterations), desc=f"[hybrid]   {inst['name']:<14}",
                disable=not verbose, ncols=100, unit="it")
    pbar.set_postfix(obj=f"{best_score:.0f}", K=len(best_routes), feas="Y" if best_feas else "N")
    exact_calls = 0
    for _ in pbar:
        cand_seqs, cand_feats = [], []
        for _ in range(candidates_per_iter):
            seq = mutate(best_seq)
            routes_pred, feas_pred = build_routes(seq, inst)
            cand_seqs.append(seq)
            cand_feats.append(extract_features(routes_pred, feas_pred, inst))
        preds = model.predict(scaler.transform(np.array(cand_feats)))
        idx = int(np.argmin(preds))
        s, routes, feas = exact_eval(cand_seqs[idx], inst, use_2opt=use_2opt)
        exact_calls += 1
        if s < best_score:
            best_seq, best_score, best_routes, best_feas = cand_seqs[idx], s, routes, feas
            pbar.set_postfix(obj=f"{best_score:.0f}", K=len(best_routes), feas="Y" if feas else "N")
    pbar.close()
    return {"routes": best_routes, "score": best_score, "feasible": best_feas,
            "time": time.time() - t0, "exact_calls": exact_calls}


# ---------------------------------------------------------
# 8. I/O & VERIFICATION
# ---------------------------------------------------------
def write_solution(routes, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for i, r in enumerate(routes, 1):
            f.write(f"Route #{i}: " + " ".join(str(c) for c in r) + "\n")


def validate_with_evaluator(instance_name, solution_path):
    res = subprocess.run(
        [sys.executable, "evaluator.py", "cvrptw", instance_name, str(solution_path)],
        cwd=str(REPO), capture_output=True, text=True,
    )
    return (res.stdout + res.stderr).strip()


def _parse_eval_output(output):
    out = {"feasible": False, "objective": None, "K": None, "distance": None, "raw": output}
    if "infeasible" in output.lower():
        return out
    for line in output.splitlines():
        if "Number of vehicles" in line and "Objective value" in line:
            try:
                parts = line.replace(",", " ").split()
                out["K"] = int(float(parts[parts.index("vehicles:") + 1]))
                out["distance"] = float(parts[parts.index("distance:") + 1])
                out["objective"] = float(parts[parts.index("value:") + 1])
                out["feasible"] = True
            except (ValueError, IndexError):
                pass
    return out


# ---------------------------------------------------------
# 9. MAIN
# ---------------------------------------------------------
CSV_COLUMNS = [
    "instance", "num_customers", "capacity", "max_vehicles",
    "baseline_obj", "baseline_K", "baseline_distance", "baseline_time_s", "baseline_feasible",
    "hybrid_obj", "hybrid_K", "hybrid_distance", "hybrid_time_s", "hybrid_feasible",
    "hybrid_exact_calls",
    "delta_obj", "delta_obj_pct", "winner",
]


def run_instance(name, iterations=300):
    print("=" * 68)
    print(f"INSTANCE: {name}")
    print("=" * 68)
    inst = load_cvrptw(name)
    print(f"  customers={len(inst['ids'])}  capacity={inst['capacity']}  "
          f"max_vehicles={inst['max_vehicles']}")

    baseline = solve_baseline(inst, iterations=iterations)
    print(f"  [baseline] obj={baseline['score']:.1f}  K={len(baseline['routes'])}  "
          f"time={baseline['time']:.1f}s  feasible_internal={baseline['feasible']}")

    hybrid = solve_hybrid(inst, iterations=iterations)
    print(f"  [hybrid]   obj={hybrid['score']:.1f}  K={len(hybrid['routes'])}  "
          f"time={hybrid['time']:.1f}s  feasible_internal={hybrid['feasible']}")

    baseline_path = BASELINE_DIR / f"{name}.txt"
    hybrid_path = HYBRID_DIR / f"{name}.txt"
    write_solution(baseline["routes"], baseline_path)
    write_solution(hybrid["routes"], hybrid_path)
    print(f"  [saved]   {baseline_path.relative_to(REPO)}")
    print(f"  [saved]   {hybrid_path.relative_to(REPO)}")

    baseline_check = _parse_eval_output(
        validate_with_evaluator(name, baseline_path.relative_to(REPO)))
    hybrid_check = _parse_eval_output(
        validate_with_evaluator(name, hybrid_path.relative_to(REPO)))
    print(f"  [verify]  baseline: {'OK' if baseline_check['feasible'] else 'INFEASIBLE'}  "
          f"obj={baseline_check['objective']}")
    print(f"  [verify]  hybrid:   {'OK' if hybrid_check['feasible'] else 'INFEASIBLE'}  "
          f"obj={hybrid_check['objective']}")

    # Use evaluator's reported objective for the CSV when feasible, else the internal score.
    b_obj = baseline_check["objective"] if baseline_check["feasible"] else baseline["score"]
    h_obj = hybrid_check["objective"] if hybrid_check["feasible"] else hybrid["score"]
    delta = h_obj - b_obj
    delta_pct = 100.0 * delta / b_obj if b_obj else 0.0
    winner = "hybrid" if h_obj < b_obj else ("baseline" if b_obj < h_obj else "tie")

    return {
        "instance": name,
        "num_customers": len(inst["ids"]),
        "capacity": inst["capacity"],
        "max_vehicles": inst["max_vehicles"],
        "baseline_obj": b_obj,
        "baseline_K": len(baseline["routes"]),
        "baseline_distance": round(total_distance(baseline["routes"], inst["dist"]), 2),
        "baseline_time_s": round(baseline["time"], 2),
        "baseline_feasible": baseline_check["feasible"],
        "hybrid_obj": h_obj,
        "hybrid_K": len(hybrid["routes"]),
        "hybrid_distance": round(total_distance(hybrid["routes"], inst["dist"]), 2),
        "hybrid_time_s": round(hybrid["time"], 2),
        "hybrid_feasible": hybrid_check["feasible"],
        "hybrid_exact_calls": hybrid.get("exact_calls", 0),
        "delta_obj": round(delta, 2),
        "delta_obj_pct": round(delta_pct, 3),
        "winner": winner,
    }


def write_csv(rows, path):
    import csv
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def all_instances():
    return sorted(p.stem for p in INSTANCES_DIR.glob("*.json"))


if __name__ == "__main__":
    args = sys.argv[1:]
    if args and args[0] == "--all":
        names = all_instances()
    elif args:
        names = args
    else:
        names = ["toy"]

    results = []
    for n in names:
        results.append(run_instance(n))
        write_csv(results, RESULTS_CSV)

    print()
    print("=" * 88)
    print(f"{'instance':<14}{'baseline':>14}{'hybrid':>14}{'delta':>12}{'delta%':>10}{'b_feas':>8}{'h_feas':>8}{'winner':>10}")
    print("-" * 88)
    for r in results:
        print(f"{r['instance']:<14}{r['baseline_obj']:>14.1f}{r['hybrid_obj']:>14.1f}"
              f"{r['delta_obj']:>+12.1f}{r['delta_obj_pct']:>+10.2f}"
              f"{str(r['baseline_feasible']):>8}{str(r['hybrid_feasible']):>8}{r['winner']:>10}")
    print("-" * 88)
    print(f"CSV written to: {RESULTS_CSV.relative_to(REPO)}")
