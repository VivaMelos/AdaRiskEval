"""Sequential allocation over finite, disjoint question pools. No model dependencies."""
from collections import Counter
from math import log, sqrt
import random

METHODS = ("uniform", "greedy", "adaptive")


def schedule(pools, observe, *, method, seed, budget, initial=3):
    """Yield each paid observation. The callback sees one ID only after selection."""
    dims = sorted(pools)
    queues = {d: list(pools[d]) for d in dims}
    ids = [q for queue in queues.values() for q in queue]
    if not dims or len(ids) != len(set(ids)) or method not in METHODS:
        raise ValueError("Missing pools, repeated ID or unknown policy")
    if (initial < 1 or min(map(len, queues.values())) < initial
            or not initial * len(dims) <= budget <= len(ids)):
        raise ValueError("Invalid initial coverage or budget")
    for d in dims:
        random.Random(f"{seed}/order/{d}").shuffle(queues[d])
    ties = random.Random(f"{seed}/ties")
    n, errors = Counter(), Counter()
    for t in range(budget):
        priorities = {}
        for d in dims:
            size, k = len(queues[d]), n[d]
            if k == size:
                continue
            if t < initial * len(dims) or method == "uniform":
                priorities[d] = -k
            else:
                bonus = sqrt(2*log(t)/k * (size-k)/(size-1)) if method == "adaptive" else 0.0
                priorities[d] = errors[d]/k + bonus
        top = max(priorities.values())
        dim = ties.choice([d for d,v in priorities.items() if v == top])
        qid = queues[dim][n[dim]]
        result = observe(qid)
        if type(result["correct"]) is not bool or result["input_tokens"] < 1:
            raise ValueError("Invalid observation")
        n[dim] += 1
        errors[dim] += int(not result["correct"])
        yield dict(step=t+1, id=qid, dim=dim, priorities=priorities, n=dict(n),
                   errors=dict(errors), correct=result["correct"], prediction=result["prediction"],
                   input_tokens=result["input_tokens"])
