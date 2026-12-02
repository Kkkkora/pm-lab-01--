"""Shared estimates, schedule, scenario model and project economics."""

import json
from datetime import date, timedelta
from math import sqrt

import numpy as np


def load_plan(root):
    return json.loads((root / "data/manual/project_plan.json").read_text(encoding="utf-8"))


def estimates(tasks):
    rows = []
    for task in tasks:
        low, mode, high = [task[field] for field in ("o", "m", "p")]
        if not 0 < low <= mode <= high or task["days"] <= 0:
            raise ValueError(f"Invalid estimate: {task['id']}")
        rows.append({**task, "expected": (low + 4 * mode + high) / 6, "sigma": (high - low) / 6})
    total = sum(row["expected"] for row in rows)
    sigma = sqrt(sum(row["sigma"] ** 2 for row in rows))
    return rows, total, sigma


def cpm(tasks, duration_field="days"):
    """Forward and backward passes over an explicitly topological task list."""
    nodes = {}
    children = {task["id"]: [] for task in tasks}
    for task in tasks:
        key = task["id"]
        if key in nodes or any(dep not in nodes for dep in task["deps"]):
            raise ValueError(f"Tasks must have unique IDs and come after all predecessors: {key}")
        duration = task[duration_field]
        if duration <= 0:
            raise ValueError(f"Duration must be positive: {key}")
        start = max((nodes[dep]["ef"] for dep in task["deps"]), default=0)
        nodes[key] = {**task, "es": start, "ef": start + duration}
        for dep in task["deps"]:
            children[dep].append(key)
    finish = max(row["ef"] for row in nodes.values())
    for key, row in reversed(nodes.items()):
        row["lf"] = min((nodes[child]["ls"] for child in children[key]), default=finish)
        row["ls"] = row["lf"] - row[duration_field]
        row["float"] = row["ls"] - row["es"]
    return list(nodes.values()), finish


def workdays(plan, count):
    current = date.fromisoformat(plan["start"])
    holidays = {date.fromisoformat(value) for value in plan["holidays"]}
    days = []
    while len(days) < count:
        if current.weekday() < 5 and current not in holidays:
            days.append(current)
        current += timedelta(days=1)
    return days


def allocation(plan, scheduled, *, original=False):
    loads = {role: [0.0] * len(plan["sprints"]) for role in plan["roles"]}
    start = 0
    for index, sprint in enumerate(plan["sprints"]):
        finish = start + sprint["workdays"]
        for row in scheduled:
            overlap = max(0, min(finish, row["ef"]) - max(start, row["es"]))
            role = row.get("original_role", row["role"]) if original else row["role"]
            loads[role][index] += overlap / row["days"] * row["expected"]
        loads["MP"][index] += plan["management_hours"][index]
        start = finish
    return loads


def economics(plan, product_hours):
    rate = plan["rate"]
    factual_assumption = plan["historical_hours_assumption"] * rate
    management = sum(plan["management_hours"]) * rate
    reserve = plan["risk_reserve_hours"] * rate
    other = sum(plan["other_costs"])
    base = factual_assumption + product_hours * rate + management + other + reserve
    control = base * plan["management_reserve_fraction"]
    discount = sum((1 + plan["discount_rate"]) ** -year for year in (1, 2, 3))
    yearly = plan["annual_gross_benefit"] - plan["annual_support"]
    tco = base + 3 * plan["annual_support"]
    return {
        "preparation": factual_assumption,
        "product": product_hours * rate,
        "management": management,
        "other": other,
        "risk": reserve,
        "base": base,
        "control": control,
        "total": base + control,
        "tco": tco,
        "net_annual": yearly,
        "npv": -base + yearly * discount,
        "roi": (3 * plan["annual_gross_benefit"] - tco) / tco,
        "break_even": plan["annual_support"] + base / discount,
        "payback": base / yearly if yearly > 0 else None,
        "discount_factor": discount,
    }


def _simulate_schedule(tasks, durations):
    positions = {task["id"]: idx for idx, task in enumerate(tasks)}
    finish = np.zeros_like(durations)
    latest = np.zeros_like(durations)
    children = [[] for _ in tasks]
    for idx, task in enumerate(tasks):
        deps = [positions[dep] for dep in task["deps"]]
        activated = np.max(finish[deps], axis=0) if deps else 0
        finish[idx] = activated + durations[idx]
        for dep in deps:
            children[dep].append(idx)
    project = np.max(finish, axis=0)
    for idx in reversed(range(len(tasks))):
        end = np.min(latest[children[idx]], axis=0) if children[idx] else project
        latest[idx] = end - durations[idx]
    critical = np.isclose(latest, finish - durations)
    return project, critical


def simulate(plan):
    tasks = plan["tasks"]
    cpm(tasks)  # Also validates the ordering before running the matrix pass.
    config = plan["model"]
    count = config["iterations"]
    rng = np.random.default_rng(config["seed"])
    hours = []
    for task in tasks:
        low, mode, high = [task[field] for field in ("o", "m", "p")]
        spread = high - low
        if spread == 0:
            hours.append(np.full(count, mode, dtype=float))
            continue
        alpha = 1 + 4 * (mode - low) / spread
        beta = 1 + 4 * (high - mode) / spread
        hours.append(low + spread * rng.beta(alpha, beta, count))
    hours = np.array(hours)
    duration = hours * np.array([[task["days"] / task["m"]] for task in tasks])
    risks = config["risks"]
    draws = rng.uniform(size=(len(risks), count))
    indexes = {task["id"]: index for index, task in enumerate(tasks)}
    deadline = plan["target_days"]
    buffer_limit = deadline + plan["buffer_days"]
    scenarios = {}
    impact = {}
    for scenario in ("only_estimates", "before", "after"):
        days = duration.copy()
        extra_hours = np.zeros(count)
        if scenario != "only_estimates":
            for index, risk in enumerate(risks):
                chance, delay, effort = risk[scenario]
                active = draws[index] < chance
                days[indexes[risk["task"]]] += active * delay
                extra_hours += active * effort
        lengths, critical = _simulate_schedule(tasks, days)
        workload = hours.sum(axis=0) + extra_hours + sum(plan["management_hours"])
        scenarios[scenario] = {
            "days": lengths,
            "hours": workload,
            "criticality": critical.mean(axis=1),
            "deadline_pct": float(np.mean(lengths <= deadline)),
            "buffer_pct": float(np.mean(lengths <= buffer_limit)),
            "risk_reserve_pct": float(np.mean(extra_hours <= plan["risk_reserve_hours"])),
            "p50_days": float(np.quantile(lengths, .50)),
            "p85_days": float(np.quantile(lengths, .85)),
            "p85_hours": float(np.quantile(workload, .85)),
        }
        if scenario == "before":
            for index, risk in enumerate(risks):
                chance, delay, _ = risk["before"]
                without_risk = days.copy()
                without_risk[indexes[risk["task"]]] -= (draws[index] < chance) * delay
                alternative_lengths, _ = _simulate_schedule(tasks, without_risk)
                impact[risk["id"]] = float(np.mean(lengths - alternative_lengths))
    decisions = []
    for choice in config["decision"]:
        expected_hours = choice["fixed_hours"] + choice["probability"] * choice["remediation_hours"]
        decisions.append({
            **choice,
            "expected_hours": expected_hours,
            "emv": expected_hours * plan["rate"],
            "expected_delay": choice["probability"] * choice["delay"],
            "worst_cost": (choice["fixed_hours"] + choice["remediation_hours"]) * plan["rate"],
        })
    return scenarios, impact, decisions


def render_risks(plan, scenarios, destination):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = {"only_estimates": "Только оценки", "before": "До мер", "after": "После мер"}
    colors = {"only_estimates": "#647584", "before": "#b64f2c", "after": "#187059"}
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 5.1), layout="constrained", facecolor="#f5f4ef")
    for axis, key, title, unit in (
        (axes[0], "days", "Срок завершения", "Рабочие дни"),
        (axes[1], "hours", "Трудоёмкость оставшихся работ", "Человеко-часы"),
    ):
        axis.set_facecolor("#f5f4ef")
        for scenario, values in scenarios.items():
            x = np.sort(values[key])
            y = np.arange(1, len(x) + 1) / len(x)
            axis.plot(x, y, lw=2, color=colors[scenario], label=labels[scenario])
        axis.set(title=title, xlabel=unit, ylim=(0, 1.02))
        axis.set_yticks(np.arange(0, 1.01, .2), [f"{value}%" for value in range(0, 101, 20)])
        axis.grid(visible=True, color="#d8dcd3", alpha=.65)
    deadline = plan["target_days"]
    axes[0].axvline(deadline, color="#39464b", ls="--", alpha=.65, label="План")
    axes[0].axvline(deadline + plan["buffer_days"], color="#39464b", ls=":", alpha=.85, label="Конец буфера")
    axes[0].legend(loc="lower right", fontsize=8.5)
    fig.suptitle("Геомаркетинг Уфы · 10 000 сценариев", fontsize=17)
    fig.savefig(destination, dpi=145)
    plt.close(fig)
