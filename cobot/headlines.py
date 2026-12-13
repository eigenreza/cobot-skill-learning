"""Fixed report endpoints shared by the repository and the browser."""

NAMES = {"bc": "BC", "act": "ACT", "diffusion": "Diffusion", "flow": "Flow"}
SOLVER_TWO = "solver/insert-state-flow-50-euler-2"
SOLVER_EIGHT = "solver/insert-state-flow-50-euler-8"


def interval(value, scale=1, unit="", digits=1):
    if not value or value.get("mean") is None:
        return "Not measured"
    return (f"{scale*value['mean']:.{digits}f}{unit} "
            f"[{scale*value['low']:.{digits}f}, {scale*value['high']:.{digits}f}]")


def key_results(summary):
    cells = {c["id"]: c for c in summary["cells"] if c["status"] == "complete"}
    rows = []

    def add(capability, text, sources):
        rows.append({"capability": capability, "result": text, "source_ids": sources})

    def success(identifier):
        return interval(cells[identifier]["metrics"]["success"], 100, "%")

    def difference(first, second):
        return next((r["difference"] for r in summary.get("comparisons", [])
                     if r["first"] == first and r["second"] == second and r["metric"] == "success"), None)

    learning = ["main/push/state-act-50", "main/insert/state-diffusion-50", "main/insert/state-diffusion-25"]
    if all(identifier in cells for identifier in learning):
        add("Learning from few demonstrations",
            f"From 50 demonstrations, ACT completes {success(learning[0])} of pushes and Diffusion {success(learning[1])} of insertions; Diffusion reaches {success(learning[2])} from 25.", learning)
    delta = difference(SOLVER_TWO, SOLVER_EIGHT)
    if SOLVER_TWO in cells and SOLVER_EIGHT in cells and delta:
        text = (f"Euler Flow completes {success(SOLVER_TWO)} of insertions with 2 network calls per chunk versus {success(SOLVER_EIGHT)} with 8 "
                f"(paired difference {interval(delta, 100, ' pp')})")
        timing = summary.get("headline_solver_timing")
        if timing:
            def latency(steps):
                value = next(r for r in timing["conditions"] if r["steps"] == steps)["summary"]["p50"]
                return interval({"mean": value["value"], "low": value["low"], "high": value["high"]}, unit=" ms", digits=2)
            text += f" at median chunk latencies of {latency(2)} and {latency(8)} on {timing['hardware']}"
        add("Fast generation", text+".", [SOLVER_TWO, SOLVER_EIGHT])
    integer = [f"deployment/{task}-flow-evaluation-{precision}" for task in ["insert", "push"] for precision in ["int8", "float"]]
    if all(identifier in cells for identifier in integer) and all(difference(integer[i], integer[i+1]) for i in [0, 2]):
        add("Small integer models",
            f"On deployment evaluation episodes, INT8 Flow completes {success(integer[0])} of insertions versus float {success(integer[1])} "
            f"(paired difference {interval(difference(*integer[:2]), 100, ' pp')}), and {success(integer[2])} of pushes versus {success(integer[3])} "
            f"(paired difference {interval(difference(*integer[2:]), 100, ' pp')}).", integer)
    delays = {r["scheme"]: r for r in summary.get("delay_tolerance", []) if r["task"] == "insert"}
    if all(scheme in delays for scheme in ["rtc", "wait"]):
        add("Tolerance to delay", f"Insertion success stays within five percentage points of each scheme's own zero-delay level up to {interval(delays['rtc']['tolerance'], unit=' ms', digits=0)} with real-time chunking, versus {interval(delays['wait']['tolerance'], unit=' ms', digits=0)} when waiting for each new chunk.", [identifier for identifier, cell in cells.items() if cell.get("study") == "delay" and cell.get("task") == "insert" and cell.get("condition", {}).get("scheme") in {"rtc", "wait"}])
    monitor = "monitor/push-state-flow-50"
    if monitor in cells:
        m = cells[monitor]["metrics"]
        add("Knowing when it is failing", f"The monitor flags {interval(m['caught'], 100, '%')} of failed pushes a median {interval(m['lead_seconds'], unit=' s')} before timeout, with false alarms in {interval(m['false_alarm'], 100, '%')} of successful episodes.", [monitor])
    safety = [f"safety/push-state-flow-50-{mode}" for mode in ["none", "barrier", "classic"]]
    if all(identifier in cells for identifier in safety):
        violation = [interval(cells[identifier]["metrics"]["violation"], 100, "%", digits=0) for identifier in safety]
        completion = [interval(cells[identifier]["metrics"]["success"], 100, "%", digits=0) for identifier in safety]
        add("Sharing the workspace with a person", f"The barrier filter reduces episodes with a separation violation from {violation[0]} to {violation[1]}, while completion falls from {completion[0]} to {completion[1]} (classic speed scaling: {violation[2]} violations and {completion[2]} completion).", safety)
    path = summary.get("extensions", {}).get("path_safety")
    if path and all(identifier in cells for identifier in safety):
        row = next(r for r in rows if r["capability"] == "Sharing the workspace with a person")
        m = path["modes"]
        row["result"] = (f"By 15 s, Barrier reduces any separation violation from {interval(m['none']['violation'], 100, '%')} to {interval(m['barrier']['violation'], 100, '%')}. "
                         f"Completion changes from {interval(m['none']['success'], 100, '%')} to {interval(m['barrier']['success'], 100, '%')}. "
                         f"Classic, Barrier and Along path each record {interval(m['barrier']['moving_violation'], 100, '%')} violations while moving, versus {interval(m['none']['moving_violation'], 100, '%')} without a filter. "
                         "Remaining violations occur at tool speeds at or below 1 cm/s. This sampled tool-speed measure is not a continuous-motion guarantee.")
        row["source_ids"].append("extensions/path-safety.json")
    noisy = summary.get("extensions", {}).get("noisy_experts")
    if noisy and noisy["live_promotion"]["qualifies"]:
        selected = {r["condition"]: r for r in noisy["comparisons"] if r["count"] == 50}
        ordinary, delayed = selected["nominal"], selected["actuator_delay_ms-100"]
        add("Recovery from noisy demonstrations",
            f"With 50 noise-injected demonstrations, Flow completes {interval(ordinary['noisy']['success'], 100, '%')} of ordinary pushes "
            f"(paired change {interval(ordinary['paired_difference']['success'], 100, ' pp')} from original Flow). "
            f"With 100 ms actuator delay, it completes {interval(delayed['noisy']['success'], 100, '%')} "
            f"(paired change {interval(delayed['paired_difference']['success'], 100, ' pp')}).",
            ["extensions/noisy-experts.json"])
    camera = summary.get("extensions", {}).get("camera_recipe")
    if camera:
        nominal = next(row for row in camera["comparisons"] if row["camera_shift_m"] == 0)
        gain = nominal["paired_difference"]["success"]
        if gain.get("low") is not None and gain["low"] > 0:
            add("Learning from images",
                f"With camera input and 200 demonstrations, the spatial-encoder Flow policy completes {interval(nominal['reference']['success'], 100, '%')} of pushes "
                f"versus {interval(nominal['original']['success'], 100, '%')} for the earlier trainable encoder "
                f"(paired change {interval(gain, 100, ' pp')}).",
                ["extensions/camera-recipe.json"])
    practice = summary.get("extensions", {}).get("noise_practice")
    if practice and practice["promote"]:
        endpoint = practice["curve"][-1]
        add("Practice", f"After {endpoint['budget']} practice episodes per training seed, the validation-selected noise actor completes {interval(endpoint['metrics']['success'], 100, '%')} of pushes, a paired change of {interval(endpoint['paired_minus_base']['success'], 100, ' pp')} from its frozen Flow base.", ["extensions/noise-practice.json"])
    parity = summary.get("browser_parity")
    if parity:
        reports = parity["reports"]
        add("Browser equals Python", f"The largest observed browser-to-Python action difference is {max(r['actionError'] for r in reports):.3g} across {len(reports)} live FP32 graphs in normalized action units.", ["browser-parity.json"])
    return rows


def render_findings(summary):
    return "\n".join(["| Capability | Measured result (95% intervals) |", "|---|---|"]+
                     [f"| {r['capability']} | {r['result']} |" for r in key_results(summary)])


def render_table(summary, full=False):
    header = "| Task | Policy | Trajectories | Success, 95% interval |"
    rule = "|---|---|---:|---:|"
    if full:
        header += " Seed 401 | Seed 809 | Seed 1601 |"
        rule += "---:|---:|---:|"
    lines = [header, rule]
    for c in sorted(summary["cells"], key=lambda r: (r["task"], list(NAMES).index(r["family"]) if r["family"] in NAMES else 9, r["count"])):
        if c["study"] != "main" or c["input"] != "state" or c["status"] != "complete" or (not full and c["count"] != 50):
            continue
        line = f"| {c['task'].capitalize()} | {NAMES[c['family']]} | {c['count']} | {interval(c['metrics']['success'], 100, '%')} |"
        if full:
            seeds = {r['seed']: r for r in c.get('per_seed', [])}
            line += " "+" ".join(f"{seeds[s]['successes']} / {seeds[s]['episodes']} |" if s in seeds else "Not recorded |" for s in [401, 809, 1601])
        lines.append(line)
    return "\n".join(lines)


def render_variation(summary):
    cell = next((c for c in summary['cells'] if c['id'] == 'main/push/state-act-200' and c['status'] == 'complete'), None)
    if not cell:
        return "The full training-seed comparison is pending."
    value = cell['metrics']['success']
    return f"ACT varies strongly across training seeds at {cell['count']} push trajectories (95% interval {value['low']*100:.1f} to {value['high']*100:.1f}%), so data-count comparisons use the stated intervals."


def render_student(summary):
    cells = {cell["id"]: cell for cell in summary["cells"] if cell["status"] == "complete"}
    rows = []
    students = []
    matched_timings = []
    for task in ["push", "insert"]:
        student = cells.get(f"student/{task}")
        teacher = cells.get(f"main/{task}/state-flow-{student['count']}") if student else None
        if not student or not teacher:
            continue
        difference = next((row["difference"] for row in summary.get("comparisons", [])
                           if row["first"] == student["id"] and row.get("metric", "success") == "success"), None)
        timing = next((row for row in summary.get("student_speedups", []) if row["task"] == task), None)
        if timing:
            matched_timings.append(timing)
        students.append(f"| {task.capitalize()} | {interval(timing['speedup'], unit='x', digits=2) if timing else 'Not measured'} "
                        f"| {interval(student['metrics']['success'], 100, '%')} | {interval(teacher['metrics']['success'], 100, '%')} "
                        f"| {interval(difference, 100)} | {student['count']} trajectories |")
    if students:
        rows.append("One-step students generate a chunk in one network call. Each is compared with its validation-selected Flow teacher. All table intervals are 95%.\n\n"
                    "| Task | Median inference speedup | Student success | Teacher success | Student minus teacher (pp) | Teacher data |\n"
                    "|---|---|---|---|---|---|\n"+"\n".join(students))
        if matched_timings:
            hardware = ", ".join(sorted({row["hardware"] for row in matched_timings}))
            calls = sorted({n for row in matched_timings for n in row["speedup"]["calls_per_policy"]})
            rows.append(f"Speedups use matched PyTorch inputs on {hardware}, with one CPU thread and {', '.join(map(str, calls))} timed calls per model. "
                        "Their intervals describe repeated calls from one trained pair per task. Success intervals include all training seeds. Here pp means percentage points.")
    rows.append("The solver-call comparison evaluates integration steps without distilling a new policy. The student comparison instead measures a separately trained one-step model.")
    return "\n\n".join(rows)
