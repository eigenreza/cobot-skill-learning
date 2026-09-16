"""Tables with measured estimates and the fixed selection rules."""

from .headlines import interval

def noise_table(summary):
    lines = []
    if all(row["selected_checkpoint"] == 0 for row in summary["curve"]):
        lines += ["Validation retained the original Flow sampler at every budget. The curve reuses its single frozen evaluation; no trained noise actor replaced it.", ""]
    lines += ["| Practice budget per seed | Selected checkpoint, episodes | Completion | Paired change from base |",
             "|---:|---:|---:|---:|"]
    for row in summary["curve"]:
        lines.append(f"| {row['budget']} | {row['selected_checkpoint']} | {interval(row['metrics']['success'], 100, '%')} | {interval(row['paired_minus_base']['success'], 100, ' pp')} |")
    lines += ["", "All intervals are hierarchical 95% intervals across three training seeds and 100 evaluation episodes per seed. Budgets that select the same checkpoint share one frozen evaluation.", "",
              f"The retained training sequences contain {summary['cost']['total_episodes']} episodes in total and {summary['cost']['simulated_seconds']:.1f} simulated seconds. The frozen base weights stayed unchanged. Insertion has no useful headroom for this practice study and is not run."]
    overhead = summary["cost"].get("recovery_overhead")
    if overhead:
        lines += ["", f"Recovery recomputed {overhead['recomputed_completed_episodes']} completed episodes and at most {overhead['discarded_partial_episodes_upper_bound']} partial episodes outside those retained sequences. Discarded-work duration was not recorded.",
                  "", f"Training used {summary['cost']['hardware']}. Processes were suspended for {overhead['process_suspension_seconds']:.1f} wall-clock seconds in total. In-progress episode timers can include these pauses. They do not measure exclusive CPU use."]
    lines += ["", "| Checkpoint, episodes | Validation completion |", "|---:|---:|"]
    for row in summary["validation"]:
        lines.append(f"| {row['budget']} | {100 * row['success']:.1f}% |")
    lines += ["", "Validation rates above are selection scores over the fixed validation set, not estimates of frozen evaluation performance."]
    lines += ["", "![Practice and helper correction curves](../results/figures/practice.png)"]
    return "\n".join(lines)
