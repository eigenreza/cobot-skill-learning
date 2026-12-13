"""Tables with measured estimates and the fixed selection rules."""

from .headlines import interval

def noise_table(summary):
    lines = []
    if all(row["selected_checkpoint"] == 0 for row in summary["curve"]):
        lines += ["Checkpoint zero denotes the original Flow sampler. Repeated checkpoint selections share one frozen evaluation.", ""]
    lines += ["| Practice budget per seed | Selected checkpoint, episodes | Completion | Paired change from base |",
             "|---:|---:|---:|---:|"]
    for row in summary["curve"]:
        lines.append(f"| {row['budget']} | {row['selected_checkpoint']} | {interval(row['metrics']['success'], 100, '%')} | {interval(row['paired_minus_base']['success'], 100, ' pp')} |")
    lines += ["", "All intervals are hierarchical 95% intervals across three training seeds and 100 evaluation episodes per seed. Budgets that select the same checkpoint share one frozen evaluation.", "",
              f"The retained training sequences contain {summary['cost']['total_episodes']} episodes in total and {summary['cost']['simulated_seconds']:.1f} simulated seconds. The frozen base weights stayed unchanged. This practice study evaluates pushing."]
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


def noisy_table(summary):
    lines = ["| Expert command noise | Accepted trajectories | Attempts | Discarded attempts |", "|---:|---:|---:|---:|"]
    for row in summary["datasets"]:
        lines.append(f"| {row['noise_std']} | {row['accepted']} | {row['attempted']} | {row['discarded']} |")
    lines += ["", "| Trajectories | Command noise | Mean validation completion | Nominal validation completion | Selected |", "|---:|---:|---:|---:|---|"]
    for row in summary["validation"]:
        lines.append(f"| {row['count']} | {row['noise_std']} | {100 * row['mean']:.1f}% | {100 * row['nominal']:.1f}% | {'Yes' if summary['selection'][str(row['count'])] == row['noise_std'] else 'No'} |")
    lines += ["", "Validation scores average the declared nominal and perturbation conditions. They select one noise level per trajectory count before frozen evaluation.", "",
              "| Trajectories | Evaluation condition | Original completion | Noisy-expert completion | Paired change |", "|---:|---|---:|---:|---:|"]
    for row in summary["comparisons"]:
        lines.append(f"| {row['count']} | {row['condition']} | {interval(row['original']['success'], 100, '%')} | {interval(row['noisy']['success'], 100, '%')} | {interval(row['paired_difference']['success'], 100, ' pp')} |")
    lines += ["", "All frozen estimates use three training seeds, 100 paired episodes per seed and hierarchical 95% intervals. The nominal row reports the cost, if any, in ordinary conditions. Each perturbation is evaluated separately.", "",
              "| Trajectories / filter | Original violations by 15 s | Noisy-expert violations by 15 s | Original moving violations by 15 s | Noisy-expert moving violations by 15 s | Original completion by 25 s | Noisy-expert completion by 25 s |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for row in summary["comparisons"]:
        if row["condition"] not in ["barrier", "path"]:
            continue
        cells = [interval(row[source][metric], 100, "%") for metric in ["violation", "moving_violation", "success_25_seconds"] for source in ["original", "noisy"]]
        lines.append(f"| {row['count']} / {row['condition']} | " + " | ".join(cells) + " |")
    cost = summary["cost"]
    lines += ["", f"All {cost['training_runs']} training runs used {cost['training_seconds']:.1f} seconds of timed updates on {' / '.join(cost['hardware'])}. Collection used {cost['collection_worker_seconds']:.1f} seconds summed across workers and all attempts.", "", "![Paired recovery-training comparisons](../results/figures/noisy-experts.png)"]
    return "\n".join(lines)


def camera_table(summary):
    lines = [f"Validation selected the checkpoint at {summary['epoch']} complete data epochs. Camera policies remain recorded rollouts only.", "",
             "| Checkpoint, epochs | Nominal validation completion |", "|---:|---:|"]
    for row in summary["validation"]:
        lines.append(f"| {row['epoch']} | {100 * row['success']:.1f}% |")
    lines += ["", "These validation scores choose the checkpoint. The following frozen comparison uses 200 trajectories for both encoders.", "",
              "| Camera shift (m) | Trainable MobileNet completion | Reference-encoder completion | Paired change |", "|---:|---:|---:|---:|"]
    for row in summary["comparisons"]:
        lines.append(f"| {row['camera_shift_m']} | {interval(row['original']['success'], 100, '%')} | {interval(row['reference']['success'], 100, '%')} | {interval(row['paired_difference']['success'], 100, ' pp')} |")
    lines += ["", "All frozen estimates have hierarchical 95% intervals across three training seeds and 100 paired episodes per seed. Encoder architecture, augmentation, initialization and training duration differ; this comparison does not isolate one of those changes."]
    lines += ["", "| Training seed | Complete epochs | Update attempts | Skipped updates | Timed training (s) | Hardware segments |", "|---:|---:|---:|---:|---:|---|"]
    for run in summary["training"]:
        hardware = " / ".join(dict.fromkeys(segment["environment"]["hardware"] for segment in run["segments"]))
        lines.append(f"| {run['seed']} | {run['epochs']:.0f} | {run['steps']} | {run['skipped_steps']} | {run['training_seconds']:.1f} | {hardware} |")
    lines += ["", "Training durations sum synchronized update attempts and exclude environment setup. Automatic loss scaling can skip an update to avoid nonfinite gradients. Skipped attempts remain in the epoch and timing counts. Saved optimizer and random state continue across the listed hardware segments.", "", "![Camera-policy comparison under shifts](../results/figures/camera-recipe.png)"]
    return "\n".join(lines)


def integer_table(summary):
    lines = ["| Policy / task | Weight bits | Refinement | Validation completion |", "|---|---:|---|---:|"]
    for row in summary["validation"]:
        lines.append(f"| {row['family'].upper()} / {row['task']} | {row['bits'] if row['bits'] else 'Float'} | {'Yes' if row['refined'] else 'No'} | {100 * row['success']:.1f}% |")
    lines += ["", "Validation selects the lowest integer weight precision within two percentage points of float. One fixed quantization-aware refinement is tried only when four-bit post-training quantization misses that margin.", "",
              "| Policy / task | Selected weight bits | Within validation margin | Float completion | Integer completion | Paired change | Packed weights (kB) | Other typed buffers (kB) | Multiply-accumulates per chunk |",
              "|---|---:|---|---:|---:|---:|---:|---:|---:|"]
    for row in summary["comparisons"]:
        choice, memory = row["selection"], row["precision"]
        others = sum(memory[key] for key in ["bias_bytes", "lookup_bytes", "coefficient_bytes", "constant_bytes", "input_normalization_bytes"])
        lines.append(f"| {choice['family'].upper()} / {choice['task']} | {choice['bits']} | {'Yes' if choice['within_margin'] else 'No'} | {interval(row['float']['success'], 100, '%')} | {interval(row['integer']['success'], 100, '%')} | {interval(row['paired_difference']['success'], 100, ' pp')} | {memory['packed_weight_bytes'] / 1000:.3f} | {others / 1000:.3f} | {memory['macs_per_chunk']} |")
    lines += ["", "Frozen estimates use three training seeds, 100 paired episodes per seed and hierarchical 95% intervals. All intermediate activations have eight-bit ranges. This is integer-arithmetic emulation on CPU, without hardware synthesis or accelerator timing.", "",
              "A kB is 1,000 bytes. Weight storage is the packed payload. Other typed buffers include biases, integer rescaling coefficients, lookup tables, constants and input normalization. Archive/text overhead and temporary emulator arrays are excluded. Multiply-accumulates count dense and attention matrix products; scalar rescaling, normalization and lookups are excluded. If no precision meets the validation margin, the selected integer is a reported comparison and float remains the retained policy."]
    cost = summary["cost"]
    lines += ["", f"The fixed refinement used {cost['refinement_runs']} training runs and {cost['training_seconds']:.1f} seconds of timed updates on {cost['hardware']}. Post-training calibration uses training histories only.", "", "![Selected integer-arithmetic comparison](../results/figures/integer-arithmetic.png)"]
    return "\n".join(lines)
