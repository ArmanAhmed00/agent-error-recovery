# M1 data card

Expert (hand-coded, seeded) trajectories on ALFWorld train games, rendered with `src/prompt.py`, templated thoughts, windows of up to 12 agent turns. Built by `python -m src.train.build_m1`. `train.jsonl` (36 MB) and `trajectories.jsonl` are not in git; rebuild with the command above.

- **seed**: `42`
- **window_turns**: `12`
- **max_length**: `2048`
- **tokenizer**: `"Qwen2.5-7B-Instruct tokenizer, rebuilt from llama.cpp's Qwen2 vocab + the Qwen2.5-7B-Instruct chat template (Hugging Face was unreachable from the build machine; same token ids)"`
- **games**: `{"train_games": 3553, "expert_solved": 2814, "expert_failed": 739, "expert_errors": 0}`
- **trajectory_turns**: `{"n": 2814, "min": 4, "mean": 16.0, "p50": 13, "p95": 40, "max": 50}`
- **dropped_steps**: `{"help": 81}`
- **windows**: `{"candidates": 45136, "over_max_length": 0, "eligible": 45136, "sampled": 10000}`
- **sampled_agent_turns_per_example**: `{"n": 10000, "min": 1, "mean": 8.1, "p50": 9, "p95": 12, "max": 12}`
- **sampled_task_types**: `{"look_at_obj_in_light": 868, "pick_and_place_simple": 1989, "pick_clean_then_place_in_recep": 2297, "pick_cool_then_place_in_recep": 1833, "pick_heat_then_place_in_recep": 1732, "pick_two_obj_and_place": 1281}`
- **sampled_distinct_games**: `2603`
- **sampled_tokens**: `{"n": 10000, "min": 376, "mean": 837.9, "p50": 884, "p95": 1139, "max": 1398}`
- **all_candidate_tokens**: `{"n": 45136, "min": 376, "mean": 841.3, "p50": 886, "p95": 1140, "max": 1462}`
- **actions_by_verb**: `{"go": 22463, "open": 5276, "look": 5199, "close": 4356, "take": 3013, "move": 2673, "clean": 620, "cool": 491, "heat": 436, "use": 302, "examine": 223, "inventory": 84}`
- **built_on**: `"2026-12-02, CPU, 2 workers, ~100 min; expert seeded per game (seed 42)"`
- **masking_check**: `{"examples_tokenized": 10000, "truncated": 0, "unparseable_agent_turns": 0, "total_tokens": 8379019, "trained_on_tokens": 1440431}`
