"""Train the MCTS league or select paired verification with --verified-policy."""

from __future__ import annotations

import sys

from train_league import main


if __name__ == "__main__":
    if "--verified-policy" in sys.argv[1:]:
        from train_mcts_policy import main as verified_main

        verified_main([arg for arg in sys.argv[1:] if arg != "--verified-policy"])
    else:
        main(fixed_training_stage="mcts")
