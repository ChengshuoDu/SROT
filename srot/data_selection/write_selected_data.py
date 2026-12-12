# Adapted from LESS (https://github.com/princeton-nlp/LESS), MIT License,
# Copyright (c) 2021 Princeton Natural Language Processing.
# Top-p subset export from SROT selection scores.
import argparse
import os
import torch


def parse_args():
    argparser = argparse.ArgumentParser(
        description="Script for selecting the data for training"
    )
    argparser.add_argument(
        "--train_file_names",
        type=str,
        nargs="+",
        help="Source dataset names (as passed to matching_srot.py)",
    )
    argparser.add_argument(
        "--train_files",
        type=str,
        nargs="+",
        help="The path of the training file that corresponds to the score file",
    )
    argparser.add_argument(
        "--target_task_names",
        type=str,
        nargs="+",
        help="The name of the target task",
    )
    argparser.add_argument(
        "--output_path",
        type=str,
        default="selected_data",
        help="The path to the output",
    )
    argparser.add_argument(
        "--percentage",
        type=float,
        required=True,
        help="The percentage of the data to be selected",
    )

    args = argparser.parse_args()
    return args


if __name__ == "__main__":
    args = parse_args()

    assert len(args.train_file_names) == len(args.train_files)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for target_task in args.target_task_names:
        task_dir = os.path.join(args.output_path, target_task)

        # Scores are read from task_dir; outputs are written to task_dir/<percentage>/.
        output_dir = os.path.join(task_dir, str(args.percentage))

        os.makedirs(output_dir, exist_ok=True)

        score_paths = [
            os.path.join(task_dir, f"{task_name}_srot_score.pt")
            for task_name in args.train_file_names
        ]

        num_samples = []
        for sp in score_paths:
            if not os.path.isfile(sp):
                raise FileNotFoundError(
                    f"Missing score file: {sp}\n"
                    f"Run srot/scripts/select_data.sh with the same OUTPUT_PATH first."
                )
            num_samples.append(len(torch.load(sp, map_location=device)))

        total_samples = sum(num_samples)

        num_selected = int(args.percentage * total_samples)

        all_scores = []
        for sp in score_paths:
            score = torch.load(sp, map_location=device)
            all_scores.append(score)
        all_scores = torch.cat(all_scores, dim=0)

        # Rank all source examples by score.
        file_specific_index = torch.cat(
            [torch.arange(line_num) for line_num in num_samples]
        ).to(device)

        data_from = torch.cat(
            [torch.ones(line_num, dtype=torch.long) * i for i, line_num in enumerate(num_samples)]
        ).to(device)

        sorted_scores, sorted_index = torch.sort(all_scores, dim=0, descending=True)

        data_from = data_from[sorted_index]
        sorted_index = file_specific_index[sorted_index]

        sorted_score_file = os.path.join(output_dir, "sorted.csv")
        with open(sorted_score_file, "w", encoding="utf-8", errors="ignore") as f:
            f.write("file name, index, score\n")
            for score, index, name in zip(sorted_scores, sorted_index, data_from):
                f.write(
                    f"{args.train_file_names[name.item()]}, {index.item()}, {round(score.item(), 6)}\n"
                )

        # Export the top-ranked examples.
        all_lines = []
        for i, train_file in enumerate(args.train_files):
            with open(train_file, "r", encoding="utf-8", errors="ignore") as f:
                all_lines.append(f.readlines()[:num_samples[i]])

        final_index_list = sorted_index[:num_selected].tolist()
        final_data_from = data_from[:num_selected].tolist()

        out_jsonl = os.path.join(output_dir, f"top_p{args.percentage}.jsonl")
        with open(out_jsonl, "w", encoding="utf-8", errors="ignore") as f:
            for idx, src_id in zip(final_index_list, final_data_from):
                try:
                    f.write(all_lines[src_id][idx])
                except Exception as e:
                    raise RuntimeError(
                        f"Failed writing line: src_id={src_id}, idx={idx}, output={out_jsonl}"
                    ) from e
        print(f"[SROT] Selected subset saved to {out_jsonl}")
