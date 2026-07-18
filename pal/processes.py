
import numpy as np


def _process_assignment(al_settings: dict, processor_list: list):
    n_pred = al_settings["pred_process"]            # number of prediction processes
    n_orcl = al_settings["orcl_process"]            # number of oracle processes
    n_gene = al_settings["gene_process"]            # number of generator processes
    n_ml = al_settings["ml_process"]                # number of machine learning processes

    # assign task to processes
    if al_settings["designate_task_number"]:
        processor_info = {}
        for proc_rank, host in processor_list:
            if proc_rank < 2:
                continue

            processor_info.setdefault(host, []).append(proc_rank)
        for kernel, proc_list in al_settings["task_per_node"].items():
            if proc_list is not None and len(proc_list) != len(processor_info.keys()):
                raise ValueError(
                    f"{kernel} in task_per_node specify assignment for {len(proc_list)} " +
                    f"nodes while {len(processor_info.keys())} available. Check the " +
                    "task_per_node in al_setting."
                )

        # lists for process ranks
        rank_info = {    # record the task distribution on each node
            "prediction": {},
            "generator": {},
            "oracle": {},
            "learning": {},
        }
        ranks = {}
        kernel_map = {
            "prediction": "pred_process",
            "generator": "gene_process",
            "oracle": "orcl_process",
            "learning": "ml_process",
        }
        # assign processes on each node to different tasks if 'task_per_node' is not None:
        for kernel in ["prediction", "generator", "oracle", "learning"]:
            ranks[kernel] = []
            if al_settings["task_per_node"][kernel] is None:
                continue
            _add_procs(ranks[kernel], rank_info[kernel], al_settings["task_per_node"][kernel], processor_info)

        # assign left over processes:
        for kernel in ["prediction", "generator", "oracle", "learning"]:
            if al_settings["task_per_node"][kernel] is not None:
                continue
            _add_procs(ranks[kernel], rank_info[kernel], al_settings[kernel_map[kernel]], processor_info)

        for key, rank in ranks.items():
            label = kernel_map[key]
            if len(rank) != al_settings[label]:
                raise ValueError(f"Number of {key} processes ({len(rank)}) does not match {label} ({al_settings[label]}) after assignment. Check the task_per_node setting.")
            if al_settings["task_per_node"][kernel] is not None:
                for node_idx, host in enumerate(processor_info.keys()):
                    if node_idx < len(al_settings["task_per_node"][kernel]) and al_settings["task_per_node"][kernel][node_idx] != rank_info[kernel].get(host, 0):
                        raise ValueError(f"Number of {key} processes on node '{host}' ({rank_info[kernel].get(host, 0)}) does not match task_per_node ({al_settings['task_per_node'][kernel][node_idx]}) after assignment. Check the task_per_node setting.")
        return ranks["prediction"], ranks["generator"], ranks["oracle"], ranks["learning"], f"Task distribution on each processor after assignment: {rank_info}."
    else:
        # assign by order
        rank_pred = list(range(2, n_pred+2))
        rank_gene = list(range(n_pred+2, n_gene+n_pred+2))
        rank_orcl = list(range(n_gene+n_pred+2, n_orcl+n_gene+n_pred+2))
        rank_ml = list(range(n_gene+n_orcl+n_pred+2, n_ml+n_gene+n_orcl+n_pred+2))
        return rank_pred, rank_gene, rank_orcl, rank_ml, None


def _add_procs(rank, rank_info0, n_procs, processor_info):
    if isinstance(n_procs, int):
        n_procs = [n_procs] * len(processor_info)
    for node_idx, (host, proc_ranks) in enumerate(processor_info.items()):
        while len(proc_ranks) > 0 and len(rank) < n_procs[node_idx]:
            rank.append(proc_ranks[0])
            rank_info0.setdefault(host, 0)
            rank_info0[host] += 1
            del proc_ranks[0]
