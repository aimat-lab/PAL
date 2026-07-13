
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
        for kernel, lis in al_settings["task_per_node"].items():
            if lis is not None and len(lis) != len(processor_info.keys()):
                raise ValueError(
                    f"{kernel} in task_per_node specify assignment for {len(lis)} \
                      nodes while {len(processor_info.keys())} available. Check the \
                      task_per_node in al_setting."
                )

        # lists for process ranks
        rank_pred = []
        rank_gene = []
        rank_orcl = []
        rank_ml = []
        rank_info = {    # record the task distribution on each node
            "Prediction": {},
            "Generator": {},
            "Oracle": {},
            "Learning": {},
        }
        # assign processes on each node to different tasks
        node_idx = -1
        for node in processor_info.keys():
            node_idx += 1
            # assign Prediction tasks
            if len(rank_pred) < n_pred:
                if not al_settings["task_per_node"]['prediction'] is None:
                    l1, l2 = np.split(processor_info[node], [min(al_settings["task_per_node"]['prediction'][node_idx], n_pred-len(rank_pred)),])
                else:
                    l1, l2 = np.split(processor_info[node], [n_pred-len(rank_pred),])
                rank_pred += l1.tolist()
                processor_info[node] = l2.tolist()
                rank_info["Prediction"][node] = rank_info["Prediction"].get(node, 0) + len(l1)
                if len(processor_info[node]) == 0: continue
            # assign Generator tasks
            if len(rank_gene) < n_gene:
                if not al_settings["task_per_node"]['generator'] is None:
                    l1, l2 = np.split(processor_info[node], [min(al_settings["task_per_node"]['generator'][node_idx], n_gene-len(rank_gene)),])
                else:
                    l1, l2 = np.split(processor_info[node], [n_gene-len(rank_gene),])
                rank_gene += l1.tolist()
                processor_info[node] = l2.tolist()
                rank_info["Generator"][node] = rank_info["Generator"].get(node, 0) + len(l1)
                if len(processor_info[node]) == 0: continue
            # assign Oracle tasks
            if len(rank_orcl) < n_orcl:
                if not al_settings["task_per_node"]['oracle'] is None:
                    l1, l2 = np.split(processor_info[node], [min(al_settings["task_per_node"]['oracle'][node_idx], n_orcl-len(rank_orcl)),])
                else:
                    l1, l2 = np.split(processor_info[node], [n_orcl-len(rank_orcl),])
                rank_orcl += l1.tolist()
                processor_info[node] = l2.tolist()
                rank_info["Oracle"][node] = rank_info["Oracle"].get(node, 0) + len(l1)
                if len(processor_info[node]) == 0: continue
            # assign Prediction tasks
            if len(rank_ml) < n_ml:
                if not al_settings["task_per_node"]['learning'] is None:
                    l1, l2 = np.split(processor_info[node], [min(al_settings["task_per_node"]['learning'][node_idx], n_ml-len(rank_ml)),])
                else:
                    l1, l2 = np.split(processor_info[node], [n_ml-len(rank_ml),])
                rank_ml += l1.tolist()
                processor_info[node] = l2.tolist()
                rank_info["Learning"][node] = rank_info["Learning"].get(node, 0) + len(l1)
        assert len(rank_pred) == n_pred, f"Number of Prediction processes ({len(rank_pred)}) does not match n_pred ({n_pred}) after assignment. Check the task_per_node setting."
        assert len(rank_gene) == n_gene, f"Number of Generator processes ({len(rank_gene)}) does not match n_gene ({n_gene}) after assignment. Check the task_per_node setting."
        assert len(rank_orcl) == n_orcl, f"Number of Oracle processes ({len(rank_orcl)}) does not match n_orcl ({n_orcl}) after assignment. Check the task_per_node setting."
        assert len(rank_ml) == n_ml, f"Number of Training processes ({len(rank_ml)}) does not match n_ml ({n_ml}) after assignment. Check the task_per_node setting."
        return rank_pred, rank_gene, rank_orcl, rank_ml, f"Task distribution on each processor after assignment: {rank_info}."
    else:
        # assign by order
        rank_pred = list(range(2, n_pred+2))
        rank_gene = list(range(n_pred+2, n_gene+n_pred+2))
        rank_orcl = list(range(n_gene+n_pred+2, n_orcl+n_gene+n_pred+2))
        rank_ml = list(range(n_gene+n_orcl+n_pred+2, n_ml+n_gene+n_orcl+n_pred+2))
        return rank_pred, rank_gene, rank_orcl, rank_ml, None
