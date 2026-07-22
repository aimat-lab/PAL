"""Test process assignmnet."""


import pytest
from pal.processes import _process_assignment


def test_process_assignmnet_errors():
    # Test mismatch between 'task_per_node' and total number of processes per kernel:
    al_settings = {
        "pred_process": 2,
        "orcl_process": 2,
        "gene_process": 2,
        "ml_process": 2,
        "designate_task_number": True,
        "task_per_node": {
            "prediction": [0, 0],
            "generator": [1, 1],
            "oracle": [1],
            "learning": [0],
        }
    }
    processor_list = [(0, "node0"), (1, "node1")]
    with pytest.raises(ValueError) as error:
        rank_pred, rank_gene, rank_orcl, rank_ml, msg = _process_assignment(processor_list=processor_list, al_settings=al_settings)
    assert str(error.value) == "prediction in task_per_node specify assignment for 2 nodes while 0 available. Check the task_per_node in al_setting."

    # Test wrong number of processes
    al_settings = {
        "pred_process": 2,
        "orcl_process": 2,
        "gene_process": 2,
        "ml_process": 2,
        "designate_task_number": True,
        "task_per_node": {
            "prediction": [0, 0],
            "generator": [1, 1],
            "oracle": [1, 1],
            "learning": [0, 0],
        }
    }
    processor_list = [(0, "node0"), (1, "node1"), (2, "node1"), (3, "node0"), (4, "node1"), (5, "node1"), (6, "node0"), (7, "node0"), (8, "node1"), (9, "node1")]
    with pytest.raises(ValueError) as error:
        rank_pred, rank_gene, rank_orcl, rank_ml, msg = _process_assignment(processor_list=processor_list, al_settings=al_settings)
    assert str(error.value) == "Number of prediction processes (0) does not match pred_process (2) after assignment. Check the task_per_node setting."

    # Test wrong number of processes on specific node
    al_settings = {
        "pred_process": 2,
        "orcl_process": 2,
        "gene_process": 2,
        "ml_process": 2,
        "designate_task_number": True,
        "task_per_node": {
            "prediction": [2, 0],
            "generator": [1, 1],
            "oracle": [1, 1],
            "learning": [2, 2],
        }
    }
    processor_list = [(0, "node0"), (1, "node1"), (2, "node1"), (3, "node0"), (4, "node0"), (5, "node1"), (6, "node0"), (7, "node0"), (8, "node1"), (9, "node1")]
    with pytest.raises(ValueError) as error:
        rank_pred, rank_gene, rank_orcl, rank_ml, msg = _process_assignment(processor_list=processor_list, al_settings=al_settings)
    assert str(error.value) == "Number of prediction processes on node 'node1' (0) does not match task_per_node (2) after assignment. Check the task_per_node setting."

def test_process_assignment():
    # Test case 'designate_task_number' is False:
    al_settings = {
        "pred_process": 2,
        "orcl_process": 2,
        "gene_process": 2,
        "ml_process": 2,
        "designate_task_number": False,
    }
    processor_list = None
    rank_pred, rank_gene, rank_orcl, rank_ml, msg = _process_assignment(processor_list=processor_list, al_settings=al_settings)
    assert rank_pred == [2, 3]
    assert rank_gene == [4, 5]
    assert rank_orcl == [6, 7]
    assert rank_ml == [8, 9]
    assert msg is None

    # Test case 'designate_task_number' is True:
    al_settings = {
        "pred_process": 2,
        "orcl_process": 2,
        "gene_process": 2,
        "ml_process": 2,
        "designate_task_number": True,
        "task_per_node": {
            "prediction": [2, 0],
            "generator": [0, 2],
            "oracle": [2, 0],
            "learning": [0, 2],
        }
    }
    processor_list = [(0, "node0"), (1, "node0"), (2, "node1"), (3, "node0"), (4, "node1"), (5, "node1"), (6, "node0"), (7, "node0"), (8, "node1"), (9, "node0")]
    rank_pred, rank_gene, rank_orcl, rank_ml, msg = _process_assignment(processor_list=processor_list, al_settings=al_settings)
    assert rank_pred == [2, 4]
    assert rank_gene == [3, 6]
    assert rank_orcl == [5, 8]
    assert rank_ml == [7, 9]
    assert msg == "Task distribution on each processor after assignment: {'prediction': {'node1': 2}, 'generator': {'node0': 2}, 'oracle': {'node1': 2}, 'learning': {'node0': 2}}."

    # Test case 'designate_task_number' is True and 'task_per_node' is None:
    al_settings = {
        "pred_process": 2,
        "orcl_process": 2,
        "gene_process": 2,
        "ml_process": 2,
        "designate_task_number": True,
        "task_per_node": {
            "prediction": [2, 0],
            "generator": None,
            "oracle": None,
            "learning": None,
        }
    }
    processor_list = [(0, "node0"), (1, "node0"), (2, "node1"), (3, "node0"), (4, "node1"), (5, "node1"), (6, "node0"), (7, "node0"), (8, "node1"), (9, "node0")]
    rank_pred, rank_gene, rank_orcl, rank_ml, msg = _process_assignment(processor_list=processor_list, al_settings=al_settings)
    assert rank_pred == [2, 4]
    assert rank_gene == [5, 8]
    assert rank_orcl == [3, 6]
    assert rank_ml == [7, 9]
    assert msg == "Task distribution on each processor after assignment: {'prediction': {'node1': 2}, 'generator': {'node1': 2}, 'oracle': {'node0': 2}, 'learning': {'node0': 2}}."

    al_settings = {
        "pred_process": 2,
        "orcl_process": 2,
        "gene_process": 2,
        "ml_process": 2,
        "designate_task_number": True,
        "task_per_node": {
            "prediction": None,
            "generator": [0, 2],
            "oracle": [2, 0],
            "learning": [0, 2],
        }
    }
    processor_list = [(0, "node0"), (1, "node0"), (2, "node1"), (3, "node0"), (4, "node1"), (5, "node1"), (6, "node0"), (7, "node0"), (8, "node1"), (9, "node0")]
    rank_pred, rank_gene, rank_orcl, rank_ml, msg = _process_assignment(processor_list=processor_list, al_settings=al_settings)
    assert rank_pred == [5, 8]
    assert rank_gene == [3, 6]
    assert rank_orcl == [2, 4]
    assert rank_ml == [7, 9]
    assert msg == "Task distribution on each processor after assignment: {'prediction': {'node1': 2}, 'generator': {'node0': 2}, 'oracle': {'node1': 2}, 'learning': {'node0': 2}}."
